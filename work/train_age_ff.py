#!/usr/bin/env python3
"""Train fast 9-bin -> 3-class age model on FairFace train (NO val!) with robot camera physics."""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)

AGE9_NAMES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]
RACE_NAMES = ["East Asian", "Indian", "Black", "White", "Middle Eastern", "Latino_Hispanic", "Southeast Asian"]
AGE3_CLASSES = ["child", "teen", "adult"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bin9_to_3(b9: int) -> int:
    return 0 if b9 <= 1 else (1 if b9 == 2 else 2)


def robot_face_degrade(rgb: np.ndarray, img_size: int, rng: np.random.Generator, train: bool) -> np.ndarray:
    """Simulate robot_camera.face_shot physics with wider-than-candidate variation."""
    h, w = rgb.shape[:2]
    x = rgb
    if train:
        if rng.random() < 0.5:
            x = np.ascontiguousarray(x[:, ::-1, :])
        # Slight crop/scale/rotation to match margin 0.35 + bbox jitter
        if rng.random() < 0.9:
            ang = float(rng.uniform(-14.0, 14.0))
            sc = float(rng.uniform(0.82, 1.18))
            tx = float(rng.uniform(-0.06, 0.06)) * w
            ty = float(rng.uniform(-0.06, 0.06)) * h
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        fp = float(rng.uniform(22.0, 132.0))
        margin = float(rng.uniform(0.28, 0.45))
        blur = float(rng.uniform(0.25, 1.45))
        mot = int(rng.integers(0, 5))
        gain = float(rng.uniform(0.68, 1.42))
        wb = float(rng.uniform(0.86, 1.14))
        clip_w = float(rng.uniform(0.89, 1.0))
        noise = float(rng.uniform(1.0, 7.0))
        jpeg_q = int(rng.integers(40, 92))
    else:
        fp = float(rng.uniform(24.0, 120.0))
        margin = 0.35
        blur = float(rng.uniform(0.4, 1.1))
        mot = int(rng.integers(0, 4))
        gain = float(rng.uniform(0.75, 1.35))
        wb = float(rng.uniform(0.90, 1.10))
        clip_w = float(rng.uniform(0.92, 1.0))
        noise = float(rng.uniform(1.5, 5.0))
        jpeg_q = int(rng.integers(55, 85))

    # Downscale to native camera face size first!
    side = max(24, int(round(fp * (1.0 + 2.0 * margin))))
    x = cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA)

    if blur > 0.05:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    if mot >= 2:
        k = np.zeros((mot, mot), np.float32)
        k[mot // 2, :] = 1.0 / mot
        rot = cv2.getRotationMatrix2D(((mot - 1) / 2.0, (mot - 1) / 2.0), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, rot, (mot, mot))
        k /= max(float(k.sum()), 1e-6)
        x = cv2.filter2D(x, -1, k)

    xf = x.astype(np.float32) / 255.0
    if train and rng.random() < 0.6:
        xf = np.clip(xf, 0.0, 1.0) ** float(rng.uniform(0.82, 1.22))
    xf *= gain
    xf[..., 2] *= wb       # B channel in RGB
    xf[..., 0] *= 2.0 - wb # R channel in RGB
    xf = np.minimum(xf / clip_w, 1.0)
    sigma = (noise / 255.0) * np.sqrt(np.clip(xf, 0.02, 1.0) / 0.5)
    xf = np.clip(xf + rng.standard_normal(xf.shape).astype(np.float32) * sigma, 0.0, 1.0)
    x = (xf * 255.0 + 0.5).astype(np.uint8)

    bgr = cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    if ok:
        x = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    return cv2.resize(x, (img_size, img_size), interpolation=cv2.INTER_LINEAR)


class FairFaceDS(Dataset):
    def __init__(self, hf_ds, indices, img_size: int, train: bool, seed: int = 0):
        self.ds = hf_ds
        self.indices = indices
        self.img_size = img_size
        self.train = train
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        row = self.ds[idx]
        rgb = np.array(row["image"].convert("RGB"))
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed + idx)
        rgb = robot_face_degrade(rgb, self.img_size, rng, self.train)
        ten = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(ten), int(row["age"]), int(row["race"])


class AgeWrapper(nn.Module):
    """Wraps 9-bin backbone and outputs 3-class probabilities [child, teen, adult]."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        p9 = F.softmax(self.backbone(x), dim=1)
        p_child = p9[:, 0:2].sum(dim=1, keepdim=True)
        p_teen = p9[:, 2:3]
        p_adult = p9[:, 3:9].sum(dim=1, keepdim=True)
        return torch.cat([p_child, p_teen, p_adult], dim=1)


def score_age(y3, races, probs3, mult):
    pred = (probs3 * mult[None, :]).argmax(axis=1)

    def pts(v, op, thr, target):
        if v is None or math.isnan(v):
            return 0.0
        if (v < thr) if op == ">=" else (v > thr):
            return 0.0
        span = (target - thr) if op == ">=" else (thr - target)
        done = (v - thr) if op == ">=" else (thr - v)
        return min(12.0, 6.0 + 4.0 * done / span)

    def rec(m, k):
        mk = m & (y3 == k)
        return float((pred[mk] == k).sum() / mk.sum()) if mk.sum() else float("nan")

    def ba(m):
        rs = [rec(m, k) for k in range(3)]
        return float(sum(rs) / 3.0)

    all_m = np.ones(len(y3), dtype=bool)
    r0, r1, r2 = rec(all_m, 0), rec(all_m, 1), rec(all_m, 2)
    b = ba(all_m)
    per = [ba(races == g) for g in range(7) if (races == g).sum() >= 30]
    gap = max(0.0, b - min(per)) if len(per) >= 2 else 0.0
    ok = b >= 0.68
    ps = [pts(b, ">=", 0.68, 0.85),
          pts(r0, ">=", 0.85, 0.95) if ok else 0.0,
          pts(r1, ">=", 0.40, 0.70) if ok else 0.0,
          pts(r2, ">=", 0.90, 0.97) if ok else 0.0,
          pts(gap, "<=", 0.05, 0.02) if ok else 0.0]
    return float(sum(ps) / len(ps)), {"bal_acc": round(b, 4), "rec": [round(r0, 4), round(r1, 4), round(r2, 4)], "race_gap": round(gap, 4)}


def calibrate_age(y3, races, probs3, seed=42):
    rng = np.random.default_rng(seed)
    best_m = np.ones(3, dtype=np.float32)
    best_tp, best_info = score_age(y3, races, probs3, best_m)
    print(f"  [cal val] raw  tp={best_tp:.2f} info={best_info}")
    best_obj = best_tp
    for scale, iters in [(0.6, 2000), (0.2, 1500), (0.06, 1000)]:
        center = np.log(best_m)
        for _ in range(iters):
            cand = np.clip(np.exp(center + rng.normal(0.0, scale, size=3)), 0.35, 3.0).astype(np.float32)
            cand /= np.exp(np.mean(np.log(cand)))
            tp, info = score_age(y3, races, probs3, cand)
            obj = tp - 0.05 * float(np.sum(np.log(cand) ** 2))
            if obj > best_obj:
                best_obj, best_tp, best_m, best_info = obj, tp, cand, info
    print(f"  [cal val] best tp={best_tp:.2f} mult={np.round(best_m, 4).tolist()} info={best_info}")
    return best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="work/models_age_ff")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out_dir = Path(a.out_dir) / a.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[age-ff] Loading HuggingFaceM4/FairFace train split ONLY...")
    ds = load_dataset("HuggingFaceM4/FairFace", "1.25", split="train")
    ages = np.array(ds["age"])
    races = np.array(ds["race"])
    strat = np.array([f"{x}|{r}" for x, r in zip(ages, races)])

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=a.seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(ds)), strat))
    print(f"[age-ff] train={len(tr_idx)} val={len(va_idx)} (NO validation split touched!)")

    tr_ds = FairFaceDS(ds, tr_idx, a.img_size, train=True, seed=a.seed)
    va_ds = FairFaceDS(ds, va_idx, a.img_size, train=False, seed=a.seed + 1000)
    tr_loader = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=a.workers, pin_memory=True, persistent_workers=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(a.backbone, pretrained=True, num_classes=9, drop_rate=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)

    warmup = 2
    def lr_fn(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        prog = (ep - warmup) / max(1, a.epochs - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_ba = -1.0
    best_probs3 = None
    va_y3 = np.array([bin9_to_3(int(ages[i])) for i in va_idx])
    va_races = np.array([int(races[i]) for i in va_idx])
    t0 = time.time()

    for ep in range(1, a.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y, _ in tr_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item()) * x.size(0)
            n += x.size(0)
        sched.step()

        # Eval on degraded FairFace-train holdout
        model.eval()
        p3_list = []
        with torch.no_grad():
            for x, _, _ in va_loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    p9 = F.softmax(model(x).float(), dim=1)
                    p9f = F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)
                    p9 = 0.5 * (p9 + p9f)
                p3 = torch.stack([p9[:, 0:2].sum(1), p9[:, 2], p9[:, 3:9].sum(1)], dim=1)
                p3_list.append(p3.cpu().numpy())
        p3_all = np.concatenate(p3_list, axis=0)
        tp, info = score_age(va_y3, va_races, p3_all, np.ones(3, dtype=np.float32))
        # Select by balanced accuracy (or tp + 5*ba) so representation is sharpest
        mark = ""
        if info["bal_acc"] > best_ba:
            best_ba = info["bal_acc"]
            best_probs3 = p3_all
            torch.save(model.state_dict(), out_dir / "best.pt")
            mark = " *"
        print(f"  ep {ep:02d}/{a.epochs} loss={loss_sum/n:.4f} val={info} raw_tp={tp:.2f} ({time.time()-t0:.0f}s){mark}", flush=True)

    # Calibrate 3-class multipliers strictly on degraded FairFace-train holdout (NO test!)
    mult = calibrate_age(va_y3, va_races, best_probs3, seed=a.seed)
    json.dump({"backbone": a.backbone, "img_size": a.img_size, "mult": mult.tolist(), "val_ba": best_ba},
              open(out_dir / "meta.json", "w"), indent=2)

    # Export ONNX wrapper outputting 3-class probabilities
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True))
    wrap = AgeWrapper(model.cpu().eval()).eval()
    onnx_p = out_dir / "model.onnx"
    dummy = torch.randn(1, 3, a.img_size, a.img_size)
    torch.onnx.export(wrap, dummy, str(onnx_p), input_names=["input"], output_names=["probs"],
                      opset_version=17, dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}}, dynamo=False)
    print(f"[age-ff] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")

    # Official test check via ORT
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    test_dir = Path("chatty-cv-test/data/age/test")
    with open(test_dir / "labels.csv", newline="", encoding="utf-8-sig") as f:
        test_rows = list(csv.DictReader(f))
    ans_p = out_dir / "age_test.csv"
    t_inf0 = time.time()
    with open(ans_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "age_group"])
        for r in test_rows:
            bgr = cv2.imread(str(test_dir / "input" / "img" / f"{r['id']}.jpg"), cv2.IMREAD_COLOR)
            bgr = cv2.resize(bgr, (a.img_size, a.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None, ...]
            p3 = sess.run(None, {"input": inp})[0][0]
            w.writerow([r["id"], AGE3_CLASSES[int((p3 * mult).argmax())]])
    dt = time.time() - t_inf0
    print(f"[age-ff] ORT x86 test: {dt:.2f}s / {len(test_rows)} imgs ({dt*1000/len(test_rows):.2f} ms/img)")
    print(f"\n=== OFFICIAL METRICS (age on test, FairFace-train 9-bin, {a.backbone}) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "age", str(test_dir / "labels.csv"), str(ans_p)], check=False)


if __name__ == "__main__":
    main()
