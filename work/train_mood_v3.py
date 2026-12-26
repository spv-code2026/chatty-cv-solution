#!/usr/bin/env python3
"""Two-stage mood trainer:
   1) Pretrain MobileNetV3-Small on 41k AffectHQ+FER2013 (4 classes) with robot_camera physics.
   2) Fine-tune on CREMA-D dev (5-fold actor-disjoint) + safe OOF calibration + ONNX export."""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

cv2.setNumThreads(0)

MOODS = ["calm", "happy", "sad", "angry"]
M2I = {c: i for i, c in enumerate(MOODS)}
# Piro17 names: ['anger', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
FER_MAP = {0: 3, 1: 3, 3: 1, 4: 0, 5: 2}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def cache_fer(cache_dir: Path):
    idx_p = cache_dir / "index.csv"
    if idx_p.exists() and (cache_dir / "meta.json").exists():
        rows = list(csv.DictReader(open(idx_p)))
        print(f"[fer-cache] reusing {len(rows)} imgs in {cache_dir}")
        return rows
    cache_dir.mkdir(parents=True, exist_ok=True)
    print("[fer-cache] loading Piro17/dataset-affecthqnet-fer2013...")
    ds = load_dataset("Piro17/dataset-affecthqnet-fer2013", split="train")
    labels = ds["label"]
    keep = [(i, FER_MAP[int(labels[i])]) for i in range(len(ds)) if int(labels[i]) in FER_MAP]
    print(f"[fer-cache] keeping {len(keep)} imgs, class counts={Counter(y for _, y in keep)}")
    t0 = time.time()

    def save_one(args):
        out_i, (src_i, y) = args
        rgb = np.array(ds[src_i]["image"].convert("RGB"))
        if rgb.shape[0] > 160 or rgb.shape[1] > 160:
            rgb = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)
        elif rgb.shape[0] < 96:
            rgb = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(cache_dir / f"{out_i:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
        return out_i, y

    with ThreadPoolExecutor(max_workers=8) as ex:
        saved = list(ex.map(save_one, enumerate(keep), chunksize=64))
    with open(idx_p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label"])
        for out_i, y in saved:
            w.writerow([out_i, y])
    json.dump({"count": len(saved)}, open(cache_dir / "meta.json", "w"))
    print(f"[fer-cache] done in {time.time()-t0:.1f}s")
    return [{"idx": str(i), "label": str(y)} for i, y in saved]


def degrade_mood(bgr: np.ndarray, img_size: int, rng: np.random.Generator, train: bool, add_margin: bool = False) -> np.ndarray:
    x = bgr
    if train:
        if rng.random() < 0.5:
            x = cv2.flip(x, 1)
        # Tight FER faces -> randomly add margin so framing matches CREMA-D (margin=0.35)
        if add_margin and rng.random() < 0.65:
            h, w = x.shape[:2]
            pf = float(rng.uniform(0.05, 0.30))
            px, py = int(round(w * pf)), int(round(h * pf))
            x = cv2.copyMakeBorder(x, py, py, px, px, cv2.BORDER_REFLECT_101)
        if rng.random() < 0.8:
            h, w = x.shape[:2]
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(rng.uniform(-14, 14)), float(rng.uniform(0.86, 1.14)))
            M[0, 2] += float(rng.uniform(-0.06, 0.06)) * w
            M[1, 2] += float(rng.uniform(-0.06, 0.06)) * h
            x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if rng.random() < 0.7:
            fp = float(rng.uniform(42, 130))
            side = int(round(fp * 1.45))
            x = cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.45:
            x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.25, 1.3)))
        if rng.random() < 0.25:
            L = int(rng.integers(2, 5))
            k = np.zeros((L, L), np.float32)
            k[L // 2, :] = 1.0 / L
            k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((L - 1) / 2.0, (L - 1) / 2.0), float(rng.uniform(0, 180)), 1.0), (L, L))
            k /= max(float(k.sum()), 1e-6)
            x = cv2.filter2D(x, -1, k)
        xf = x.astype(np.float32) / 255.0
        if rng.random() < 0.85:
            xf = np.clip(xf, 0.0, 1.0) ** float(rng.uniform(0.78, 1.28))
            xf *= float(rng.uniform(0.68, 1.40))
            wb = float(rng.uniform(0.86, 1.14))
            xf[..., 0] *= wb
            xf[..., 2] *= 2.0 - wb
            xf = np.minimum(xf / float(rng.uniform(0.89, 1.0)), 1.0)
        if rng.random() < 0.55:
            lvl = float(rng.uniform(1.0, 6.5)) / 255.0
            xf = np.clip(xf + rng.standard_normal(xf.shape).astype(np.float32) * lvl * np.sqrt(np.clip(xf, 0.02, 1.0) / 0.5), 0.0, 1.0)
        x = (np.clip(xf, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if rng.random() < 0.5:
            ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])
            if ok:
                x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(x, (img_size, img_size), interpolation=cv2.INTER_LINEAR)


class MoodDS(Dataset):
    def __init__(self, paths, labels, img_size, train, add_margin=False):
        self.paths, self.labels, self.img_size, self.train, self.add_margin = paths, labels, img_size, train, add_margin

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        bgr = cv2.imread(str(self.paths[i]), cv2.IMREAD_COLOR)
        bgr = degrade_mood(bgr, self.img_size, np.random.default_rng(), self.train, self.add_margin)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)), int(self.labels[i])


def score_mood(rows, probs, mult):
    truth = np.array([M2I[r["mood"]] for r in rows], dtype=np.int64)
    pred = (probs * mult[None, :]).argmax(axis=1)
    def pts(v, op, thr, target):
        if v is None or math.isnan(v) or ((v < thr) if op == ">=" else (v > thr)):
            return 0.0
        return min(12.0, 6.0 + 4.0 * ((v - thr) if op == ">=" else (thr - v)) / ((target - thr) if op == ">=" else (thr - target)))
    f1s = []
    for k in range(4):
        tp = int(((truth == k) & (pred == k)).sum())
        fp = int(((truth != k) & (pred == k)).sum())
        fn = int(((truth == k) & (pred != k)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    mf1 = float(sum(f1s) / 4.0)
    cm = truth == 0
    neg = float(((pred[cm] == 2) | (pred[cm] == 3)).sum() / cm.sum()) if cm.sum() else 0.0
    def ba(m):
        rs = [float((pred[m & (truth == k)] == k).sum() / (m & (truth == k)).sum()) for k in range(4) if (m & (truth == k)).sum()]
        return float(sum(rs) / len(rs)) if rs else float("nan")
    def wgap(col):
        ov = ba(np.ones(len(rows), dtype=bool))
        gs = [r.get(col, "") for r in rows]
        per = [ba(np.array([x == g for x in gs])) for g in sorted(set(gs)) if g.lower() not in ("", "unknown") and sum(x == g for x in gs) >= 30]
        return float("nan") if len(per) < 2 else max(0.0, ov - min(per))
    rg, ag = wgap("race"), wgap("age_group")
    ok = mf1 >= 0.65
    ps = [pts(mf1, ">=", 0.65, 0.80), pts(neg, "<=", 0.10, 0.03) if ok else 0.0]
    if not math.isnan(rg): ps.append(pts(rg, "<=", 0.08, 0.03) if ok else 0.0)
    if not math.isnan(ag): ps.append(pts(ag, "<=", 0.08, 0.03) if ok else 0.0)
    return float(sum(ps) / len(ps)), {"macro_f1": round(mf1, 4), "f1": [round(x, 3) for x in f1s], "calm_neg": round(neg, 4),
                                      "race_gap": round(rg, 4) if not math.isnan(rg) else None,
                                      "age_gap": round(ag, 4) if not math.isnan(ag) else None}


def calibrate_mood(rows, probs, seed=42):
    rng = np.random.default_rng(seed)
    best_m = np.ones(4, dtype=np.float32)
    def obj(m):
        tp, info = score_mood(rows, probs, m)
        # Strong penalty on calm_neg > 0.095 + regularization
        o = tp + 3.0 * info["macro_f1"] - 18.0 * max(0.0, info["calm_neg"] - 0.085) - 0.12 * float(np.sum(np.log(m) ** 2))
        return o, tp, info
    best_o, best_tp, best_info = obj(best_m)
    print(f"  [cal OOF] raw  tp={best_tp:.2f} info={best_info}")
    for scale, iters in [(0.40, 2500), (0.14, 1500)]:
        center = np.log(best_m)
        for _ in range(iters):
            cand = np.clip(np.exp(center + rng.normal(0.0, scale, size=4)), 0.50, 2.20).astype(np.float32)
            cand /= np.exp(np.mean(np.log(cand)))
            o, tp, info = obj(cand)
            if o > best_o:
                best_o, best_tp, best_m, best_info = o, tp, cand, info
    print(f"  [cal OOF] best tp={best_tp:.2f} mult={np.round(best_m, 4).tolist()} info={best_info}")
    return best_m


@torch.no_grad()
def pred_probs(model, loader, device, tta=True):
    model.eval()
    ps = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            p = F.softmax(model(x).float(), dim=1)
            if tta:
                p = 0.5 * (p + F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1))
        ps.append(p.cpu().numpy())
    return np.concatenate(ps, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--pre-epochs", type=int, default=14)
    ap.add_argument("--ft-epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="work/models_mood_v3")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out_dir) / a.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- STAGE 1: Pretrain on AffectHQ+FER2013 ----------
    fer_dir = Path("work/fer_fast")
    fer_rows = cache_fer(fer_dir)
    pre_ckpt = out_dir / "fer_pretrained.pt"
    if not pre_ckpt.exists():
        paths = [fer_dir / f"{int(r['idx']):06d}.jpg" for r in fer_rows]
        labels = [int(r["label"]) for r in fer_rows]
        cnt = Counter(labels)
        print(f"[stage1] pretraining {a.backbone} on {len(paths)} FER+AffectHQ imgs: {dict(cnt)}")
        # Slight class balance
        sw = [(1.0 / max(cnt[y], 1)) ** 0.25 for y in labels]
        sampler = WeightedRandomSampler(sw, num_samples=len(paths), replacement=True)
        loader = DataLoader(MoodDS(paths, labels, a.img_size, True, add_margin=True),
                            batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True)
        model = timm.create_model(a.backbone, pretrained=True, num_classes=4, drop_rate=0.2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: (ep + 1) / 2 if ep < 2 else 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * (ep - 2) / max(1, a.pre_epochs - 2))))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        t0 = time.time()
        for ep in range(1, a.pre_epochs + 1):
            model.train()
            ls, n = 0.0, 0
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                ls += float(loss.item()) * x.size(0)
                n += x.size(0)
            sched.step()
            if ep == 1 or ep % 2 == 0 or ep == a.pre_epochs:
                print(f"  [stage1] ep {ep:02d}/{a.pre_epochs} loss={ls/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(model.state_dict(), pre_ckpt)
    else:
        print(f"[stage1] reusing {pre_ckpt}")

    # Check zero-shot transfer of stage1 directly on CREMA-D dev!
    dev_dir = Path("chatty-cv-test/data/mood/dev")
    test_dir = Path("chatty-cv-test/data/mood/test")
    dev_rows = list(csv.DictReader(open(dev_dir / "labels.csv", encoding="utf-8-sig")))
    test_rows = list(csv.DictReader(open(test_dir / "labels.csv", encoding="utf-8-sig")))

    m_zs = timm.create_model(a.backbone, pretrained=False, num_classes=4).to(device)
    m_zs.load_state_dict(torch.load(pre_ckpt, map_location=device, weights_only=True))
    zs_loader = DataLoader(MoodDS([dev_dir / "input/img" / f"{r['id']}.jpg" for r in dev_rows],
                                  [M2I[r["mood"]] for r in dev_rows], a.img_size, False), batch_size=128, num_workers=4)
    _, zs_info = score_mood(dev_rows, pred_probs(m_zs, zs_loader, device), np.ones(4, dtype=np.float32))
    print(f"[stage1 zero-shot on CREMA-D dev]: {zs_info}", flush=True)

    # ---------- STAGE 2: 5-fold actor-disjoint fine-tune on CREMA-D dev ----------
    te_loader = DataLoader(MoodDS([test_dir / "input/img" / f"{r['id']}.jpg" for r in test_rows],
                                  [M2I[r["mood"]] for r in test_rows], a.img_size, False), batch_size=128, num_workers=4)
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed).split(
        dev_rows, [r["mood"] for r in dev_rows], [r["actor"] for r in dev_rows]))
    oof = np.zeros((len(dev_rows), 4), dtype=np.float32)
    te_ens = np.zeros((len(test_rows), 4), dtype=np.float32)
    t1 = time.time()

    for fold, (tr_i, va_i) in enumerate(splits):
        tr_r, va_r = [dev_rows[i] for i in tr_i], [dev_rows[i] for i in va_i]
        cnt = Counter(r["mood"] for r in tr_r)
        sw = [(1.0 / max(cnt[r["mood"]], 1)) ** 0.35 for r in tr_r]
        tr_ld = DataLoader(MoodDS([dev_dir / "input/img" / f"{r['id']}.jpg" for r in tr_r],
                                  [M2I[r["mood"]] for r in tr_r], a.img_size, True, add_margin=False),
                           batch_size=64, sampler=WeightedRandomSampler(sw, len(tr_r), replacement=True),
                           num_workers=4, pin_memory=True, drop_last=True)
        va_ld = DataLoader(MoodDS([dev_dir / "input/img" / f"{r['id']}.jpg" for r in va_r],
                                  [M2I[r["mood"]] for r in va_r], a.img_size, False), batch_size=128, num_workers=4)

        model = timm.create_model(a.backbone, pretrained=False, num_classes=4, drop_rate=0.25).to(device)
        model.load_state_dict(torch.load(pre_ckpt, map_location=device, weights_only=True))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.03)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.ft_epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        crit = nn.CrossEntropyLoss(label_smoothing=0.04)

        best_k, best_p = -1e9, None
        for ep in range(1, a.ft_epochs + 1):
            model.train()
            for x, y in tr_ld:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
            vp = pred_probs(model, va_ld, device, tta=True)
            _, info = score_mood(va_r, vp, np.ones(4, dtype=np.float32))
            k = info["macro_f1"] - 0.25 * max(0.0, info["calm_neg"] - 0.10)
            if k > best_k:
                best_k, best_p = k, vp
                torch.save(model.state_dict(), out_dir / f"fold{fold}.pt")
        oof[va_i] = best_p
        model.load_state_dict(torch.load(out_dir / f"fold{fold}.pt", map_location=device, weights_only=True))
        te_ens += pred_probs(model, te_loader, device, tta=True) / 5.0
        _, fi = score_mood(va_r, best_p, np.ones(4, dtype=np.float32))
        print(f"[stage2] fold {fold}/4 best={fi} ({time.time()-t1:.0f}s)", flush=True)

    np.save(out_dir / "oof.npy", oof)
    np.save(out_dir / "test_ens.npy", te_ens)
    mult = calibrate_mood(dev_rows, oof, seed=a.seed)
    json.dump({"backbone": a.backbone, "img_size": a.img_size, "mult": mult.tolist(), "classes": MOODS},
              open(out_dir / "meta.json", "w"), indent=2)

    # Eval 5-fold ensemble on test
    ens_csv = out_dir / "mood_test_ens.csv"
    with open(ens_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "mood"])
        for r, p in zip(test_rows, te_ens):
            w.writerow([r["id"], MOODS[int((p * mult).argmax())]])
    print(f"\n=== OFFICIAL METRICS (mood v3 5-fold ENS, {a.backbone}) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood", str(test_dir / "labels.csv"), str(ens_csv)], check=False)

    # Export single fast fold0.onnx & evaluate standalone!
    m0 = timm.create_model(a.backbone, pretrained=False, num_classes=4).eval()
    m0.load_state_dict(torch.load(out_dir / "fold0.pt", map_location="cpu", weights_only=True))
    onnx_p = out_dir / "fold0.onnx"
    torch.onnx.export(m0, torch.randn(1, 3, a.img_size, a.img_size), str(onnx_p),
                      input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    print(f"\n[mood-v3] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    s_csv = out_dir / "mood_test_fold0.csv"
    t_inf = time.time()
    with open(s_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "mood"])
        for r in test_rows:
            bgr = cv2.imread(str(test_dir / "input/img" / f"{r['id']}.jpg"), cv2.IMREAD_COLOR)
            bgr = cv2.resize(bgr, (a.img_size, a.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            lg = sess.run(None, {"input": ((rgb - MEAN) / STD).transpose(2, 0, 1)[None, ...]})[0][0]
            lg -= lg.max()
            p = np.exp(lg) / np.exp(lg).sum()
            w.writerow([r["id"], MOODS[int((p * mult).argmax())]])
    dt = time.time() - t_inf
    print(f"[mood-v3] single fold0 ORT x86: {dt:.2f}s / {len(test_rows)} imgs ({dt*1000/len(test_rows):.2f} ms/img)")
    print(f"\n=== OFFICIAL METRICS (mood v3 SINGLE fold0.onnx) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood", str(test_dir / "labels.csv"), str(s_csv)], check=False)


if __name__ == "__main__":
    main()
