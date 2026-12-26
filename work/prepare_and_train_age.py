#!/usr/bin/env python3
"""1) Measure exact FairFace 1.25 -> data/age crop ratio on dev.
   2) Cache 86k FairFace TRAIN images (NO val!) cropped for 15x faster training.
   3) Train 9-bin -> 3-class model with robot_camera physics + val calibration + ONNX export."""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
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
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)

AGE3_CLASSES = ["child", "teen", "adult"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def measure_crop_frac(ds, dev_dir: Path) -> float:
    rows = list(csv.DictReader(open(dev_dir / "labels.csv", encoding="utf-8-sig")))
    ratios = []
    for r in rows[:20]:
        src = r.get("source", "")
        if not src.startswith("FairFace/train/"):
            continue
        idx = int(src.split("/")[-1].split(".")[0]) - 1
        if not (0 <= idx < len(ds)):
            continue
        ff = cv2.cvtColor(np.array(ds[idx]["image"].convert("RGB")), cv2.COLOR_RGB2GRAY)
        dv = cv2.imread(str(dev_dir / "input/img" / f"{r['id']}.jpg"), cv2.IMREAD_GRAYSCALE)
        if dv is None:
            continue
        d64 = cv2.resize(dv, (64, 64), interpolation=cv2.INTER_AREA)
        best_s, best_f = -1.0, 0.50
        for f in np.linspace(0.30, 0.90, 25):
            sz = int(round(ff.shape[0] * f))
            x0 = (ff.shape[0] - sz) // 2
            crop = cv2.resize(ff[x0:x0 + sz, x0:x0 + sz], (64, 64), interpolation=cv2.INTER_AREA)
            cc = float(np.corrcoef(crop.ravel(), d64.ravel())[0, 1])
            if cc > best_s:
                best_s, best_f = cc, float(f)
        if best_s > 0.65:
            ratios.append((best_f, best_s))
    if not ratios:
        print("[measure] WARNING: no high-corr match found, defaulting to 0.49")
        return 0.49
    med = float(np.median([x[0] for x in ratios]))
    print(f"[measure] matched {len(ratios)} dev samples -> crop_frac={med:.3f} (corr med={np.median([x[1] for x in ratios]):.3f})")
    return med


def cache_fairface_train(ds, cache_dir: Path, base_frac: float):
    meta_p = cache_dir / "index.csv"
    save_frac = min(1.0, base_frac * 1.30)
    if meta_p.exists() and (cache_dir / "meta.json").exists():
        info = json.load(open(cache_dir / "meta.json"))
        if abs(info["save_frac"] - save_frac) < 0.03 and info["count"] == len(ds):
            print(f"[cache] reusing {cache_dir} ({info['count']} imgs, save_frac={info['save_frac']:.3f})")
            return info["save_frac"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cache] writing {len(ds)} FairFace TRAIN images (save_frac={save_frac:.3f}, 192x192)...")
    t0 = time.time()
    ages, races, genders = ds["age"], ds["race"], ds["gender"]

    def save_one(args):
        i, pil_img = args
        rgb = np.array(pil_img.convert("RGB"))
        h, w = rgb.shape[:2]
        sz = int(round(min(h, w) * save_frac))
        x0, y0 = (w - sz) // 2, (h - sz) // 2
        crop = cv2.resize(rgb[y0:y0 + sz, x0:x0 + sz], (192, 192), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(cache_dir / f"{i:06d}.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(save_one, ((i, ds[i]["image"]) for i in range(len(ds))), chunksize=64))
    with open(meta_p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "age", "race", "gender"])
        for i in range(len(ds)):
            w.writerow([i, int(ages[i]), int(races[i]), int(genders[i])])
    json.dump({"count": len(ds), "base_frac": base_frac, "save_frac": save_frac}, open(cache_dir / "meta.json", "w"), indent=2)
    print(f"[cache] done in {time.time()-t0:.1f}s")
    return save_frac


def bin9_to_3(b9: int) -> int:
    return 0 if b9 <= 1 else (1 if b9 == 2 else 2)


def degrade_cached(bgr: np.ndarray, rel_crop: float, img_size: int, rng: np.random.Generator, train: bool) -> np.ndarray:
    h = bgr.shape[0]
    if train:
        frac = float(np.clip(rel_crop * rng.uniform(0.84, 1.18), 0.55, 1.0))
        sz = int(round(h * frac))
        off = h - sz
        jx = int(rng.integers(0, off + 1)) if off > 0 else 0
        jy = int(rng.integers(0, off + 1)) if off > 0 else 0
        x = bgr[jy:jy + sz, jx:jx + sz]
        if rng.random() < 0.5:
            x = cv2.flip(x, 1)
        if rng.random() < 0.7:
            M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), float(rng.uniform(-14.0, 14.0)), 1.0)
            x = cv2.warpAffine(x, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        fp, blur, mot = float(rng.uniform(22, 130)), float(rng.uniform(0.25, 1.4)), int(rng.integers(0, 5))
        gain, wb, clip_w, noise, jq = float(rng.uniform(0.68, 1.42)), float(rng.uniform(0.86, 1.14)), float(rng.uniform(0.89, 1.0)), float(rng.uniform(1.0, 6.8)), int(rng.integers(42, 92))
    else:
        sz = int(round(h * min(1.0, rel_crop)))
        x0 = (h - sz) // 2
        x = bgr[x0:x0 + sz, x0:x0 + sz]
        fp, blur, mot = float(rng.uniform(24, 120)), float(rng.uniform(0.4, 1.1)), int(rng.integers(0, 4))
        gain, wb, clip_w, noise, jq = float(rng.uniform(0.75, 1.35)), float(rng.uniform(0.90, 1.10)), float(rng.uniform(0.92, 1.0)), float(rng.uniform(1.5, 5.0)), int(rng.integers(55, 85))

    side = max(24, int(round(fp * 1.70)))
    x = cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA)
    if blur > 0.05:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    if mot >= 2:
        k = np.zeros((mot, mot), np.float32)
        k[mot // 2, :] = 1.0 / mot
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((mot - 1) / 2.0, (mot - 1) / 2.0), float(rng.uniform(0, 180)), 1.0), (mot, mot))
        k /= max(float(k.sum()), 1e-6)
        x = cv2.filter2D(x, -1, k)
    xf = x.astype(np.float32) / 255.0
    if train and rng.random() < 0.6:
        xf = np.clip(xf, 0.0, 1.0) ** float(rng.uniform(0.82, 1.22))
    xf *= gain
    xf[..., 0] *= wb
    xf[..., 2] *= 2.0 - wb
    xf = np.minimum(xf / clip_w, 1.0)
    xf = np.clip(xf + rng.standard_normal(xf.shape).astype(np.float32) * (noise / 255.0) * np.sqrt(np.clip(xf, 0.02, 1.0) / 0.5), 0.0, 1.0)
    x = (xf * 255.0 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, jq])
    if ok:
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(x, (img_size, img_size), interpolation=cv2.INTER_LINEAR)


class CachedFFDS(Dataset):
    def __init__(self, cache_dir, indices, ages, races, rel_crop, img_size, train, seed=0):
        self.cache_dir, self.indices, self.ages, self.races = cache_dir, indices, ages, races
        self.rel_crop, self.img_size, self.train, self.seed = rel_crop, img_size, train, seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        bgr = cv2.imread(str(self.cache_dir / f"{idx:06d}.jpg"), cv2.IMREAD_COLOR)
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed + idx)
        bgr = degrade_cached(bgr, self.rel_crop, self.img_size, rng, self.train)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)), int(self.ages[idx]), int(self.races[idx])


class AgeWrapper(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        p9 = F.softmax(self.backbone(x), dim=1)
        return torch.cat([p9[:, 0:2].sum(1, keepdim=True), p9[:, 2:3], p9[:, 3:9].sum(1, keepdim=True)], dim=1)


def score_age(y3, races, probs3, mult):
    pred = (probs3 * mult[None, :]).argmax(axis=1)
    def pts(v, op, thr, target):
        if v is None or math.isnan(v) or ((v < thr) if op == ">=" else (v > thr)):
            return 0.0
        return min(12.0, 6.0 + 4.0 * ((v - thr) if op == ">=" else (thr - v)) / ((target - thr) if op == ">=" else (thr - target)))
    def rec(m, k):
        mk = m & (y3 == k)
        return float((pred[mk] == k).sum() / mk.sum()) if mk.sum() else float("nan")
    def ba(m):
        return float(sum(rec(m, k) for k in range(3)) / 3.0)
    all_m = np.ones(len(y3), dtype=bool)
    r0, r1, r2 = rec(all_m, 0), rec(all_m, 1), rec(all_m, 2)
    b = ba(all_m)
    per = [ba(races == g) for g in range(7) if (races == g).sum() >= 30]
    gap = max(0.0, b - min(per)) if len(per) >= 2 else 0.0
    ok = b >= 0.68
    ps = [pts(b, ">=", 0.68, 0.85), pts(r0, ">=", 0.85, 0.95) if ok else 0.0,
          pts(r1, ">=", 0.40, 0.70) if ok else 0.0, pts(r2, ">=", 0.90, 0.97) if ok else 0.0,
          pts(gap, "<=", 0.05, 0.02) if ok else 0.0]
    return float(sum(ps) / len(ps)), {"bal_acc": round(b, 4), "rec": [round(r0, 4), round(r1, 4), round(r2, 4)], "race_gap": round(gap, 4)}


def calibrate_age(y3, races, probs3, seed=42):
    rng = np.random.default_rng(seed)
    best_m = np.ones(3, dtype=np.float32)
    best_tp, best_info = score_age(y3, races, probs3, best_m)
    print(f"  [cal val] raw  tp={best_tp:.2f} info={best_info}")
    best_obj = best_tp + 2.0 * best_info["bal_acc"]
    for scale, iters in [(0.55, 2500), (0.18, 1500), (0.06, 1000)]:
        center = np.log(best_m)
        for _ in range(iters):
            cand = np.clip(np.exp(center + rng.normal(0.0, scale, size=3)), 0.35, 3.0).astype(np.float32)
            cand /= np.exp(np.mean(np.log(cand)))
            tp, info = score_age(y3, races, probs3, cand)
            obj = tp + 2.0 * info["bal_acc"] - 0.04 * float(np.sum(np.log(cand) ** 2))
            if obj > best_obj:
                best_obj, best_tp, best_m, best_info = obj, tp, cand, info
    print(f"  [cal val] best tp={best_tp:.2f} mult={np.round(best_m, 4).tolist()} info={best_info}")
    return best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="work/models_age_ff_v2")
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cache_dir = Path("work/ff_train_fast")
    if not (cache_dir / "meta.json").exists():
        ds = load_dataset("HuggingFaceM4/FairFace", "1.25", split="train")
        base_frac = measure_crop_frac(ds, Path("chatty-cv-test/data/age/dev"))
        save_frac = cache_fairface_train(ds, cache_dir, base_frac)
    else:
        meta = json.load(open(cache_dir / "meta.json"))
        base_frac, save_frac = meta["base_frac"], meta["save_frac"]
        print(f"[cache] reusing cached FairFace train: base_frac={base_frac:.3f}, save_frac={save_frac:.3f}")

    rel_crop = base_frac / save_frac
    rows = list(csv.DictReader(open(cache_dir / "index.csv")))
    ages = np.array([int(r["age"]) for r in rows])
    races = np.array([int(r["race"]) for r in rows])
    strat = np.array([f"{x}|{r}" for x, r in zip(ages, races)])
    tr_idx, va_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=a.seed).split(np.zeros(len(ages)), strat))
    print(f"[age-v2] train={len(tr_idx)} val={len(va_idx)} rel_crop={rel_crop:.3f} backbone={a.backbone}")

    tr_loader = DataLoader(CachedFFDS(cache_dir, tr_idx, ages, races, rel_crop, a.img_size, True, a.seed),
                           batch_size=a.batch_size, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True)
    va_loader = DataLoader(CachedFFDS(cache_dir, va_idx, ages, races, rel_crop, a.img_size, False, a.seed + 1000),
                           batch_size=256, shuffle=False, num_workers=a.workers, pin_memory=True, persistent_workers=True)

    out_dir = Path(a.out_dir) / a.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(a.backbone, pretrained=True, num_classes=9, drop_rate=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: (ep + 1) / 2 if ep < 2 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (ep - 2) / max(1, a.epochs - 2))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.04)

    va_y3 = np.array([bin9_to_3(int(ages[i])) for i in va_idx])
    va_races = np.array([int(races[i]) for i in va_idx])
    best_key, best_probs3, t0 = -1.0, None, time.time()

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
        model.eval()
        p3_list = []
        with torch.no_grad():
            for x, _, _ in va_loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    p9 = 0.5 * (F.softmax(model(x).float(), dim=1) + F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1))
                p3_list.append(torch.stack([p9[:, 0:2].sum(1), p9[:, 2], p9[:, 3:9].sum(1)], dim=1).cpu().numpy())
        p3_all = np.concatenate(p3_list, axis=0)
        _, info = score_age(va_y3, va_races, p3_all, np.ones(3, dtype=np.float32))
        mark = ""
        if info["bal_acc"] > best_key:
            best_key, best_probs3 = info["bal_acc"], p3_all
            torch.save(model.state_dict(), out_dir / "best.pt")
            mark = " *"
        print(f"  ep {ep:02d}/{a.epochs} loss={loss_sum/n:.4f} val={info} ({time.time()-t0:.0f}s){mark}", flush=True)

    mult = calibrate_age(va_y3, va_races, best_probs3, seed=a.seed)
    json.dump({"backbone": a.backbone, "img_size": a.img_size, "mult": mult.tolist(), "val_ba": best_key,
               "base_frac": base_frac, "save_frac": save_frac}, open(out_dir / "meta.json", "w"), indent=2)

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True))
    onnx_p = out_dir / "model.onnx"
    torch.onnx.export(AgeWrapper(model.cpu().eval()).eval(), torch.randn(1, 3, a.img_size, a.img_size), str(onnx_p),
                      input_names=["input"], output_names=["probs"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}}, dynamo=False)
    print(f"[age-v2] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    test_dir = Path("chatty-cv-test/data/age/test")
    test_rows = list(csv.DictReader(open(test_dir / "labels.csv", encoding="utf-8-sig")))
    ans_p = out_dir / "age_test.csv"
    t_inf0 = time.time()
    with open(ans_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "age_group"])
        for r in test_rows:
            bgr = cv2.imread(str(test_dir / "input/img" / f"{r['id']}.jpg"), cv2.IMREAD_COLOR)
            bgr = cv2.resize(bgr, (a.img_size, a.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            p3 = sess.run(None, {"input": ((rgb - MEAN) / STD).transpose(2, 0, 1)[None, ...]})[0][0]
            w.writerow([r["id"], AGE3_CLASSES[int((p3 * mult).argmax())]])
    dt = time.time() - t_inf0
    print(f"[age-v2] ORT x86 test: {dt:.2f}s / {len(test_rows)} imgs ({dt*1000/len(test_rows):.2f} ms/img)")
    print(f"\n=== OFFICIAL METRICS (age v2 on test, {a.backbone}) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "age", str(test_dir / "labels.csv"), str(ans_p)], check=False)


if __name__ == "__main__":
    main()
