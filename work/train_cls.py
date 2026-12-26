#!/usr/bin/env python3
"""Train fast ARM64-ready face classifier (age / mood) + ONNX export + val calibration."""
import argparse
import csv
import json
import math
import os
import random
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

TASK_CFG = {
    "age": {"label_col": "age_group", "classes": ["child", "teen", "adult"]},
    "mood": {"label_col": "mood", "classes": ["calm", "happy", "sad", "angry"]},
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_rows(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def robot_augment(img_bgr: np.ndarray, img_size: int, task: str, rng: np.random.Generator) -> np.ndarray:
    """Wider-than-candidate degradations so model generalizes to hidden profile & real robot camera."""
    h, w = img_bgr.shape[:2]
    x = img_bgr

    # Random horizontal flip
    if rng.random() < 0.5:
        x = cv2.flip(x, 1)

    # Random affine: slight scale, shift, rotation (simulates imperfect detector box)
    if rng.random() < 0.85:
        angle = float(rng.uniform(-16.0, 16.0))
        scale = float(rng.uniform(0.86, 1.14))
        tx = float(rng.uniform(-0.08, 0.08)) * w
        ty = float(rng.uniform(-0.08, 0.08)) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Random low-res simulation (wider than candidate)
    if rng.random() < 0.65:
        lo = 24 if task == "age" else 36
        target_s = int(rng.integers(lo, max(lo + 1, min(h, w, img_size))))
        x = cv2.resize(x, (target_s, target_s), interpolation=cv2.INTER_AREA)

    x = cv2.resize(x, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    # Gaussian blur
    if rng.random() < 0.45:
        sig = float(rng.uniform(0.3, 1.6))
        x = cv2.GaussianBlur(x, (0, 0), sig)

    # Motion blur
    if rng.random() < 0.25:
        L = int(rng.integers(2, 6))
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1.0 / L
        rot = cv2.getRotationMatrix2D(((L - 1) / 2.0, (L - 1) / 2.0), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, rot, (L, L))
        k /= max(float(k.sum()), 1e-6)
        x = cv2.filter2D(x, -1, k)

    # Exposure, contrast, white balance, saturation, noise
    xf = x.astype(np.float32) / 255.0
    if rng.random() < 0.85:
        gain = float(rng.uniform(0.65, 1.45))
        gamma = float(rng.uniform(0.75, 1.35))
        xf = np.clip(xf, 0.0, 1.0) ** gamma
        xf *= gain
        wb = float(rng.uniform(0.85, 1.15))
        xf[..., 0] *= wb
        xf[..., 2] *= 2.0 - wb
        clip_w = float(rng.uniform(0.88, 1.0))
        xf = np.minimum(xf / clip_w, 1.0)
        if rng.random() < 0.5:
            gray = xf.mean(axis=2, keepdims=True)
            sat = float(rng.uniform(0.6, 1.35))
            xf = gray + (xf - gray) * sat

    if rng.random() < 0.6:
        noise_lvl = float(rng.uniform(1.0, 8.0)) / 255.0
        sigma = noise_lvl * np.sqrt(np.clip(xf, 0.02, 1.0) / 0.5)
        xf = np.clip(xf + rng.standard_normal(xf.shape).astype(np.float32) * sigma, 0.0, 1.0)

    x = (np.clip(xf, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    # JPEG compression
    if rng.random() < 0.5:
        q = int(rng.integers(35, 92))
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # Light random erasing (small occlusion)
    if rng.random() < 0.2:
        eh = int(rng.integers(img_size // 10, img_size // 4))
        ew = int(rng.integers(img_size // 10, img_size // 4))
        ey = int(rng.integers(0, img_size - eh))
        ex = int(rng.integers(0, img_size - ew))
        x[ey : ey + eh, ex : ex + ew] = int(rng.integers(0, 255))

    return x


class FaceDataset(Dataset):
    def __init__(self, img_dir: Path, rows, classes, label_col: str, img_size: int, train: bool, task: str):
        self.img_dir = img_dir
        self.rows = rows
        self.c2i = {c: i for i, c in enumerate(classes)}
        self.label_col = label_col
        self.img_size = img_size
        self.train = train
        self.task = task

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        p = self.img_dir / f"{r['id']}.jpg"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(str(p))
        if self.train:
            rng = np.random.default_rng()
            img = robot_augment(img, self.img_size, self.task, rng)
        else:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        ten = torch.from_numpy(rgb.transpose(2, 0, 1))
        y = self.c2i[r[self.label_col]] if self.label_col in r else -1
        return ten, y, r["id"]


def compute_metrics_fast(task: str, rows, probs: np.ndarray, mult: np.ndarray):
    cfg = TASK_CFG[task]
    classes = cfg["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    truth = np.array([c2i[r[cfg["label_col"]]] for r in rows], dtype=np.int64)
    pred = (probs * mult[None, :]).argmax(axis=1)

    def pts(v, op, thr, target):
        if v is None or math.isnan(v):
            return 0.0
        if (v < thr) if op == ">=" else (v > thr):
            return 0.0
        span = (target - thr) if op == ">=" else (thr - target)
        done = (v - thr) if op == ">=" else (thr - v)
        return min(12.0, 6.0 + 4.0 * done / span)

    def rec(mask, k):
        m = mask & (truth == k)
        n = int(m.sum())
        return float((pred[m] == k).sum() / n) if n else float("nan")

    def ba(mask):
        rs = [rec(mask, k) for k in range(len(classes))]
        rs = [x for x in rs if not math.isnan(x)]
        return float(sum(rs) / len(rs)) if rs else float("nan")

    def worst_gap(group_col):
        overall = ba(np.ones(len(rows), dtype=bool))
        groups = [r.get(group_col, "") for r in rows]
        per = []
        for g in sorted(set(groups)):
            if g.strip().lower() in ("", "unknown"):
                continue
            m = np.array([x == g for x in groups], dtype=bool)
            if int(m.sum()) >= 30:
                per.append(ba(m))
        if len(per) < 2:
            return float("nan")
        return max(0.0, overall - min(per))

    all_m = np.ones(len(rows), dtype=bool)
    if task == "age":
        r0, r1, r2 = rec(all_m, 0), rec(all_m, 1), rec(all_m, 2)
        b = ba(all_m)
        gap = worst_gap("race")
        main_ok = b >= 0.68
        ps = [pts(b, ">=", 0.68, 0.85)]
        ps += [pts(r0, ">=", 0.85, 0.95) if main_ok else 0.0,
               pts(r1, ">=", 0.40, 0.70) if main_ok else 0.0,
               pts(r2, ">=", 0.90, 0.97) if main_ok else 0.0]
        if not math.isnan(gap):
            ps.append(pts(gap, "<=", 0.05, 0.02) if main_ok else 0.0)
        return float(sum(ps) / len(ps)), {"bal_acc": b, "rec": [r0, r1, r2], "race_gap": gap}

    # mood
    f1s = []
    for k in range(len(classes)):
        tp = int(((truth == k) & (pred == k)).sum())
        fp = int(((truth != k) & (pred == k)).sum())
        fn = int(((truth == k) & (pred != k)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    mf1 = float(sum(f1s) / len(f1s))
    calm_m = truth == 0
    neg = float(((pred[calm_m] == 2) | (pred[calm_m] == 3)).sum() / calm_m.sum()) if calm_m.sum() else 0.0
    rgap = worst_gap("race")
    agap = worst_gap("age_group")
    main_ok = mf1 >= 0.65
    ps = [pts(mf1, ">=", 0.65, 0.80), pts(neg, "<=", 0.10, 0.03) if main_ok else 0.0]
    if not math.isnan(rgap):
        ps.append(pts(rgap, "<=", 0.08, 0.03) if main_ok else 0.0)
    if not math.isnan(agap):
        ps.append(pts(agap, "<=", 0.08, 0.03) if main_ok else 0.0)
    return float(sum(ps) / len(ps)), {"macro_f1": mf1, "calm_neg": neg, "race_gap": rgap, "age_gap": agap}


def calibrate_multipliers(task: str, val_rows, val_probs: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    c = val_probs.shape[1]
    best_m = np.ones(c, dtype=np.float32)
    best_s, best_info = compute_metrics_fast(task, val_rows, val_probs, best_m)
    print(f"  [cal] default score={best_s:.2f} info={best_info}")
    # Random + local refinement in log-space (strictly on val split!)
    for step_scale, n_iter in [(0.9, 1500), (0.25, 1000)]:
        center = np.log(best_m)
        for _ in range(n_iter):
            cand = np.exp(center + rng.normal(0.0, step_scale, size=c)).astype(np.float32)
            cand /= cand.mean()
            s, info = compute_metrics_fast(task, val_rows, val_probs, cand)
            if s > best_s:
                best_s, best_m, best_info = s, cand, info
    print(f"  [cal] best    score={best_s:.2f} mult={best_m.round(4).tolist()} info={best_info}")
    return best_m, best_s, best_info


@torch.no_grad()
def predict_torch(model, loader, device, tta_flip: bool = False):
    model.eval()
    probs_all, ids_all = [], []
    for x, _, ids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
            p = F.softmax(logits.float(), dim=1)
            if tta_flip:
                p2 = F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)
                p = 0.5 * (p + p2)
        probs_all.append(p.cpu().numpy())
        ids_all.extend(ids)
    return np.concatenate(probs_all, axis=0), ids_all


def make_sampler(rows, task: str, classes, label_col: str):
    c_cnt = Counter(r[label_col] for r in rows)
    r_cnt = Counter(r.get("race", "unknown") for r in rows)
    weights = []
    for r in rows:
        # Mild inverse-sqrt class + slight race balance to improve minority recall & fairness
        wc = (1.0 / max(c_cnt[r[label_col]], 1)) ** (0.55 if task == "age" else 0.5)
        wr = (1.0 / max(r_cnt[r.get("race", "unknown")], 1)) ** 0.2
        weights.append(wc * wr)
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["age", "mood"])
    ap.add_argument("--data-root", default="chatty-cv-test/data")
    ap.add_argument("--out-dir", default="work/models")
    ap.add_argument("--backbone", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=112)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    seed_all(a.seed)
    cfg = TASK_CFG[a.task]
    classes, label_col = cfg["classes"], cfg["label_col"]
    dev_dir = Path(a.data_root) / a.task / "dev"
    test_dir = Path(a.data_root) / a.task / "test"
    out_dir = Path(a.out_dir) / a.task
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(dev_dir / "labels.csv")
    y_all = [r[label_col] for r in rows]

    if a.task == "mood":
        groups = [r["actor"] for r in rows]
        splitter = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
        splits = list(splitter.split(rows, y_all, groups))
    else:
        strat = [f"{r[label_col]}|{r.get('race', '')}" for r in rows]
        splitter = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
        splits = list(splitter.split(rows, strat))

    tr_idx, va_idx = splits[a.fold]
    tr_rows = [rows[i] for i in tr_idx]
    va_rows = [rows[i] for i in va_idx]
    print(f"[{a.task}] train={len(tr_rows)} val={len(va_rows)} classes={Counter(r[label_col] for r in tr_rows)}")

    tr_ds = FaceDataset(dev_dir / "input" / "img", tr_rows, classes, label_col, a.img_size, True, a.task)
    va_ds = FaceDataset(dev_dir / "input" / "img", va_rows, classes, label_col, a.img_size, False, a.task)
    sampler = make_sampler(tr_rows, a.task, classes, label_col)
    tr_loader = DataLoader(tr_ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=128, shuffle=False, num_workers=a.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(a.backbone, pretrained=True, num_classes=len(classes), drop_rate=0.2).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=a.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_probs = None
    best_ckpt = out_dir / "best.pt"
    t0 = time.time()

    for ep in range(1, a.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # Mild Mixup (p=0.3)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                if random.random() < 0.3:
                    lam = float(np.random.beta(0.2, 0.2))
                    perm = torch.randperm(x.size(0), device=device)
                    out = model(lam * x + (1.0 - lam) * x[perm])
                    loss = lam * criterion(out, y) + (1.0 - lam) * criterion(out, y[perm])
                else:
                    loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * x.size(0)
            n += x.size(0)
        scheduler.step()

        va_probs, _ = predict_torch(model, va_loader, device, tta_flip=False)
        raw_score, info = compute_metrics_fast(a.task, va_rows, va_probs, np.ones(len(classes), dtype=np.float32))
        primary = info["bal_acc"] if a.task == "age" else info["macro_f1"]
        # Track primary + competition score so we pick best-separating representation
        sel_score = raw_score + 5.0 * primary
        mark = ""
        if sel_score > best_score:
            best_score = sel_score
            best_probs = va_probs
            torch.save(model.state_dict(), best_ckpt)
            mark = " *"
        if ep == 1 or ep % 5 == 0 or mark:
            print(f"  ep {ep:02d}/{a.epochs} loss={loss_sum/n:.4f} primary={primary:.4f} score={raw_score:.2f} ({time.time()-t0:.0f}s){mark}", flush=True)

    # Load best, calibrate multipliers strictly on val
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.eval()
    mult, val_cal_score, val_cal_info = calibrate_multipliers(a.task, va_rows, best_probs, seed=a.seed)

    # Export ONNX (CPU-safe, dynamo=False for universal ORT compatibility)
    onnx_path = out_dir / "model.onnx"
    dummy = torch.randn(1, 3, a.img_size, a.img_size)
    model_cpu = model.cpu().eval()
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[{a.task}] exported {onnx_path} ({mb:.2f} MB)")

    # Parity check vs ORT
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_in = dummy.numpy()
    pt_out = model_cpu(dummy).detach().numpy()
    ort_out = sess.run(None, {"input": test_in})[0]
    max_diff = float(np.abs(pt_out - ort_out).max())
    print(f"[{a.task}] ONNX parity max_diff={max_diff:.2e}")

    meta = {
        "task": a.task,
        "backbone": a.backbone,
        "img_size": a.img_size,
        "classes": classes,
        "mean": MEAN.tolist(),
        "std": STD.tolist(),
        "multipliers": mult.tolist(),
        "val_score_calibrated": val_cal_score,
        "val_info_calibrated": val_cal_info,
    }
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=2)

    # Evaluate on test via ONNX Runtime (exact same code path as container!)
    test_rows = load_rows(test_dir / "labels.csv")
    test_img_dir = test_dir / "input" / "img"
    ans_path = out_dir / f"{a.task}_test.csv"
    t_inf0 = time.time()
    with open(ans_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", label_col])
        for r in test_rows:
            bgr = cv2.imread(str(test_img_dir / f"{r['id']}.jpg"), cv2.IMREAD_COLOR)
            bgr = cv2.resize(bgr, (a.img_size, a.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None, ...]
            logits = sess.run(None, {"input": inp})[0][0]
            logits = logits - logits.max()
            probs = np.exp(logits) / np.exp(logits).sum()
            pred_cls = classes[int((probs * mult).argmax())]
            w.writerow([r["id"], pred_cls])
    dt = time.time() - t_inf0
    print(f"[{a.task}] test inference (x86 1-img ORT): {dt:.2f}s for {len(test_rows)} imgs ({dt*1000/len(test_rows):.2f} ms/img)")
    print(f"\n=== OFFICIAL METRICS ({a.task} on test) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", a.task, str(test_dir / "labels.csv"), str(ans_path)], check=False)


if __name__ == "__main__":
    main()
