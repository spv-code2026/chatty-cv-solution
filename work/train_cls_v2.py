#!/usr/bin/env python3
"""Clean v2 face classifier: warmup, no-mixup, 5-fold OOF calibration, ONNX export."""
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

TASK_CFG = {
    "age": {"label_col": "age_group", "classes": ["child", "teen", "adult"]},
    "mood": {"label_col": "mood", "classes": ["calm", "happy", "sad", "angry"]},
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_rows(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def robot_augment(img_bgr: np.ndarray, img_size: int, task: str, rng: np.random.Generator) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x = img_bgr
    if rng.random() < 0.5:
        x = cv2.flip(x, 1)
    if rng.random() < 0.8:
        angle = float(rng.uniform(-14.0, 14.0))
        scale = float(rng.uniform(0.88, 1.12))
        tx = float(rng.uniform(-0.07, 0.07)) * w
        ty = float(rng.uniform(-0.07, 0.07)) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.55:
        lo = 26 if task == "age" else 40
        hi = max(lo + 1, min(h, w, img_size))
        s = int(rng.integers(lo, hi))
        x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)
    x = cv2.resize(x, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.25, 1.4)))
    if rng.random() < 0.2:
        L = int(rng.integers(2, 5))
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1.0 / L
        rot = cv2.getRotationMatrix2D(((L - 1) / 2.0, (L - 1) / 2.0), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, rot, (L, L))
        k /= max(float(k.sum()), 1e-6)
        x = cv2.filter2D(x, -1, k)
    xf = x.astype(np.float32) / 255.0
    if rng.random() < 0.8:
        xf = np.clip(xf, 0.0, 1.0) ** float(rng.uniform(0.8, 1.25))
        xf *= float(rng.uniform(0.7, 1.35))
        wb = float(rng.uniform(0.87, 1.13))
        xf[..., 0] *= wb
        xf[..., 2] *= 2.0 - wb
        xf = np.minimum(xf / float(rng.uniform(0.90, 1.0)), 1.0)
    if rng.random() < 0.5:
        lvl = float(rng.uniform(1.0, 6.5)) / 255.0
        sigma = lvl * np.sqrt(np.clip(xf, 0.02, 1.0) / 0.5)
        xf = np.clip(xf + rng.standard_normal(xf.shape).astype(np.float32) * sigma, 0.0, 1.0)
    x = (np.clip(xf, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if rng.random() < 0.45:
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 92))])
        if ok:
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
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
        p = Path(r["_path"]) if "_path" in r else (self.img_dir / f"{r['id']}.jpg")
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(str(p))
        if self.train:
            img = robot_augment(img, self.img_size, self.task, np.random.default_rng())
        else:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        return torch.from_numpy(rgb.transpose(2, 0, 1)), self.c2i[r[self.label_col]], r["id"]


def eval_probs(task: str, rows, probs: np.ndarray, mult: np.ndarray):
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

    def rec(m, k):
        mk = m & (truth == k)
        n = int(mk.sum())
        return float((pred[mk] == k).sum() / n) if n else float("nan")

    def ba(m):
        rs = [rec(m, k) for k in range(len(classes))]
        rs = [x for x in rs if not math.isnan(x)]
        return float(sum(rs) / len(rs)) if rs else float("nan")

    def worst_gap(col):
        ov = ba(np.ones(len(rows), dtype=bool))
        gs = [r.get(col, "") for r in rows]
        per = []
        for g in sorted(set(gs)):
            if g.strip().lower() in ("", "unknown"):
                continue
            m = np.array([x == g for x in gs], dtype=bool)
            if int(m.sum()) >= 30:
                per.append(ba(m))
        return float("nan") if len(per) < 2 else max(0.0, ov - min(per))

    all_m = np.ones(len(rows), dtype=bool)
    if task == "age":
        r0, r1, r2 = rec(all_m, 0), rec(all_m, 1), rec(all_m, 2)
        b, gap = ba(all_m), worst_gap("race")
        ok = b >= 0.68
        ps = [pts(b, ">=", 0.68, 0.85),
              pts(r0, ">=", 0.85, 0.95) if ok else 0.0,
              pts(r1, ">=", 0.40, 0.70) if ok else 0.0,
              pts(r2, ">=", 0.90, 0.97) if ok else 0.0]
        if not math.isnan(gap):
            ps.append(pts(gap, "<=", 0.05, 0.02) if ok else 0.0)
        return float(sum(ps) / len(ps)), {"bal_acc": round(b, 4), "rec": [round(r0, 4), round(r1, 4), round(r2, 4)], "race_gap": round(gap, 4) if not math.isnan(gap) else None}

    f1s = []
    for k in range(len(classes)):
        tp = int(((truth == k) & (pred == k)).sum())
        fp = int(((truth != k) & (pred == k)).sum())
        fn = int(((truth == k) & (pred != k)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    mf1 = float(sum(f1s) / len(f1s))
    cm = truth == 0
    neg = float(((pred[cm] == 2) | (pred[cm] == 3)).sum() / cm.sum()) if cm.sum() else 0.0
    rgap, agap = worst_gap("race"), worst_gap("age_group")
    ok = mf1 >= 0.65
    ps = [pts(mf1, ">=", 0.65, 0.80), pts(neg, "<=", 0.10, 0.03) if ok else 0.0]
    if not math.isnan(rgap):
        ps.append(pts(rgap, "<=", 0.08, 0.03) if ok else 0.0)
    if not math.isnan(agap):
        ps.append(pts(agap, "<=", 0.08, 0.03) if ok else 0.0)
    return float(sum(ps) / len(ps)), {"macro_f1": round(mf1, 4), "calm_neg": round(neg, 4), "race_gap": round(rgap, 4) if not math.isnan(rgap) else None, "age_gap": round(agap, 4) if not math.isnan(agap) else None}


def safe_calibrate(task: str, oof_rows, oof_probs: np.ndarray, seed: int = 42):
    """Regularized multiplier search on FULL OOF predictions (protects against small-val overfitting)."""
    rng = np.random.default_rng(seed)
    c = oof_probs.shape[1]
    best_m = np.ones(c, dtype=np.float32)

    def obj(m):
        tp, info = eval_probs(task, oof_rows, oof_probs, m)
        # Regularize toward 1.0 & protect critical constraints explicitly
        reg = 0.25 * float(np.sum(np.log(m) ** 2))
        if task == "age":
            bonus = 4.0 * info["bal_acc"] - 2.0 * max(0.0, 0.86 - info["rec"][0]) - 2.0 * max(0.0, 0.90 - info["rec"][2])
        else:
            bonus = 4.0 * info["macro_f1"] - 6.0 * max(0.0, info["calm_neg"] - 0.09)
        return tp + bonus - reg, tp, info

    best_o, best_tp, best_info = obj(best_m)
    print(f"  [cal OOF] raw  tp={best_tp:.2f} info={best_info}")
    for scale, iters in [(0.35, 1800), (0.12, 1200)]:
        center = np.log(best_m)
        for _ in range(iters):
            cand = np.clip(np.exp(center + rng.normal(0.0, scale, size=c)), 0.55, 1.85).astype(np.float32)
            cand /= np.exp(np.mean(np.log(cand)))
            o, tp, info = obj(cand)
            if o > best_o:
                best_o, best_tp, best_m, best_info = o, tp, cand, info
    print(f"  [cal OOF] best tp={best_tp:.2f} mult={np.round(best_m, 4).tolist()} info={best_info}")
    return best_m, best_tp, best_info


@torch.no_grad()
def predict_torch(model, loader, device, tta_flip: bool = True):
    model.eval()
    ps = []
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            p = F.softmax(model(x).float(), dim=1)
            if tta_flip:
                p = 0.5 * (p + F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1))
        ps.append(p.cpu().numpy())
    return np.concatenate(ps, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["age", "mood"])
    ap.add_argument("--data-root", default="chatty-cv-test/data")
    ap.add_argument("--out-dir", default="work/models_v2")
    ap.add_argument("--backbone", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    seed_all(a.seed)
    cfg = TASK_CFG[a.task]
    classes, label_col = cfg["classes"], cfg["label_col"]
    dev_dir = Path(a.data_root) / a.task / "dev"
    test_dir = Path(a.data_root) / a.task / "test"
    out_dir = Path(a.out_dir) / a.task
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(dev_dir / "labels.csv")
    test_rows = load_rows(test_dir / "labels.csv")
    y_all = [r[label_col] for r in rows]

    if a.task == "mood":
        splits = list(StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed).split(rows, y_all, [r["actor"] for r in rows]))
    else:
        strat = [f"{r[label_col]}|{r.get('race', '')}" for r in rows]
        splits = list(StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed).split(rows, strat))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    te_ds = FaceDataset(test_dir / "input" / "img", test_rows, classes, label_col, a.img_size, False, a.task)
    te_loader = DataLoader(te_ds, batch_size=128, shuffle=False, num_workers=a.workers, pin_memory=True)

    oof_probs = np.zeros((len(rows), len(classes)), dtype=np.float32)
    test_probs_ens = np.zeros((len(test_rows), len(classes)), dtype=np.float32)
    t_all = time.time()

    for fold, (tr_idx, va_idx) in enumerate(splits):
        seed_all(a.seed + fold)
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        tr_ds = FaceDataset(dev_dir / "input" / "img", tr_rows, classes, label_col, a.img_size, True, a.task)
        va_ds = FaceDataset(dev_dir / "input" / "img", va_rows, classes, label_col, a.img_size, False, a.task)

        # Gentle class balancing so minority recall improves without collapsing majority
        c_cnt = Counter(r[label_col] for r in tr_rows)
        pow_c = 0.30 if a.task == "age" else 0.35
        sw = [(1.0 / max(c_cnt[r[label_col]], 1)) ** pow_c for r in tr_rows]
        sampler = WeightedRandomSampler(sw, num_samples=len(tr_rows), replacement=True)

        tr_loader = DataLoader(tr_ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True)
        va_loader = DataLoader(va_ds, batch_size=128, shuffle=False, num_workers=a.workers, pin_memory=True)

        model = timm.create_model(a.backbone, pretrained=True, num_classes=len(classes), drop_rate=0.2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
        warmup = 3

        def lr_fn(ep):
            if ep < warmup:
                return (ep + 1) / warmup
            prog = (ep - warmup) / max(1, a.epochs - warmup)
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        crit = nn.CrossEntropyLoss(label_smoothing=0.03)

        best_key = -1e9
        best_p = None
        best_path = out_dir / f"fold{fold}.pt"
        for ep in range(1, a.epochs + 1):
            model.train()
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
            sched.step()
            vp = predict_torch(model, va_loader, device, tta_flip=True)
            _, info = eval_probs(a.task, va_rows, vp, np.ones(len(classes), dtype=np.float32))
            key = info["bal_acc"] if a.task == "age" else (info["macro_f1"] - 0.15 * max(0.0, info["calm_neg"] - 0.10))
            if key > best_key:
                best_key = key
                best_p = vp
                torch.save(model.state_dict(), best_path)

        oof_probs[va_idx] = best_p
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        test_probs_ens += predict_torch(model, te_loader, device, tta_flip=True) / a.folds
        _, fi = eval_probs(a.task, va_rows, best_p, np.ones(len(classes), dtype=np.float32))
        print(f"[{a.task}] fold {fold}/{a.folds-1} best={fi} ({time.time()-t_all:.0f}s)", flush=True)

    # Save OOF & test ensemble probs for distillation/analysis
    np.save(out_dir / "oof_probs.npy", oof_probs)
    np.save(out_dir / "test_probs_ens.npy", test_probs_ens)

    mult, _, _ = safe_calibrate(a.task, rows, oof_probs, seed=a.seed)
    json.dump({"mult": mult.tolist(), "backbone": a.backbone, "img_size": a.img_size, "classes": classes},
              open(out_dir / "meta.json", "w"), indent=2)

    # Evaluate 5-fold ensemble on test
    ens_csv = out_dir / f"{a.task}_test_ens.csv"
    with open(ens_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", label_col])
        for r, p in zip(test_rows, test_probs_ens):
            w.writerow([r["id"], classes[int((p * mult).argmax())]])
    print(f"\n=== OFFICIAL METRICS ({a.task} 5-fold ENS, {a.backbone}) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", a.task, str(test_dir / "labels.csv"), str(ens_csv)], check=False)

    # Export fold 0 ONNX & test single-model speed/score as baseline check
    m0 = timm.create_model(a.backbone, pretrained=False, num_classes=len(classes)).eval()
    m0.load_state_dict(torch.load(out_dir / "fold0.pt", map_location="cpu", weights_only=True))
    onnx_p = out_dir / "fold0.onnx"
    torch.onnx.export(m0, torch.randn(1, 3, a.img_size, a.img_size), str(onnx_p),
                      input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    print(f"[{a.task}] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
