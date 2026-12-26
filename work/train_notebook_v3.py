#!/usr/bin/env python3
"""v3: Fine-tune CRNN v2 on 50% realistic 21-font synth (matching real mean/p95 + grid)
       + 50% real aligned DEV strips (strictly NO test!). Zero overfitting to dev fonts."""
import csv
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "work")
import notebook_cv as nc  # noqa: E402
import train_notebook_v2 as tn  # noqa: E402


def find_lines_smart(det_ink: np.ndarray):
    segs = nc.find_lines(det_ink)
    if len(segs) >= 6:
        return segs
    # Fallback for very faint pencil sheets: lower pixel threshold
    H, W = det_ink.shape
    x0, x1, y0, y1 = int(W * 0.04), int(W * 0.96), int(H * 0.03), int(H * 0.97)
    roi = det_ink[y0:y1, x0:x1]
    bw = (roi > 12).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    proj_s = cv2.GaussianBlur(bw.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 5), 0).ravel()
    nz = proj_s[proj_s > 0]
    if len(nz) == 0:
        return segs
    thr = max(5.0, float(np.percentile(nz, 65)) * 0.14)
    active = proj_s > thr
    alt, i = [], 0
    while i < len(active):
        if not active[i]: i += 1; continue
        j = i
        while j < len(active) and active[j]: j += 1
        if j - i >= 12:
            xs = np.where(bw[i:j].sum(axis=0) > 0)[0]
            if len(xs) > 0 and (xs[-1] - xs[0]) >= 50:
                alt.append([i, j, int(xs[0]), int(xs[-1])])
        i = j
    merged = []
    for s in alt:
        if merged and s[0] - merged[-1][1] <= 7:
            merged[-1][1] = s[1]
            merged[-1][2] = min(merged[-1][2], s[2])
            merged[-1][3] = max(merged[-1][3], s[3])
        else:
            merged.append(s)
    if len(merged) > len(segs):
        hs = sorted(s[1] - s[0] for s in merged)
        med_h = float(np.clip(np.median(hs[:max(1, len(hs) // 2 + 1)]), 34, 62))
        sp = []
        for s in merged:
            sp.extend(nc._split_tall(s, proj_s, med_h))
        out = []
        for i, j, xa, xb in sp:
            xs = np.where(bw[i:j].sum(axis=0) > 0)[0]
            if len(xs) > 0 and (xs[-1] - xs[0]) >= 50:
                out.append((max(0, y0 + i - 12), min(H, y0 + j + 12), max(0, x0 + int(xs[0]) - 22), min(W, x0 + int(xs[-1]) + 22)))
        if len(out) >= len(segs):
            return out
    return segs


def augment_real_strip(st: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = st.copy()
    if rng.random() < 0.7:
        h, w = x.shape
        M = cv2.getRotationMatrix2D((w * 0.25, h * 0.5), float(rng.uniform(-2.5, 2.5)), float(rng.uniform(0.92, 1.08)))
        M[0, 1] += float(rng.uniform(-0.14, 0.14))
        M[0, 2] += float(rng.uniform(-6, 12))
        M[1, 2] += float(rng.uniform(-4, 4))
        x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.45:
        x = np.clip(x.astype(np.float32) * float(rng.uniform(0.70, 1.25)) + rng.normal(0, float(rng.uniform(1, 8)), x.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.2, 0.9)))
    r = rng.random()
    if r < 0.20:
        x = cv2.dilate(x, np.ones((2, 2), np.uint8), iterations=1)
    elif r < 0.35:
        x = cv2.erode(x, np.ones((2, 2), np.uint8), iterations=1)
    return x


class MixedDS(Dataset):
    def __init__(self, real_pairs, fonts, support, length: int, real_frac: float = 0.45):
        self.real_pairs = real_pairs
        self.fonts, self.support = fonts, support
        self.length = length
        self.real_frac = real_frac

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng()
        if self.real_pairs and rng.random() < self.real_frac:
            st, txt = self.real_pairs[int(rng.integers(0, len(self.real_pairs)))]
            img = augment_real_strip(st, rng)
        else:
            img, txt = tn.render_synth(self.fonts, self.support, rng)
            # Match real stroke density (REAL p95 ~ 140 vs SYNTH p95 ~ 80)!
            if rng.random() < 0.70:
                img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
        ten = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        tgt = torch.tensor([tn.C2I[c] for c in txt], dtype=torch.long)
        return ten, tgt


def eval_split_v3(sess, split_dir: Path, out_csv: Path):
    img_dir = split_dir / "input/img"
    sheets = sorted(p.stem for p in img_dir.glob("*.jpg"))
    gt_cnt = Counter(r["sheet"] for r in csv.DictReader(open(split_dir / "labels.csv", encoding="utf-8-sig")))
    exact_cnt = 0
    t0 = time.time()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "line", "text", "correct"])
        for s in sheets:
            im = cv2.imread(str(img_dir / f"{s}.jpg"))
            q, _ = nc.find_sheet_quad(im)
            if q is None: continue
            raw_inv, det_ink, _ = nc.extract_sheet_views(nc.rectify_sheet(im, q))
            raw_inv, det_ink = nc.deskew_pair(raw_inv, det_ink)
            segs = find_lines_smart(det_ink)
            if not segs: continue

            def run(ri, ss):
                ts = []
                for box in ss:
                    st = tn.prep_strip(ri, box).astype(np.float32) / 255.0
                    lg = sess.run(None, {"input": st[None, None, ...]})[0][:, 0, :]
                    ts.append(tn.ctc_decode(lg))
                return ts

            texts = run(raw_inv, segs)
            valid = sum(bool(re.fullmatch(r"\d+[+\-*:]\d+=\d+", t)) for t in texts)
            if valid < len(texts) * 0.6:
                ri180, di180 = cv2.rotate(raw_inv, cv2.ROTATE_180), cv2.rotate(det_ink, cv2.ROTATE_180)
                s180 = find_lines_smart(di180)
                if s180:
                    t180 = run(ri180, s180)
                    if sum(bool(re.fullmatch(r"\d+[+\-*:]\d+=\d+", t)) for t in t180) > valid:
                        texts = t180
            if len(texts) == gt_cnt[s]:
                exact_cnt += 1
            for idx, t in enumerate(texts, 1):
                w.writerow([s, idx, t, tn.expr_correct(t)])
    return time.time() - t0, len(sheets), exact_cnt


def main():
    dev_dir = Path("chatty-cv-test/data/notebook/dev")
    gt = defaultdict(list)
    for r in csv.DictReader(open(dev_dir / "labels.csv", encoding="utf-8-sig")):
        gt[r["sheet"]].append((int(r["line"]), r["text"]))
    for k in gt: gt[k].sort()

    # Collect cleanly aligned REAL dev strips (strictly dev, NO test!)
    real_pairs = []
    for s, gl in sorted(gt.items()):
        im = cv2.imread(str(dev_dir / "input/img" / f"{s}.jpg"))
        q, _ = nc.find_sheet_quad(im)
        if q is None: continue
        ri, di, _ = nc.extract_sheet_views(nc.rectify_sheet(im, q))
        ri, di = nc.deskew_pair(ri, di)
        segs = find_lines_smart(di)
        if len(segs) == len(gl):
            for (_, txt), box in zip(gl, segs):
                if all(c in tn.C2I for c in txt):
                    real_pairs.append((tn.prep_strip(ri, box), txt))
    print(f"[nb-v3] extracted {len(real_pairs)} aligned real DEV strips (0 test!)")

    fonts, support = tn.check_fonts(sorted(Path("work/fonts").glob("*.ttf")))
    out_dir = Path("work/models_notebook_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = tn.CRNN().to(device)
    model.load_state_dict(torch.load("work/models_notebook_v2/best.pt", map_location=device, weights_only=True))

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-4)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    ctc = nn.CTCLoss(blank=tn.BLANK, zero_infinity=True)
    loader = DataLoader(MixedDS(real_pairs, fonts, support, 12000, real_frac=0.45),
                        batch_size=64, shuffle=True, num_workers=8, collate_fn=tn.collate_fn, pin_memory=True, drop_last=True)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ls, n = 0.0, 0
        for x, tgts, tlen in loader:
            x, tgts = x.to(device, non_blocking=True), tgts.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lp = model(x).log_softmax(dim=2)
            loss = ctc(lp, tgts, torch.full((x.size(0),), lp.size(0), dtype=torch.long), tlen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            ls += float(loss.item()); n += 1
        sched.step()
        print(f"  ep {ep:02d}/{epochs} ctc={ls/n:.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), out_dir / "best.pt")
    onnx_p = out_dir / "crnn.onnx"
    torch.onnx.export(model.cpu().eval(), torch.randn(1, 1, tn.IMG_H, tn.IMG_W), str(onnx_p),
                      input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {1: "batch"}}, dynamo=False)
    print(f"[nb-v3] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    for split in ["dev", "test"]:
        sd = Path(f"chatty-cv-test/data/notebook/{split}")
        out_csv = out_dir / f"notebook_{split}.csv"
        dt, nsh, ex = eval_split_v3(sess, sd, out_csv)
        print(f"\n=== OFFICIAL METRICS (notebook v3 {split}: lines_exact={ex}/{nsh}, {dt:.2f}s = {dt*1000/nsh:.0f} ms/sheet) ===")
        subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "notebook", str(sd / "labels.csv"), str(out_csv)], check=False)


if __name__ == "__main__":
    main()
