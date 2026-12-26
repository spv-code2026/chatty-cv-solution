#!/usr/bin/env python3
"""v2: Train CRNN directly on NON-DESTRUCTIVE norm-inverted grayscale WITH faint grid intact!"""
import argparse
import csv
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "work")
import notebook_cv as nc  # noqa: E402

CHARS = "0123456789+-*:="
BLANK = 0
C2I = {c: i + 1 for i, c in enumerate(CHARS)}
I2C = {i + 1: c for i, c in enumerate(CHARS)}
IMG_H, IMG_W = 48, 352
OP_GLYPHS = {"+": ["+"], "-": ["-", "−", "–"], "*": ["*", "×", "·", "x", "X"], ":": [":", "÷", "/"]}


def random_expr(rng):
    op = str(rng.choice(["+", "-", "*", ":"]))
    if op == "+":
        a, b = int(rng.integers(1, 100)), int(rng.integers(1, 100))
        ans = a + b
    elif op == "-":
        a = int(rng.integers(5, 100))
        b = int(rng.integers(1, a))
        ans = a - b
    elif op == "*":
        a = int(rng.integers(2, 20)) if rng.random() < 0.8 else int(rng.integers(2, 30))
        b = int(rng.integers(2, 10))
        ans = a * b
    else:
        b = int(rng.integers(2, 10))
        ans = int(rng.integers(1, 13))
        a = ans * b
    # 50% wrong answers so OCR faithfully reads whatever is written!
    if rng.random() < 0.50:
        kind = int(rng.integers(0, 4))
        if kind == 0:
            ans = max(0, ans + int(rng.choice([-2, -1, 1, 2])))
        elif kind == 1:
            ans = max(0, ans + int(rng.choice([-10, 10])))
        elif kind == 2 and ans >= 10:
            s = list(str(ans))
            s[-1], s[-2] = s[-2], s[-1]
            ans = int("".join(s))
        else:
            ans = max(0, ans + int(rng.integers(-18, 19)))
    # Extra random 3-digit answers starting with 1 (e.g. =114, =144, =158) so '1' never drops
    if rng.random() < 0.15:
        ans = int(rng.integers(100, 199))
    return f"{a}{op}{b}={ans}", str(a), str(rng.choice(OP_GLYPHS[op])), op, str(b), str(ans)


def render_synth(fonts, support, rng):
    norm_text, sa, gop, raw_op, sb, sans = random_expr(rng)
    f_idx = int(rng.integers(0, len(fonts)))
    if gop not in support[f_idx]:
        gop = raw_op
    sp = " " if rng.random() < 0.50 else ""
    disp = f"{sa}{sp}{gop}{sp}{sb}{sp}={sp}{sans}"
    fsize = int(rng.integers(25, 44))
    font = ImageFont.truetype(str(fonts[f_idx]), fsize)

    cw, ch = 460, 80
    canvas = Image.new("L", (cw, ch), 255)
    draw = ImageDraw.Draw(canvas)
    x = int(rng.integers(8, 32))
    base_y = int(rng.integers(10, 22))
    ink_val = int(rng.integers(10, 130))
    for c in disp:
        if c == " ":
            x += int(rng.integers(4, 16))
            continue
        draw.text((x, base_y + int(rng.integers(-4, 5))), c, fill=ink_val, font=font)
        try:
            adv = draw.textlength(c, font=font)
        except Exception:
            adv = fsize * 0.55
        x += int(max(6, adv + rng.uniform(-2.0, 5.0)))
        if x > cw - 24:
            break

    ink = (255 - np.array(canvas, dtype=np.uint8))
    h, w = ink.shape
    M = cv2.getRotationMatrix2D((w * 0.3, h * 0.5), float(rng.uniform(-3.5, 3.5)), float(rng.uniform(0.86, 1.14)))
    M[0, 1] += float(rng.uniform(-0.22, 0.22))
    ink = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    r = rng.random()
    if r < 0.30:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8), iterations=1)
    elif r < 0.52:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8), iterations=1)

    # Strong realistic squared notebook grid lines (since we feed NON-DESTRUCTIVE norm gray!)
    if rng.random() < 0.85:
        gv = int(rng.integers(12, 58))
        step = int(rng.integers(24, 42))
        y_off, x_off = int(rng.integers(0, step)), int(rng.integers(0, step))
        lw = int(rng.choice([1, 1, 2]))
        for yy in range(y_off, h, step):
            ink[yy:yy + lw, :] = np.maximum(ink[yy:yy + lw, :], gv)
        for xx in range(x_off, w, step):
            ink[:, xx:xx + lw] = np.maximum(ink[:, xx:xx + lw], gv)

    # Also randomly add a vertical red margin line near the left edge
    if rng.random() < 0.20:
        mx = int(rng.integers(0, 18))
        ink[:, mx:mx + 2] = np.maximum(ink[:, mx:mx + 2], int(rng.integers(30, 80)))

    # Tight vertical crop from actual ink (not grid!)
    thr_c = int(max(65, float(np.percentile(ink, 95)) * 0.45))
    ys, xs = np.where(ink > thr_c)
    if len(xs) > 5 and len(ys) > 5:
        ya = max(0, int(ys.min()) - int(rng.integers(6, 18)))
        yb = min(h, int(ys.max()) + int(rng.integers(6, 18)))
        xa = max(0, int(xs.min()) - int(rng.integers(8, 28)))
        xb = min(w, int(xs.max()) + int(rng.integers(8, 28)))
        ink = ink[ya:yb, xa:xb]

    # Contrast normalize just like inference!
    p99 = float(np.percentile(ink, 99.5))
    if p99 > 20:
        ink = np.clip(ink.astype(np.float32) * (float(rng.uniform(190, 240)) / p99), 0, 255).astype(np.uint8)
    if rng.random() < 0.55:
        ink = cv2.GaussianBlur(ink, (0, 0), float(rng.uniform(0.3, 1.3)))
    if rng.random() < 0.60:
        ink = np.clip(ink.astype(np.float32) + rng.normal(0, float(rng.uniform(2, 11)), ink.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        ok, buf = cv2.imencode(".jpg", ink, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(38, 88))])
        if ok:
            ink = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    ih, iw = ink.shape
    sc = IMG_H / max(1, ih)
    nw = min(IMG_W, max(8, int(round(iw * sc))))
    res = cv2.resize(ink, (nw, IMG_H), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    out = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    xp = int(rng.integers(0, min(14, max(1, IMG_W - nw + 1))))
    out[:, xp:xp + nw] = res[:, :IMG_W - xp]
    return out, norm_text


def prep_strip(raw_inv: np.ndarray, box) -> np.ndarray:
    ya, yb, xa, xb = box
    crop = raw_inv[ya:yb, xa:xb]
    if crop.size == 0:
        return np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    p99 = float(np.percentile(crop, 99.5))
    if p99 > 20:
        crop = np.clip(crop.astype(np.float32) * (220.0 / p99), 0, 255).astype(np.uint8)
    ih, iw = crop.shape
    sc = IMG_H / max(1, ih)
    nw = min(IMG_W, max(8, int(round(iw * sc))))
    res = cv2.resize(crop, (nw, IMG_H), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    out = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    out[:, :nw] = res
    return out


def check_fonts(fonts):
    test_chars = list(CHARS) + ["×", "·", "x", "X", "−", "–", "÷", "/"]
    kf, ks = [], []
    for fp in fonts:
        try:
            f = ImageFont.truetype(str(fp), 32)
            ok = set()
            for c in test_chars:
                im = Image.new("L", (40, 40), 255)
                ImageDraw.Draw(im).text((6, 4), c, fill=0, font=f)
                if (255 - np.array(im)).sum() > 200:
                    ok.add(c)
            if all(d in ok for d in "0123456789+-="):
                kf.append(fp); ks.append(ok)
        except Exception:
            pass
    return kf, ks


class SynthDS(Dataset):
    def __init__(self, fonts, support, n):
        self.fonts, self.support, self.n = fonts, support, n
    def __len__(self): return self.n
    def __getitem__(self, i):
        img, txt = render_synth(self.fonts, self.support, np.random.default_rng())
        return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0), torch.tensor([C2I[c] for c in txt], dtype=torch.long)


def collate_fn(b):
    return torch.stack([x[0] for x in b]), torch.cat([x[1] for x in b]), torch.tensor([len(x[1]) for x in b], dtype=torch.long)


class CRNN(nn.Module):
    def __init__(self, nc_out=len(CHARS) + 1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 224, 3, 1, 1), nn.BatchNorm2d(224), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(224, 224, (3, 1), 1, 0), nn.BatchNorm2d(224), nn.ReLU(True),
        )
        self.rnn = nn.GRU(224, 128, num_layers=2, bidirectional=True, batch_first=False, dropout=0.15)
        self.fc = nn.Linear(256, nc_out)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)
        y, _ = self.rnn(f)
        return self.fc(y)


def ctc_decode(lg):
    out, prev = [], BLANK
    for k in lg.argmax(axis=1):
        if k != prev and k != BLANK:
            out.append(I2C[int(k)])
        prev = int(k)
    return "".join(out)


def expr_correct(t):
    m = re.fullmatch(r"(\d+)([+\-*:])(\d+)=(\d+)", t.strip())
    if not m: return 0
    a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    return int((a + b == c) if op == "+" else (a - b == c) if op == "-" else (a * b == c) if op == "*" else (b != 0 and a == b * c))


def eval_split(sess, split_dir: Path, out_csv: Path):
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
            sh = nc.rectify_sheet(im, q)
            raw_inv, det_ink, _ = nc.extract_sheet_views(sh)
            raw_inv, det_ink = nc.deskew_pair(raw_inv, det_ink)
            segs = nc.find_lines(det_ink)
            if not segs: continue

            def run(ri, ss):
                ts = []
                for box in ss:
                    st = prep_strip(ri, box).astype(np.float32) / 255.0
                    lg = sess.run(None, {"input": st[None, None, ...]})[0][:, 0, :]
                    ts.append(ctc_decode(lg))
                return ts

            texts = run(raw_inv, segs)
            valid = sum(bool(re.fullmatch(r"\d+[+\-*:]\d+=\d+", t)) for t in texts)
            if valid < len(texts) * 0.6:
                ri180, di180 = cv2.rotate(raw_inv, cv2.ROTATE_180), cv2.rotate(det_ink, cv2.ROTATE_180)
                s180 = nc.find_lines(di180)
                if s180:
                    t180 = run(ri180, s180)
                    if sum(bool(re.fullmatch(r"\d+[+\-*:]\d+=\d+", t)) for t in t180) > valid:
                        texts = t180
            if len(texts) == gt_cnt[s]:
                exact_cnt += 1
            for idx, t in enumerate(texts, 1):
                w.writerow([s, idx, t, expr_correct(t)])
    return time.time() - t0, len(sheets), exact_cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default="work/models_notebook_v2")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fonts, support = check_fonts(sorted(Path("work/fonts").glob("*.ttf")))
    print(f"[nb-v2] usable fonts: {len(fonts)}")

    # Check v2 line detection FIRST
    nd = Path("chatty-cv-test/data/notebook/dev")
    gt_cnt = Counter(r["sheet"] for r in csv.DictReader(open(nd / "labels.csv", encoding="utf-8-sig")))
    hit, miss = 0, []
    for s, k in sorted(gt_cnt.items()):
        im = cv2.imread(str(nd / "input/img" / f"{s}.jpg"))
        q, _ = nc.find_sheet_quad(im)
        if q is None: miss.append((s, k, 0)); continue
        raw_inv, det_ink, _ = nc.extract_sheet_views(nc.rectify_sheet(im, q))
        raw_inv, det_ink = nc.deskew_pair(raw_inv, det_ink)
        segs = nc.find_lines(det_ink)
        if len(segs) == k: hit += 1
        else: miss.append((s, k, len(segs)))
    print(f"[nb-v2] line count dev: {hit}/{len(gt_cnt)}! miss={miss}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=3e-5)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    loader = DataLoader(SynthDS(fonts, support, a.steps), batch_size=a.batch_size, shuffle=True,
                        num_workers=8, collate_fn=collate_fn, pin_memory=True, drop_last=True)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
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
        print(f"  ep {ep:02d}/{a.epochs} ctc={ls/n:.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), out_dir / "best.pt")
    onnx_p = out_dir / "crnn.onnx"
    torch.onnx.export(model.cpu().eval(), torch.randn(1, 1, IMG_H, IMG_W), str(onnx_p),
                      input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {1: "batch"}}, dynamo=False)
    print(f"[nb-v2] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    for split in ["dev", "test"]:
        sd = Path(f"chatty-cv-test/data/notebook/{split}")
        out_csv = out_dir / f"notebook_{split}.csv"
        dt, nsh, ex = eval_split(sess, sd, out_csv)
        print(f"\n=== OFFICIAL METRICS (notebook v2 {split}: lines_exact={ex}/{nsh}, {dt:.2f}s = {dt*1000/nsh:.0f} ms/sheet) ===")
        subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "notebook", str(sd / "labels.csv"), str(out_csv)], check=False)


if __name__ == "__main__":
    main()
