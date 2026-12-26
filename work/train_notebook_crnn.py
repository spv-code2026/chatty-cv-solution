#!/usr/bin/env python3
"""Train fast, font-generalizing CRNN (CTC) ONNX for handwritten arithmetic lines."""
import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
import time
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
IMG_H, IMG_W = 48, 320

OP_GLYPHS = {
    "+": ["+"],
    "-": ["-", "−", "–"],
    "*": ["*", "×", "·", "x", "X"],
    ":": [":", "÷", "/"],
}


def random_expr(rng: np.random.Generator):
    op = str(rng.choice(["+", "-", "*", ":"]))
    if op == "+":
        a, b = int(rng.integers(1, 100)), int(rng.integers(1, 100))
        ans = a + b
    elif op == "-":
        a = int(rng.integers(5, 100))
        b = int(rng.integers(1, a))
        ans = a - b
    elif op == "*":
        if rng.random() < 0.7:
            a, b = int(rng.integers(2, 13)), int(rng.integers(2, 10))
        else:
            a, b = int(rng.integers(2, 25)), int(rng.integers(2, 10))
        ans = a * b
    else:
        b = int(rng.integers(2, 10))
        ans = int(rng.integers(1, 13))
        a = ans * b

    # 50% wrong answers so OCR NEVER memorizes math & faithfully reads wrong answers!
    if rng.random() < 0.50:
        kind = int(rng.integers(0, 4))
        if kind == 0:
            ans = max(0, ans + int(rng.choice([-2, -1, 1, 2])))
        elif kind == 1:
            ans = max(0, ans + int(rng.choice([-10, 10])))
        elif kind == 2 and ans >= 10:
            s = list(str(ans))
            if len(s) >= 2:
                s[-1], s[-2] = s[-2], s[-1]
                ans = int("".join(s))
        else:
            ans = max(0, ans + int(rng.integers(-15, 16)))

    norm_text = f"{a}{op}{b}={ans}"
    # Choose glyph variant for rendering (some fonts may miss ×/÷/· -> fallback)
    glyph_op = str(rng.choice(OP_GLYPHS[op]))
    return norm_text, str(a), glyph_op, op, str(b), str(ans)


def render_synth_line(fonts, font_support, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    norm_text, sa, gop, raw_op, sb, sans = random_expr(rng)
    f_idx = int(rng.integers(0, len(fonts)))
    f_path = fonts[f_idx]
    if gop not in font_support[f_idx]:
        gop = raw_op

    # Compose display string with optional spaces
    sp = " " if rng.random() < 0.45 else ""
    disp = f"{sa}{sp}{gop}{sp}{sb}{sp}={sp}{sans}"

    fsize = int(rng.integers(26, 42))
    font = ImageFont.truetype(str(f_path), fsize)

    # Render onto white canvas character-by-character with slight vertical/size/spacing jitter
    cw, ch = 420, 76
    canvas = Image.new("L", (cw, ch), 255)
    draw = ImageDraw.Draw(canvas)
    x = int(rng.integers(8, 28))
    base_y = int(rng.integers(10, 20))
    ink_val = int(rng.integers(15, 120))
    for ch_s in disp:
        if ch_s == " ":
            x += int(rng.integers(4, 14))
            continue
        dy = int(rng.integers(-4, 5))
        draw.text((x, base_y + dy), ch_s, fill=ink_val, font=font)
        try:
            adv = draw.textlength(ch_s, font=font)
        except Exception:
            adv = fsize * 0.55
        x += int(max(6, adv + rng.uniform(-2.0, 4.5)))
        if x > cw - 20:
            break

    arr = np.array(canvas, dtype=np.uint8)
    # Invert so ink is bright (matching clean_ink from notebook_cv.extract_ink_mask!)
    ink = (255 - arr).astype(np.uint8)

    # Optional slant / slight rotation / affine shear
    h, w = ink.shape
    shear = float(rng.uniform(-0.22, 0.22))
    ang = float(rng.uniform(-3.0, 3.0))
    M = cv2.getRotationMatrix2D((w * 0.3, h * 0.5), ang, float(rng.uniform(0.88, 1.12)))
    M[0, 1] += shear
    ink = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Optional stroke thickness variation (pencil vs thick marker)
    r = rng.random()
    if r < 0.30:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8), iterations=1)
    elif r < 0.50:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8), iterations=1)

    # Random faint residual grid lines & background noise (simulating imperfect grid removal)
    if rng.random() < 0.65:
        gv = int(rng.integers(8, 38))
        step = int(rng.integers(24, 42))
        y_off = int(rng.integers(0, step))
        for yy in range(y_off, h, step):
            ink[yy:yy + 1, :] = np.maximum(ink[yy:yy + 1, :], gv)
        x_off = int(rng.integers(0, step))
        for xx in range(x_off, w, step):
            ink[:, xx:xx + 1] = np.maximum(ink[:, xx:xx + 1], int(gv * 0.8))

    # Tight crop around ink with random margin
    ys, xs = np.where(ink > 35)
    if len(xs) > 5 and len(ys) > 5:
        ya = max(0, int(ys.min()) - int(rng.integers(2, 14)))
        yb = min(h, int(ys.max()) + int(rng.integers(2, 14)))
        xa = max(0, int(xs.min()) - int(rng.integers(4, 22)))
        xb = min(w, int(xs.max()) + int(rng.integers(4, 22)))
        ink = ink[ya:yb, xa:xb]

    # Blur / noise / JPEG compression
    if rng.random() < 0.55:
        ink = cv2.GaussianBlur(ink, (0, 0), float(rng.uniform(0.3, 1.3)))
    if rng.random() < 0.60:
        ink = np.clip(ink.astype(np.float32) * float(rng.uniform(0.55, 1.35)) + rng.normal(0, float(rng.uniform(2, 10)), ink.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        ok, buf = cv2.imencode(".jpg", ink, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 88))])
        if ok:
            ink = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    # Fit height to IMG_H preserving aspect ratio, right-pad to IMG_W
    ih, iw = ink.shape
    scale = IMG_H / max(1, ih)
    nw = min(IMG_W, max(8, int(round(iw * scale))))
    resized = cv2.resize(ink, (nw, IMG_H), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    x_pad = int(rng.integers(0, min(12, max(1, IMG_W - nw + 1))))
    out[:, x_pad:x_pad + nw] = resized[:, :IMG_W - x_pad]
    return out, norm_text


def prep_real_strip(clean_ink: np.ndarray, box) -> np.ndarray:
    ya, yb, xa, xb = box
    crop = clean_ink[ya:yb, xa:xb]
    if crop.size == 0:
        return np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    # Normalize contrast gently so faint pencil and dark pen share similar range
    p99 = float(np.percentile(crop, 99.5))
    if p99 > 20:
        crop = np.clip(crop.astype(np.float32) * (220.0 / p99), 0, 255).astype(np.uint8)
    ih, iw = crop.shape
    scale = IMG_H / max(1, ih)
    nw = min(IMG_W, max(8, int(round(iw * scale))))
    resized = cv2.resize(crop, (nw, IMG_H), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    out[:, :nw] = resized
    return out


def check_font_support(fonts):
    sup = []
    test_chars = list(CHARS) + ["×", "·", "x", "X", "−", "–", "÷", "/"]
    for fp in fonts:
        try:
            f = ImageFont.truetype(str(fp), 32)
            ok = set()
            for c in test_chars:
                img = Image.new("L", (40, 40), 255)
                ImageDraw.Draw(img).text((6, 4), c, fill=0, font=f)
                if (255 - np.array(img)).sum() > 200:
                    ok.add(c)
            sup.append(ok)
        except Exception:
            sup.append(set())
    keep_f, keep_s = [], []
    for fp, s in zip(fonts, sup):
        if all(d in s for d in "0123456789+-="):
            keep_f.append(fp)
            keep_s.append(s)
    return keep_f, keep_s


class SynthDS(Dataset):
    def __init__(self, fonts, support, length: int):
        self.fonts, self.support, self.length = fonts, support, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        img, txt = render_synth_line(self.fonts, self.support, np.random.default_rng())
        ten = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        tgt = torch.tensor([C2I[c] for c in txt], dtype=torch.long)
        return ten, tgt


def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch])
    tgts = torch.cat([b[1] for b in batch])
    tlen = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    return xs, tgts, tlen


class CRNN(nn.Module):
    def __init__(self, num_classes: int = len(CHARS) + 1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                                # 24x160
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d((2, 2)),                                # 12x80
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                                # 6x80
            nn.Conv2d(128, 192, 3, 1, 1), nn.BatchNorm2d(192), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                                # 3x80
            nn.Conv2d(192, 192, (3, 1), 1, 0), nn.BatchNorm2d(192), nn.ReLU(True),  # 1x80
        )
        self.rnn = nn.GRU(192, 128, num_layers=2, bidirectional=True, batch_first=False, dropout=0.15)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2)        # [B, C, T]
        f = f.permute(2, 0, 1)            # [T, B, C]
        y, _ = self.rnn(f)                # [T, B, 256]
        return self.fc(y)                 # [T, B, num_classes]


def ctc_decode(logits: np.ndarray) -> str:
    # logits: [T, C]
    ids = logits.argmax(axis=1)
    out, prev = [], BLANK
    for k in ids:
        if k != prev and k != BLANK:
            out.append(I2C[int(k)])
        prev = int(k)
    return "".join(out)


def expr_correct(text: str) -> int:
    m = re.fullmatch(r"(\d+)([+\-*:])(\d+)=(\d+)", text.strip())
    if not m:
        return 0
    a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    if op == "+": return int(a + b == c)
    if op == "-": return int(a - b == c)
    if op == "*": return int(a * b == c)
    if op == ":": return int(b != 0 and a == b * c)
    return 0


def eval_split(sess, split_dir: Path, out_csv: Path):
    img_dir = split_dir / "input/img"
    sheets = sorted(p.stem for p in img_dir.glob("*.jpg"))
    t0 = time.time()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "line", "text", "correct"])
        for s in sheets:
            im = cv2.imread(str(img_dir / f"{s}.jpg"))
            q, _ = nc.find_sheet_quad(im)
            if q is None:
                continue
            sh = nc.rectify_sheet(im, q)
            ik, _ = nc.extract_ink_mask(sh)
            segs = nc.find_lines(ik)
            if not segs:
                continue
            # Check normal vs 180-deg rotated if '=' missing in most lines
            def run_segs(ink_m, ss):
                texts = []
                for box in ss:
                    strip = prep_real_strip(ink_m, box).astype(np.float32) / 255.0
                    lg = sess.run(None, {"input": strip[None, None, ...]})[0][:, 0, :]
                    texts.append(ctc_decode(lg))
                return texts

            texts = run_segs(ik, segs)
            valid = sum(bool(re.fullmatch(r"\d+[+\-*:]\d+=\d+", t)) for t in texts)
            if valid < len(texts) * 0.5:
                ik180 = cv2.rotate(ik, cv2.ROTATE_180)
                segs180 = nc.find_lines(ik180)
                if segs180:
                    t180 = run_segs(ik180, segs180)
                    v180 = sum(bool(re.fullmatch(r"\d+[+\-*:]\d+=\d+", t)) for t in t180)
                    if v180 > valid:
                        texts = t180
            for idx, t in enumerate(texts, 1):
                w.writerow([s, idx, t, expr_correct(t)])
    return time.time() - t0, len(sheets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-per-epoch", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--out-dir", default="work/models_notebook")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_fonts = sorted(Path("work/fonts").glob("*.ttf"))
    fonts, support = check_font_support(raw_fonts)
    print(f"[notebook] usable fonts: {len(fonts)}/{len(raw_fonts)} -> {[f.stem for f in fonts]}")
    if len(fonts) < 3:
        sys.exit("Need more fonts in work/fonts!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.03)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    ds = SynthDS(fonts, support, a.steps_per_epoch)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=8, collate_fn=collate_fn, pin_memory=True, drop_last=True)

    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        ls, n = 0.0, 0
        for x, tgts, tlen in loader:
            x = x.to(device, non_blocking=True)
            tgts = tgts.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            logp = logits.log_softmax(dim=2)
            ilen = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, tgts, ilen, tlen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            ls += float(loss.item())
            n += 1
        sched.step()
        print(f"  ep {ep:02d}/{a.epochs} ctc_loss={ls/n:.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), out_dir / "best.pt")
    onnx_p = out_dir / "crnn.onnx"
    model_cpu = model.cpu().eval()
    torch.onnx.export(model_cpu, torch.randn(1, 1, IMG_H, IMG_W), str(onnx_p),
                      input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {1: "batch"}}, dynamo=False)
    print(f"[notebook] exported {onnx_p} ({onnx_p.stat().st_size/1024/1024:.2f} MB)")

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    for split in ["dev", "test"]:
        sd = Path(f"chatty-cv-test/data/notebook/{split}")
        out_csv = out_dir / f"notebook_{split}.csv"
        dt, nsh = eval_split(sess, sd, out_csv)
        print(f"\n=== OFFICIAL METRICS (notebook {split}: {dt:.2f}s / {nsh} sheets = {dt*1000/nsh:.0f} ms/sheet) ===")
        subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "notebook", str(sd / "labels.csv"), str(out_csv)], check=False)


if __name__ == "__main__":
    main()
