import csv, re, sys, time, subprocess
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "work")
import notebook_cv as nc
import train_notebook_v2 as tn

VALID_RE = re.compile(r"\d+[+\-*:]\d+=\d+")

def find_faint_in_roi(det_roi: np.ndarray, x0_off: int, y0_off: int, H: int, W: int):
    if det_roi.shape[0] < 24:
        return []
    bw = (det_roi > 18).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    proj = cv2.GaussianBlur(bw.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 5), 0).ravel()
    nz = proj[proj > 0]
    if len(nz) < 8:
        return []
    thr = max(8.0, min(18.0, float(np.percentile(nz, 70)) * 0.25))
    act = proj > thr
    segs, i = [], 0
    while i < len(act):
        if not act[i]:
            i += 1; continue
        j = i
        while j < len(act) and act[j]:
            j += 1
        if j - i >= 12:
            xs = np.where(bw[i:j].sum(axis=0) > 0)[0]
            if len(xs) > 0 and (xs[-1] - xs[0]) >= 55:
                segs.append([i, j, int(xs[0]), int(xs[-1])])
        i = j
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= 8:
            merged[-1][1] = s[1]
            merged[-1][2] = min(merged[-1][2], s[2])
            merged[-1][3] = max(merged[-1][3], s[3])
        else:
            merged.append(s)
    if not merged:
        return []
    hs = sorted(s[1] - s[0] for s in merged)
    med_h = float(np.clip(np.median(hs[:max(1, len(hs)//2 + 1)]), 34, 62))
    sp = []
    for s in merged:
        sp.extend(nc._split_tall(s, proj, med_h))
    out = []
    for i, j, xa, xb in sp:
        xs = np.where(bw[i:j].sum(axis=0) > 0)[0]
        if len(xs) == 0:
            continue
        w_s, h_s = int(xs[-1] - xs[0]), j - i
        if w_s < 55 or h_s < 14 or h_s > 95:
            continue
        ink_px = int(bw[i:j, xs[0]:xs[-1]+1].sum())
        if ink_px < 150:
            continue
        out.append((max(0, y0_off + i - 12), min(H, y0_off + j + 12),
                    max(0, x0_off + int(xs[0]) - 22), min(W, x0_off + int(xs[-1]) + 22)))
    return out


def ocr_box(sess, raw_inv, box):
    st = tn.prep_strip(raw_inv, box).astype(np.float32) / 255.0
    lg = sess.run(None, {"input": st[None, None, ...]})[0][:, 0, :]
    return tn.ctc_decode(lg)


def ocr_sheet(sess, raw_inv, det_ink):
    H, W = det_ink.shape
    segs = list(nc.find_lines(det_ink))
    x0, x1 = int(W * 0.04), int(W * 0.96)
    y_top, y_bot = int(H * 0.03), int(H * 0.97)

    if len(segs) == 0:
        segs = find_faint_in_roi(det_ink[y_top:y_bot, x0:x1], x0, y_top, H, W)
        if not segs:
            return [], 0, 0

    base_items = [(box, ocr_box(sess, raw_inv, box)) for box in segs]

    # Only scan large gaps (>= 75 px) and ONLY keep extras confirmed by OCR regex + real contrast
    gaps = [(y_top, segs[0][0])]
    for k in range(len(segs) - 1):
        gaps.append((segs[k][1], segs[k + 1][0]))
    gaps.append((segs[-1][1], y_bot))

    extras = []
    for a, b in gaps:
        if b - a >= 75:
            pad_a, pad_b = max(y_top, a + 6), min(y_bot, b - 6)
            cands = find_faint_in_roi(det_ink[pad_a:pad_b, x0:x1], x0, pad_a, H, W)
            for box in cands:
                by0, by1, bx0, bx1 = box
                if any(min(by1, s[1]) - max(by0, s[0]) >= 10 for s in segs):
                    continue
                patch = raw_inv[by0:by1, bx0:bx1]
                if patch.size == 0 or (np.percentile(patch, 99) - np.median(patch)) < 30:
                    continue
                txt = ocr_box(sess, raw_inv, box)
                if VALID_RE.fullmatch(txt):
                    extras.append((box, txt))

    all_items = sorted(base_items + extras, key=lambda it: it[0][0])
    texts = [t for _, t in all_items]
    valid = sum(bool(VALID_RE.fullmatch(t)) for t in texts)
    return texts, valid, len(texts)


def rectify_no_autorot(img_bgr: np.ndarray, quad: np.ndarray, out_w: int = 800, out_h: int = 1120):
    q = nc.order_quad(quad)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    # Only auto-rotate clearly sideways portrait sheets (ratio > 1.25), NOT near-square full-frame crops!
    if w > 1.25 * h:
        q = np.roll(q, -1, axis=0)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    return cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(q, dst), (out_w, out_h), flags=cv2.INTER_LINEAR)


def solve_image(sess, im):
    q, q_sc = nc.find_sheet_quad(im)
    if q is None:
        rect = cv2.resize(im, (800, 1120))
        q_w, q_h = im.shape[1], im.shape[0]
    else:
        oq = nc.order_quad(q)
        q_w = float(0.5 * (np.linalg.norm(oq[1] - oq[0]) + np.linalg.norm(oq[2] - oq[3])))
        q_h = float(0.5 * (np.linalg.norm(oq[3] - oq[0]) + np.linalg.norm(oq[2] - oq[1])))
        rect = rectify_no_autorot(im, q)

    raw0, det0, _ = nc.extract_sheet_views(rect)
    raw0, det0 = nc.deskew_pair(raw0, det0)
    best_texts, best_valid, best_n = ocr_sheet(sess, raw0, det0)

    if best_valid >= max(5, int(np.ceil(0.8 * max(1, best_n)))) and 6 <= best_n <= 9:
        return best_texts

    # Try 180°
    r180, d180 = cv2.rotate(raw0, cv2.ROTATE_180), cv2.rotate(det0, cv2.ROTATE_180)
    t180, v180, n180 = ocr_sheet(sess, r180, d180)
    if (v180 > best_valid) or (v180 == best_valid and 6 <= n180 <= 9 and not (6 <= best_n <= 9)):
        best_texts, best_valid, best_n = t180, v180, n180

    # If still bad, try 90°/270° and full-frame portrait/landscape
    if best_valid < max(4, int(np.ceil(0.7 * max(1, best_n)))) or not (5 <= best_n <= 10):
        cands = []
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            cands.append(cv2.resize(cv2.rotate(rect, rot), (800, 1120), interpolation=cv2.INTER_LINEAR))
        if q_sc < 4.5 or (q_w / max(1.0, q_h)) > 0.9:
            cands.append(cv2.resize(im, (800, 1120), interpolation=cv2.INTER_LINEAR))
            cands.append(cv2.resize(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), (800, 1120), interpolation=cv2.INTER_LINEAR))
            cands.append(cv2.resize(cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE), (800, 1120), interpolation=cv2.INTER_LINEAR))
        for rc in cands:
            ri, di, _ = nc.extract_sheet_views(rc)
            ri, di = nc.deskew_pair(ri, di)
            tt, vv, nn = ocr_sheet(sess, ri, di)
            if (vv > best_valid) or (vv == best_valid and 6 <= nn <= 9 and not (6 <= best_n <= 9)):
                best_texts, best_valid, best_n = tt, vv, nn
    return best_texts


def eval_split(sess, split_dir: Path, out_csv: Path, tag: str):
    img_dir = split_dir / "input/img"
    sheets = sorted(p.stem for p in img_dir.glob("*.jpg"))
    gt = {}
    with open(split_dir / "labels.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gt.setdefault(r["sheet"], []).append((int(r["line"]), r["text"]))
    for k in gt:
        gt[k] = [t for _, t in sorted(gt[k])]

    exact_cnt = 0
    misses = []
    t0 = time.time()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "line", "text", "correct"])
        for s in sheets:
            im = cv2.imread(str(img_dir / f"{s}.jpg"))
            texts = solve_image(sess, im)
            if len(texts) == len(gt[s]):
                exact_cnt += 1
            else:
                misses.append((s, len(gt[s]), len(texts), texts))
            for idx, t in enumerate(texts, 1):
                w.writerow([s, idx, t, tn.expr_correct(t)])
    dt = time.time() - t0
    print(f"\n=== OFFICIAL METRICS ({tag}: lines_exact={exact_cnt}/{len(sheets)}, {dt:.2f}s = {dt/len(sheets)*1000:.0f} ms/sheet) ===")
    if misses and tag.startswith("dev"):
        print("  dev misses:", [(m[0], m[1], m[2]) for m in misses])
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "notebook",
                    str(split_dir / "labels.csv"), str(out_csv)], check=False)


sess = ort.InferenceSession("work/models_notebook_v3/crnn.onnx", providers=["CPUExecutionProvider"])
eval_split(sess, Path("chatty-cv-test/data/notebook/dev"), Path("work/models_notebook_v3/dev_v4.csv"), "dev v4")
eval_split(sess, Path("chatty-cv-test/data/notebook/test"), Path("work/models_notebook_v3/test_v4.csv"), "test v4")
