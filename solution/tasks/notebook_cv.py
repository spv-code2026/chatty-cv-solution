"""v2: Robust sheet rectification, deskew, non-destructive norm grayscale for OCR, recursive line split."""
import cv2
import numpy as np


def order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_sheet_quad(img_bgr: np.ndarray):
    h, w = img_bgr.shape[:2]
    scale = 0.5
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    corners_lab = np.concatenate([
        lab[:20, :20].reshape(-1, 3), lab[:20, -20:].reshape(-1, 3),
        lab[-20:, :20].reshape(-1, 3), lab[-20:, -20:].reshape(-1, 3),
    ], axis=0)
    desk_med = np.median(corners_lab, axis=0)
    color_dist = np.sqrt(((lab - desk_med) ** 2 * np.array([0.8, 2.5, 2.5])).sum(axis=2))
    chroma = np.sqrt(a * a + b * b)

    hp = cv2.absdiff(gray, cv2.GaussianBlur(gray, (15, 15), 0))
    _, m_grid = cv2.threshold(hp, 5, 255, cv2.THRESH_BINARY)
    m_grid = cv2.morphologyEx(m_grid, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    m_grid = cv2.morphologyEx(m_grid, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8), iterations=1)

    candidates = [m_grid]
    for thr in [10, 16, 24, 34, 48]:
        candidates.append((color_dist > thr).astype(np.uint8) * 255)
    for dL in [8, 16, 28, 42]:
        candidates.append(((L - desk_med[0]) > dL).astype(np.uint8) * 255)
    _, m_l = cv2.threshold(cv2.GaussianBlur(L.astype(np.uint8), (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(m_l)
    for c_thr in [8, 14, 20]:
        candidates.append(((chroma < c_thr) & (L > np.percentile(L, 25))).astype(np.uint8) * 255)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 25, 95)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    candidates.append(edges)

    grad_mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    best_quad, best_score = None, -1e9
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    area_tot = float(sh * sw)

    for mask in candidates:
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            frac = area / area_tot
            if not (0.12 <= frac <= 0.88):
                continue
            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            q = order_quad(approx) if len(approx) == 4 else order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))
            mw = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
            mh = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
            if min(mw, mh) < 90 or not (1.05 <= max(mw, mh) / max(1.0, min(mw, mh)) <= 2.1):
                continue
            cx, cy = q.mean(axis=0)
            cpen = np.hypot((cx - sw / 2) / sw, (cy - sh / 2) / sh)
            if cpen > 0.38:
                continue
            pmask = np.zeros((sh, sw), np.uint8)
            cv2.fillPoly(pmask, [q.astype(np.int32)], 255)
            inside = pmask > 0
            outside = ~inside
            in_L = float(L[inside].mean())
            out_L = float(L[outside].mean()) if outside.any() else in_L
            in_c = float(chroma[inside].mean())
            out_c = float(chroma[outside].mean()) if outside.any() else in_c
            in_g = float(grad_mag[inside].mean())
            out_g = float(grad_mag[outside].mean()) if outside.any() else in_g
            rect = area / max(1.0, cv2.contourArea(q))
            sc = (2.0 * rect + 0.025 * (in_L - out_L) + 0.04 * (out_c - in_c) + 0.04 * (in_g - out_g)
                  - 1.5 * cpen + (0.4 if len(approx) == 4 else 0.0) - 0.015 * in_c
                  + (0.6 if 0.22 <= frac <= 0.68 else 0.0) - (2.5 if frac > 0.80 else 0.0))
            if sc > best_score:
                best_score, best_quad = sc, q / scale
    return best_quad, best_score


def rectify_sheet(img_bgr: np.ndarray, quad: np.ndarray, out_w: int = 800, out_h: int = 1120) -> np.ndarray:
    q = order_quad(quad)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0]):
        q = np.roll(q, -1, axis=0)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    return cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(q, dst), (out_w, out_h), flags=cv2.INTER_LINEAR)


def extract_sheet_views(sheet_bgr: np.ndarray):
    """Returns:
       - raw_inv: NON-DESTRUCTIVE illumination-normalized inverted gray (keeps ALL digit strokes intact for OCR!)
       - det_ink: grid-suppressed mask strictly for finding line y-boundaries."""
    blur_bg = cv2.GaussianBlur(sheet_bgr, (0, 0), 21).astype(np.float32)
    norm = np.clip(sheet_bgr.astype(np.float32) / np.maximum(blur_bg, 12.0) * 238.0, 0, 255).astype(np.uint8)
    raw_inv = (255 - cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)).astype(np.uint8)
    # Suppress ONLY very long grid lines (150px!) and red margin for line detection
    h_l = cv2.morphologyEx(raw_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (150, 1)))
    v_l = cv2.morphologyEx(raw_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 150)))
    det_ink = np.clip(raw_inv.astype(np.int16) - (np.maximum(h_l, v_l).astype(np.int16) * 0.9).astype(np.int16), 0, 255).astype(np.uint8)
    redness = norm[..., 2].astype(np.int16) - norm[..., 0].astype(np.int16)
    det_ink[redness > 40] = 0
    return raw_inv, det_ink, norm


def deskew_pair(raw_inv: np.ndarray, det_ink: np.ndarray):
    H, W = det_ink.shape
    roi = (det_ink[int(H * 0.05):int(H * 0.95), int(W * 0.05):int(W * 0.95)] > 25).astype(np.uint8)
    best_a, best_v = 0.0, float(roi.sum(1).var())
    for ang in range(-10, 11, 2):
        if ang == 0:
            continue
        M = cv2.getRotationMatrix2D((roi.shape[1] * 0.5, roi.shape[0] * 0.5), float(ang), 1.0)
        v = float(cv2.warpAffine(roi, M, (roi.shape[1], roi.shape[0])).sum(1).var())
        if v > best_v:
            best_v, best_a = v, float(ang)
    if abs(best_a) >= 2.0:
        M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), best_a, 1.0)
        raw_inv = cv2.warpAffine(raw_inv, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        det_ink = cv2.warpAffine(det_ink, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    return raw_inv, det_ink


def _split_tall(seg, proj_s, med_h, depth=0):
    i, j, xa, xb = seg
    h_s = j - i
    if h_s <= max(84, 1.75 * med_h) or depth >= 4:
        return [seg]
    lo, hi = i + max(18, int(med_h * 0.65)), j - max(18, int(med_h * 0.65))
    if lo >= hi:
        return [seg]
    cut = lo + int(np.argmin(proj_s[lo:hi]))
    return _split_tall([i, cut, xa, xb], proj_s, med_h, depth + 1) + _split_tall([cut, j, xa, xb], proj_s, med_h, depth + 1)


def find_lines(det_ink: np.ndarray):
    H, W = det_ink.shape
    x0, x1 = int(W * 0.04), int(W * 0.96)
    y0, y1 = int(H * 0.03), int(H * 0.97)
    roi = det_ink[y0:y1, x0:x1]
    pos = roi[roi > 15]
    if len(pos) < 150:
        return []
    # Lower floor catches faint pencil strokes!
    thr_px = float(np.clip(np.percentile(pos, 68), 18, 58))
    bw = (roi > thr_px).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    proj_s = cv2.GaussianBlur(bw.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 5), 0).ravel()
    nz = proj_s[proj_s > 0]
    if len(nz) == 0:
        return []
    # Low threshold relative to median active projection (doesn't get killed by 1 thick line!)
    thr = max(7.0, float(np.percentile(nz, 75)) * 0.16)
    active = proj_s > thr

    segs = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        j = i
        while j < len(active) and active[j]:
            j += 1
        if j - i >= 12:
            xs = np.where(bw[i:j].sum(axis=0) > 0)[0]
            if len(xs) > 0 and (xs[-1] - xs[0]) >= 50:
                segs.append([i, j, int(xs[0]), int(xs[-1])])
        i = j

    # Merge tiny vertical gaps inside same line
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
    # Estimate true single-line height from the shorter half of segments
    hs = sorted(s[1] - s[0] for s in merged)
    med_h = float(np.clip(np.median(hs[:max(1, len(hs) // 2 + 1)]), 34, 64))
    split_segs = []
    for s in merged:
        split_segs.extend(_split_tall(s, proj_s, med_h))
    # Recompute tight x-bounds per split line
    out = []
    for i, j, xa, xb in split_segs:
        if j - i < 12:
            continue
        xs = np.where(bw[i:j].sum(axis=0) > 0)[0]
        if len(xs) > 0 and (xs[-1] - xs[0]) >= 50:
            out.append((max(0, y0 + i - 12), min(H, y0 + j + 12), max(0, x0 + int(xs[0]) - 22), min(W, x0 + int(xs[-1]) + 22)))
    return out
