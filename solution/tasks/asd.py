import argparse, csv, json, math, os, subprocess, sys, wave
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "asd"
OFFSETS = (-0.16, -0.12, -0.08, -0.04, 0.0)
SR = 16000
WIN_SAMPLES = 10240  # 0.64s


def make_sess(path: Path, threads: int = 1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def make_mel_fb(sr=16000, n_fft=512, n_mels=40, fmin=80.0, fmax=7600.0):
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        if c > l:
            fb[i, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[i, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


MEL_FB = make_mel_fb()
_HANN400 = np.hanning(400).astype(np.float32)
WIN_PAD = np.zeros(512, dtype=np.float32)
WIN_PAD[56:456] = _HANN400


def compute_logmel(aud_10240: np.ndarray) -> np.ndarray:
    # Matches torch.stft(n_fft=512, hop=160, win=400, hann(400), center=True, pad_mode="reflect")
    pad_l = aud_10240[256:0:-1]
    pad_r = aud_10240[-2:-258:-1]
    xp = np.concatenate([pad_l, aud_10240, pad_r], axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(xp, 512)[::160]  # (65, 512)
    spec = np.fft.rfft(frames * WIN_PAD[None, :], axis=1)  # (65, 257)
    mag = (spec.real ** 2 + spec.imag ** 2).T.astype(np.float32)  # (257, 65)
    mel = np.empty((MEL_FB.shape[0], mag.shape[1]), dtype=np.float32)
    for bi in range(MEL_FB.shape[0]):
        nz = np.nonzero(MEL_FB[bi])[0]
        if nz.size:
            mel[bi] = np.sum(MEL_FB[bi, nz, None] * mag[nz], axis=0)
        else:
            mel[bi] = 0.0
    mel = np.maximum(mel, 0.0)
    return ((np.log(mel + 1e-6) + 5.0) / 3.0).astype(np.float32)


def load_audio_16k(clips_dir: Path, cid: str) -> np.ndarray:
    wav_p = clips_dir / f"{cid}.wav"
    if wav_p.is_file():
        with wave.open(str(wav_p), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if sr != SR and len(arr) > 1:
            n_out = int(round(len(arr) * SR / sr))
            arr = np.interp(np.linspace(0, len(arr) - 1, n_out), np.arange(len(arr)), arr).astype(np.float32)
        return arr
    mp4_p = clips_dir / f"{cid}.mp4"
    if mp4_p.is_file():
        p = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(mp4_p),
             "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
            capture_output=True, check=False
        )
        if p.returncode == 0 and len(p.stdout) > 0:
            return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return np.zeros(SR, dtype=np.float32)


def crop_face(gray: np.ndarray, x1: float, y1: float, x2: float, y2: float,
              out_sz: int = 64, pad_top: float = 0.10, pad_bot: float = 0.22, pad_side: float = 0.18) -> np.ndarray:
    H, W = gray.shape
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx1 = int(round(x1 - bw * pad_side))
    cx2 = int(round(x2 + bw * pad_side))
    cy1 = int(round(y1 - bh * pad_top))
    cy2 = int(round(y2 + bh * pad_bot))
    cw, ch = max(2, cx2 - cx1), max(2, cy2 - cy1)
    px1, py1 = max(0, cx1), max(0, cy1)
    px2, py2 = min(W, cx2), min(H, cy2)
    patch = np.zeros((ch, cw), dtype=np.uint8)
    if px2 > px1 and py2 > py1:
        patch[py1 - cy1:py2 - cy1, px1 - cx1:px2 - cx1] = gray[py1:py2, px1:px2]
    return cv2.resize(patch, (out_sz, out_sz), interpolation=cv2.INTER_AREA if max(cw, ch) > out_sz else cv2.INTER_LINEAR)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def eval_lr(cfg: dict, X: np.ndarray) -> np.ndarray:
    mean = np.asarray(cfg["mean"], np.float64)
    scale = np.asarray(cfg["scale"], np.float64)
    coef = np.asarray(cfg["coef"], np.float64)
    inter = float(cfg["intercept"])
    z = (X.astype(np.float64) - mean) / scale
    return sigmoid(np.sum(z * coef[None, :], axis=1) + inter).astype(np.float32)


def eval_mlp(cfg: dict, X: np.ndarray) -> np.ndarray:
    mean = np.asarray(cfg["mean"], np.float64)
    scale = np.asarray(cfg["scale"], np.float64)
    h = (X.astype(np.float64) - mean) / scale
    coefs = cfg["coefs"]
    inters = cfg["intercepts"]
    for i in range(len(coefs)):
        w = np.asarray(coefs[i], np.float64)
        b = np.asarray(inters[i], np.float64)
        # Zero-BLAS matmul (immune to OpenBLAS arm64 bugs)
        out = np.empty((h.shape[0], w.shape[1]), dtype=np.float64)
        for j in range(w.shape[1]):
            out[:, j] = np.sum(h * w[None, :, j], axis=1) + b[j]
        h = out
        if i < len(coefs) - 1:
            h = np.maximum(h, 0.0)
    return sigmoid(h.ravel()).astype(np.float32)


def eval_gb(cfg: dict, X: np.ndarray) -> np.ndarray:
    out = np.full(X.shape[0], float(cfg["baseline"]), dtype=np.float64)
    X64 = X.astype(np.float64)
    for tr in cfg["trees"]:
        f = np.asarray(tr["f"], np.int32)
        t = np.asarray(tr["t"], np.float64)
        l = np.asarray(tr["l"], np.int32)
        r = np.asarray(tr["r"], np.int32)
        v = np.asarray(tr["v"], np.float64)
        leaf = np.asarray(tr["leaf"], np.bool_)
        mgl = np.asarray(tr["mgl"], np.bool_)
        idx = np.zeros(X.shape[0], dtype=np.int32)
        active = ~leaf[idx]
        while np.any(active):
            ai = idx[active]
            xv = X64[active, f[ai]]
            go_l = np.where(np.isnan(xv), mgl[ai], xv <= t[ai])
            idx[active] = np.where(go_l, l[ai], r[ai])
            active = ~leaf[idx]
        out += v[idx]
    return sigmoid(out).astype(np.float32)


def build_stage2_features(p_av, p_v, vad_seq, ts_arr, px_arr, group_keys, use_audio=True):
    N = len(p_v)
    def logit(x):
        x = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(x / (1 - x))
    l_av = logit(p_av)
    l_v = logit(p_v)
    log_px = np.log1p(px_arr) / 6.0

    vf = vad_seq.astype(np.float32)
    vad_now = vf[:, -1]
    vad_015 = vf[:, -5:].mean(axis=1)
    vad_050 = vf.mean(axis=1)
    vad_max = vf[:, -8:].max(axis=1)
    vad_std = vf.std(axis=1)
    vad_dlt = vf[:, -4:].mean(axis=1) - vf[:, :8].mean(axis=1)

    by_tr = {}
    for i in range(N):
        by_tr.setdefault(group_keys[i], []).append((float(ts_arr[i]), i))
    p_use = p_av if use_audio else p_v
    ema_f = np.zeros(N, dtype=np.float32)
    ema_s = np.zeros(N, dtype=np.float32)
    prev_d = np.zeros(N, dtype=np.float32)
    v_ema = np.zeros(N, dtype=np.float32)
    for k, lst in by_tr.items():
        lst.sort()
        ef = es = ve = None; pt = -999.0; pp = None
        for t, ri in lst:
            if t - pt > 0.35 or ef is None:
                ef = es = float(p_use[ri]); ve = float(p_v[ri]); pp = float(p_use[ri])
            else:
                ef = 0.65 * float(p_use[ri]) + 0.35 * ef
                es = 0.35 * float(p_use[ri]) + 0.65 * es
                ve = 0.55 * float(p_v[ri]) + 0.45 * ve
            ema_f[ri] = ef; ema_s[ri] = es; v_ema[ri] = ve; prev_d[ri] = float(p_use[ri]) - pp
            pt = t; pp = float(p_use[ri])

    by_ct = {}
    for i in range(N):
        by_ct.setdefault((group_keys[i][0], round(float(ts_arr[i]), 1)), []).append(i)
    n_faces = np.ones(N, dtype=np.float32)
    gap_av = np.zeros(N, dtype=np.float32)
    gap_v = np.zeros(N, dtype=np.float32)
    rel_px = np.zeros(N, dtype=np.float32)
    is_top = np.ones(N, dtype=np.float32)
    for k, idxs in by_ct.items():
        n = len(idxs)
        if n <= 1:
            continue
        mx_px = float(np.max(px_arr[idxs]))
        for ri in idxs:
            others_av = [p_av[j] for j in idxs if j != ri]
            others_v = [p_v[j] for j in idxs if j != ri]
            n_faces[ri] = min(5.0, float(n))
            gap_av[ri] = float(p_av[ri]) - max(others_av)
            gap_v[ri] = float(p_v[ri]) - max(others_v)
            rel_px[ri] = float(px_arr[ri]) / max(1.0, mx_px)
            is_top[ri] = 1.0 if p_use[ri] >= max(p_use[j] for j in idxs) else 0.0

    if use_audio:
        return np.stack([
            l_av, l_v, p_av, p_v, ema_f, ema_s, v_ema, prev_d,
            vad_now, vad_015, vad_050, vad_max, vad_std, vad_dlt,
            p_v * vad_015, p_v * vad_now, p_av * vad_015,
            log_px, np.log1p(n_faces), gap_av, gap_v, rel_px, is_top,
        ], axis=1).astype(np.float32)
    return np.stack([
        l_v, p_v, ema_f, ema_s, prev_d,
        log_px, np.log1p(n_faces), gap_v, rel_px, is_top,
    ], axis=1).astype(np.float32)


def build_s2_v6(av_list, v_list, vad_seq, ts_arr, px_arr, group_keys, use_audio=True):
    p_av = np.mean(av_list, axis=0) if av_list else np.zeros_like(v_list[0])
    p_v = np.mean(v_list, axis=0)
    base = build_stage2_features(p_av, p_v, vad_seq, ts_arr, px_arr, group_keys, use_audio=use_audio)
    def lg(x):
        x = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(x / (1 - x))
    N = len(p_v)
    p_use = p_av if use_audio else p_v

    by_tr = {}
    for i in range(N):
        by_tr.setdefault(group_keys[i], []).append((float(ts_arr[i]), i))
    d1 = np.zeros(N, np.float32)
    d2 = np.zeros(N, np.float32)
    d_ema = np.zeros(N, np.float32)
    for k, lst in by_tr.items():
        lst.sort()
        p1 = p2 = ema = None; pt = -999.0
        for t, ri in lst:
            pv = float(p_use[ri])
            if t - pt > 0.35 or p1 is None:
                p1 = p2 = ema = pv
            d1[ri] = pv - p1
            d2[ri] = pv - p2
            ema = 0.35 * pv + 0.65 * ema
            d_ema[ri] = pv - ema
            p2, p1, pt = p1, pv, t

    by_ct = {}
    for i in range(N):
        by_ct.setdefault((group_keys[i][0], round(float(ts_arr[i]), 1)), []).append(i)
    ratio_top = np.ones(N, np.float32)
    share = np.ones(N, np.float32)
    for k, idxs in by_ct.items():
        if len(idxs) <= 1:
            continue
        vals = np.array([max(1e-4, float(p_use[j])) for j in idxs], np.float32)
        mx = float(vals.max()); sm = float(vals.sum())
        for j, v in zip(idxs, vals):
            ratio_top[j] = v / mx
            share[j] = v / sm

    is_small = (px_arr < 60.0).astype(np.float32)
    vf = vad_seq.astype(np.float32)
    vad_d1 = (vf[:, -1] - vf[:, -4]) if use_audio else np.zeros(N, np.float32)

    parts = [base]
    if use_audio:
        parts.append(np.stack(av_list + v_list, axis=1))
        parts.append(np.stack([lg(a) for a in av_list] + [lg(v) for v in v_list], axis=1))
        parts.append(np.std(av_list, axis=0)[:, None])
        parts.append(np.stack([d1, d2, d_ema, ratio_top, share, is_small, vad_d1], axis=1))
    else:
        parts.append(np.stack(v_list, axis=1))
        parts.append(np.stack([lg(v) for v in v_list], axis=1))
        parts.append(np.std(v_list, axis=0)[:, None])
        parts.append(np.stack([d1, d2, d_ema, ratio_top, share, is_small], axis=1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_csv")
    ap.add_argument("--variant", choices=["av", "v"], default="av")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    clips_dir = in_dir / "clips"
    use_audio = (args.variant == "av")

    meta_j = {}
    meta_path = in_dir / "meta.json"
    if meta_path.is_file():
        meta_j = json.loads(meta_path.read_text(encoding="utf-8")).get("clips", {})

    rows_by_clip = {}
    all_rows = []
    with open(in_dir / "faces.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ri = len(all_rows)
            item = (
                ri, r["clip_id"], r["face_id"], float(r["t_s"]),
                float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]),
                float(r["face_px"]),
            )
            all_rows.append(item)
            rows_by_clip.setdefault(r["clip_id"], []).append(item)

    N = len(all_rows)
    if use_audio:
        av_sess = [make_sess(MODEL_DIR / n) for n in ("small_av.onnx", "large_av.onnx", "res18_av.onnx")]
        v_sess = [make_sess(MODEL_DIR / n) for n in ("small_v.onnx", "large_v.onnx", "res18_v.onnx")]
        vad_sess = make_sess(MODEL_DIR / "silero_vad.onnx")
        s2_cfg = json.loads((MODEL_DIR / "s2_v7_pure_av.json").read_text())
        thr_sm, thr_big, drop_r, drop_all, vad_cut = 0.14, 0.25, 0.72, False, 0.14
    else:
        av_sess = []
        v_sess = [make_sess(MODEL_DIR / n) for n in ("small_v.onnx", "large_v.onnx", "res18_v.onnx")]
        vad_sess = None
        s2_cfg = json.loads((MODEL_DIR / "s2_v7_pure_v.json").read_text())
        thr_sm, thr_big, drop_r, drop_all, vad_cut = 0.17, 0.31, 0.90, True, 0.0

    av_in_names = [[i.name for i in s.get_inputs()] for s in av_sess]
    v_in_names = [[i.name for i in s.get_inputs()] for s in v_sess]

    av_preds = [np.zeros(N, dtype=np.float32) for _ in av_sess]
    v_preds = [np.zeros(N, dtype=np.float32) for _ in v_sess]
    vad_seqs = np.zeros((N, 16), dtype=np.float32)
    ts_arr = np.zeros(N, dtype=np.float32)
    px_arr = np.zeros(N, dtype=np.float32)
    group_keys = [("", "")] * N
    sr_i64 = np.array(SR, dtype=np.int64)

    for cid in sorted(rows_by_clip.keys()):
        crows = rows_by_clip[cid]
        by_t = {}
        for item in crows:
            by_t.setdefault(item[3], []).append(item)
        sorted_ts = sorted(by_t.keys())

        vid_p = clips_dir / f"{cid}.mp4"
        cap = cv2.VideoCapture(str(vid_p))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps < 1.0 or fps > 120.0:
            fps = float(meta_j.get(cid, {}).get("fps", 25.0) or 25.0)

        aud = load_audio_16k(clips_dir, cid) if use_audio else None
        vad_hist = []
        vad_state = np.zeros((2, 1, 128), dtype=np.float32)
        vad_ctx = np.zeros((1, 64), dtype=np.float32)
        vad_pos = 0

        gray_buf = {}
        last_gray = None
        cur_fi = -1
        keep_n = max(12, int(math.ceil(fps * 0.40)) + 4)

        # Strictly causal per-track hidden states
        h_av = {}  # fid -> (last_t, [h0, h1, h2])
        h_v = {}   # fid -> (last_t, [h0, h1, h2])

        for t_s in sorted_ts:
            target_fi = max(0, int(round(t_s * fps)))
            while cur_fi < target_fi:
                ok, bgr = cap.read()
                if not ok:
                    break
                cur_fi += 1
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                gray_buf[cur_fi] = g
                last_gray = g
            # Evict old frames
            min_keep = cur_fi - keep_n
            if len(gray_buf) > keep_n + 4:
                for fk in [k for k in gray_buf if k < min_keep]:
                    del gray_buf[fk]

            if use_audio:
                end_s = max(0, int(round(t_s * SR)))
                # Strictly causal Silero VAD advancing only up to end_s
                while vad_pos + 512 <= end_s:
                    if vad_pos + 512 <= len(aud):
                        chunk = aud[vad_pos:vad_pos + 512][None, :]
                    else:
                        chunk = np.zeros((1, 512), dtype=np.float32)
                        if vad_pos < len(aud):
                            rem = len(aud) - vad_pos
                            chunk[0, :rem] = aud[vad_pos:len(aud)]
                    xin = np.concatenate([vad_ctx, chunk], axis=1)
                    out_p, vad_state = vad_sess.run(None, {"input": xin, "state": vad_state, "sr": sr_i64})
                    vad_hist.append(float(np.asarray(out_p).ravel()[0]))
                    vad_ctx = chunk[:, -64:]
                    vad_pos += 512
                if len(vad_hist) > 0:
                    vi = max(0, min(len(vad_hist) - 1, int(t_s / 0.032) - 1))
                    s0 = max(0, vi - 15)
                    seq = vad_hist[s0:vi + 1]
                    vseq = np.zeros(16, dtype=np.float32)
                    vseq[16 - len(seq):] = seq
                else:
                    vseq = np.zeros(16, dtype=np.float32)

                # Strictly causal 0.64s audio window ending at t_s
                w = np.zeros(WIN_SAMPLES, dtype=np.float32)
                if end_s > 0:
                    s_end = min(end_s, len(aud))
                    s_start = max(0, end_s - WIN_SAMPLES)
                    if s_end > s_start:
                        d_start = s_start - (end_s - WIN_SAMPLES)
                        w[d_start:d_start + (s_end - s_start)] = aud[s_start:s_end]
                mel = compute_logmel(w)[None, None, :, :]

            # Gather 5 causal grayscale frames for this timestamp
            f_imgs = []
            for off in OFFSETS:
                fi = max(0, int(round((t_s + off) * fps)))
                if fi > cur_fi:
                    fi = cur_fi
                g = gray_buf.get(fi)
                if g is None:
                    # Causal fallback: nearest frame <= fi
                    le = [k for k in gray_buf if k <= fi]
                    g = gray_buf[max(le)] if le else (last_gray if last_gray is not None else np.zeros((480, 640), np.uint8))
                f_imgs.append(g)

            for (ri, _cid, fid, _ts, x1, y1, x2, y2, px) in by_t[t_s]:
                ts_arr[ri] = t_s
                px_arr[ri] = px
                group_keys[ri] = (cid, fid)
                if use_audio:
                    vad_seqs[ri] = vseq

                crops = np.stack([crop_face(g, x1, y1, x2, y2) for g in f_imgs], axis=0).astype(np.float32) / 255.0
                fr_in = crops[None, :, :, :]  # (1, 5, 64, 64)
                lpx_in = np.array([[math.log1p(px) / 6.0]], dtype=np.float32)

                if use_audio:
                    pt, hs = h_av.get(fid, (-999.0, None))
                    if hs is None or (t_s - pt) > 0.35:
                        hs = [np.zeros((1, 1, 256), dtype=np.float32) for _ in av_sess]
                    new_hs = []
                    for m_i, s in enumerate(av_sess):
                        nm = av_in_names[m_i]
                        feed = {nm[0]: fr_in, nm[1]: mel, nm[2]: lpx_in, nm[3]: hs[m_i]}
                        pr, h_out = s.run(None, feed)
                        av_preds[m_i][ri] = float(np.asarray(pr).ravel()[0])
                        new_hs.append(h_out)
                    h_av[fid] = (t_s, new_hs)

                pt, hs = h_v.get(fid, (-999.0, None))
                if hs is None or (t_s - pt) > 0.35:
                    hs = [np.zeros((1, 1, 256), dtype=np.float32) for _ in v_sess]
                new_hs = []
                for m_i, s in enumerate(v_sess):
                    nm = v_in_names[m_i]
                    feed = {nm[0]: fr_in, nm[1]: lpx_in, nm[2]: hs[m_i]}
                    pr, h_out = s.run(None, feed)
                    v_preds[m_i][ri] = float(np.asarray(pr).ravel()[0])
                    new_hs.append(h_out)
                h_v[fid] = (t_s, new_hs)

        cap.release()

    X = build_s2_v6(av_preds, v_preds, vad_seqs, ts_arr, px_arr, group_keys, use_audio=use_audio)
    wts = s2_cfg["weights"]
    probs = np.zeros(N, dtype=np.float32)
    if wts[0] > 0:
        probs += float(wts[0]) * eval_lr(s2_cfg["lr"], X)
    if wts[1] > 0:
        probs += float(wts[1]) * eval_mlp(s2_cfg["mlp"], X)
    if len(wts) > 2 and wts[2] > 0 and "gb" in s2_cfg:
        probs += float(wts[2]) * eval_gb(s2_cfg["gb"], X)

    # Strictly causal track-prev tracker & decision rule
    tracks = {}
    for item in all_rows:
        tracks.setdefault((item[1], item[2]), []).append((item[3], item[0]))
    prev_arr = np.zeros(N, dtype=np.float32)
    for tr in tracks.values():
        tr.sort()
        po, to = 0.0, -999.0
        for t_s, ri in tr:
            prev_arr[ri] = po if (t_s - to) <= 0.35 else 0.0
            po, to = float(probs[ri]), t_s

    vad_now = vad_seqs[:, -1]
    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for ri, cid, fid, t_s, _x1, _y1, _x2, _y2, px in all_rows:
            sc = float(probs[ri])
            thr = thr_sm if px < 60 else thr_big
            sp = int(sc >= thr)
            if sp and drop_r > 0 and (drop_all or px >= 60) and prev_arr[ri] > thr and sc < drop_r * prev_arr[ri]:
                sp = 0
            if use_audio and vad_cut > 0 and vad_now[ri] < vad_cut:
                sp = 0
            w.writerow([cid, f"{t_s:.2f}", fid, sp, f"{sc:.5f}"])


if __name__ == "__main__":
    main()
