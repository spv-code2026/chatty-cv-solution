import json, os, subprocess, sys, tempfile, time, wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "work")
from train_asd_v1 import compute_logmel_batch

URL = "https://s3.amazonaws.com/ava-dataset/trainval/"
OUT_DIR = Path("work/ava_pool")
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUD_LEN = 10240
OFFSETS_S = (-0.16, -0.12, -0.08, -0.04, 0.0)
OUT_SZ = 64
VAD_PATH = "work/models_asd_vad/silero_vad.onnx"

def load_films(p):
    return {ln.split("\t")[0].rsplit(".", 1)[0] for ln in Path(p).read_text().splitlines() if ln.strip() and not ln.startswith("#")}

DEV_FILMS = load_films("chatty-cv-test/data/asd/dev/manifest.tsv")
TEST_FILMS = load_films("chatty-cv-test/data/asd/test/manifest.tsv")
FNAME_MAP = {ln.strip().rsplit(".", 1)[0]: ln.strip()
             for ln in Path("work/ava_meta/filenames.txt").read_text().splitlines() if ln.strip()}

def run_silero_vad(wav_sig: np.ndarray):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(VAD_PATH, sess_options=so, providers=["CPUExecutionProvider"])
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr = np.array(16000, dtype=np.int64)
    ctx = np.zeros((1, 64), dtype=np.float32)
    probs = []
    for s in range(0, len(wav_sig) - 512 + 1, 512):
        chunk = wav_sig[s:s+512][None, :]
        out, state = sess.run(None, {"input": np.concatenate([ctx, chunk], axis=1), "state": state, "sr": sr})
        probs.append(float(out[0, 0]))
        ctx = chunk[:, -64:]
    return np.array(probs, dtype=np.float32)

def crop_face(gray, x1, y1, x2, y2, out_sz=64, pad_top=0.10, pad_bot=0.22, pad_side=0.18):
    H, W = gray.shape
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx1, cx2 = int(round(x1 - bw * pad_side)), int(round(x2 + bw * pad_side))
    cy1, cy2 = int(round(y1 - bh * pad_top)), int(round(y2 + bh * pad_bot))
    cw, ch = max(2, cx2 - cx1), max(2, cy2 - cy1)
    px1, py1, px2, py2 = max(0, cx1), max(0, cy1), min(W, cx2), min(H, cy2)
    patch = np.zeros((ch, cw), dtype=np.uint8)
    if px2 > px1 and py2 > py1:
        patch[py1 - cy1:py2 - cy1, px1 - cx1:px2 - cx1] = gray[py1:py2, px1:px2]
    return cv2.resize(patch, (out_sz, out_sz), interpolation=cv2.INTER_AREA if max(cw, ch) > out_sz else cv2.INTER_LINEAR)

def pick_best_window(csv_path: str, dur_s: float = 240.0):
    rows_by_bin, all_rows = {}, []
    with open(csv_path) as f:
        for ln in f:
            parts = ln.strip().split(",")
            if len(parts) < 8 or parts[6] not in ("SPEAKING_AUDIBLE", "NOT_SPEAKING"):
                continue
            ts = float(parts[1])
            y = 1 if parts[6] == "SPEAKING_AUDIBLE" else 0
            all_rows.append((ts, float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), y, parts[7]))
            b = int(ts // 30) * 30
            rows_by_bin[b] = rows_by_bin.get(b, 0) + (2 if y == 1 else 1)
    if not all_rows:
        return None, []
    best_st, best_sc = 900.0, -1
    for st in range(900, 1561, 60):
        sc = sum(v for b, v in rows_by_bin.items() if st <= b < st + dur_s)
        if sc > best_sc:
            best_sc, best_st = sc, float(st)
    return best_st, [r for r in all_rows if best_st + 0.2 <= r[0] <= best_st + dur_s - 0.2]

def downsample_to_5hz(win_rows):
    by_ent = {}
    for r in win_rows:
        by_ent.setdefault(r[6], []).append(r)
    kept = []
    for lst in by_ent.values():
        lst.sort(key=lambda x: x[0])
        last_t = -1e9
        for r in lst:
            if r[0] - last_t >= 0.18:
                kept.append(r); last_t = r[0]
    return kept

def process_film(vid, csv_path, dur_s=240.0):
    assert vid not in DEV_FILMS and vid not in TEST_FILMS, f"FORBIDDEN {vid}!"
    out_npz = OUT_DIR / f"{vid}.npz"
    if out_npz.exists():
        d = np.load(out_npz)
        return vid, len(d["y"]), int(d["y"].sum()), "cached"

    fname = FNAME_MAP.get(vid)
    if not fname:
        return vid, 0, 0, "no_fname"
    st_s, win_rows = pick_best_window(csv_path, dur_s=dur_s)
    if not win_rows:
        return vid, 0, 0, "empty"
    rows = downsample_to_5hz(win_rows)
    if len(rows) < 200:
        return vid, 0, 0, "too_few"

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"ava_{vid}_") as td:
        mp4, wav = Path(td) / "clip.mp4", Path(td) / "clip.wav"
        cmd = [
            "ffmpeg", "-loglevel", "error", "-y",
            "-ss", f"{st_s:.2f}", "-t", f"{dur_s:.2f}",
            "-i", URL + fname,
            "-vf", "scale=640:-2", "-r", "25",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-an", str(mp4),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav),
        ]
        ok = False
        for _ in range(2):
            if subprocess.run(cmd, timeout=240).returncode == 0 and mp4.exists() and wav.exists() and mp4.stat().st_size > 100000:
                ok = True; break
        if not ok:
            return vid, 0, 0, "dl_fail"

        with wave.open(str(wav), "rb") as w:
            wav_sig = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        vad_probs = run_silero_vad(wav_sig)
        cap = cv2.VideoCapture(str(mp4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if W <= 0 or H <= 0 or len(vad_probs) < 50:
            cap.release(); return vid, 0, 0, "bad_media"

        rows.sort(key=lambda x: x[0])
        need_fidx = {max(0, int(round(((r[0] - st_s) + off) * fps))) for r in rows for off in OFFSETS_S}
        max_f = max(need_fidx)
        cache_f, fi = {}, 0
        while fi <= max_f:
            ret, bgr = cap.read()
            if not ret: break
            if fi in need_fidx:
                cache_f[fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            fi += 1
        cap.release()
        if not cache_f:
            return vid, 0, 0, "no_frames"
        max_avail = max(cache_f.keys())

        N = len(rows)
        frames = np.zeros((N, 5, OUT_SZ, OUT_SZ), dtype=np.uint8)
        aud = np.zeros((N, AUD_LEN), dtype=np.float32)
        vad_seq = np.zeros((N, 16), dtype=np.float16)
        ys = np.zeros(N, dtype=np.int8)
        ts_arr = np.zeros(N, dtype=np.float32)
        px_arr = np.zeros(N, dtype=np.float32)
        ent_map, ent_ids = {}, np.zeros(N, dtype=np.int32)

        for i, (ts, nx1, ny1, nx2, ny2, y, ent) in enumerate(rows):
            tl = ts - st_s
            x1, y1, x2, y2 = nx1 * W, ny1 * H, nx2 * W, ny2 * H
            for k, off in enumerate(OFFSETS_S):
                idx_f = min(max_avail, max(0, int(round((tl + off) * fps))))
                while idx_f not in cache_f and idx_f > 0:
                    idx_f -= 1
                if idx_f in cache_f:
                    frames[i, k] = crop_face(cache_f[idx_f], x1, y1, x2, y2, out_sz=OUT_SZ)
            end_s = max(0, min(len(wav_sig), int(round(tl * 16000))))
            st_a = end_s - AUD_LEN
            if st_a >= 0: aud[i] = wav_sig[st_a:end_s]
            else: aud[i, -st_a:] = wav_sig[:end_s]
            # Strictly causal 16 steps of Silero VAD ending at tl (~0.51s)
            v_idx = max(0, min(len(vad_probs) - 1, int(tl / 0.032) - 1))
            vs = vad_probs[max(0, v_idx - 15):v_idx + 1]
            vad_seq[i, 16 - len(vs):] = vs.astype(np.float16)
            ys[i] = y; ts_arr[i] = tl; px_arr[i] = max(1.0, x2 - x1)
            if ent not in ent_map: ent_map[ent] = len(ent_map)
            ent_ids[i] = ent_map[ent]

        mels = np.concatenate([compute_logmel_batch(aud[i:i+2000]) for i in range(0, N, 2000)], axis=0)
        tmp_p = out_npz.with_suffix(".tmp.npz")
        np.savez(tmp_p, frames=frames, mel=mels, vad=vad_seq, y=ys, ts=ts_arr, px=px_arr, ent=ent_ids)
        os.replace(tmp_p, out_npz)
    return vid, N, int(ys.sum()), f"ok {time.time()-t0:.1f}s"

def main():
    clean = json.load(open("work/ava_meta/clean_train_films.json"))
    print(f"Expanding AVA pool to {len(clean)} CLEAN films (+Silero VAD, 4 workers, 0 dev/test overlap)...", flush=True)
    tot_n = tot_p = done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(process_film, vid, csv_p): vid for vid, csv_p, _, _ in clean}
        for fut in as_completed(futs):
            vid = futs[fut]
            try: v, n, p, st = fut.result()
            except Exception as e: v, n, p, st = vid, 0, 0, f"err:{e}"
            done += 1; tot_n += n; tot_p += p
            if st != "cached" or done % 15 == 0:
                print(f"  [{done:2d}/{len(clean)}] {v}: rows={n:5d} pos={p:4d} ({st}) | total={tot_n} pos={tot_p} [{time.time()-t0:.0f}s]", flush=True)
    print(f"DONE FULL AVA POOL: {tot_n} rows ({tot_p} pos, {tot_p/max(1,tot_n):.3f}) in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
