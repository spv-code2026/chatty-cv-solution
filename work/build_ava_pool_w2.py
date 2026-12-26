import json, os, subprocess, sys, tempfile, time, wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, "work")
from build_ava_pool_v2 import (
    URL, AUD_LEN, OFFSETS_S, OUT_SZ, DEV_FILMS, TEST_FILMS, FNAME_MAP,
    run_silero_vad, crop_face, pick_best_window, downsample_to_5hz
)
from train_asd_v1 import compute_logmel_batch

OUT_DIR = Path("work/ava_pool_w2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def pick_second_window(csv_path: str, dur_s: float = 240.0):
    best_st1, _ = pick_best_window(csv_path, dur_s=dur_s)
    if best_st1 is None:
        return None, []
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
    best_st2, best_sc2 = None, -1
    for st in range(900, 1561, 30):
        # Strictly non-overlapping with window 1!
        if not (st + dur_s <= best_st1 or st >= best_st1 + dur_s):
            continue
        sc = sum(v for b, v in rows_by_bin.items() if st <= b < st + dur_s)
        if sc > best_sc2:
            best_sc2, best_st2 = sc, float(st)
    if best_st2 is None:
        return None, []
    return best_st2, [r for r in all_rows if best_st2 + 0.2 <= r[0] <= best_st2 + dur_s - 0.2]

def process_film_w2(vid, csv_path, dur_s=240.0):
    assert vid not in DEV_FILMS and vid not in TEST_FILMS, f"FORBIDDEN {vid}!"
    out_npz = OUT_DIR / f"{vid}_w2.npz"
    if out_npz.exists():
        d = np.load(out_npz)
        return vid, len(d["y"]), int(d["y"].sum()), "cached"
    fname = FNAME_MAP.get(vid)
    if not fname:
        return vid, 0, 0, "no_fname"
    st_s, win_rows = pick_second_window(csv_path, dur_s=dur_s)
    if not win_rows:
        return vid, 0, 0, "no_w2"
    rows = downsample_to_5hz(win_rows)
    if len(rows) < 200:
        return vid, 0, 0, "too_few"

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"ava2_{vid}_") as td:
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
            try:
                if subprocess.run(cmd, timeout=180).returncode == 0 and mp4.exists() and wav.exists() and mp4.stat().st_size > 100000:
                    ok = True; break
            except subprocess.TimeoutExpired:
                pass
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
    print(f"Building AVA WINDOW-2 pool for {len(clean)} CLEAN films (+Silero VAD, 6 workers, 0 dev/test overlap)...", flush=True)
    tot_n = tot_p = done = ok_n = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process_film_w2, vid, csv_p): vid for vid, csv_p, _, _ in clean}
        for fut in as_completed(futs):
            vid = futs[fut]
            try: v, n, p, st = fut.result()
            except Exception as e: v, n, p, st = vid, 0, 0, f"err:{e}"
            done += 1; tot_n += n; tot_p += p
            if n > 0: ok_n += 1
            if st not in ("no_fname", "no_w2", "cached") or done % 20 == 0:
                print(f"  [{done:2d}/{len(clean)}] {v}: rows={n:5d} pos={p:4d} ({st}) | ok={ok_n} total={tot_n} pos={tot_p} [{time.time()-t0:.0f}s]", flush=True)
    print(f"DONE W2 POOL: {ok_n} films, {tot_n} rows ({tot_p} pos, {tot_p/max(1,tot_n):.3f}) in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
