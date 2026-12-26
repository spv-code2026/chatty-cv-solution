import csv, json, sys, time, wave
from pathlib import Path
import cv2
import numpy as np

def read_wav_mono(p: Path):
    with wave.open(str(p), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 16000
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

def crop_face(gray, x1, y1, x2, y2, out_sz=64, pad_top=0.10, pad_bot=0.22, pad_side=0.18):
    H, W = gray.shape
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx1 = int(round(x1 - bw * pad_side))
    cx2 = int(round(x2 + bw * pad_side))
    cy1 = int(round(y1 - bh * pad_top))
    cy2 = int(round(y2 + bh * pad_bot))
    cw, ch = max(2, cx2 - cx1), max(2, cy2 - cy1)
    # Zero-pad out-of-bounds
    px1, py1 = max(0, cx1), max(0, cy1)
    px2, py2 = min(W, cx2), min(H, cy2)
    patch = np.zeros((ch, cw), dtype=np.uint8)
    if px2 > px1 and py2 > py1:
        patch[py1 - cy1:py2 - cy1, px1 - cx1:px2 - cx1] = gray[py1:py2, px1:px2]
    return cv2.resize(patch, (out_sz, out_sz), interpolation=cv2.INTER_AREA if max(cw, ch) > out_sz else cv2.INTER_LINEAR)

def build_split(split_dir: Path, out_dir: Path, has_labels=True, out_sz=64, offsets_s=(-0.16, -0.12, -0.08, -0.04, 0.0)):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = split_dir / ("faces.csv" if has_labels else "input/faces.csv")
    rows = list(csv.DictReader(open(csv_p)))
    by_clip = {}
    for idx, r in enumerate(rows):
        by_clip.setdefault(r["clip_id"], []).append((idx, r))

    N = len(rows)
    frames_arr = np.zeros((N, len(offsets_s), out_sz, out_sz), dtype=np.uint8)
    # Strictly causal 0.64s audio window (10240 samples @ 16kHz) ending at t_s
    AUD_LEN = 10240
    # Store raw float16? Too big only if huge; for 13.8k rows: 13878*10240*2 = 284 MB (super compact!)
    # Better: store per-clip wav float32 in npz/npy or just store row-indexed audio window as float16
    aud_arr = np.zeros((N, AUD_LEN), dtype=np.float16)
    y_arr = np.full(N, -1, dtype=np.int8)
    meta = []

    t0 = time.time()
    for ci, (cid, items) in enumerate(sorted(by_clip.items()), 1):
        mp4 = split_dir / "input/clips" / f"{cid}.mp4"
        wav = split_dir / "input/clips" / f"{cid}.wav"
        wav_sig = read_wav_mono(wav) if wav.exists() else None

        # Sort items by time so sequential decode is strictly forward & fast
        items.sort(key=lambda x: (float(x[1]["t_s"]), x[0]))
        needed_ts = sorted({max(0.0, float(r["t_s"]) + off) for _, r in items for off in offsets_s})

        cap = cv2.VideoCapture(str(mp4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Read clip into gray frames sequentially (~480x640 -> only ~220 MB max for 1 clip!)
        need_fidx = {min(10000, int(round(t * fps))) for t in needed_ts}
        max_f = max(need_fidx)
        cache_f = {}
        fidx = 0
        last_g = None
        while fidx <= max_f:
            ok, bgr = cap.read()
            if not ok:
                break
            if fidx in need_fidx:
                cache_f[fidx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            last_g = None
            fidx += 1
        cap.release()
        max_avail = max(cache_f.keys()) if cache_f else 0

        for idx, r in items:
            t_s = float(r["t_s"])
            x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
            for k, off in enumerate(offsets_s):
                ft = max(0.0, t_s + off)
                fi = min(max_avail, int(round(ft * fps)))
                # Strictly causal fallback: nearest cached frame <= fi
                while fi not in cache_f and fi > 0:
                    fi -= 1
                if fi in cache_f:
                    frames_arr[idx, k] = crop_face(cache_f[fi], x1, y1, x2, y2, out_sz=out_sz)
            if wav_sig is not None:
                end_s = int(round(t_s * 16000))
                end_s = max(0, min(len(wav_sig), end_s))
                st_s = end_s - AUD_LEN
                if st_s >= 0:
                    aud_arr[idx] = wav_sig[st_s:end_s].astype(np.float16)
                else:
                    aud_arr[idx, -st_s:] = wav_sig[:end_s].astype(np.float16)
            if has_labels:
                y_arr[idx] = int(r["speaking"])
            meta.append((idx, cid, r["face_id"], t_s, float(r["face_px"])))
        if ci % 25 == 0 or ci == len(by_clip):
            print(f"  [{split_dir.name}] {ci}/{len(by_clip)} clips cached ({time.time()-t0:.1f}s)", flush=True)

    meta.sort(key=lambda x: x[0])
    np.save(out_dir / "frames.npy", frames_arr)
    np.save(out_dir / "audio.npy", aud_arr)
    np.save(out_dir / "labels.npy", y_arr)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f)
    print(f"DONE {out_dir}: frames={frames_arr.shape} audio={aud_arr.shape} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    build_split(Path("chatty-cv-test/data/asd/dev"), Path("work/asd_cache_dev"), has_labels=True)
