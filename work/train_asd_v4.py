import csv, json, math, sys, time, wave, subprocess
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score

# ---- 0. Ensure DEV has strictly causal Silero VAD seq (N, 16) ----
def ensure_dev_vad():
    out_p = Path("work/asd_cache_dev/vad_seq.npy")
    if out_p.exists():
        return np.load(out_p)
    print("Computing strictly causal Silero VAD for DEV...", flush=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession("work/models_asd_vad/silero_vad.onnx", sess_options=so, providers=["CPUExecutionProvider"])
    meta = json.load(open("work/asd_cache_dev/meta.json"))
    clips = sorted({m[1] for m in meta})
    vad_by = {}
    for cid in clips:
        wp = Path(f"chatty-cv-test/data/asd/dev/input/clips/{cid}.wav")
        with wave.open(str(wp), "rb") as w:
            sig = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array(16000, dtype=np.int64)
        ctx = np.zeros((1, 64), dtype=np.float32)
        pr = []
        for s in range(0, len(sig) - 512 + 1, 512):
            ch = sig[s:s+512][None, :]
            o, state = sess.run(None, {"input": np.concatenate([ctx, ch], axis=1), "state": state, "sr": sr})
            pr.append(float(o[0, 0])); ctx = ch[:, -64:]
        vad_by[cid] = np.array(pr, dtype=np.float32)
    arr = np.zeros((len(meta), 16), dtype=np.float16)
    for row_idx, cid, fid, t_s, px in meta:
        vp = vad_by[cid]
        vi = max(0, min(len(vp) - 1, int(t_s / 0.032) - 1))
        vs = vp[max(0, vi - 15):vi + 1]
        arr[row_idx, 16 - len(vs):] = vs.astype(np.float16)
    np.save(out_p, arr)
    return arr

# ---- 1. 4-channel strictly causal mel ----
def mel_4ch(mel: torch.Tensor) -> torch.Tensor:
    f_c = mel - mel.mean(dim=-1, keepdim=True)
    w_c = mel - mel.mean(dim=(-2, -1), keepdim=True)
    d_t = F.pad(mel[..., 2:] - mel[..., :-2], (2, 0)) * 2.0
    return torch.cat([mel, f_c, w_c, d_t], dim=-3)

# ---- 2. High-res stride-1 MobileNetV3-Small + dedicated MOUTH-MOTION branch ----
class VisualEncV4(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        m = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=0, global_pool="avg")
        oc = m.conv_stem
        # stride=(1,1) keeps 4x more spatial resolution for tiny mouths/lips!
        nc = nn.Conv2d(9, oc.out_channels, kernel_size=oc.kernel_size, stride=(1, 1), padding=oc.padding, bias=False)
        with torch.no_grad():
            rw = oc.weight.mean(dim=1, keepdim=True)
            nc.weight[:, :5] = rw.repeat(1, 5, 1, 1) / 5.0
            nc.weight[:, 5:] = rw.repeat(1, 4, 1, 1) * 0.25
        m.conv_stem = nc
        self.backbone = m
        with torch.no_grad():
            fd = m(torch.zeros(1, 9, 64, 64)).shape[1]

        # Dedicated lower-face / mouth-motion CNN (preserves lip opening/closing velocity!)
        self.mouth = nn.Sequential(
            nn.Conv2d(9, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),   # 18x20
            nn.Conv2d(64, 96, 3, 2, 1, bias=False), nn.BatchNorm2d(96), nn.SiLU(inplace=True),   # 9x10
            nn.Conv2d(96, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True), # 5x5
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Linear(fd + 128, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        # x: (N, 5, 64, 64) in [0,1]
        d = x[:, 1:] - x[:, :-1]
        inp = torch.cat([(x - 0.5) * 2.0, d * 4.0], dim=1)  # (N, 9, 64, 64)
        fb = self.backbone(inp)
        fm = self.mouth(inp[:, :, 28:64, 12:52]).flatten(1)
        return self.proj(torch.cat([fb, fm], dim=-1))

class ConvBNAct(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, k, s, p, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True))
    def forward(self, x): return self.net(x)

class AudioEncV4(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.c1 = ConvBNAct(4, 32, 3, (2, 1), 1)
        self.c2 = ConvBNAct(32, 64, 3, (2, 2), 1)
        self.c3 = ConvBNAct(64, 112, 3, (2, 2), 1)
        self.c4 = ConvBNAct(112, 160, 3, (2, 2), 1)
        self.c5 = ConvBNAct(160, 224, (3, 3), (1, 1), (0, 1))
        self.proj = nn.Sequential(nn.Linear(224 * 4, out_dim), nn.LayerNorm(out_dim), nn.SiLU(inplace=True))
        self.aux = nn.Linear(out_dim, 1)

    def forward(self, x):
        h = self.c5(self.c4(self.c3(self.c2(self.c1(mel_4ch(x)))))).squeeze(2)  # (N, 224, 9)
        e = self.proj(torch.cat([h.mean(-1), h[:, :, -3:].mean(-1), h[:, :, -1], h.std(-1, unbiased=False)], dim=-1))
        return e, self.aux(e).squeeze(-1)

class CausalSyncASDV4(nn.Module):
    def __init__(self, use_audio=True, emb=256, hidden=256):
        super().__init__()
        self.use_audio = use_audio
        self.venc = VisualEncV4(emb)
        if use_audio:
            self.aenc = AudioEncV4(emb)
            in_d = emb * 4 + 2
        else:
            in_d = emb + 1
        self.fuse = nn.Sequential(nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.SiLU(inplace=True), nn.Dropout(0.25))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(0.2), nn.Linear(hidden, 1))
        self.sync_head = nn.Sequential(nn.Linear(in_d, 128), nn.SiLU(inplace=True), nn.Linear(128, 1))
        self.v_aux = nn.Linear(emb, 1)

    def fuse_feats(self, v, a, log_px):
        cos = F.cosine_similarity(v, a, dim=-1, eps=1e-6).unsqueeze(-1)
        return torch.cat([v, a, v * a, (v - a).abs(), cos, log_px], dim=-1)

    def forward(self, frames, mel, log_px, h=None, do_swap=False, ys=None, mk=None):
        B, T = frames.shape[:2]
        v = self.venc(frames.reshape(B * T, 5, 64, 64)).reshape(B, T, -1)
        v_aux = self.v_aux(v).squeeze(-1)
        sync_loss = None
        if self.use_audio:
            a, a_aux = self.aenc(mel.reshape(B * T, 1, 40, 65))
            a = a.reshape(B, T, -1)
            a_aux = a_aux.reshape(B, T)
            feat = self.fuse_feats(v, a, log_px)
            if do_swap and ys is not None and B >= 4:
                perm = torch.roll(torch.arange(B, device=v.device), shifts=int(torch.randint(1, B, (1,)).item()))
                feat_neg = self.fuse_feats(v, a[perm].detach(), log_px)
                lg_p = self.sync_head(feat).squeeze(-1)
                lg_n = self.sync_head(feat_neg).squeeze(-1)
                sync_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(lg_p[mk], ys[mk]) +
                    F.binary_cross_entropy_with_logits(lg_n[mk], torch.zeros_like(ys[mk]))
                )
        else:
            a_aux = None
            feat = torch.cat([v, log_px], dim=-1)
        z = self.fuse(feat)
        out, h2 = self.gru(z, h)
        return self.head(out + 0.45 * z).squeeze(-1), v_aux, a_aux, sync_loss, h2

def load_ava_pool(pool_dir: Path):
    segs, arrays, has_vad_flags = [], [], []
    tot_rows = 0
    for p in sorted(pool_dir.glob("*.npz")):
        d = np.load(p)
        fr, ml, y, ts, px, ent = d["frames"], d["mel"], d["y"], d["ts"], d["px"], d["ent"]
        vad = d["vad"] if "vad" in d.files else None
        fi = len(arrays)
        arrays.append((fr, ml, y, vad, ts, px))
        has_vad_flags.append(vad is not None)
        tot_rows += len(y)
        by_e = {}
        for i in range(len(y)):
            by_e.setdefault(int(ent[i]), []).append((float(ts[i]), i, float(px[i])))
        for e, lst in by_e.items():
            lst.sort()
            cur = [lst[0]]
            for it in lst[1:]:
                if it[0] - cur[-1][0] > 0.35:
                    segs.append((fi, cur)); cur = [it]
                else:
                    cur.append(it)
            segs.append((fi, cur))
    return arrays, segs, has_vad_flags, tot_rows

def load_dev_cache(dev_dir: Path):
    fr = np.load(dev_dir / "frames.npy")
    ml = np.load(dev_dir / "logmel.npy")
    y = np.load(dev_dir / "labels.npy")
    vad = ensure_dev_vad()
    meta = json.load(open(dev_dir / "meta.json"))
    by_tf = {}
    for row_idx, cid, fid, t_s, px in meta:
        by_tf.setdefault((cid, fid), []).append((t_s, row_idx, px))
    segs = []
    for k, lst in by_tf.items():
        lst.sort()
        cur = [lst[0]]
        for it in lst[1:]:
            if it[0] - cur[-1][0] > 0.35:
                segs.append((0, cur)); cur = [it]
            else:
                cur.append(it)
        segs.append((0, cur))
    return [(fr, ml, y, vad, None, None)], segs, meta, y, vad

class PoolDS(Dataset):
    def __init__(self, arrays, segs, max_len=24, train=True):
        self.arrays = arrays
        self.train = train
        self.items = []
        for fi, lst in segs:
            if train and len(lst) > max_len:
                for st in range(0, len(lst), max_len // 2):
                    sub = lst[st:st + max_len]
                    if len(sub) >= 2:
                        self.items.append((fi, sub))
            else:
                self.items.append((fi, lst))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        fi, lst = self.items[i]
        fr_a, ml_a, y_a = self.arrays[fi][:3]
        idxs = [x[1] for x in lst]
        pxs = np.array([math.log1p(x[2]) / 6.0 for x in lst], dtype=np.float32)[:, None]
        fr = fr_a[idxs].astype(np.float32) / 255.0
        ml = ml_a[idxs].astype(np.float32)
        ys = y_a[idxs].astype(np.float32)
        if self.train:
            if np.random.rand() < 0.5:
                fr = fr[..., ::-1].copy()
            fr = np.clip(fr * np.random.uniform(0.65, 1.40) + np.random.uniform(-0.16, 0.16), 0.0, 1.0)
            if np.random.rand() < 0.50:
                sz = int(np.random.choice([14, 18, 22, 28, 36, 44]))
                L = fr.shape[0]
                flat = fr.reshape(L * 5, 64, 64)
                out_f = np.empty_like(flat)
                for k in range(L * 5):
                    out_f[k] = cv2.resize(cv2.resize(flat[k], (sz, sz), interpolation=cv2.INTER_AREA), (64, 64), interpolation=cv2.INTER_LINEAR)
                fr = out_f.reshape(L, 5, 64, 64)
            if np.random.rand() < 0.55:
                fr = np.roll(fr, (np.random.randint(-5, 6), np.random.randint(-5, 6)), axis=(-2, -1))
            if np.random.rand() < 0.55:
                fr = np.clip(fr + np.random.normal(0, np.random.uniform(0.01, 0.055), fr.shape).astype(np.float32), 0.0, 1.0)
            ml = ml * np.random.uniform(0.80, 1.25) + np.random.uniform(-0.85, 0.85)
            if np.random.rand() < 0.55:
                ml = ml + np.random.normal(0, np.random.uniform(0.03, 0.25), ml.shape).astype(np.float32)
            if np.random.rand() < 0.45:
                f0 = np.random.randint(0, 33); fw = np.random.randint(2, 8); ml[:, f0:f0 + fw, :] = 0.0
            if np.random.rand() < 0.30:
                t0 = np.random.randint(0, 56); tw = np.random.randint(3, 9); ml[:, :, t0:t0 + tw] = 0.0
        return fr, ml[:, None, :, :], pxs, ys, np.array(idxs, dtype=np.int64)

def collate_pad(batch):
    B = len(batch); T = max(b[0].shape[0] for b in batch)
    fr = torch.zeros(B, T, 5, 64, 64); ml = torch.zeros(B, T, 1, 40, 65)
    px = torch.zeros(B, T, 1); ys = torch.zeros(B, T); mk = torch.zeros(B, T, dtype=torch.bool); idxs = []
    for i, (f, m, p, y, ix) in enumerate(batch):
        L = f.shape[0]
        fr[i, :L] = torch.from_numpy(f); ml[i, :L] = torch.from_numpy(m)
        px[i, :L] = torch.from_numpy(p); ys[i, :L] = torch.from_numpy(y)
        mk[i, :L] = True; idxs.append(ix)
    return fr, ml, px, ys, mk, idxs

def predict_segs(model, arrays, segs, device, n_rows_per_fi=None):
    model.eval()
    ds = PoolDS(arrays, segs, max_len=999, train=False)
    # Group by fi so we can handle multi-film pool cleanly
    out = [np.zeros(len(a[2]), dtype=np.float32) for a in arrays]
    with torch.no_grad():
        for i in range(0, len(ds), 16):
            items = [ds.items[j] for j in range(i, min(len(ds), i + 16))]
            batch = [ds[j] for j in range(i, min(len(ds), i + 16))]
            fr, ml, px, ys, mk, idxs = collate_pad(batch)
            lg, _, _, _, _ = model(fr.to(device), ml.to(device), px.to(device))
            pr = torch.sigmoid(lg).cpu().numpy()
            for bi, (fi, _) in enumerate(items):
                ix = idxs[bi]
                out[fi][ix] = pr[bi, :len(ix)]
    return out

def train_one(use_audio, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, out_dir, epochs=12):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ds = PoolDS(tr_arrays, tr_segs, max_len=24, train=True)
    tr_dl = DataLoader(tr_ds, batch_size=40, shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True, drop_last=True)
    tag = "av" if use_audio else "v"
    print(f"\n=== Training v4 [{tag}] on {len(tr_ds)} train seqs from {len(tr_arrays)} films ({epochs} ep) ===", flush=True)

    model = CausalSyncASDV4(use_audio=use_audio).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.2e-3, epochs=epochs, steps_per_epoch=len(tr_dl), pct_start=0.12)
    scaler = torch.amp.GradScaler("cuda")
    best_ap, best_probs = -1.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tot_l, nb = 0.0, 0
        for fr, ml, px, ys, mk, _ in tr_dl:
            fr, ml, px, ys, mk = fr.to(device, non_blocking=True), ml.to(device, non_blocking=True), px.to(device, non_blocking=True), ys.to(device, non_blocking=True), mk.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lg, va, aa, sl, _ = model(fr, ml, px, do_swap=use_audio, ys=ys, mk=mk)
                loss = F.binary_cross_entropy_with_logits(lg[mk], ys[mk]) + 0.28 * F.binary_cross_entropy_with_logits(va[mk], ys[mk])
                if aa is not None:
                    loss = loss + 0.18 * F.binary_cross_entropy_with_logits(aa[mk], ys[mk])
                if sl is not None:
                    loss = loss + 0.35 * sl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            old_sc = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_sc:
                sched.step()
            tot_l += float(loss.item()); nb += 1

        probs = predict_segs(model, dev_arrays, dev_segs, device)[0]
        ap = average_precision_score(dev_y, probs)
        auc = roc_auc_score(dev_y, probs)
        mk_t = ""
        if ap > best_ap:
            best_ap, best_probs = ap, probs
            torch.save(model.state_dict(), out_dir / "best.pt")
            mk_t = " *BEST*"
        print(f"  ep {ep:02d}/{epochs} loss={tot_l/max(1,nb):.4f} DEV_mAP={ap:.4f} DEV_AUC={auc:.4f} ({time.time()-t0:.0f}s){mk_t}", flush=True)

    np.save(out_dir / "dev_probs.npy", best_probs)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    return model, best_probs

# ---- 3. Strictly Causal Stage-2 Features (av + v + Silero VAD + multi-face competition!) ----
def build_stage2_features(p_av, p_v, vad_seq, ts_arr, px_arr, group_keys, use_audio=True):
    # group_keys: list of (clip_or_film, face_id) per row
    N = len(p_av)
    def logit(x):
        x = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(x / (1 - x))
    l_av = logit(p_av)
    l_v  = logit(p_v)
    log_px = np.log1p(px_arr) / 6.0

    # Strictly causal VAD features from last 16 steps (0.51s ending at t_s)
    vf = vad_seq.astype(np.float32)
    vad_now = vf[:, -1]
    vad_015 = vf[:, -5:].mean(axis=1)
    vad_050 = vf.mean(axis=1)
    vad_max = vf[:, -8:].max(axis=1)
    vad_std = vf.std(axis=1)
    vad_dlt = vf[:, -4:].mean(axis=1) - vf[:, :8].mean(axis=1)

    # Strictly causal per-track EMA (no future frames! reset on gap > 0.35s)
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

    # Strictly causal same-timestamp multi-face competition!
    by_ct = {}
    for i in range(N):
        by_ct.setdefault((group_keys[i][0], round(float(ts_arr[i]), 1)), []).append(i)
    n_faces = np.ones(N, dtype=np.float32)
    gap_av = np.zeros(N, dtype=np.float32)
    gap_v  = np.zeros(N, dtype=np.float32)
    rel_px = np.zeros(N, dtype=np.float32)
    is_top = np.ones(N, dtype=np.float32)
    for k, idxs in by_ct.items():
        n = len(idxs)
        if n <= 1: continue
        mx_px = float(np.max(px_arr[idxs]))
        for ri in idxs:
            others_av = [p_av[j] for j in idxs if j != ri]
            others_v  = [p_v[j]  for j in idxs if j != ri]
            n_faces[ri] = min(5.0, float(n))
            gap_av[ri] = float(p_av[ri]) - max(others_av)
            gap_v[ri]  = float(p_v[ri])  - max(others_v)
            rel_px[ri] = float(px_arr[ri]) / max(1.0, mx_px)
            is_top[ri] = 1.0 if p_use[ri] >= max(p_use[j] for j in idxs) else 0.0

    if use_audio:
        return np.stack([
            l_av, l_v, p_av, p_v, ema_f, ema_s, v_ema, prev_d,
            vad_now, vad_015, vad_050, vad_max, vad_std, vad_dlt,
            p_v * vad_015, p_v * vad_now, p_av * vad_015,
            log_px, np.log1p(n_faces), gap_av, gap_v, rel_px, is_top,
        ], axis=1).astype(np.float32)
    else:
        return np.stack([
            l_v, p_v, ema_f, ema_s, prev_d,
            log_px, np.log1p(n_faces), gap_v, rel_px, is_top,
        ], axis=1).astype(np.float32)

def write_and_score(meta, probs, thr, use_audio, out_csv, tag):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for row_idx, cid, fid, t_s, px in meta:
            sc = float(probs[row_idx])
            w.writerow([cid, f"{t_s:.2f}", fid, int(sc >= thr), f"{sc:.5f}"])
    print(f"\n=== OFFICIAL DEV [{tag}] thr={thr:.2f} ===")
    cmd = [sys.executable, "chatty-cv-test/tools/metrics.py", "asd",
           "chatty-cv-test/data/asd/dev/faces.csv", str(out_csv)]
    if not use_audio:
        cmd.append("--video-only")
    subprocess.run(cmd, check=False)

def main():
    tr_arrays, tr_segs, has_vad, tot_rows = load_ava_pool(Path("work/ava_pool"))
    dev_arrays, dev_segs, dev_meta, dev_y, dev_vad = load_dev_cache(Path("work/asd_cache_dev"))
    print(f"Train pool: {len(tr_arrays)} films ({sum(has_vad)} with Silero VAD), {tot_rows} rows, {len(tr_segs)} tracks")
    print(f"Unseen DEV: {len(dev_y)} rows, {len(dev_segs)} tracks")

    m_av, d_av = train_one(True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, Path("work/models_asd_v4/av"), epochs=12)
    m_v,  d_v  = train_one(False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, Path("work/models_asd_v4/v"),  epochs=12)

    # Also build Stage-2 causal VAD+competition LogisticRegression stacker trained ONLY on the 60 pool films with VAD!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    print("\nRunning v4 inference on VAD-equipped pool films for Stage-2 causal stacker...", flush=True)
    # Build dev stage-2 features
    dev_ts = np.array([m[3] for m in dev_meta], dtype=np.float32)
    dev_px = np.array([m[4] for m in dev_meta], dtype=np.float32)
    dev_gk = [(m[1], m[2]) for m in dev_meta]
    X_dev_av = build_stage2_features(d_av, d_v, dev_vad, dev_ts, dev_px, dev_gk, use_audio=True)
    X_dev_v  = build_stage2_features(d_av, d_v, dev_vad, dev_ts, dev_px, dev_gk, use_audio=False)

    # Build pool stage-2 features (subset with VAD)
    vad_fis = [i for i, hv in enumerate(has_vad) if hv]
    sub_segs = [s for s in tr_segs if has_vad[s[0]]]
    pr_av_pool = predict_segs(m_av, tr_arrays, sub_segs, device)
    pr_v_pool  = predict_segs(m_v,  tr_arrays, sub_segs, device)

    Xs_av, Xs_v, ys_p = [], [], []
    # Need entity ids per fi
    pool_files = sorted(Path("work/ava_pool").glob("*.npz"))
    for fi in vad_fis:
        z = np.load(pool_files[fi])
        _, _, y_f, vad_f, ts_f, px_f = tr_arrays[fi]
        gk_f = [(fi, int(e)) for e in z["ent"]]
        Xs_av.append(build_stage2_features(pr_av_pool[fi], pr_v_pool[fi], vad_f, ts_f, px_f, gk_f, use_audio=True))
        Xs_v.append(build_stage2_features(pr_av_pool[fi], pr_v_pool[fi], vad_f, ts_f, px_f, gk_f, use_audio=False))
        ys_p.append(y_f)
    X_tr_av = np.concatenate(Xs_av, axis=0)
    X_tr_v  = np.concatenate(Xs_v, axis=0)
    y_tr_p  = np.concatenate(ys_p, axis=0)
    print(f"Stage-2 train rows: {len(y_tr_p)} (from {len(vad_fis)} films, 0 dev/test!)")

    # Fit simple regularized causal stackers (immune to overfitting!)
    st_av = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
    st_av.fit(X_tr_av, y_tr_p)
    p_dev_av_st = st_av.predict_proba(X_dev_av)[:, 1]
    np.save("work/models_asd_v4/dev_av_stage2.npy", p_dev_av_st)

    st_v = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
    st_v.fit(X_tr_v, y_tr_p)
    p_dev_v_st = st_v.predict_proba(X_dev_v)[:, 1]
    np.save("work/models_asd_v4/dev_v_stage2.npy", p_dev_v_st)

    # Save weights for pure-numpy ONNX/inference deployment!
    for nm, pipe in [("av", st_av), ("v", st_v)]:
        sc, lr = pipe.steps[0][1], pipe.steps[1][1]
        json.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                   "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
                  open(f"work/models_asd_v4/stacker_{nm}.json", "w"))

    # Print raw vs stage-2 metrics on UNSEEN DEV
    for tag, pr, is_av in [
        ("v4_av_raw", d_av, True),
        ("v4_av_stage2_vad", p_dev_av_st, True),
        ("v4_v_raw", d_v, False),
        ("v4_v_stage2", p_dev_v_st, False),
    ]:
        ap = average_precision_score(dev_y, pr)
        auc = roc_auc_score(dev_y, pr)
        best_thr, best_bal = 0.5, -1.0
        for th in np.linspace(0.15, 0.70, 23):
            ba = balanced_accuracy_score(dev_y, (pr >= th).astype(int))
            if ba > best_bal:
                best_bal, best_thr = ba, float(th)
        print(f"SUMMARY {tag:20s}: mAP={ap:.4f} AUC={auc:.4f} bal={best_bal:.4f} @ thr={best_thr:.2f}")
        write_and_score(dev_meta, pr, best_thr, is_av, Path(f"work/models_asd_v4/dev_{tag}.csv"), tag)

if __name__ == "__main__":
    main()
