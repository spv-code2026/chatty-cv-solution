import csv, json, math, sys, time, subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score

# ---- 4-channel strictly causal mel transform (computed ONLY inside [t-0.64, t]!) ----
def mel_4ch(mel: torch.Tensor) -> torch.Tensor:
    # mel: (..., 1, 40, 65)
    f_c = mel - mel.mean(dim=-1, keepdim=True)               # per-freq modulation (gain invariant!)
    w_c = mel - mel.mean(dim=(-2, -1), keepdim=True)         # full-window zero-mean spectrogram
    d_t = F.pad(mel[..., 2:] - mel[..., :-2], (2, 0)) * 2.0  # causal temporal onset/syllable delta
    return torch.cat([mel, f_c, w_c, d_t], dim=-3)           # (..., 4, 40, 65)

class VisualEnc(nn.Module):
    def __init__(self, out_dim=224, backbone="mobilenetv3_small_100"):
        super().__init__()
        m = timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="avg")
        oc = m.conv_stem
        nc = nn.Conv2d(9, oc.out_channels, kernel_size=oc.kernel_size, stride=oc.stride, padding=oc.padding, bias=False)
        with torch.no_grad():
            rw = oc.weight.mean(dim=1, keepdim=True)
            nc.weight[:, :5] = rw.repeat(1, 5, 1, 1) / 5.0
            nc.weight[:, 5:] = rw.repeat(1, 4, 1, 1) * 0.20
        m.conv_stem = nc
        self.backbone = m
        with torch.no_grad():
            fd = m(torch.zeros(1, 9, 64, 64)).shape[1]
        self.proj = nn.Sequential(nn.Linear(fd, out_dim), nn.LayerNorm(out_dim), nn.SiLU(inplace=True))

    def forward(self, x):
        # x: (N, 5, 64, 64) in [0,1]
        d = x[:, 1:] - x[:, :-1]
        inp = torch.cat([(x - 0.5) * 2.0, d * 4.0], dim=1)
        return self.proj(self.backbone(inp))

class ConvBNAct(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, k, s, p, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True))
    def forward(self, x): return self.net(x)

class AudioEnc(nn.Module):
    def __init__(self, out_dim=224):
        super().__init__()
        self.c1 = ConvBNAct(4, 32, 3, (2, 1), 1)          # 20x65
        self.c2 = ConvBNAct(32, 64, 3, (2, 2), 1)         # 10x33
        self.c3 = ConvBNAct(64, 112, 3, (2, 2), 1)        # 5x17
        self.c4 = ConvBNAct(112, 160, 3, (2, 2), 1)       # 3x9
        self.c5 = ConvBNAct(160, 224, (3, 3), (1, 1), (0, 1)) # 1x9 (strictly ordered ending at t_s!)
        # Multi-scale temporal summary: [all_mean, last_3 (~0.2s), last_1 (now), std_over_time]
        self.proj = nn.Sequential(
            nn.Linear(224 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )
        self.aux = nn.Linear(out_dim, 1)

    def forward(self, x):
        # x: (N, 1, 40, 65) -> 4ch strictly causal
        x4 = mel_4ch(x)
        h = self.c5(self.c4(self.c3(self.c2(self.c1(x4))))).squeeze(2)  # (N, 224, 9)
        m_all = h.mean(dim=-1)
        m_rec = h[:, :, -3:].mean(dim=-1)
        m_now = h[:, :, -1]
        s_all = h.std(dim=-1, unbiased=False)
        e = self.proj(torch.cat([m_all, m_rec, m_now, s_all], dim=-1))
        return e, self.aux(e).squeeze(-1)

class CausalSyncASD(nn.Module):
    def __init__(self, use_audio=True, emb=224, hidden=256):
        super().__init__()
        self.use_audio = use_audio
        self.venc = VisualEnc(emb)
        if use_audio:
            self.aenc = AudioEnc(emb)
            # Cosine similarity + elementwise product + abs diff + concat + log_px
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
                # Audio-Swap hard negatives: shift batch index so speaker lip motion DOES NOT match audio!
                perm = torch.roll(torch.arange(B, device=v.device), shifts=int(torch.randint(1, B, (1,)).item()))
                a_sw = a[perm].detach()
                feat_pos = feat
                feat_neg = self.fuse_feats(v, a_sw, log_px)
                lg_p = self.sync_head(feat_pos).squeeze(-1)
                lg_n = self.sync_head(feat_neg).squeeze(-1)
                # Real matches label ys; swapped positive rows MUST be 0 (not synced!)
                sync_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(lg_p[mk], ys[mk]) +
                    F.binary_cross_entropy_with_logits(lg_n[mk], torch.zeros_like(ys[mk]))
                )
        else:
            a_aux = None
            feat = torch.cat([v, log_px], dim=-1)
        z = self.fuse(feat)
        out, h2 = self.gru(z, h)
        # Skip connection preserves sharp start/stop transitions!
        logits = self.head(out + 0.45 * z).squeeze(-1)
        return logits, v_aux, a_aux, sync_loss, h2

def load_ava_pool(pool_dir: Path):
    segs, arrays = [], []
    for p in sorted(pool_dir.glob("*.npz")):
        d = np.load(p)
        fr, ml, y, ts, px, ent = d["frames"], d["mel"], d["y"], d["ts"], d["px"], d["ent"]
        fi = len(arrays)
        arrays.append((fr, ml, y))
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
    return arrays, segs

def load_dev_cache(dev_dir: Path):
    fr = np.load(dev_dir / "frames.npy")
    ml = np.load(dev_dir / "logmel.npy")
    y = np.load(dev_dir / "labels.npy")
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
    return [(fr, ml, y)], segs, meta, y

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
        fr_a, ml_a, y_a = self.arrays[fi]
        idxs = [x[1] for x in lst]
        pxs = np.array([math.log1p(x[2]) / 6.0 for x in lst], dtype=np.float32)[:, None]
        fr = fr_a[idxs].astype(np.float32) / 255.0
        ml = ml_a[idxs].astype(np.float32)
        ys = y_a[idxs].astype(np.float32)
        if self.train:
            if np.random.rand() < 0.5:
                fr = fr[..., ::-1].copy()
            gain = np.random.uniform(0.65, 1.40)
            bias = np.random.uniform(-0.16, 0.16)
            fr = np.clip(fr * gain + bias, 0.0, 1.0)
            if np.random.rand() < 0.50:
                sz = int(np.random.choice([14, 18, 22, 28, 36, 44]))
                L = fr.shape[0]
                flat = fr.reshape(L * 5, 64, 64)
                out_f = np.empty_like(flat)
                for k in range(L * 5):
                    sm = cv2.resize(flat[k], (sz, sz), interpolation=cv2.INTER_AREA)
                    out_f[k] = cv2.resize(sm, (64, 64), interpolation=cv2.INTER_LINEAR)
                fr = out_f.reshape(L, 5, 64, 64)
            if np.random.rand() < 0.55:
                dx, dy = np.random.randint(-5, 6), np.random.randint(-5, 6)
                fr = np.roll(fr, (dy, dx), axis=(-2, -1))
            if np.random.rand() < 0.55:
                fr = np.clip(fr + np.random.normal(0, np.random.uniform(0.01, 0.055), fr.shape).astype(np.float32), 0.0, 1.0)
            # Wider audio gain + scale jitter (crucial for cross-film transfer!)
            ml = ml * np.random.uniform(0.80, 1.25) + np.random.uniform(-0.85, 0.85)
            if np.random.rand() < 0.55:
                ml = ml + np.random.normal(0, np.random.uniform(0.03, 0.25), ml.shape).astype(np.float32)
            if np.random.rand() < 0.45:
                f0 = np.random.randint(0, 33); fw = np.random.randint(2, 8)
                ml[:, f0:f0 + fw, :] = 0.0
            if np.random.rand() < 0.30:
                t0 = np.random.randint(0, 56); tw = np.random.randint(3, 9)
                ml[:, :, t0:t0 + tw] = 0.0
        return fr, ml[:, None, :, :], pxs, ys, np.array(idxs, dtype=np.int64)

def collate_pad(batch):
    B = len(batch)
    T = max(b[0].shape[0] for b in batch)
    fr = torch.zeros(B, T, 5, 64, 64)
    ml = torch.zeros(B, T, 1, 40, 65)
    px = torch.zeros(B, T, 1)
    ys = torch.zeros(B, T)
    mk = torch.zeros(B, T, dtype=torch.bool)
    idxs = []
    for i, (f, m, p, y, ix) in enumerate(batch):
        L = f.shape[0]
        fr[i, :L] = torch.from_numpy(f)
        ml[i, :L] = torch.from_numpy(m)
        px[i, :L] = torch.from_numpy(p)
        ys[i, :L] = torch.from_numpy(y)
        mk[i, :L] = True
        idxs.append(ix)
    return fr, ml, px, ys, mk, idxs

def causal_multiface_rerank(meta, probs, alpha=0.35, beta=0.15):
    # 100% strictly causal: ONLY compares faces visible at the EXACT same (clip_id, t_s)!
    # Suppresses bystanders when another face at the same timestamp has clearly higher speaking probability.
    out = probs.copy()
    by_ct = {}
    for row_idx, cid, fid, t_s, px in meta:
        by_ct.setdefault((cid, round(t_s, 2)), []).append(row_idx)
    for k, idxs in by_ct.items():
        if len(idxs) <= 1:
            continue
        ps = probs[idxs]
        mx = ps.max()
        if mx > 0.35:
            # Soft competitive damping for non-top faces (does NOT kill true simultaneous speakers if close to max!)
            for ri in idxs:
                gap = mx - probs[ri]
                if gap > beta:
                    out[ri] = probs[ri] * (1.0 - alpha * min(1.0, (gap - beta) / 0.5))
    return out

def eval_on_dev(model, dev_dl, dev_y, device):
    model.eval()
    probs = np.zeros(len(dev_y), dtype=np.float32)
    with torch.no_grad():
        for fr, ml, px, ys, mk, idxs in dev_dl:
            fr, ml, px = fr.to(device), ml.to(device), px.to(device)
            lg, _, _, _, _ = model(fr, ml, px)
            pr = torch.sigmoid(lg).cpu().numpy()
            for bi, ix in enumerate(idxs):
                probs[ix] = pr[bi, :len(ix)]
    return average_precision_score(dev_y, probs), roc_auc_score(dev_y, probs), probs

def write_and_score(meta, probs, thr, use_audio, out_csv, tag=""):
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

def train_one(use_audio, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_meta, dev_y, out_dir, epochs=16):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ds = PoolDS(tr_arrays, tr_segs, max_len=24, train=True)
    va_ds = PoolDS(dev_arrays, dev_segs, max_len=999, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_pad)
    tag = "av" if use_audio else "v"
    print(f"\n=== Training v3 [{tag}] on {len(tr_ds)} train seqs ({epochs} ep) ===", flush=True)

    model = CausalSyncASD(use_audio=use_audio).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.4e-3, epochs=epochs, steps_per_epoch=len(tr_dl), pct_start=0.12)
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
                loss = F.binary_cross_entropy_with_logits(lg[mk], ys[mk])
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(va[mk], ys[mk])
                if aa is not None:
                    loss = loss + 0.20 * F.binary_cross_entropy_with_logits(aa[mk], ys[mk])
                if sl is not None:
                    loss = loss + 0.35 * sl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
            tot_l += float(loss.item()); nb += 1

        ap, auc, probs = eval_on_dev(model, va_dl, dev_y, device)
        mk_tag = ""
        if ap > best_ap:
            best_ap = ap
            best_probs = probs
            torch.save(model.state_dict(), out_dir / "best.pt")
            mk_tag = " *BEST*"
        print(f"  ep {ep:02d}/{epochs} loss={tot_l/max(1,nb):.4f} DEV_mAP={ap:.4f} DEV_AUC={auc:.4f} ({time.time()-t0:.0f}s){mk_tag}", flush=True)

    np.save(out_dir / "dev_probs.npy", best_probs)
    # Test causal multi-face competition!
    reranked = causal_multiface_rerank(dev_meta, best_probs, alpha=0.55, beta=0.10)
    ap_raw = average_precision_score(dev_y, best_probs)
    ap_rr  = average_precision_score(dev_y, reranked)
    auc_rr = roc_auc_score(dev_y, reranked)
    print(f"  [{tag}] mAP raw={ap_raw:.4f} -> causal_multiface={ap_rr:.4f} (AUC={auc_rr:.4f})")

    use_p = reranked if ap_rr > ap_raw else best_probs
    use_tag = f"v3_{tag}_rr" if ap_rr > ap_raw else f"v3_{tag}"
    best_thr, best_bal = 0.5, -1.0
    for th in np.linspace(0.15, 0.70, 23):
        ba = balanced_accuracy_score(dev_y, (use_p >= th).astype(int))
        if ba > best_bal:
            best_bal, best_thr = ba, float(th)
    write_and_score(dev_meta, use_p, best_thr, use_audio, out_dir / f"dev_pred_{tag}.csv", tag=use_tag)

def main():
    tr_arrays, tr_segs = load_ava_pool(Path("work/ava_pool"))
    dev_arrays, dev_segs, dev_meta, dev_y = load_dev_cache(Path("work/asd_cache_dev"))
    print(f"Train pool: {len(tr_arrays)} films, {len(tr_segs)} tracks | Unseen DEV: {len(dev_y)} rows")
    train_one(True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_meta, dev_y, Path("work/models_asd_v3/av"), epochs=16)
    train_one(False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_meta, dev_y, Path("work/models_asd_v3/v"),  epochs=16)

if __name__ == "__main__":
    main()
