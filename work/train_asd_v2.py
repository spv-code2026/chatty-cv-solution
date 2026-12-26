import csv, json, math, sys, time, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score

# ---- Pretrained MobileNetV3-Small adapted to 9 channels (5 gray + 4 motion diff) ----
class PretrainedVisualEnc(nn.Module):
    def __init__(self, out_dim=192):
        super().__init__()
        m = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=0, global_pool="avg")
        old_conv = m.conv_stem
        new_conv = nn.Conv2d(9, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride, padding=old_conv.padding, bias=False)
        with torch.no_grad():
            rgb_w = old_conv.weight.mean(dim=1, keepdim=True)  # (C,1,3,3)
            new_conv.weight[:, :5] = rgb_w.repeat(1, 5, 1, 1) / 5.0
            new_conv.weight[:, 5:] = rgb_w.repeat(1, 4, 1, 1) * 0.15
        m.conv_stem = new_conv
        self.backbone = m
        with torch.no_grad():
            feat_d = m(torch.zeros(1, 9, 64, 64)).shape[1]
        self.proj = nn.Sequential(nn.Linear(feat_d, out_dim), nn.LayerNorm(out_dim), nn.SiLU(inplace=True))

    def forward(self, x):
        # x: (N, 5, 64, 64) in [0,1]
        d = x[:, 1:] - x[:, :-1]
        inp = torch.cat([(x - 0.5) * 2.0, d * 4.0], dim=1)
        f = self.backbone(inp)
        return self.proj(f)

class ConvBNAct(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1, g=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, k, s, p, groups=g, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True))
    def forward(self, x): return self.net(x)

class AudioEnc(nn.Module):
    def __init__(self, out_dim=192):
        super().__init__()
        self.c1 = ConvBNAct(1, 32, 3, (2, 1), 1)       # 20x65
        self.c2 = ConvBNAct(32, 64, 3, (2, 2), 1)      # 10x33
        self.c3 = ConvBNAct(64, 96, 3, (2, 2), 1)      # 5x17
        self.c4 = ConvBNAct(96, 128, 3, (2, 2), 1)     # 3x9
        self.c5 = ConvBNAct(128, 192, (3, 3), (1, 1), (0, 1)) # 1x9 (preserves recent vs past!)
        # Attention-like weighting over last 9 time slots (strictly causal inside [t-0.64, t])
        self.t_proj = nn.Linear(192 * 3, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.aux_head = nn.Linear(out_dim, 1)

    def forward(self, x):
        # x: (N, 1, 40, 65)
        h = self.c5(self.c4(self.c3(self.c2(self.c1(x)))))  # (N, 192, 1, 9)
        h = h.squeeze(2)  # (N, 192, 9)
        # Concatenate [avg_all, recent_3_frames (last ~0.2s!), max_all] -> crisp sync & timing!
        avg_all = h.mean(dim=-1)
        rec = h[:, :, -3:].mean(dim=-1)
        mx = h.amax(dim=-1)
        e = F.silu(self.norm(self.t_proj(torch.cat([avg_all, rec, mx], dim=-1))))
        return e, self.aux_head(e).squeeze(-1)

class CausalASD(nn.Module):
    def __init__(self, use_audio=True, emb=192, hidden=192):
        super().__init__()
        self.use_audio = use_audio
        self.venc = PretrainedVisualEnc(emb)
        if use_audio:
            self.aenc = AudioEnc(emb)
            in_d = emb * 4 + 1  # v, a, v*a, |v-a|, log_px
        else:
            in_d = emb + 1
        self.fuse = nn.Sequential(nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.SiLU(inplace=True), nn.Dropout(0.2))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(0.2), nn.Linear(hidden, 1))
        self.v_aux = nn.Linear(emb, 1)

    def forward(self, frames, mel, log_px, h=None):
        B, T = frames.shape[:2]
        v = self.venc(frames.reshape(B * T, 5, 64, 64)).reshape(B, T, -1)
        v_aux = self.v_aux(v).squeeze(-1)
        if self.use_audio:
            a, a_aux = self.aenc(mel.reshape(B * T, 1, 40, 65))
            a = a.reshape(B, T, -1)
            a_aux = a_aux.reshape(B, T)
            feat = torch.cat([v, a, v * a, (v - a).abs(), log_px], dim=-1)
        else:
            a_aux = None
            feat = torch.cat([v, log_px], dim=-1)
        z = self.fuse(feat)
        out, h2 = self.gru(z, h)
        # Skip connection from instantaneous fused feature keeps stop_delay/start_delay super sharp!
        return self.head(out + 0.35 * z).squeeze(-1), v_aux, a_aux, h2

# ---- Build tracks from AVA pool (.npz per film) ----
def load_ava_pool(pool_dir: Path):
    segs = []
    arrays = []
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
                    segs.append((fi, cur))
                    cur = [it]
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
                segs.append((0, cur))
                cur = [it]
            else:
                cur.append(it)
        segs.append((0, cur))
    return [(fr, ml, y)], segs, meta, y

class PoolTrackDS(Dataset):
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
        fr = fr_a[idxs].astype(np.float32) / 255.0  # (L, 5, 64, 64)
        ml = ml_a[idxs].astype(np.float32)          # (L, 40, 65)
        ys = y_a[idxs].astype(np.float32)

        if self.train:
            if np.random.rand() < 0.5:
                fr = fr[..., ::-1].copy()
            # Wider robot-camera degradations (consistent across sequence!)
            gain = np.random.uniform(0.68, 1.38)
            bias = np.random.uniform(-0.15, 0.15)
            fr = np.clip(fr * gain + bias, 0.0, 1.0)
            # Simulate small/blurry robot camera faces (<60px!)
            if np.random.rand() < 0.45:
                sz = int(np.random.choice([16, 20, 24, 32, 40]))
                L = fr.shape[0]
                flat = fr.reshape(L * 5, 64, 64)
                out_f = np.empty_like(flat)
                import cv2
                for k in range(L * 5):
                    sm = cv2.resize(flat[k], (sz, sz), interpolation=cv2.INTER_AREA)
                    out_f[k] = cv2.resize(sm, (64, 64), interpolation=cv2.INTER_LINEAR)
                fr = out_f.reshape(L, 5, 64, 64)
            # Spatial shift / slight box jitter
            if np.random.rand() < 0.55:
                dx, dy = np.random.randint(-5, 6), np.random.randint(-5, 6)
                fr = np.roll(fr, (dy, dx), axis=(-2, -1))
            # Gaussian sensor noise
            if np.random.rand() < 0.55:
                fr = np.clip(fr + np.random.normal(0, np.random.uniform(0.01, 0.05), fr.shape).astype(np.float32), 0.0, 1.0)
            # Audio gain + background noise + SpecAugment
            ml = ml + np.random.uniform(-0.55, 0.55)
            if np.random.rand() < 0.55:
                ml = ml + np.random.normal(0, np.random.uniform(0.03, 0.22), ml.shape).astype(np.float32)
            if np.random.rand() < 0.4:
                f0 = np.random.randint(0, 33); fw = np.random.randint(2, 8)
                ml[:, f0:f0 + fw, :] = 0.0
            if np.random.rand() < 0.25:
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

def eval_on_dev(model, dev_dl, dev_y, device):
    model.eval()
    probs = np.zeros(len(dev_y), dtype=np.float32)
    with torch.no_grad():
        for fr, ml, px, ys, mk, idxs in dev_dl:
            fr, ml, px = fr.to(device), ml.to(device), px.to(device)
            lg, _, _, _ = model(fr, ml, px)
            pr = torch.sigmoid(lg).cpu().numpy()
            for bi, ix in enumerate(idxs):
                probs[ix] = pr[bi, :len(ix)]
    ap = average_precision_score(dev_y, probs)
    auc = roc_auc_score(dev_y, probs)
    return ap, auc, probs

def write_and_score(meta, probs, thr, use_audio, out_csv):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for row_idx, cid, fid, t_s, px in meta:
            sc = float(probs[row_idx])
            w.writerow([cid, f"{t_s:.2f}", fid, int(sc >= thr), f"{sc:.5f}"])
    cmd = [sys.executable, "chatty-cv-test/tools/metrics.py", "asd",
           "chatty-cv-test/data/asd/dev/faces.csv", str(out_csv)]
    if not use_audio:
        cmd.append("--video-only")
    subprocess.run(cmd, check=False)

def train_one(use_audio, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_meta, dev_y, out_dir, epochs=12):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ds = PoolTrackDS(tr_arrays, tr_segs, max_len=24, train=True)
    va_ds = PoolTrackDS(dev_arrays, dev_segs, max_len=999, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_pad)
    print(f"\n=== Training [{'av' if use_audio else 'v'}] on {len(tr_ds)} train seqs ({epochs} ep) ===", flush=True)

    model = CausalASD(use_audio=use_audio).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=epochs, steps_per_epoch=len(tr_dl), pct_start=0.15)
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
                lg, va, aa, _ = model(fr, ml, px)
                loss = F.binary_cross_entropy_with_logits(lg[mk], ys[mk])
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(va[mk], ys[mk])
                if aa is not None:
                    loss = loss + 0.20 * F.binary_cross_entropy_with_logits(aa[mk], ys[mk])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_l += float(loss.item()); nb += 1

        ap, auc, probs = eval_on_dev(model, va_dl, dev_y, device)
        tag = ""
        if ap > best_ap:
            best_ap = ap
            best_probs = probs
            torch.save(model.state_dict(), out_dir / "best.pt")
            tag = " *BEST*"
        print(f"  ep {ep:02d}/{epochs} loss={tot_l/max(1,nb):.4f} DEV_mAP={ap:.4f} DEV_AUC={auc:.4f} ({time.time()-t0:.0f}s){tag}", flush=True)

    np.save(out_dir / "dev_probs.npy", best_probs)
    best_thr, best_bal = 0.5, -1.0
    for th in np.linspace(0.20, 0.70, 26):
        ba = balanced_accuracy_score(dev_y, (best_probs >= th).astype(int))
        if ba > best_bal:
            best_bal, best_thr = ba, float(th)
    print(f"\n=== OFFICIAL DEV (UNSEEN 12 FILMS!) [{'av' if use_audio else 'v'}] thr={best_thr:.2f} (bal_acc={best_bal:.4f}) ===")
    write_and_score(dev_meta, best_probs, best_thr, use_audio, out_dir / f"dev_pred_{'av' if use_audio else 'v'}.csv")

def main():
    tr_arrays, tr_segs = load_ava_pool(Path("work/ava_pool"))
    dev_arrays, dev_segs, dev_meta, dev_y = load_dev_cache(Path("work/asd_cache_dev"))
    print(f"Train pool: {len(tr_arrays)} films, {len(tr_segs)} tracks | Unseen DEV: {len(dev_y)} rows, {len(dev_segs)} tracks")
    train_one(True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_meta, dev_y, Path("work/models_asd_v2/av"), epochs=12)
    train_one(False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_meta, dev_y, Path("work/models_asd_v2/v"),  epochs=12)

if __name__ == "__main__":
    main()
