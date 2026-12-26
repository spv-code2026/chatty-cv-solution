import csv, json, math, sys, time, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---- Deterministic fixed mel filterbank (NO clip-wide stats -> 100% strictly causal!) ----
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
HANN = np.hanning(400).astype(np.float32)

def compute_logmel_batch(aud_np: np.ndarray):
    # aud_np: (N, 10240) float32 -> (N, 40, 65) float32
    # Fixed normalization constants -> strictly causal!
    x = torch.from_numpy(aud_np).float()
    win = torch.from_numpy(HANN)
    spec = torch.stft(x, n_fft=512, hop_length=160, win_length=400, window=win,
                      center=True, pad_mode="reflect", return_complex=True)
    mag = spec.abs() ** 2  # (N, 257, 65)
    fb = torch.from_numpy(MEL_FB)
    mel = torch.matmul(fb, mag)
    logmel = torch.log(mel + 1e-6)
    return ((logmel + 5.0) / 3.0).numpy().astype(np.float16)

# ---- Lightweight Strictly Causal Conv + Unidirectional GRU ----
class ConvBNAct(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1, g=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, k, s, p, groups=g, bias=False),
            nn.BatchNorm2d(co),
            nn.SiLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class DSBlock(nn.Module):
    def __init__(self, ci, co, s=1):
        super().__init__()
        self.dw = ConvBNAct(ci, ci, 3, s, 1, g=ci)
        self.pw = ConvBNAct(ci, co, 1, 1, 0)
        self.res = (s == 1 and ci == co)
    def forward(self, x):
        y = self.pw(self.dw(x))
        return x + y if self.res else y

class VisualEnc(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        # Input: 5 gray frames + 4 temporal diffs = 9 channels at 64x64
        self.stem = ConvBNAct(9, 32, 3, 2, 1)  # 32x32
        self.b = nn.Sequential(
            DSBlock(32, 48, 1),
            DSBlock(48, 64, 2),   # 16x16
            DSBlock(64, 64, 1),
            DSBlock(64, 128, 2),  # 8x8
            DSBlock(128, 128, 1),
            DSBlock(128, 192, 2), # 4x4
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(192, out_dim)
    def forward(self, x):
        # x: (N, 5, 64, 64) in [0,1]
        d = x[:, 1:] - x[:, :-1]  # (N, 4, 64, 64)
        inp = torch.cat([x - 0.5, d * 2.0], dim=1)
        f = self.b(self.stem(inp)).flatten(1)
        return F.silu(self.proj(f))

class AudioEnc(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNAct(1, 24, 3, (2, 1), 1),   # 20x65
            DSBlock(24, 48, 2),               # 10x33
            DSBlock(48, 64, 2),               # 5x17
            DSBlock(64, 128, (2, 2)),         # 3x9
            DSBlock(128, 128, 1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, out_dim)
        self.aux_head = nn.Linear(out_dim, 1)
    def forward(self, x):
        # x: (N, 1, 40, 65)
        f = self.net(x).flatten(1)
        e = F.silu(self.proj(f))
        return e, self.aux_head(e).squeeze(-1)

class CausalASD(nn.Module):
    def __init__(self, use_audio=True, emb=128, hidden=128):
        super().__init__()
        self.use_audio = use_audio
        self.venc = VisualEnc(emb)
        if use_audio:
            self.aenc = AudioEnc(emb)
            in_d = emb * 3 + 1  # v, a, v*a, log_px
        else:
            in_d = emb + 1      # v, log_px
        self.gru = nn.GRU(in_d, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(hidden, 1))
        self.v_aux = nn.Linear(emb, 1)

    def forward(self, frames, mel, log_px, h=None):
        # frames: (B, T, 5, 64, 64), mel: (B, T, 1, 40, 65), log_px: (B, T, 1)
        B, T = frames.shape[:2]
        v = self.venc(frames.reshape(B * T, 5, 64, 64)).reshape(B, T, -1)
        v_aux = self.v_aux(v).squeeze(-1)
        if self.use_audio:
            a, a_aux = self.aenc(mel.reshape(B * T, 1, 40, 65))
            a = a.reshape(B, T, -1)
            a_aux = a_aux.reshape(B, T)
            feat = torch.cat([v, a, v * a, log_px], dim=-1)
        else:
            a_aux = None
            feat = torch.cat([v, log_px], dim=-1)
        out, h2 = self.gru(feat, h)
        return self.head(out).squeeze(-1), v_aux, a_aux, h2

# ---- Build contiguous causal track segments (split on gap > 0.35s) ----
def build_tracks(meta):
    by_tf = {}
    for row_idx, cid, fid, t_s, px in meta:
        by_tf.setdefault((cid, fid), []).append((t_s, row_idx, px))
    segs = []
    for (cid, fid), lst in by_tf.items():
        lst.sort()
        cur = [lst[0]]
        for item in lst[1:]:
            if item[0] - cur[-1][0] > 0.35:
                segs.append((cid, cur))
                cur = [item]
            else:
                cur.append(item)
        segs.append((cid, cur))
    return segs

class TrackDS(Dataset):
    def __init__(self, segs, frames, mel, labels, max_len=32, train=True):
        self.segs = segs
        self.frames = frames
        self.mel = mel
        self.labels = labels
        self.max_len = max_len
        self.train = train
        # Expand long tracks into overlapping windows during training
        self.items = []
        for si, (cid, lst) in enumerate(segs):
            if train and len(lst) > max_len:
                for st in range(0, len(lst), max_len // 2):
                    sub = lst[st:st + max_len]
                    if len(sub) >= 2:
                        self.items.append(sub)
            else:
                self.items.append(lst)

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        lst = self.items[i]
        L = len(lst)
        idxs = [x[1] for x in lst]
        pxs = np.array([math.log1p(x[2]) / 6.0 for x in lst], dtype=np.float32)[:, None]
        fr = self.frames[idxs].astype(np.float32) / 255.0  # (L, 5, 64, 64)
        ml = self.mel[idxs].astype(np.float32)             # (L, 40, 65)
        ys = self.labels[idxs].astype(np.float32)

        if self.train:
            # Horizontal flip (consistent across the track window!)
            if np.random.rand() < 0.5:
                fr = fr[..., ::-1].copy()
            # Mild brightness/contrast/gamma + gaussian noise (consistent across 5 frames + mild jitter)
            gain = np.random.uniform(0.75, 1.30)
            bias = np.random.uniform(-0.12, 0.12)
            fr = np.clip(fr * gain + bias, 0.0, 1.0)
            if np.random.rand() < 0.5:
                fr = np.clip(fr + np.random.normal(0, np.random.uniform(0.01, 0.045), fr.shape).astype(np.float32), 0.0, 1.0)
            # Random small spatial jitter / scale consistent across sequence
            if np.random.rand() < 0.5:
                dx, dy = np.random.randint(-4, 5), np.random.randint(-4, 5)
                fr = np.roll(fr, (dy, dx), axis=(-2, -1))
            # Audio gain + background noise + mild specaugment
            ag = np.random.uniform(-0.4, 0.4)
            ml = ml + ag
            if np.random.rand() < 0.5:
                ml = ml + np.random.normal(0, np.random.uniform(0.02, 0.15), ml.shape).astype(np.float32)
            if np.random.rand() < 0.35:
                f0 = np.random.randint(0, 34); fw = np.random.randint(2, 7)
                ml[:, f0:f0 + fw, :] = 0.0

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

def write_and_score(meta, oof_probs, thr, variant, out_csv):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for row_idx, cid, fid, t_s, px in meta:
            sc = float(oof_probs[row_idx])
            w.writerow([cid, f"{t_s:.2f}", fid, int(sc >= thr), f"{sc:.5f}"])
    print(f"\n=== OFFICIAL ASD DEV OOF [{variant}] thr={thr:.2f} ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "asd",
                    "chatty-cv-test/data/asd/dev/faces.csv", str(out_csv), "--variant", variant], check=False)

def train_variant(use_audio, frames, mel, labels, meta, segs, out_dir, epochs=22):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = sorted({c for c, _ in segs})
    rng = np.random.RandomState(42)
    rng.shuffle(clips)
    folds = {c: i % 5 for i, c in enumerate(clips)}

    oof = np.zeros(len(labels), dtype=np.float32)
    t_start = time.time()
    for fd in range(5):
        tr_segs = [s for s in segs if folds[s[0]] != fd]
        va_segs = [s for s in segs if folds[s[0]] == fd]
        tr_ds = TrackDS(tr_segs, frames, mel, labels, max_len=32, train=True)
        va_ds = TrackDS(va_segs, frames, mel, labels, max_len=999, train=False)
        tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=2, collate_fn=collate_pad, pin_memory=True)
        va_dl = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_pad)

        model = CausalASD(use_audio=use_audio).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_ap, best_probs = -1.0, None
        from sklearn.metrics import average_precision_score

        for ep in range(1, epochs + 1):
            model.train()
            for fr, ml, px, ys, mk, _ in tr_dl:
                fr, ml, px, ys, mk = fr.to(device), ml.to(device), px.to(device), ys.to(device), mk.to(device)
                lg, va, aa, _ = model(fr, ml, px)
                loss = F.binary_cross_entropy_with_logits(lg[mk], ys[mk])
                loss = loss + 0.3 * F.binary_cross_entropy_with_logits(va[mk], ys[mk])
                if aa is not None:
                    loss = loss + 0.25 * F.binary_cross_entropy_with_logits(aa[mk], ys[mk])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 8:
                model.eval()
                vp, vy, vi = [], [], []
                with torch.no_grad():
                    for fr, ml, px, ys, mk, idxs in va_dl:
                        fr, ml, px = fr.to(device), ml.to(device), px.to(device)
                        lg, _, _, _ = model(fr, ml, px)
                        pr = torch.sigmoid(lg).cpu().numpy()
                        for bi, ix in enumerate(idxs):
                            L = len(ix)
                            vp.append(pr[bi, :L]); vy.append(labels[ix]); vi.append(ix)
                vp_c, vy_c = np.concatenate(vp), np.concatenate(vy)
                ap = average_precision_score(vy_c, vp_c)
                if ap > best_ap:
                    best_ap = ap
                    best_probs = (np.concatenate(vi), vp_c)
                    torch.save(model.state_dict(), out_dir / f"fold{fd}.pt")
        oof[best_probs[0]] = best_probs[1]
        print(f"  [{'av' if use_audio else 'v'}] fold {fd}/4 best_AP={best_ap:.4f} ({time.time()-t_start:.0f}s)", flush=True)

    np.save(out_dir / "oof.npy", oof)
    variant = "av" if use_audio else "v"
    # Sweep threshold for best balanced accuracy & delays
    best_thr, best_bal = 0.5, -1.0
    from sklearn.metrics import balanced_accuracy_score
    for th in np.linspace(0.15, 0.70, 23):
        ba = balanced_accuracy_score(labels, (oof >= th).astype(int))
        if ba > best_bal:
            best_bal, best_thr = ba, float(th)
    print(f"  [{variant}] best OOF bal_acc={best_bal:.4f} @ thr={best_thr:.3f}")
    write_and_score(meta, oof, best_thr, variant, out_dir / f"dev_oof_{variant}.csv")

def main():
    cdir = Path("work/asd_cache_dev")
    frames = np.load(cdir / "frames.npy")
    labels = np.load(cdir / "labels.npy")
    meta = json.load(open(cdir / "meta.json"))
    mel_p = cdir / "logmel.npy"
    if not mel_p.exists():
        print("Computing fixed causal log-mel...", flush=True)
        aud = np.load(cdir / "audio.npy").astype(np.float32)
        chunks = [compute_logmel_batch(aud[i:i+2000]) for i in range(0, len(aud), 2000)]
        mel = np.concatenate(chunks, axis=0)
        np.save(mel_p, mel)
    else:
        mel = np.load(mel_p)
    print(f"Loaded: frames={frames.shape} mel={mel.shape} pos={labels.mean():.3f}")
    segs = build_tracks(meta)
    print(f"Tracks (split on >0.35s gap): {len(segs)}")

    train_variant(True,  frames, mel, labels, meta, segs, Path("work/models_asd_v1/av"), epochs=22)
    train_variant(False, frames, mel, labels, meta, segs, Path("work/models_asd_v1/v"),  epochs=22)

if __name__ == "__main__":
    main()
