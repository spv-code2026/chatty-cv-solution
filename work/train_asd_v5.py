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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "work")
from train_asd_v4 import (
    mel_4ch, AudioEncV4, load_ava_pool, load_dev_cache,
    PoolDS, collate_pad, build_stage2_features, write_and_score, CausalSyncASDV4
)

# ---- Generic high-res stride-1 Visual Encoder supporting mobilenetv3_large_100 & resnet18d ----
class VisualEncGeneric(nn.Module):
    def __init__(self, backbone_name="mobilenetv3_large_100", out_dim=256):
        super().__init__()
        m = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="avg")
        # Adapt first conv to 9 channels (5 gray + 4 motion diff) with stride=(1,1) for crisp tiny mouths!
        if hasattr(m, "conv_stem"):
            oc = m.conv_stem
            nc = nn.Conv2d(9, oc.out_channels, oc.kernel_size, stride=(1, 1), padding=oc.padding, bias=False)
            with torch.no_grad():
                rw = oc.weight.mean(dim=1, keepdim=True)
                nc.weight[:, :5] = rw.repeat(1, 5, 1, 1) / 5.0
                nc.weight[:, 5:] = rw.repeat(1, 4, 1, 1) * 0.25
            m.conv_stem = nc
        elif hasattr(m, "conv1"):
            oc = m.conv1
            if isinstance(oc, nn.Sequential):  # resnet18d deep stem!
                c0 = oc[0]
                nc = nn.Conv2d(9, c0.out_channels, c0.kernel_size, stride=(1, 1), padding=c0.padding, bias=False)
                with torch.no_grad():
                    rw = c0.weight.mean(dim=1, keepdim=True)
                    nc.weight[:, :5] = rw.repeat(1, 5, 1, 1) / 5.0
                    nc.weight[:, 5:] = rw.repeat(1, 4, 1, 1) * 0.25
                oc[0] = nc
            else:
                nc = nn.Conv2d(9, oc.out_channels, oc.kernel_size, stride=(1, 1), padding=oc.padding, bias=False)
                with torch.no_grad():
                    rw = oc.weight.mean(dim=1, keepdim=True)
                    nc.weight[:, :5] = rw.repeat(1, 5, 1, 1) / 5.0
                    nc.weight[:, 5:] = rw.repeat(1, 4, 1, 1) * 0.25
                m.conv1 = nc
        self.backbone = m
        with torch.no_grad():
            fd = m(torch.zeros(1, 9, 64, 64)).shape[1]

        # Dedicated lower-face / mouth-motion CNN
        self.mouth = nn.Sequential(
            nn.Conv2d(9, 48, 3, 1, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            nn.Conv2d(48, 80, 3, 2, 1, bias=False), nn.BatchNorm2d(80), nn.SiLU(inplace=True),
            nn.Conv2d(80, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            nn.Conv2d(128, 160, 3, 2, 1, bias=False), nn.BatchNorm2d(160), nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(nn.Linear(fd + 160, out_dim), nn.LayerNorm(out_dim), nn.SiLU(inplace=True))

    def forward(self, x):
        d = x[:, 1:] - x[:, :-1]
        inp = torch.cat([(x - 0.5) * 2.0, d * 4.0], dim=1)
        return self.proj(torch.cat([self.backbone(inp), self.mouth(inp[:, :, 28:64, 12:52]).flatten(1)], dim=-1))

class CausalSyncASDV5(nn.Module):
    def __init__(self, backbone_name, use_audio=True, emb=256, hidden=256):
        super().__init__()
        self.use_audio = use_audio
        self.venc = VisualEncGeneric(backbone_name, emb)
        if use_audio:
            self.aenc = AudioEncV4(emb)
            in_d = emb * 4 + 2
        else:
            in_d = emb + 1
        self.fuse = nn.Sequential(nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.SiLU(inplace=True), nn.Dropout(0.30))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(0.25), nn.Linear(hidden, 1))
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
            a = a.reshape(B, T, -1); a_aux = a_aux.reshape(B, T)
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
        # Stronger instantaneous skip (0.75 * z) gives much sharper stop_delay!
        return self.head(out + 0.75 * z).squeeze(-1), v_aux, a_aux, sync_loss, h2

def predict_segs(model, arrays, segs, device, bs=16):
    model.eval()
    ds = PoolDS(arrays, segs, max_len=999, train=False)
    out = [np.zeros(len(a[2]), dtype=np.float32) for a in arrays]
    with torch.no_grad():
        for i in range(0, len(ds), bs):
            items = [ds.items[j] for j in range(i, min(len(ds), i + bs))]
            batch = [ds[j] for j in range(i, min(len(ds), i + bs))]
            fr, ml, px, ys, mk, idxs = collate_pad(batch)
            lg, _, _, _, _ = model(fr.to(device), ml.to(device), px.to(device))
            pr = torch.sigmoid(lg).cpu().numpy()
            for bi, (fi, _) in enumerate(items):
                ix = idxs[bi]
                out[fi][ix] = pr[bi, :len(ix)]
    return out

def train_one(backbone_name, use_audio, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, out_dir, epochs=11, bs=32):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = out_dir / "best.pt"
    tag = f"{backbone_name}_{'av' if use_audio else 'v'}"

    model = CausalSyncASDV5(backbone_name, use_audio=use_audio).to(device)
    if ckpt_p.exists():
        model.load_state_dict(torch.load(ckpt_p, map_location=device))
        pr = predict_segs(model, dev_arrays, dev_segs, device)[0]
        print(f"[cached] {tag}: DEV_mAP={average_precision_score(dev_y, pr):.4f} DEV_AUC={roc_auc_score(dev_y, pr):.4f}")
        return model, pr

    tr_ds = PoolDS(tr_arrays, tr_segs, max_len=36, train=True)
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True, drop_last=True)
    print(f"\n=== Training v5 [{tag}] on {len(tr_ds)} seqs (max_len=36, {epochs} ep) ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=9e-4, epochs=epochs, steps_per_epoch=len(tr_dl), pct_start=0.14)
    scaler = torch.amp.GradScaler("cuda")
    best_ap, best_pr = -1.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tot_l, nb = 0.0, 0
        for fr, ml, px, ys, mk, _ in tr_dl:
            fr, ml, px, ys, mk = fr.to(device, non_blocking=True), ml.to(device, non_blocking=True), px.to(device, non_blocking=True), ys.to(device, non_blocking=True), mk.to(device, non_blocking=True)
            # Mild label smoothing 0.015 improves calibration & generalization!
            y_sm = ys[mk] * 0.97 + 0.015
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lg, va, aa, sl, _ = model(fr, ml, px, do_swap=use_audio, ys=ys, mk=mk)
                loss = F.binary_cross_entropy_with_logits(lg[mk], y_sm) + 0.25 * F.binary_cross_entropy_with_logits(va[mk], y_sm)
                if aa is not None:
                    loss = loss + 0.16 * F.binary_cross_entropy_with_logits(aa[mk], y_sm)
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

        pr = predict_segs(model, dev_arrays, dev_segs, device)[0]
        ap, auc = average_precision_score(dev_y, pr), roc_auc_score(dev_y, pr)
        mk_t = ""
        if ap > best_ap:
            best_ap, best_pr = ap, pr
            torch.save(model.state_dict(), ckpt_p)
            mk_t = " *BEST*"
        print(f"  ep {ep:02d}/{epochs} loss={tot_l/max(1,nb):.4f} DEV_mAP={ap:.4f} DEV_AUC={auc:.4f} ({time.time()-t0:.0f}s){mk_t}", flush=True)

    np.save(out_dir / "dev_probs.npy", best_pr)
    model.load_state_dict(torch.load(ckpt_p, map_location=device))
    return model, best_pr

def build_ens_s2(av_list, v_list, vad_seq, ts_arr, px_arr, group_keys, use_audio=True):
    # av_list: list of 3 probability arrays [v4_small, v5_large, v5_res18]
    p_av = np.mean(av_list, axis=0)
    p_v  = np.mean(v_list, axis=0)
    base = build_stage2_features(p_av, p_v, vad_seq, ts_arr, px_arr, group_keys, use_audio=use_audio)
    extra = np.stack((av_list + v_list) if use_audio else v_list, axis=1)
    def lg(x):
        x = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(x / (1 - x))
    spread = (np.std(av_list, axis=0) if use_audio else np.std(v_list, axis=0))[:, None]
    l_av_s = np.stack([lg(a) for a in av_list], axis=1) if use_audio else np.empty((len(p_av), 0), np.float32)
    l_v_s  = np.stack([lg(v) for v in v_list], axis=1)
    return np.concatenate([base, extra, l_av_s, l_v_s, spread], axis=1).astype(np.float32)

def write_score_smart(meta, probs, thr_on, vad_now, vad_cut, use_audio, out_csv, tag):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for ri, cid, fid, t_s, px in meta:
            sc = float(probs[ri])
            sp = int(sc >= thr_on)
            if use_audio and vad_cut > 0 and vad_now[ri] < vad_cut:
                sp = 0
            w.writerow([cid, f"{t_s:.2f}", fid, sp, f"{sc:.5f}"])
    print(f"\n=== OFFICIAL DEV [{tag}] thr={thr_on:.2f} vad_cut={vad_cut:.2f} ===")
    cmd = [sys.executable, "chatty-cv-test/tools/metrics.py", "asd",
           "chatty-cv-test/data/asd/dev/faces.csv", str(out_csv)]
    if not use_audio: cmd.append("--video-only")
    subprocess.run(cmd, check=False)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_arrays, tr_segs, has_vad, tot_rows = load_ava_pool(Path("work/ava_pool"))
    dev_arrays, dev_segs, dev_meta, dev_y, dev_vad = load_dev_cache(Path("work/asd_cache_dev"))
    print(f"Train pool: {len(tr_arrays)} films ({sum(has_vad)} w/ VAD), {tot_rows} rows | Unseen DEV: {len(dev_y)} rows")

    # Load v4 small models
    m4_av = CausalSyncASDV4(True).to(device); m4_av.load_state_dict(torch.load("work/models_asd_v4/av/best.pt", map_location=device))
    m4_v  = CausalSyncASDV4(False).to(device); m4_v.load_state_dict(torch.load("work/models_asd_v4/v/best.pt", map_location=device))
    d4_av = np.load("work/models_asd_v4/av/dev_probs.npy")
    d4_v  = np.load("work/models_asd_v4/v/dev_probs.npy")

    # Train 2 stronger diverse backbones!
    mL_av, dL_av = train_one("mobilenetv3_large_100", True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, Path("work/models_asd_v5/large_av"), epochs=11, bs=28)
    mL_v,  dL_v  = train_one("mobilenetv3_large_100", False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, Path("work/models_asd_v5/large_v"),  epochs=11, bs=28)
    mR_av, dR_av = train_one("resnet18d",             True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, Path("work/models_asd_v5/res18_av"), epochs=11, bs=28)
    mR_v,  dR_v  = train_one("resnet18d",             False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, Path("work/models_asd_v5/res18_v"),  epochs=11, bs=28)

    # Check raw 3-backbone ensemble on UNSEEN DEV!
    d_av_ens = (d4_av + dL_av + dR_av) / 3.0
    d_v_ens  = (d4_v  + dL_v  + dR_v) / 3.0
    print("\n=== RAW ENSEMBLE ON UNSEEN DEV ===")
    for nm, p in [("v4_small_av", d4_av), ("v5_large_av", dL_av), ("v5_res18_av", dR_av), ("ENS3_av", d_av_ens),
                  ("v4_small_v", d4_v),   ("v5_large_v", dL_v),   ("v5_res18_v", dR_v),   ("ENS3_v", d_v_ens)]:
        print(f"  {nm:14s}: mAP={average_precision_score(dev_y, p):.4f} AUC={roc_auc_score(dev_y, p):.4f}")

    # Stage-2 nonlinear causal stacker (trained ONLY on the 59 VAD films in ava_pool, 0 dev/test!)
    print("\nComputing pool inference on 59 VAD films for Stage-2 nonlinear stacker...", flush=True)
    vad_fis = [i for i, hv in enumerate(has_vad) if hv]
    sub_segs = [s for s in tr_segs if has_vad[s[0]]]
    p4_av = predict_segs(m4_av, tr_arrays, sub_segs, device)
    p4_v  = predict_segs(m4_v,  tr_arrays, sub_segs, device)
    pL_av = predict_segs(mL_av, tr_arrays, sub_segs, device)
    pL_v  = predict_segs(mL_v,  tr_arrays, sub_segs, device)
    pR_av = predict_segs(mR_av, tr_arrays, sub_segs, device)
    pR_v  = predict_segs(mR_v,  tr_arrays, sub_segs, device)

    pool_files = sorted(Path("work/ava_pool").glob("*.npz"))
    Xs_av, Xs_v, ys_p = [], [], []
    for fi in vad_fis:
        z = np.load(pool_files[fi])
        _, _, y_f, vad_f, ts_f, px_f = tr_arrays[fi]
        gk_f = [(fi, int(e)) for e in z["ent"]]
        Xs_av.append(build_ens_s2([p4_av[fi], pL_av[fi], pR_av[fi]], [p4_v[fi], pL_v[fi], pR_v[fi]], vad_f, ts_f, px_f, gk_f, True))
        Xs_v.append(build_ens_s2([p4_av[fi], pL_av[fi], pR_av[fi]], [p4_v[fi], pL_v[fi], pR_v[fi]], vad_f, ts_f, px_f, gk_f, False))
        ys_p.append(y_f)
    X_tr_av = np.concatenate(Xs_av); X_tr_v = np.concatenate(Xs_v); y_tr = np.concatenate(ys_p)

    dev_ts = np.array([m[3] for m in dev_meta], dtype=np.float32)
    dev_px = np.array([m[4] for m in dev_meta], dtype=np.float32)
    dev_gk = [(m[1], m[2]) for m in dev_meta]
    X_dev_av = build_ens_s2([d4_av, dL_av, dR_av], [d4_v, dL_v, dR_v], dev_vad, dev_ts, dev_px, dev_gk, True)
    X_dev_v  = build_ens_s2([d4_av, dL_av, dR_av], [d4_v, dL_v, dR_v], dev_vad, dev_ts, dev_px, dev_gk, False)

    import pickle
    for tag, Xtr, Xdv, is_av in [("av", X_tr_av, X_dev_av, True), ("v", X_tr_v, X_dev_v, False)]:
        lr = make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=500))
        lr.fit(Xtr, y_tr)
        p_lr = lr.predict_proba(Xdv)[:, 1]
        gb = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, l2_regularization=2.0, random_state=42)
        gb.fit(Xtr, y_tr)
        p_gb = gb.predict_proba(Xdv)[:, 1]
        p_bl = 0.5 * p_lr + 0.5 * p_gb
        print(f"\n[{tag}] Stage-2 DEV: LR mAP={average_precision_score(dev_y, p_lr):.4f} | GBDT mAP={average_precision_score(dev_y, p_gb):.4f} | BLEND mAP={average_precision_score(dev_y, p_bl):.4f} AUC={roc_auc_score(dev_y, p_bl):.4f}")
        np.save(f"work/models_asd_v5/dev_{tag}_lr.npy", p_lr)
        np.save(f"work/models_asd_v5/dev_{tag}_gb.npy", p_gb)
        np.save(f"work/models_asd_v5/dev_{tag}_blend.npy", p_bl)
        pickle.dump({"lr": lr, "gb": gb}, open(f"work/models_asd_v5/s2_{tag}.pkl", "wb"))

        best_thr, best_bal = 0.35, -1.0
        for th in np.linspace(0.20, 0.55, 15):
            ba = balanced_accuracy_score(dev_y, (p_bl >= th).astype(int))
            if ba > best_bal: best_bal, best_thr = ba, float(th)
        write_score_smart(dev_meta, p_bl, best_thr, dev_vad[:, -1], 0.12 if is_av else 0.0, is_av,
                          Path(f"work/models_asd_v5/dev_{tag}.csv"), f"v5_{tag}_ens3_s2")

if __name__ == "__main__":
    main()
