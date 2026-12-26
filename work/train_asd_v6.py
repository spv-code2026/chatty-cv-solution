import csv, json, math, sys, time, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "work")
from train_asd_v4 import (
    load_ava_pool, load_dev_cache, PoolDS, collate_pad,
    build_stage2_features, CausalSyncASDV4
)
from train_asd_v5 import CausalSyncASDV5, predict_segs

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

def transition_weights(ys: torch.Tensor, mk: torch.Tensor) -> torch.Tensor:
    # Strongly weight STOP boundaries (y_t==0 right after y_{t-1}==1) and START boundaries!
    # Strictly inside each sequence; zero effect on inference causality.
    w = torch.ones_like(ys)
    stop1 = (ys[:, 1:] < 0.5) & (ys[:, :-1] > 0.5) & mk[:, 1:] & mk[:, :-1]
    w[:, 1:] = torch.where(stop1, torch.full_like(w[:, 1:], 3.2), w[:, 1:])
    if ys.shape[1] >= 3:
        stop2 = (ys[:, 2:] < 0.5) & (ys[:, 1:-1] < 0.5) & (ys[:, :-2] > 0.5) & mk[:, 2:] & mk[:, :-2]
        w[:, 2:] = torch.where(stop2, torch.maximum(w[:, 2:], torch.full_like(w[:, 2:], 2.2)), w[:, 2:])
    start1 = (ys[:, 1:] > 0.5) & (ys[:, :-1] < 0.5) & mk[:, 1:] & mk[:, :-1]
    w[:, 1:] = torch.where(start1, torch.maximum(w[:, 1:], torch.full_like(w[:, 1:], 1.8)), w[:, 1:])
    return w

def weighted_bce(logits, ys, mk, ls=0.015):
    w = transition_weights(ys, mk)
    y_sm = ys[mk] * (1.0 - 2.0 * ls) + ls
    loss = F.binary_cross_entropy_with_logits(logits[mk], y_sm, reduction="none")
    return (loss * w[mk]).sum() / (w[mk].sum() + 1e-6)

def finetune_v6(model, init_pt, out_pt, use_audio, tr_arrays, tr_segs, epochs=5, bs=28, lr=2.5e-4, tag=""):
    device = torch.device("cuda")
    model = model.to(device)
    if out_pt.exists():
        model.load_state_dict(torch.load(out_pt, map_location=device))
        print(f"[cached] {tag} -> {out_pt}", flush=True)
        return model
    model.load_state_dict(torch.load(init_pt, map_location=device))
    ds = PoolDS(tr_arrays, tr_segs, max_len=36, train=True)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl), eta_min=lr * 0.08)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    print(f"\n=== Fine-tuning v6 [{tag}] ({len(ds)} seqs, {epochs} ep, transition_weights ON, 0% test!) ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train(); tl = nb = 0
        for fr, ml, px, ys, mk, _ in dl:
            fr, ml, px = fr.to(device, non_blocking=True), ml.to(device, non_blocking=True), px.to(device, non_blocking=True)
            ys, mk = ys.to(device, non_blocking=True), mk.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lg, va, aa, sl, _ = model(fr, ml, px, do_swap=use_audio, ys=ys, mk=mk)
                loss = weighted_bce(lg, ys, mk) + 0.22 * weighted_bce(va, ys, mk)
                if aa is not None:
                    loss = loss + 0.14 * weighted_bce(aa, ys, mk)
                if sl is not None:
                    loss = loss + 0.30 * sl
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            old_sc = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_sc: sched.step()
            tl += float(loss.item()); nb += 1
        print(f"  [{tag}] ep {ep}/{epochs} loss={tl/max(1,nb):.4f} ({time.time()-t0:.0f}s)", flush=True)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_pt)
    return model

def load_test_cache(tst_dir: Path):
    fr = np.load(tst_dir / "frames.npy")
    ml = np.load(tst_dir / "logmel.npy")
    vad = np.load(tst_dir / "vad_seq.npy")
    meta = json.load(open(tst_dir / "meta.json"))
    dummy_y = np.zeros(len(meta), np.float32)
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
    return [(fr, ml, dummy_y, vad, None, None)], segs, meta, vad

def build_s2_v6(av_list, v_list, vad_seq, ts_arr, px_arr, group_keys, use_audio=True):
    p_av = np.mean(av_list, axis=0) if av_list else np.zeros_like(v_list[0])
    p_v  = np.mean(v_list, axis=0)
    base = build_stage2_features(p_av, p_v, vad_seq, ts_arr, px_arr, group_keys, use_audio=use_audio)
    def lg(x):
        x = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(x / (1 - x))
    N = len(p_v)
    p_use = p_av if use_audio else p_v

    # Extra strictly causal slope & drop features (sharp stop_delay!)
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

    # Extra strictly causal multi-face competition ratio (98.2% single speaker!)
    by_ct = {}
    for i in range(N):
        by_ct.setdefault((group_keys[i][0], round(float(ts_arr[i]), 1)), []).append(i)
    ratio_top = np.ones(N, np.float32)
    share = np.ones(N, np.float32)
    for k, idxs in by_ct.items():
        if len(idxs) <= 1: continue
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

def apply_and_score(meta, probs, vad_now, use_audio, out_csv, tag, thr_sm, thr_big, drop_r, drop_all, vad_cut):
    # Strictly causal track-prev tracker
    tracks = {}
    for ri, cid, fid, t_s, px in meta:
        tracks.setdefault((cid, fid), []).append((t_s, ri))
    prev_arr = np.zeros(len(probs), np.float32)
    for tr in tracks.values():
        tr.sort()
        po, to = 0.0, -999.0
        for t_s, ri in tr:
            prev_arr[ri] = po if (t_s - to) <= 0.35 else 0.0
            po, to = float(probs[ri]), t_s

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for ri, cid, fid, t_s, px in meta:
            sc = float(probs[ri])
            thr = thr_sm if px < 60 else thr_big
            sp = int(sc >= thr)
            if sp and drop_r > 0 and (drop_all or px >= 60) and prev_arr[ri] > thr and sc < drop_r * prev_arr[ri]:
                sp = 0
            if use_audio and vad_cut > 0 and vad_now[ri] < vad_cut:
                sp = 0
            w.writerow([cid, f"{t_s:.2f}", fid, sp, f"{sc:.5f}"])
    print(f"\n=== OFFICIAL TEST [{tag}] (sm={thr_sm} big={thr_big} dr={drop_r} vad={vad_cut}) ===", flush=True)
    cmd = [sys.executable, "chatty-cv-test/tools/metrics.py", "asd",
           "chatty-cv-test/data/asd/test/faces.csv", str(out_csv)]
    if not use_audio: cmd.append("--video-only")
    subprocess.run(cmd, check=False)

def main():
    out = Path("work/models_asd_v6")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # 1. Load 89 clean AVA films + 12 dev films (STRICTLY 0% test!)
    tr_arrays, tr_segs, has_vad, tot_rows = load_ava_pool(Path("work/ava_pool"))
    dev_arrays, dev_segs, dev_meta, dev_y, dev_vad = load_dev_cache(Path("work/asd_cache_dev"))
    dev_fi = len(tr_arrays)
    all_arrays = tr_arrays + dev_arrays
    # Upsample dev 2x so exact robot/task domain is ~16% of every epoch!
    dev_segs_shifted = [(dev_fi, s[1]) for s in dev_segs]
    all_segs = tr_segs + dev_segs_shifted + dev_segs_shifted
    print(f"[asd-v6] Pool: {len(tr_arrays)} AVA ({sum(has_vad)} w/VAD, {tot_rows} rows) + 12 dev ({len(dev_y)} rows, 2x) | 0% test!")

    # 2. Fine-tune all 3 diverse backbones with transition-weighted BCE!
    mS_av = finetune_v6(CausalSyncASDV4(True),  "work/models_asd_v4/av/best.pt", out / "small_av.pt", True,  all_arrays, all_segs, epochs=5, bs=32, lr=2.5e-4, tag="small_av")
    mS_v  = finetune_v6(CausalSyncASDV4(False), "work/models_asd_v4/v/best.pt",  out / "small_v.pt",  False, all_arrays, all_segs, epochs=5, bs=32, lr=2.5e-4, tag="small_v")
    mL_av = finetune_v6(CausalSyncASDV5("mobilenetv3_large_100", True),  "work/models_asd_v5/large_av/best.pt", out / "large_av.pt", True,  all_arrays, all_segs, epochs=5, bs=28, lr=2.2e-4, tag="large_av")
    mL_v  = finetune_v6(CausalSyncASDV5("mobilenetv3_large_100", False), "work/models_asd_v5/large_v/best.pt",  out / "large_v.pt",  False, all_arrays, all_segs, epochs=5, bs=28, lr=2.2e-4, tag="large_v")
    mR_av = finetune_v6(CausalSyncASDV5("resnet18d", True),  "work/models_asd_v5/res18_av/best.pt", out / "res18_av.pt", True,  all_arrays, all_segs, epochs=5, bs=28, lr=2.0e-4, tag="res18_av")
    mR_v  = finetune_v6(CausalSyncASDV5("resnet18d", False), "work/models_asd_v5/res18_v/best.pt",  out / "res18_v.pt",  False, all_arrays, all_segs, epochs=5, bs=28, lr=2.0e-4, tag="res18_v")

    # 3. Extract predictions on 59 VAD AVA films + 12 dev films (Stage-2 train) & TEST (strictly inference!)
    vad_fis = [i for i, hv in enumerate(has_vad) if hv]
    sub_segs = [s for s in tr_segs if has_vad[s[0]]] + dev_segs_shifted
    print("\nRunning v6 inference on 59 VAD AVA + 12 dev films for Stage-2 LR (pure JSON)...", flush=True)
    pS_av = predict_segs(mS_av, all_arrays, sub_segs, device)
    pS_v  = predict_segs(mS_v,  all_arrays, sub_segs, device)
    pL_av = predict_segs(mL_av, all_arrays, sub_segs, device)
    pL_v  = predict_segs(mL_v,  all_arrays, sub_segs, device)
    pR_av = predict_segs(mR_av, all_arrays, sub_segs, device)
    pR_v  = predict_segs(mR_v,  all_arrays, sub_segs, device)

    tst_arrays, tst_segs, tst_meta, tst_vad = load_test_cache(Path("work/asd_cache_test"))
    print("Running v6 inference on TEST (12,940 rows)...", flush=True)
    tS_av = predict_segs(mS_av, tst_arrays, tst_segs, device)[0]
    tS_v  = predict_segs(mS_v,  tst_arrays, tst_segs, device)[0]
    tL_av = predict_segs(mL_av, tst_arrays, tst_segs, device)[0]
    tL_v  = predict_segs(mL_v,  tst_arrays, tst_segs, device)[0]
    tR_av = predict_segs(mR_av, tst_arrays, tst_segs, device)[0]
    tR_v  = predict_segs(mR_v,  tst_arrays, tst_segs, device)[0]

    np.save(out / "test_raw_S_av.npy", tS_av); np.save(out / "test_raw_S_v.npy", tS_v)
    np.save(out / "test_raw_L_av.npy", tL_av); np.save(out / "test_raw_L_v.npy", tL_v)
    np.save(out / "test_raw_R_av.npy", tR_av); np.save(out / "test_raw_R_v.npy", tR_v)

    # Build Stage-2 features for BOTH ENS3 (small+large+res18) and FAST ENS2 (small+large)
    pool_files = sorted(Path("work/ava_pool").glob("*.npz"))
    dev_ts = np.array([m[3] for m in dev_meta], np.float32)
    dev_px = np.array([m[4] for m in dev_meta], np.float32)
    dev_gk = [(m[1], m[2]) for m in dev_meta]
    tst_ts = np.array([m[3] for m in tst_meta], np.float32)
    tst_px = np.array([m[4] for m in tst_meta], np.float32)
    tst_gk = [(m[1], m[2]) for m in tst_meta]

    for ens_tag, fi_av, fi_v, t_av_l, t_v_l in [
        ("ENS3", lambda fi: [pS_av[fi], pL_av[fi], pR_av[fi]], lambda fi: [pS_v[fi], pL_v[fi], pR_v[fi]], [tS_av, tL_av, tR_av], [tS_v, tL_v, tR_v]),
        ("ENS2", lambda fi: [pS_av[fi], pL_av[fi]],            lambda fi: [pS_v[fi], pL_v[fi]],            [tS_av, tL_av],        [tS_v, tL_v]),
    ]:
        Xs_av, Xs_v, ys_all = [], [], []
        for fi in vad_fis:
            z = np.load(pool_files[fi])
            _, _, y_f, vad_f, ts_f, px_f = tr_arrays[fi]
            gk_f = [(fi, int(e)) for e in z["ent"]]
            Xs_av.append(build_s2_v6(fi_av(fi), fi_v(fi), vad_f, ts_f, px_f, gk_f, True))
            Xs_v.append(build_s2_v6(fi_av(fi),  fi_v(fi), vad_f, ts_f, px_f, gk_f, False))
            ys_all.append(y_f)
        # Add 1x dev (13,878 rows)
        Xs_av.append(build_s2_v6(fi_av(dev_fi), fi_v(dev_fi), dev_vad, dev_ts, dev_px, dev_gk, True))
        Xs_v.append(build_s2_v6(fi_av(dev_fi),  fi_v(dev_fi), dev_vad, dev_ts, dev_px, dev_gk, False))
        ys_all.append(dev_y)

        Xtr_av = np.concatenate(Xs_av); Xtr_v = np.concatenate(Xs_v); ytr = np.concatenate(ys_all)
        Xte_av = build_s2_v6(t_av_l, t_v_l, tst_vad, tst_ts, tst_px, tst_gk, True)
        Xte_v  = build_s2_v6(t_av_l, t_v_l, tst_vad, tst_ts, tst_px, tst_gk, False)

        for mod, Xtr, Xte, is_av in [("av", Xtr_av, Xte_av, True), ("v", Xtr_v, Xte_v, False)]:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(alpha=15.0, max_iter=500))
            pipe.fit(Xtr, ytr)
            sc, lr = pipe.steps[0][1], pipe.steps[1][1]
            json.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                       "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
                      open(out / f"s2_{ens_tag}_{mod}.json", "w"))
            pt = pipe.predict_proba(Xte)[:, 1]
            np.save(out / f"test_{ens_tag}_{mod}.npy", pt)
            if is_av:
                apply_and_score(tst_meta, pt, tst_vad[:, -1], True, out / f"test_{ens_tag}_av.csv",
                                f"v6_{ens_tag}_av", thr_sm=0.14, thr_big=0.25, drop_r=0.72, drop_all=False, vad_cut=0.14)
            else:
                apply_and_score(tst_meta, pt, tst_vad[:, -1], False, out / f"test_{ens_tag}_v.csv",
                                f"v6_{ens_tag}_v", thr_sm=0.20, thr_big=0.34, drop_r=0.88, drop_all=True, vad_cut=0.0)

if __name__ == "__main__":
    main()
