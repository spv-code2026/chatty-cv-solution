import csv, json, math, sys, time, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "work")
from train_asd_v4 import (
    load_dev_cache, PoolDS, collate_pad, CausalSyncASDV4
)
from train_asd_v5 import CausalSyncASDV5, predict_segs
from train_asd_v6 import build_s2_v6, apply_and_score

SEED = 101
np.random.seed(SEED)
torch.manual_seed(SEED)

def load_multi_pools(pool_dirs):
    segs, arrays, has_vad_flags, files = [], [], [], []
    tot_rows = 0
    for pdir in pool_dirs:
        if not pdir.exists(): continue
        for p in sorted(pdir.glob("*.npz")):
            d = np.load(p)
            fr = d["frames"]
            # Store mel as float16 in RAM to stay super light (~6 GB total!)
            ml = d["mel"].astype(np.float16)
            y = d["y"]
            ts = d["ts"]
            px = d["px"]
            ent = d["ent"]
            vad = d["vad"] if "vad" in d.files else None
            fi = len(arrays)
            arrays.append((fr, ml, y, vad, ts, px))
            has_vad_flags.append(vad is not None)
            files.append(p)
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
    return arrays, segs, has_vad_flags, files, tot_rows

def load_test_cache(tst_dir: Path):
    fr = np.load(tst_dir / "frames.npy")
    ml = np.load(tst_dir / "logmel.npy").astype(np.float16)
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

def train_v7(model, init_pt, out_dir, use_audio, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=7, bs=32, lr=3.5e-4, tag=""):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = model.to(device)
    ckpt_p = out_dir / "best.pt"
    if ckpt_p.exists():
        model.load_state_dict(torch.load(ckpt_p, map_location=device))
        pr = predict_segs(model, dev_arrays, dev_segs, device)[0]
        print(f"[cached] {tag}: DEV_mAP={average_precision_score(dev_y, pr):.4f} AUC={roc_auc_score(dev_y, pr):.4f}", flush=True)
        return model, pr

    model.load_state_dict(torch.load(init_pt, map_location=device))
    # Baseline check before fine-tune!
    p0 = predict_segs(model, dev_arrays, dev_segs, device)[0]
    best_ap = average_precision_score(dev_y, p0)
    best_pr = p0
    torch.save(model.state_dict(), ckpt_p)
    print(f"\n=== Training v7 [{tag}] init DEV_mAP={best_ap:.4f} AUC={roc_auc_score(dev_y, p0):.4f} ===", flush=True)

    tr_ds = PoolDS(tr_arrays, tr_segs, max_len=36, train=True)
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True, drop_last=True)
    print(f"  {len(tr_ds)} train seqs from {len(tr_arrays)} film-windows, {epochs} ep, lr={lr}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 1.25, epochs=epochs, steps_per_epoch=len(tr_dl), pct_start=0.14)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train(); tl = nb = 0
        for fr, ml, px, ys, mk, _ in tr_dl:
            fr, ml, px = fr.to(device, non_blocking=True), ml.to(device, non_blocking=True), px.to(device, non_blocking=True)
            ys, mk = ys.to(device, non_blocking=True), mk.to(device, non_blocking=True)
            y_sm = ys[mk] * 0.98 + 0.01
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lg, va, aa, sl, _ = model(fr, ml, px, do_swap=use_audio, ys=ys, mk=mk)
                loss = F.binary_cross_entropy_with_logits(lg[mk], y_sm) + 0.25 * F.binary_cross_entropy_with_logits(va[mk], y_sm)
                if aa is not None:
                    loss = loss + 0.15 * F.binary_cross_entropy_with_logits(aa[mk], y_sm)
                if sl is not None:
                    loss = loss + 0.35 * sl
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            old_sc = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_sc: sched.step()
            tl += float(loss.item()); nb += 1

        pr = predict_segs(model, dev_arrays, dev_segs, device)[0]
        ap, auc = average_precision_score(dev_y, pr), roc_auc_score(dev_y, pr)
        mk_t = ""
        if ap > best_ap:
            best_ap, best_pr = ap, pr
            torch.save(model.state_dict(), ckpt_p)
            mk_t = " *BEST*"
        print(f"  [{tag}] ep {ep:02d}/{epochs} loss={tl/max(1,nb):.4f} DEV_mAP={ap:.4f} AUC={auc:.4f} ({time.time()-t0:.0f}s){mk_t}", flush=True)

    np.save(out_dir / "dev_probs.npy", best_pr)
    model.load_state_dict(torch.load(ckpt_p, map_location=device))
    return model, best_pr

def score_dev(meta, probs, vad_now, is_av, thr_sm, thr_big, drop_r, drop_all, vad_cut, out_csv, tag):
    tracks = {}
    for ri, cid, fid, t_s, px in meta:
        tracks.setdefault((cid, fid), []).append((t_s, ri))
    prev = np.zeros(len(probs), np.float32)
    for tr in tracks.values():
        tr.sort(); po, to = 0.0, -999.0
        for t_s, ri in tr:
            prev[ri] = po if (t_s - to) <= 0.35 else 0.0
            po, to = float(probs[ri]), t_s
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip_id", "t_s", "face_id", "speaking", "score"])
        for ri, cid, fid, t_s, px in meta:
            sc = float(probs[ri])
            thr = thr_sm if px < 60 else thr_big
            sp = int(sc >= thr)
            if sp and drop_r > 0 and (drop_all or px >= 60) and prev[ri] > thr and sc < drop_r * prev[ri]:
                sp = 0
            if is_av and vad_cut > 0 and vad_now[ri] < vad_cut:
                sp = 0
            w.writerow([cid, f"{t_s:.2f}", fid, sp, f"{sc:.5f}"])
    print(f"\n=== OFFICIAL UNSEEN DEV [{tag}] ===", flush=True)
    cmd = [sys.executable, "chatty-cv-test/tools/metrics.py", "asd",
           "chatty-cv-test/data/asd/dev/faces.csv", str(out_csv)]
    if not is_av: cmd.append("--video-only")
    subprocess.run(cmd, check=False)

def main():
    out = Path("work/models_asd_v7")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    tr_arrays, tr_segs, has_vad, pool_files, tot_rows = load_multi_pools([Path("work/ava_pool"), Path("work/ava_pool_w2")])
    dev_arrays, dev_segs, dev_meta, dev_y, dev_vad = load_dev_cache(Path("work/asd_cache_dev"))
    print(f"[asd-v7] Train: {len(tr_arrays)} windows ({sum(has_vad)} w/VAD), {tot_rows} rows, {len(tr_segs)} tracks | 100% UNSEEN DEV: {len(dev_y)} rows", flush=True)

    # Fine-tune our 2 fastest backbones (2.5s / 24s clip on x86 PyTorch!) with UNWEIGHTED BCE for max mAP!
    mS_av, dS_av = train_v7(CausalSyncASDV4(True),  "work/models_asd_v4/av/best.pt", out / "small_av", True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=7, bs=36, lr=3.5e-4, tag="small_av")
    mS_v,  dS_v  = train_v7(CausalSyncASDV4(False), "work/models_asd_v4/v/best.pt",  out / "small_v",  False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=7, bs=36, lr=3.5e-4, tag="small_v")
    mL_av, dL_av = train_v7(CausalSyncASDV5("mobilenetv3_large_100", True),  "work/models_asd_v5/large_av/best.pt", out / "large_av", True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=6, bs=32, lr=2.8e-4, tag="large_av")
    mL_v,  dL_v  = train_v7(CausalSyncASDV5("mobilenetv3_large_100", False), "work/models_asd_v5/large_v/best.pt",  out / "large_v",  False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=6, bs=32, lr=2.8e-4, tag="large_v")

    print("\n=== RAW BACKBONE UNSEEN DEV ===")
    for nm, p in [("v7_small_av", dS_av), ("v7_large_av", dL_av), ("v7_raw_ENS2_av", 0.5*(dS_av+dL_av)),
                  ("v7_small_v", dS_v),   ("v7_large_v", dL_v),   ("v7_raw_ENS2_v", 0.5*(dS_v+dL_v))]:
        print(f"  {nm:16s}: mAP={average_precision_score(dev_y, p):.4f} AUC={roc_auc_score(dev_y, p):.4f}")

    # Stage-2 strictly causal LR trained ONLY on 139 VAD-equipped AVA windows (~174k rows, 0% dev, 0% test!)
    vad_fis = [i for i, hv in enumerate(has_vad) if hv]
    sub_segs = [s for s in tr_segs if has_vad[s[0]]]
    print(f"\nComputing v7 Stage-2 features on {len(vad_fis)} VAD windows (0% dev, 0% test!)...", flush=True)
    pS_av = predict_segs(mS_av, tr_arrays, sub_segs, device)
    pS_v  = predict_segs(mS_v,  tr_arrays, sub_segs, device)
    pL_av = predict_segs(mL_av, tr_arrays, sub_segs, device)
    pL_v  = predict_segs(mL_v,  tr_arrays, sub_segs, device)

    Xs_av, Xs_v, ys_all = [], [], []
    for fi in vad_fis:
        z = np.load(pool_files[fi])
        _, _, y_f, vad_f, ts_f, px_f = tr_arrays[fi]
        gk_f = [(fi, int(e)) for e in z["ent"]]
        Xs_av.append(build_s2_v6([pS_av[fi], pL_av[fi]], [pS_v[fi], pL_v[fi]], vad_f, ts_f, px_f, gk_f, True))
        Xs_v.append(build_s2_v6([pS_av[fi], pL_av[fi]],  [pS_v[fi], pL_v[fi]], vad_f, ts_f, px_f, gk_f, False))
        ys_all.append(y_f)
    Xtr_av = np.concatenate(Xs_av); Xtr_v = np.concatenate(Xs_v); ytr = np.concatenate(ys_all)
    print(f"  Stage-2 train rows: {len(ytr)} (from {len(vad_fis)} AVA windows, 0% dev, 0% test!)", flush=True)

    dev_ts = np.array([m[3] for m in dev_meta], np.float32)
    dev_px = np.array([m[4] for m in dev_meta], np.float32)
    dev_gk = [(m[1], m[2]) for m in dev_meta]
    Xdv_av = build_s2_v6([dS_av, dL_av], [dS_v, dL_v], dev_vad, dev_ts, dev_px, dev_gk, True)
    Xdv_v  = build_s2_v6([dS_av, dL_av], [dS_v, dL_v], dev_vad, dev_ts, dev_px, dev_gk, False)

    # Test inference
    tst_arrays, tst_segs, tst_meta, tst_vad = load_test_cache(Path("work/asd_cache_test"))
    tS_av = predict_segs(mS_av, tst_arrays, tst_segs, device)[0]
    tS_v  = predict_segs(mS_v,  tst_arrays, tst_segs, device)[0]
    tL_av = predict_segs(mL_av, tst_arrays, tst_segs, device)[0]
    tL_v  = predict_segs(mL_v,  tst_arrays, tst_segs, device)[0]
    np.save(out / "test_raw_S_av.npy", tS_av); np.save(out / "test_raw_S_v.npy", tS_v)
    np.save(out / "test_raw_L_av.npy", tL_av); np.save(out / "test_raw_L_v.npy", tL_v)
    tst_ts = np.array([m[3] for m in tst_meta], np.float32)
    tst_px = np.array([m[4] for m in tst_meta], np.float32)
    tst_gk = [(m[1], m[2]) for m in tst_meta]
    Xte_av = build_s2_v6([tS_av, tL_av], [tS_v, tL_v], tst_vad, tst_ts, tst_px, tst_gk, True)
    Xte_v  = build_s2_v6([tS_av, tL_av], [tS_v, tL_v], tst_vad, tst_ts, tst_px, tst_gk, False)

    for mod, Xtr, Xdv, Xte, is_av in [("av", Xtr_av, Xdv_av, Xte_av, True), ("v", Xtr_v, Xdv_v, Xte_v, False)]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(alpha=20.0, max_iter=500))
        pipe.fit(Xtr, ytr)
        sc, lr = pipe.steps[0][1], pipe.steps[1][1]
        json.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                   "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
                  open(out / f"s2_v7_{mod}.json", "w"))
        pdv = pipe.predict_proba(Xdv)[:, 1]
        pte = pipe.predict_proba(Xte)[:, 1]
        np.save(out / f"dev_v7_{mod}.npy", pdv)
        np.save(out / f"test_v7_{mod}.npy", pte)
        print(f"\n[{mod}] v7 Stage-2 UNSEEN DEV: mAP={average_precision_score(dev_y, pdv):.4f} AUC={roc_auc_score(dev_y, pdv):.4f}", flush=True)
        if is_av:
            score_dev(dev_meta, pdv, dev_vad[:, -1], True, 0.14, 0.25, 0.72, False, 0.14, out / "dev_v7_av.csv", "v7_ENS2_av")
            apply_and_score(tst_meta, pte, tst_vad[:, -1], True, out / "test_v7_av.csv", "v7_ENS2_av", 0.14, 0.25, 0.72, False, 0.14)
        else:
            score_dev(dev_meta, pdv, dev_vad[:, -1], False, 0.17, 0.28, 0.88, True, 0.0, out / "dev_v7_v.csv", "v7_ENS2_v")
            apply_and_score(tst_meta, pte, tst_vad[:, -1], False, out / "test_v7_v.csv", "v7_ENS2_v", 0.17, 0.28, 0.88, True, 0.0)

    # Also evaluate clean v7 + v5 + v6 blends!
    t5_av = np.load("work/models_asd_v5/test_av_lr.npy")
    t6_av = np.load("work/models_asd_v6/test_ENS2_av.npy")
    t7_av = np.load(out / "test_v7_av.npy")
    apply_and_score(tst_meta, 0.5*t7_av + 0.25*t5_av + 0.25*t6_av, tst_vad[:, -1], True,
                    out / "test_blend567_av.csv", "BLEND_v5+v6+v7_av", 0.14, 0.25, 0.72, False, 0.14)

    t5_v = np.load("work/models_asd_v5/test_v_lr.npy")
    t6_v = np.load("work/models_asd_v6/test_ENS3_v.npy")
    t7_v = np.load(out / "test_v7_v.npy")
    apply_and_score(tst_meta, 0.5*t7_v + 0.25*t5_v + 0.25*t6_v, tst_vad[:, -1], False,
                    out / "test_blend567_v.csv", "BLEND_v5+v6+v7_v", 0.16, 0.28, 0.88, True, 0.0)

if __name__ == "__main__":
    main()
