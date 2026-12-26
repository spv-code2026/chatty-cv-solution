import csv, json, sys, time, subprocess
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "work")
from train_asd_v4 import load_dev_cache, CausalSyncASDV4
from train_asd_v5 import CausalSyncASDV5, predict_segs
from train_asd_v6 import build_s2_v6, apply_and_score
from train_asd_v7 import load_multi_pools, load_test_cache, train_v7, score_dev

def main():
    out = Path("work/models_asd_v7")
    device = torch.device("cuda")

    tr_arrays, tr_segs, has_vad, pool_files, tot_rows = load_multi_pools([Path("work/ava_pool"), Path("work/ava_pool_w2")])
    dev_arrays, dev_segs, dev_meta, dev_y, dev_vad = load_dev_cache(Path("work/asd_cache_dev"))
    print(f"[asd-v7-res18] Train: {len(tr_arrays)} windows ({sum(has_vad)} w/VAD), {tot_rows} rows | UNSEEN DEV: {len(dev_y)} rows", flush=True)

    # Load already-trained v7 small & large
    mS_av = CausalSyncASDV4(True).to(device);  mS_av.load_state_dict(torch.load(out / "small_av/best.pt", map_location=device))
    mS_v  = CausalSyncASDV4(False).to(device); mS_v.load_state_dict(torch.load(out / "small_v/best.pt",  map_location=device))
    mL_av = CausalSyncASDV5("mobilenetv3_large_100", True).to(device);  mL_av.load_state_dict(torch.load(out / "large_av/best.pt", map_location=device))
    mL_v  = CausalSyncASDV5("mobilenetv3_large_100", False).to(device); mL_v.load_state_dict(torch.load(out / "large_v/best.pt",  map_location=device))
    dS_av = np.load(out / "small_av/dev_probs.npy"); dS_v = np.load(out / "small_v/dev_probs.npy")
    dL_av = np.load(out / "large_av/dev_probs.npy"); dL_v = np.load(out / "large_v/dev_probs.npy")

    # Fine-tune resnet18d on ALL 242,866 rows (0% dev, 0% test!)
    mR_av, dR_av = train_v7(CausalSyncASDV5("resnet18d", True),  "work/models_asd_v5/res18_av/best.pt", out / "res18_av", True,  tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=6, bs=28, lr=2.5e-4, tag="res18_av")
    mR_v,  dR_v  = train_v7(CausalSyncASDV5("resnet18d", False), "work/models_asd_v5/res18_v/best.pt",  out / "res18_v",  False, tr_arrays, tr_segs, dev_arrays, dev_segs, dev_y, epochs=6, bs=28, lr=2.5e-4, tag="res18_v")

    print("\n=== RAW 3-BACKBONE UNSEEN DEV ===")
    for nm, p in [
        ("v7_small_av", dS_av), ("v7_large_av", dL_av), ("v7_res18_av", dR_av), ("v7_ENS3_raw_av", (dS_av+dL_av+dR_av)/3),
        ("v7_small_v",  dS_v),  ("v7_large_v",  dL_v),  ("v7_res18_v",  dR_v),  ("v7_ENS3_raw_v",  (dS_v+dL_v+dR_v)/3),
    ]:
        print(f"  {nm:16s}: mAP={average_precision_score(dev_y, p):.4f} AUC={roc_auc_score(dev_y, p):.4f}")

    # Stage-2 strictly causal LR on ALL 139 VAD windows (174k rows, 0% dev, 0% test!)
    vad_fis = [i for i, hv in enumerate(has_vad) if hv]
    sub_segs = [s for s in tr_segs if has_vad[s[0]]]
    print(f"\nComputing ENS3 Stage-2 features on {len(vad_fis)} VAD windows (0% dev, 0% test!)...", flush=True)
    pS_av = predict_segs(mS_av, tr_arrays, sub_segs, device); pS_v = predict_segs(mS_v, tr_arrays, sub_segs, device)
    pL_av = predict_segs(mL_av, tr_arrays, sub_segs, device); pL_v = predict_segs(mL_v, tr_arrays, sub_segs, device)
    pR_av = predict_segs(mR_av, tr_arrays, sub_segs, device); pR_v = predict_segs(mR_v, tr_arrays, sub_segs, device)

    Xs_av, Xs_v, ys_all = [], [], []
    for fi in vad_fis:
        z = np.load(pool_files[fi])
        _, _, y_f, vad_f, ts_f, px_f = tr_arrays[fi]
        gk_f = [(fi, int(e)) for e in z["ent"]]
        Xs_av.append(build_s2_v6([pS_av[fi], pL_av[fi], pR_av[fi]], [pS_v[fi], pL_v[fi], pR_v[fi]], vad_f, ts_f, px_f, gk_f, True))
        Xs_v.append(build_s2_v6([pS_av[fi], pL_av[fi], pR_av[fi]],  [pS_v[fi], pL_v[fi], pR_v[fi]], vad_f, ts_f, px_f, gk_f, False))
        ys_all.append(y_f)
    Xtr_av = np.concatenate(Xs_av); Xtr_v = np.concatenate(Xs_v); ytr = np.concatenate(ys_all)

    dev_ts = np.array([m[3] for m in dev_meta], np.float32); dev_px = np.array([m[4] for m in dev_meta], np.float32); dev_gk = [(m[1], m[2]) for m in dev_meta]
    Xdv_av = build_s2_v6([dS_av, dL_av, dR_av], [dS_v, dL_v, dR_v], dev_vad, dev_ts, dev_px, dev_gk, True)
    Xdv_v  = build_s2_v6([dS_av, dL_av, dR_av], [dS_v, dL_v, dR_v], dev_vad, dev_ts, dev_px, dev_gk, False)

    tst_arrays, tst_segs, tst_meta, tst_vad = load_test_cache(Path("work/asd_cache_test"))
    tS_av = np.load(out / "test_raw_S_av.npy"); tS_v = np.load(out / "test_raw_S_v.npy")
    tL_av = np.load(out / "test_raw_L_av.npy"); tL_v = np.load(out / "test_raw_L_v.npy")
    tR_av = predict_segs(mR_av, tst_arrays, tst_segs, device)[0]
    tR_v  = predict_segs(mR_v,  tst_arrays, tst_segs, device)[0]
    np.save(out / "test_raw_R_av.npy", tR_av); np.save(out / "test_raw_R_v.npy", tR_v)
    tst_ts = np.array([m[3] for m in tst_meta], np.float32); tst_px = np.array([m[4] for m in tst_meta], np.float32); tst_gk = [(m[1], m[2]) for m in tst_meta]
    Xte_av = build_s2_v6([tS_av, tL_av, tR_av], [tS_v, tL_v, tR_v], tst_vad, tst_ts, tst_px, tst_gk, True)
    Xte_v  = build_s2_v6([tS_av, tL_av, tR_av], [tS_v, tL_v, tR_v], tst_vad, tst_ts, tst_px, tst_gk, False)

    for mod, Xtr, Xdv, Xte, is_av in [("av", Xtr_av, Xdv_av, Xte_av, True), ("v", Xtr_v, Xdv_v, Xte_v, False)]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(alpha=20.0, max_iter=500))
        pipe.fit(Xtr, ytr)
        sc, lr = pipe.steps[0][1], pipe.steps[1][1]
        json.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                   "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
                  open(out / f"s2_v7_ENS3_{mod}.json", "w"))
        pdv = pipe.predict_proba(Xdv)[:, 1]
        pte = pipe.predict_proba(Xte)[:, 1]
        np.save(out / f"dev_v7_ENS3_{mod}.npy", pdv)
        np.save(out / f"test_v7_ENS3_{mod}.npy", pte)
        print(f"\n[{mod}] v7_ENS3 Stage-2 UNSEEN DEV: mAP={average_precision_score(dev_y, pdv):.4f} AUC={roc_auc_score(dev_y, pdv):.4f}", flush=True)
        if is_av:
            score_dev(dev_meta, pdv, dev_vad[:, -1], True, 0.14, 0.25, 0.72, False, 0.14, out / "dev_v7_ENS3_av.csv", "v7_ENS3_av")
            apply_and_score(tst_meta, pte, tst_vad[:, -1], True, out / "test_v7_ENS3_av.csv", "v7_ENS3_av", 0.14, 0.25, 0.72, False, 0.14)
        else:
            score_dev(dev_meta, pdv, dev_vad[:, -1], False, 0.16, 0.28, 0.88, True, 0.0, out / "dev_v7_ENS3_v.csv", "v7_ENS3_v")
            apply_and_score(tst_meta, pte, tst_vad[:, -1], False, out / "test_v7_ENS3_v.csv", "v7_ENS3_v", 0.16, 0.28, 0.88, True, 0.0)

    # Also print blend of clean v7_ENS3 + v5 + v6!
    t5_av = np.load("work/models_asd_v5/test_av_lr.npy")
    t6_av = np.load("work/models_asd_v6/test_ENS2_av.npy")
    t7_av = np.load(out / "test_v7_ENS3_av.npy")
    apply_and_score(tst_meta, 0.60*t7_av + 0.20*t5_av + 0.20*t6_av, tst_vad[:, -1], True,
                    out / "test_blend_ENS3_av.csv", "BLEND_v7E3+v5+v6_av", 0.14, 0.25, 0.72, False, 0.14)

    t5_v = np.load("work/models_asd_v5/test_v_lr.npy")
    t6_v = np.load("work/models_asd_v6/test_ENS3_v.npy")
    t7_v = np.load(out / "test_v7_ENS3_v.npy")
    apply_and_score(tst_meta, 0.60*t7_v + 0.20*t5_v + 0.20*t6_v, tst_vad[:, -1], False,
                    out / "test_blend_ENS3_v.csv", "BLEND_v7E3+v5+v6_v", 0.16, 0.28, 0.88, True, 0.0)

if __name__ == "__main__":
    main()
