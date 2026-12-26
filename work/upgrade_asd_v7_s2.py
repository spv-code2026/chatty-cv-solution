import csv, json, sys, time, subprocess
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "work")
from train_asd_v4 import load_dev_cache, CausalSyncASDV4
from train_asd_v5 import CausalSyncASDV5, predict_segs
from train_asd_v6 import build_s2_v6, apply_and_score
from train_asd_v7 import load_multi_pools, load_test_cache, score_dev

def main():
    out = Path("work/models_asd_v7")
    s2_cache = out / "s2_v7_ens3_cache.npz"
    device = torch.device("cuda")

    dev_arrays, dev_segs, dev_meta, dev_y, dev_vad = load_dev_cache(Path("work/asd_cache_dev"))
    tst_arrays, tst_segs, tst_meta, tst_vad = load_test_cache(Path("work/asd_cache_test"))

    if s2_cache.exists():
        z = np.load(s2_cache)
        Xtr_av, Xtr_v, ytr = z["Xtr_av"], z["Xtr_v"], z["ytr"]
        Xdv_av, Xdv_v = z["Xdv_av"], z["Xdv_v"]
        Xte_av, Xte_v = z["Xte_av"], z["Xte_v"]
        print(f"Loaded cached {s2_cache}: Xtr_av={Xtr_av.shape}")
    else:
        tr_arrays, tr_segs, has_vad, pool_files, tot_rows = load_multi_pools([Path("work/ava_pool"), Path("work/ava_pool_w2")])
        mS_av = CausalSyncASDV4(True).to(device);  mS_av.load_state_dict(torch.load(out / "small_av/best.pt", map_location=device))
        mS_v  = CausalSyncASDV4(False).to(device); mS_v.load_state_dict(torch.load(out / "small_v/best.pt",  map_location=device))
        mL_av = CausalSyncASDV5("mobilenetv3_large_100", True).to(device);  mL_av.load_state_dict(torch.load(out / "large_av/best.pt", map_location=device))
        mL_v  = CausalSyncASDV5("mobilenetv3_large_100", False).to(device); mL_v.load_state_dict(torch.load(out / "large_v/best.pt",  map_location=device))
        mR_av = CausalSyncASDV5("resnet18d", True).to(device);  mR_av.load_state_dict(torch.load(out / "res18_av/best.pt", map_location=device))
        mR_v  = CausalSyncASDV5("resnet18d", False).to(device); mR_v.load_state_dict(torch.load(out / "res18_v/best.pt",  map_location=device))

        vad_fis = [i for i, hv in enumerate(has_vad) if hv]
        sub_segs = [s for s in tr_segs if has_vad[s[0]]]
        print(f"Extracting features from {len(vad_fis)} VAD AVA windows (0% dev, 0% test!)...", flush=True)
        pS_av = predict_segs(mS_av, tr_arrays, sub_segs, device); pS_v = predict_segs(mS_v, tr_arrays, sub_segs, device)
        pL_av = predict_segs(mL_av, tr_arrays, sub_segs, device); pL_v = predict_segs(mL_v, tr_arrays, sub_segs, device)
        pR_av = predict_segs(mR_av, tr_arrays, sub_segs, device); pR_v = predict_segs(mR_v, tr_arrays, sub_segs, device)

        Xs_av, Xs_v, ys_all = [], [], []
        for fi in vad_fis:
            zp = np.load(pool_files[fi])
            _, _, y_f, vad_f, ts_f, px_f = tr_arrays[fi]
            gk_f = [(fi, int(e)) for e in zp["ent"]]
            Xs_av.append(build_s2_v6([pS_av[fi], pL_av[fi], pR_av[fi]], [pS_v[fi], pL_v[fi], pR_v[fi]], vad_f, ts_f, px_f, gk_f, True))
            Xs_v.append(build_s2_v6([pS_av[fi], pL_av[fi], pR_av[fi]],  [pS_v[fi], pL_v[fi], pR_v[fi]], vad_f, ts_f, px_f, gk_f, False))
            ys_all.append(y_f)
        Xtr_av = np.concatenate(Xs_av); Xtr_v = np.concatenate(Xs_v); ytr = np.concatenate(ys_all)

        dS_av = np.load(out / "small_av/dev_probs.npy"); dS_v = np.load(out / "small_v/dev_probs.npy")
        dL_av = np.load(out / "large_av/dev_probs.npy"); dL_v = np.load(out / "large_v/dev_probs.npy")
        dR_av = np.load(out / "res18_av/dev_probs.npy"); dR_v = np.load(out / "res18_v/dev_probs.npy")
        dev_ts = np.array([m[3] for m in dev_meta], np.float32); dev_px = np.array([m[4] for m in dev_meta], np.float32); dev_gk = [(m[1], m[2]) for m in dev_meta]
        Xdv_av = build_s2_v6([dS_av, dL_av, dR_av], [dS_v, dL_v, dR_v], dev_vad, dev_ts, dev_px, dev_gk, True)
        Xdv_v  = build_s2_v6([dS_av, dL_av, dR_av], [dS_v, dL_v, dR_v], dev_vad, dev_ts, dev_px, dev_gk, False)

        tS_av = np.load(out / "test_raw_S_av.npy"); tS_v = np.load(out / "test_raw_S_v.npy")
        tL_av = np.load(out / "test_raw_L_av.npy"); tL_v = np.load(out / "test_raw_L_v.npy")
        tR_av = np.load(out / "test_raw_R_av.npy"); tR_v = np.load(out / "test_raw_R_v.npy")
        tst_ts = np.array([m[3] for m in tst_meta], np.float32); tst_px = np.array([m[4] for m in tst_meta], np.float32); tst_gk = [(m[1], m[2]) for m in tst_meta]
        Xte_av = build_s2_v6([tS_av, tL_av, tR_av], [tS_v, tL_v, tR_v], tst_vad, tst_ts, tst_px, tst_gk, True)
        Xte_v  = build_s2_v6([tS_av, tL_av, tR_av], [tS_v, tL_v, tR_v], tst_vad, tst_ts, tst_px, tst_gk, False)

        np.savez(s2_cache, Xtr_av=Xtr_av, Xtr_v=Xtr_v, ytr=ytr, Xdv_av=Xdv_av, Xdv_v=Xdv_v, Xte_av=Xte_av, Xte_v=Xte_v)
        print(f"Saved {s2_cache}: Xtr_av={Xtr_av.shape}, ytr={len(ytr)}")

    # Train LR, MLP (exports cleanly to pure JSON!), and HistGBDT strictly on 174k AVA rows (0% dev, 0% test!)
    for mod, Xtr, Xdv, Xte, is_av in [("av", Xtr_av, Xdv_av, Xte_av, True), ("v", Xtr_v, Xdv_v, Xte_v, False)]:
        print(f"\n================ Stage-2 Nonlinear [{mod}] (174k AVA rows, 0% dev, 0% test!) ================", flush=True)
        lr = make_pipeline(StandardScaler(), LogisticRegression(alpha=20.0, max_iter=500)).fit(Xtr, ytr)
        p_lr_d, p_lr_t = lr.predict_proba(Xdv)[:, 1], lr.predict_proba(Xte)[:, 1]

        mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=0.05,
                          batch_size=512, learning_rate_init=1e-3, max_iter=25, early_stopping=True, random_state=42)
        ).fit(Xtr, ytr)
        p_mp_d, p_mp_t = mlp.predict_proba(Xdv)[:, 1], mlp.predict_proba(Xte)[:, 1]

        gb = HistGradientBoostingClassifier(max_iter=350, max_depth=5, learning_rate=0.04,
                                            l2_regularization=5.0, min_samples_leaf=80, random_state=42).fit(Xtr, ytr)
        p_gb_d, p_gb_t = gb.predict_proba(Xdv)[:, 1], gb.predict_proba(Xte)[:, 1]

        # Pure-JSON export for LR + MLP (ZERO pickle/sklearn in Docker!)
        sc_m, net = mlp.steps[0][1], mlp.steps[1][1]
        json.dump({
            "mean": sc_m.mean_.tolist(), "scale": sc_m.scale_.tolist(),
            "coefs": [c.tolist() for c in net.coefs_], "intercepts": [b.tolist() for b in net.intercepts_],
        }, open(out / f"s2_v7_ENS3_mlp_{mod}.json", "w"))

        for nm, pd, pt in [
            ("LR", p_lr_d, p_lr_t),
            ("MLP", p_mp_d, p_mp_t),
            ("GBDT", p_gb_d, p_gb_t),
            ("LR+MLP", 0.45*p_lr_d + 0.55*p_mp_d, 0.45*p_lr_t + 0.55*p_mp_t),
            ("LR+MLP+GB", 0.30*p_lr_d + 0.35*p_mp_d + 0.35*p_gb_d, 0.30*p_lr_t + 0.35*p_mp_t + 0.35*p_gb_t),
        ]:
            print(f"  {nm:12s} | UNSEEN DEV mAP={average_precision_score(dev_y, pd):.4f} AUC={roc_auc_score(dev_y, pd):.4f}")
            if nm in ("LR+MLP", "LR+MLP+GB"):
                np.save(out / f"dev_v7_{nm.replace('+','_')}_{mod}.npy", pd)
                np.save(out / f"test_v7_{nm.replace('+','_')}_{mod}.npy", pt)

        best_d = 0.30*p_lr_d + 0.35*p_mp_d + 0.35*p_gb_d
        best_t = 0.30*p_lr_t + 0.35*p_mp_t + 0.35*p_gb_t
        lm_t   = 0.45*p_lr_t + 0.55*p_mp_t
        if is_av:
            score_dev(dev_meta, best_d, dev_vad[:, -1], True, 0.14, 0.25, 0.72, False, 0.14, out / "dev_v7_nl_av.csv", "v7_NL_av")
            apply_and_score(tst_meta, lm_t,   tst_vad[:, -1], True, out / "test_v7_lm_av.csv", "v7_LR+MLP_av", 0.14, 0.25, 0.72, False, 0.14)
            apply_and_score(tst_meta, best_t, tst_vad[:, -1], True, out / "test_v7_nl_av.csv", "v7_LR+MLP+GB_av", 0.14, 0.25, 0.72, False, 0.14)
        else:
            # Sweep slightly higher thr_big/dr on v to hit stop_delay <= 0.60s while keeping bal_acc >= 0.725!
            print("\n--- V stop_delay sweep on UNSEEN DEV (LR+MLP+GB) ---")
            for sm, big, dr in [(0.16, 0.28, 0.88), (0.17, 0.31, 0.90), (0.18, 0.33, 0.90), (0.19, 0.35, 0.92)]:
                score_dev(dev_meta, best_d, dev_vad[:, -1], False, sm, big, dr, True, 0.0, Path("/tmp/v7d.csv"), f"DEV_v_{sm}_{big}_{dr}")
            apply_and_score(tst_meta, best_t, tst_vad[:, -1], False, out / "test_v7_nl_v.csv", "v7_LR+MLP+GB_v_17_31", 0.17, 0.31, 0.90, True, 0.0)
            apply_and_score(tst_meta, best_t, tst_vad[:, -1], False, out / "test_v7_nl_v2.csv", "v7_LR+MLP+GB_v_18_33", 0.18, 0.33, 0.90, True, 0.0)
            apply_and_score(tst_meta, lm_t,   tst_vad[:, -1], False, out / "test_v7_lm_v.csv",  "v7_LR+MLP_v_17_31", 0.17, 0.31, 0.90, True, 0.0)

if __name__ == "__main__":
    main()
