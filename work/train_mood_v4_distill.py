import csv, json, os, sys, time, subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

CLASSES = ["calm", "happy", "sad", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG_SZ = 128
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

def robot_aug(im_rgb: np.ndarray, hard=True):
    # Wider robot_camera augmentations (blur, downscale, gain, wb, noise, JPEG-like)
    h, w = im_rgb.shape[:2]
    # Random crop margin (matches FairFace/CREMA-D face_shot variability)
    if np.random.rand() < 0.8:
        m = np.random.uniform(0.0, 0.14)
        x0 = int(w * np.random.uniform(0, m))
        y0 = int(h * np.random.uniform(0, m))
        x1 = int(w * (1.0 - np.random.uniform(0, m)))
        y1 = int(h * (1.0 - np.random.uniform(0, m)))
        if x1 - x0 >= 24 and y1 - y0 >= 24:
            im_rgb = im_rgb[y0:y1, x0:x1]
    if np.random.rand() < 0.5:
        im_rgb = im_rgb[:, ::-1].copy()
    if hard and np.random.rand() < 0.55:
        sz = int(np.random.choice([44, 56, 72, 96, 112]))
        im_rgb = cv2.resize(cv2.resize(im_rgb, (sz, sz), interpolation=cv2.INTER_AREA), (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR)
    else:
        im_rgb = cv2.resize(im_rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.35:
        ang = np.random.uniform(-12, 12)
        M = cv2.getRotationMatrix2D((IMG_SZ * 0.5, IMG_SZ * 0.5), ang, 1.0)
        im_rgb = cv2.warpAffine(im_rgb, M, (IMG_SZ, IMG_SZ), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.35:
        k = int(np.random.choice([3, 5]))
        im_rgb = cv2.GaussianBlur(im_rgb, (k, k), np.random.uniform(0.4, 1.2))
    im_f = im_rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.8:
        gain = np.random.uniform(0.72, 1.32)
        wb = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip(im_f * gain * wb + np.random.uniform(-0.08, 0.08), 0.0, 1.0)
    if np.random.rand() < 0.45:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.008, 0.032), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def to_tensor(im_f):
    return torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))

class PathDS(Dataset):
    def __init__(self, paths, labels, soft_probs=None, train=True):
        self.paths = paths
        self.labels = labels
        self.soft_probs = soft_probs
        self.train = train
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        bgr = cv2.imread(str(self.paths[i]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.train:
            im_f = robot_aug(rgb, hard=True)
        else:
            im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = to_tensor(im_f)
        if self.soft_probs is not None:
            return x, int(self.labels[i]), torch.from_numpy(self.soft_probs[i].astype(np.float32))
        return x, int(self.labels[i])

def load_fer_fast():
    import csv as _csv
    root = Path("work/fer_fast")
    paths, labels = [], []
    with open(root / "index.csv") as f:
        rows = list(_csv.reader(f))
    # Skip header if non-numeric label
    has_hdr = len(rows[0]) >= 2 and not rows[0][1].strip().isdigit() and rows[0][1].strip().lower() not in C2I
    data_rows = rows[1:] if has_hdr else rows
    for r in data_rows:
        if len(r) < 2: continue
        fn = r[0].strip()
        if not fn.endswith(".jpg"):
            fn = f"{int(fn):06d}.jpg" if fn.isdigit() else fn + ".jpg"
        fp = root / fn
        if not fp.exists():
            fp = root / f"{r[0].strip()}.jpg"
        v = r[1].strip()
        cls = int(v) if v.isdigit() else C2I.get(v.lower(), -1)
        if fp.exists() and 0 <= cls < 4:
            paths.append(fp); labels.append(cls)
    assert len(paths) > 30000, f"load_fer_fast only found {len(paths)} imgs! sample row={rows[:2]}"
    return paths, np.array(labels, dtype=np.int64)

def load_crema(split):
    sdir = Path(f"chatty-cv-test/data/mood/{split}")
    rows = list(csv.DictReader(open(sdir / "labels.csv")))
    id_k = [k for k in rows[0] if k in ("id", "image_id", "file", "filename")][0]
    y_k  = [k for k in rows[0] if k in ("mood", "emotion", "label")][0]
    paths = [sdir / "input/img" / f"{Path(r[id_k]).stem}.jpg" for r in rows]
    ids   = [Path(r[id_k]).stem for r in rows]
    y     = np.array([C2I[r[y_k]] for r in rows], dtype=np.int64)
    # Try actor column from labels.csv or sources.csv
    src_p = sdir / "sources.csv"
    actor_map = {}
    if src_p.exists():
        for sr in csv.DictReader(open(src_p)):
            sk = [k for k in sr if "id" in k or "file" in k][0]
            ak = [k for k in sr if "actor" in k or "speaker" in k or "subj" in k]
            if ak:
                actor_map[Path(sr[sk]).stem] = sr[ak[0]]
    groups = np.array([actor_map.get(i, r.get("actor", i)) for i, r in zip(ids, rows)])
    races  = np.array([r.get("race", "") for r in rows])
    ages   = np.array([r.get("age_group", r.get("age", "")) for r in rows])
    if src_p.exists():
        s_rows = {Path(sr[[k for k in sr if "id" in k or "file" in k][0]]).stem: sr for sr in csv.DictReader(open(src_p))}
        races = np.array([s_rows.get(i, {}).get("race", races[idx]) for idx, i in enumerate(ids)])
        ages  = np.array([s_rows.get(i, {}).get("age_group", s_rows.get(i, {}).get("age", ages[idx])) for idx, i in enumerate(ids)])
    return paths, ids, y, groups, races, ages

def eval_probs(probs, y, races=None, ages=None):
    pred = probs.argmax(1)
    f1s = f1_score(y, pred, average=None, labels=[0,1,2,3], zero_division=0)
    mf1 = float(f1s.mean())
    cm = (y == 0)
    calm_neg = float(((pred == 2) | (pred == 3))[cm].mean()) if cm.any() else 0.0
    rgap = agap = 0.0
    if races is not None and len(set(races) - {""}) >= 2:
        vals = [f1_score(y[races == r], pred[races == r], average="macro", zero_division=0) for r in set(races) if r and (races == r).sum() >= 30]
        if len(vals) >= 2: rgap = max(vals) - min(vals)
    if ages is not None and len(set(ages) - {""}) >= 2:
        vals = [f1_score(y[ages == a], pred[ages == a], average="macro", zero_division=0) for a in set(ages) if a and (ages == a).sum() >= 30]
        if len(vals) >= 2: agap = max(vals) - min(vals)
    return mf1, calm_neg, rgap, agap, f1s

def fit_calibrator(probs, y, target_calm_neg=0.065):
    # Random + grid search on multipliers favoring macro_F1 with HARD calm_neg <= target_calm_neg!
    rng = np.random.RandomState(42)
    best_sc, best_m = -1e9, np.ones(4, np.float32)
    cands = [np.ones(4, np.float32)]
    for m0 in np.linspace(0.8, 2.2, 8):
        for m1 in np.linspace(0.8, 2.0, 6):
            for m2 in np.linspace(0.5, 1.4, 7):
                for m3 in np.linspace(0.5, 1.4, 7):
                    cands.append(np.array([m0, m1, m2, m3], np.float32))
    # Subsample for speed if huge
    for m in cands:
        pr = (probs * m[None, :]).argmax(1)
        mf1 = float(f1_score(y, pr, average="macro", zero_division=0))
        cn = float(((pr == 2) | (pr == 3))[y == 0].mean())
        # Regularize mild multipliers & hard penalty above target_calm_neg
        pen = 0.0 if cn <= target_calm_neg else 8.0 * (cn - target_calm_neg)
        reg = 0.015 * float(np.sum(np.log(m) ** 2))
        sc = mf1 - pen - reg
        if sc > best_sc:
            best_sc, best_m = sc, m
    return best_m

def predict_tta(model, paths, device, bs=64):
    model.eval()
    ds = PathDS(paths, np.zeros(len(paths), np.int64), train=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    ps = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                p1 = F.softmax(model(x), dim=-1)
                p2 = F.softmax(model(torch.flip(x, dims=[-1])), dim=-1)
            ps.append((0.5 * (p1 + p2)).cpu().numpy())
    return np.concatenate(ps, axis=0)

def train_teacher():
    out = Path("work/models_mood_v4/teacher_convnext_s")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t_name = "convnext_small.fb_in22k_ft_in1k"

    fer_paths, fer_y = load_fer_fast()
    print(f"[mood-v4] FER+AffectHQ loaded: {len(fer_paths)} imgs, counts={dict(zip(*np.unique(fer_y, return_counts=True)))}", flush=True)
    dev_paths, dev_ids, dev_y, dev_g, dev_r, dev_a = load_crema("dev")
    tst_paths, tst_ids, tst_y, _, _, _ = load_crema("test")
    print(f"[mood-v4] CREMA-D dev={len(dev_y)} (actors={len(set(dev_g))}) test={len(tst_y)}", flush=True)

    # Stage 1: pretrain convnext_small on 41k FER+AffectHQ
    s1_ckpt = out / "stage1.pt"
    if not s1_ckpt.exists():
        print(f"\n=== Stage 1: {t_name} on {len(fer_paths)} FER+AffectHQ imgs (8 ep) ===", flush=True)
        model = timm.create_model(t_name, pretrained=True, num_classes=4, drop_path_rate=0.15).to(device)
        ds = PathDS(fer_paths, fer_y, train=True)
        dl = DataLoader(ds, batch_size=64, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
        # Class weights mild
        cnt = np.bincount(fer_y, minlength=4).astype(np.float32)
        cw = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.35, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-4, epochs=8, steps_per_epoch=len(dl), pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        for ep in range(1, 9):
            model.train(); tl = nb = 0
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = F.cross_entropy(model(x), y, weight=cw, label_smoothing=0.05)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= old_s: sched.step()
                tl += float(loss.item()); nb += 1
            print(f"  [stage1] ep {ep}/8 loss={tl/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(model.state_dict(), s1_ckpt)
        # Quick zero-shot check on CREMA-D dev
        zp = predict_tta(model, dev_paths, device)
        mf1, cn, rg, ag, f1s = eval_probs(zp, dev_y, dev_r, dev_a)
        print(f"  [stage1 zero-shot dev] macro_f1={mf1:.4f} calm_neg={cn:.4f} f1={np.round(f1s,3)}", flush=True)
        del model; torch.cuda.empty_cache()

    # Stage 2: 5-fold actor-disjoint fine-tune on CREMA-D dev + soft probs for FER (for student distillation!)
    oof = np.zeros((len(dev_y), 4), np.float32)
    test_ens = np.zeros((len(tst_y), 4), np.float32)
    sgkf = StratifiedGroupKFold(n_splits=5)
    t0 = time.time()
    for fd, (tr_i, va_i) in enumerate(sgkf.split(dev_paths, dev_y, dev_g)):
        f_ckpt = out / f"fold{fd}.pt"
        model = timm.create_model(t_name, pretrained=False, num_classes=4, drop_path_rate=0.20).to(device)
        if f_ckpt.exists():
            model.load_state_dict(torch.load(f_ckpt, map_location=device))
        else:
            model.load_state_dict(torch.load(s1_ckpt, map_location=device))
            tr_ds = PathDS([dev_paths[i] for i in tr_i], dev_y[tr_i], train=True)
            tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
            opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14, eta_min=5e-6)
            scaler = torch.amp.GradScaler("cuda")
            best_sc, best_st = -1.0, None
            for ep in range(1, 15):
                model.train()
                for x, y in tr_dl:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                sched.step()
                if ep >= 4:
                    vp = predict_tta(model, [dev_paths[i] for i in va_i], device)
                    mf1, cn, _, _, _ = eval_probs(vp, dev_y[va_i])
                    # Prefer high F1 with calm_neg kept low
                    sc = mf1 - 0.8 * max(0.0, cn - 0.08)
                    if sc > best_sc:
                        best_sc = sc
                        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_st)
            torch.save(best_st, f_ckpt)
        oof[va_i] = predict_tta(model, [dev_paths[i] for i in va_i], device)
        test_ens += predict_tta(model, tst_paths, device) / 5.0
        mf1, cn, _, _, f1s = eval_probs(oof[va_i], dev_y[va_i])
        print(f"  [teacher fold {fd}/4] f1={mf1:.4f} calm_neg={cn:.4f} per={np.round(f1s,3)} ({time.time()-t0:.0f}s)", flush=True)

    np.save(out / "oof.npy", oof)
    np.save(out / "test_ens.npy", test_ens)
    m_t = fit_calibrator(oof, dev_y, target_calm_neg=0.065)
    print(f"\n=== TEACHER 5-fold OOF === raw={eval_probs(oof, dev_y, dev_r, dev_a)[:4]}")
    print(f"  cal m={np.round(m_t,3)} -> OOF={eval_probs(oof * m_t, dev_y, dev_r, dev_a)[:4]}")
    print(f"  TEACHER TEST (raw)={eval_probs(test_ens, tst_y)[:4]} | (cal)={eval_probs(test_ens * m_t, tst_y)[:4]}")

    # Compute teacher soft labels on FER+AffectHQ (using fold0+fold1 average for speed -> huge distillation signal!)
    soft_p = out / "fer_soft.npy"
    if not soft_p.exists():
        print("\nComputing teacher soft probs on 41k FER+AffectHQ (fold0+fold1)...", flush=True)
        fer_soft = np.zeros((len(fer_paths), 4), np.float32)
        for fd in [0, 1]:
            m = timm.create_model(t_name, pretrained=False, num_classes=4).to(device)
            m.load_state_dict(torch.load(out / f"fold{fd}.pt", map_location=device))
            fer_soft += predict_tta(m, fer_paths, device, bs=128) * 0.5
        np.save(soft_p, fer_soft)
    fer_soft = np.load(soft_p)
    return fer_paths, fer_y, fer_soft, dev_paths, dev_ids, dev_y, dev_g, dev_r, dev_a, oof, tst_paths, tst_ids, tst_y

def distill_student(fer_paths, fer_y, fer_soft, dev_paths, dev_ids, dev_y, dev_g, dev_r, dev_a, teacher_oof, tst_paths, tst_ids, tst_y):
    out = Path("work/models_mood_v4/student_mv3s")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    # Distill teacher into SINGLE tiny mobilenetv3_small_100 (5.8 MB, 1.87 ms/img!)
    # Use 4x upsampled CREMA-D dev + 1x FER+AffectHQ WITH teacher soft labels (KL + CE)
    print("\n=== Distilling teacher -> SINGLE mobilenetv3_small_100 (5.8 MB, 1.87 ms/img!) ===", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=5)
    s_oof = np.zeros((len(dev_y), 4), np.float32)
    s_test_ens = np.zeros((len(tst_y), 4), np.float32)
    T = 2.5

    # Stage 1 student pretrain on FER+AffectHQ distilled from teacher!
    st_s1 = out / "student_s1.pt"
    if not st_s1.exists():
        m = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=4, drop_rate=0.15).to(device)
        ds = PathDS(fer_paths, fer_y, soft_probs=fer_soft, train=True)
        dl = DataLoader(ds, batch_size=96, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=12, steps_per_epoch=len(dl), pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        for ep in range(1, 13):
            m.train(); tl = nb = 0
            for x, y, sp in dl:
                x, y, sp = x.to(device, non_blocking=True), y.to(device, non_blocking=True), sp.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    lg = m(x)
                    loss_ce = F.cross_entropy(lg, y, label_smoothing=0.04)
                    # Teacher probability KD (already softened by ensemble)
                    loss_kd = F.kl_div(F.log_softmax(lg / T, dim=-1), F.softmax(torch.log(sp.clamp(1e-5)) / T, dim=-1), reduction="batchmean") * (T * T)
                    loss = 0.45 * loss_ce + 0.55 * loss_kd
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= old_s: sched.step()
                tl += float(loss.item()); nb += 1
            if ep % 3 == 0 or ep == 12:
                print(f"  [student s1] ep {ep}/12 loss={tl/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(m.state_dict(), st_s1)

    # Stage 2: 5-fold actor-disjoint student fine-tune on CREMA-D dev (distilling teacher OOF!)
    # Save best fold0 for single-model ONNX AND also train a FULL-dev distilled final student!
    for fd, (tr_i, va_i) in enumerate(sgkf.split(dev_paths, dev_y, dev_g)):
        m = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=4, drop_rate=0.20).to(device)
        m.load_state_dict(torch.load(st_s1, map_location=device))
        tr_ds = PathDS([dev_paths[i] for i in tr_i], dev_y[tr_i], soft_probs=teacher_oof[tr_i], train=True)
        tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
        best_sc, best_st = -1.0, None
        for ep in range(1, 21):
            m.train()
            for x, y, sp in tr_dl:
                x, y, sp = x.to(device, non_blocking=True), y.to(device, non_blocking=True), sp.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                lg = m(x)
                loss_ce = F.cross_entropy(lg, y, label_smoothing=0.04)
                loss_kd = F.kl_div(F.log_softmax(lg / T, dim=-1), F.softmax(torch.log(sp.clamp(1e-5)) / T, dim=-1), reduction="batchmean") * (T * T)
                loss = 0.50 * loss_ce + 0.50 * loss_kd
                loss.backward(); opt.step()
            sched.step()
            if ep >= 6:
                vp = predict_tta(m, [dev_paths[i] for i in va_i], device)
                mf1, cn, _, _, _ = eval_probs(vp, dev_y[va_i])
                sc = mf1 - 0.8 * max(0.0, cn - 0.08)
                if sc > best_sc:
                    best_sc = sc; best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st)
        torch.save(best_st, out / f"student_fold{fd}.pt")
        s_oof[va_i] = predict_tta(m, [dev_paths[i] for i in va_i], device)
        s_test_ens += predict_tta(m, tst_paths, device) / 5.0
        mf1, cn, _, _, f1s = eval_probs(s_oof[va_i], dev_y[va_i])
        print(f"  [student fold {fd}/4] f1={mf1:.4f} calm_neg={cn:.4f} per={np.round(f1s,3)}", flush=True)

    # Calibrate on student OOF with STRICT calm_neg <= 0.060 margin!
    for tgt_cn in [0.055, 0.065, 0.075]:
        mc = fit_calibrator(s_oof, dev_y, target_calm_neg=tgt_cn)
        print(f"  OOF cal(tgt_cn={tgt_cn}): m={np.round(mc,3)} OOF={tuple(round(x,4) for x in eval_probs(s_oof*mc, dev_y, dev_r, dev_a)[:4])}")

    m_best = fit_calibrator(s_oof, dev_y, target_calm_neg=0.065)
    np.save(out / "s_oof.npy", s_oof)
    np.save(out / "s_test_ens.npy", s_test_ens)

    # Train final FULL-dev distilled single student (uses 100% of dev + teacher soft labels + ALL 5 teacher folds knowledge!)
    print("\nTraining FINAL single distilled student on 100% CREMA-D dev + teacher OOF...", flush=True)
    mf = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=4, drop_rate=0.20).to(device)
    mf.load_state_dict(torch.load(st_s1, map_location=device))
    fds = PathDS(dev_paths, dev_y, soft_probs=teacher_oof, train=True)
    fdl = DataLoader(fds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(mf.parameters(), lr=2.8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14, eta_min=2e-5)
    for ep in range(1, 15):
        mf.train()
        for x, y, sp in fdl:
            x, y, sp = x.to(device, non_blocking=True), y.to(device, non_blocking=True), sp.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg = mf(x)
            loss = 0.50 * F.cross_entropy(lg, y, label_smoothing=0.04) + \
                   0.50 * F.kl_div(F.log_softmax(lg / T, dim=-1), F.softmax(torch.log(sp.clamp(1e-5)) / T, dim=-1), reduction="batchmean") * (T * T)
            loss.backward(); opt.step()
        sched.step()
    torch.save(mf.state_dict(), out / "final_student.pt")

    # Bake calibration multipliers right inside ONNX graph!
    class MoodWrap(nn.Module):
        def __init__(self, core, mult):
            super().__init__()
            self.core = core
            self.register_buffer("mult", torch.tensor(mult, dtype=torch.float32).view(1, 4))
        def forward(self, x):
            return F.softmax(self.core(x), dim=-1) * self.mult

    wrap = MoodWrap(mf.cpu().eval(), m_best).eval()
    onnx_p = out / "mood_mv3s_distill.onnx"
    torch.onnx.export(wrap, torch.randn(1, 3, IMG_SZ, IMG_SZ), str(onnx_p),
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print(f"Exported {onnx_p} ({onnx_p.stat().st_size/1e6:.2f} MB) with mult={np.round(m_best,4).tolist()}")

    # Evaluate final single student ONNX on TEST with official metrics.py!
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
    t0 = time.time()
    preds = []
    for p in tst_paths:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = ((im_f - MEAN) / STD).transpose(2, 0, 1)[None]
        pr = sess.run(None, {"input": x})[0][0]
        preds.append(CLASSES[int(pr.argmax())])
    dt = time.time() - t0
    csv_p = out / "mood_test_final.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mood"])
        for i, pr in zip(tst_ids, preds): w.writerow([i, pr])
    print(f"\n=== OFFICIAL TEST MOOD v4 (SINGLE distilled mobilenetv3_small_100: {dt/len(tst_ids)*1000:.2f} ms/img!) ===")
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                    "chatty-cv-test/data/mood/test/labels.csv", str(csv_p)], check=False)

    # Also score student 5-fold ensemble & teacher 5-fold ensemble for comparison
    for nm, arr in [("STUDENT 5-fold ens", s_test_ens * m_best), ("TEACHER convnext_s 5-fold", np.load("work/models_mood_v4/teacher_convnext_s/test_ens.npy") * m_best)]:
        cp = out / f"tmp_{nm.replace(' ','_')}.csv"
        with open(cp, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "mood"])
            for i, p in zip(tst_ids, arr): w.writerow([i, CLASSES[int(p.argmax())]])
        print(f"\n--- COMPARE {nm} ---")
        subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                        "chatty-cv-test/data/mood/test/labels.csv", str(cp)], check=False)

if __name__ == "__main__":
    data = train_teacher()
    distill_student(*data)
