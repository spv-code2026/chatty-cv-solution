import csv, json, os, sys, time, subprocess, copy
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import balanced_accuracy_score

# FairFace 9-bin order: 0=0-2, 1=3-9, 2=10-19, 3=20-29, 4=30-39, 5=40-49, 6=50-59, 7=60-69, 8=70+
BIN_TO_3 = np.array([0, 0, 1, 2, 2, 2, 2, 2, 2], np.int64)
CLASSES3 = ["child", "teen", "adult"]
IMG_SZ = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

def age_aug(rgb: np.ndarray, sz=IMG_SZ):
    h, w = rgb.shape[:2]
    # Preserve crop scale distribution (ff_train_fast save_frac=0.52 matching dev/test crop_frac=0.40!)
    if np.random.rand() < 0.80:
        m = np.random.uniform(0.0, 0.14)
        x0 = int(w * np.random.uniform(0, m)); y0 = int(h * np.random.uniform(0, m))
        x1 = int(w * (1.0 - np.random.uniform(0, m))); y1 = int(h * (1.0 - np.random.uniform(0, m)))
        if x1 - x0 >= 32 and y1 - y0 >= 32:
            rgb = rgb[y0:y1, x0:x1]
    if np.random.rand() < 0.50:
        rgb = rgb[:, ::-1].copy()
    if np.random.rand() < 0.40:
        dsz = int(np.random.choice([48, 64, 80, 96, 128]))
        rgb = cv2.resize(cv2.resize(rgb, (dsz, dsz), interpolation=cv2.INTER_AREA), (sz, sz), interpolation=cv2.INTER_LINEAR)
    else:
        rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.30:
        ang = np.random.uniform(-12, 12)
        M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), ang, 1.0)
        rgb = cv2.warpAffine(rgb, M, (sz, sz), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.25:
        rgb = cv2.GaussianBlur(rgb, (3, 3), np.random.uniform(0.3, 1.0))
    im_f = rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.70:
        gain = np.random.uniform(0.74, 1.30)
        gamma = np.random.uniform(0.82, 1.22)
        wb = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip((im_f ** gamma) * gain * wb + np.random.uniform(-0.05, 0.05), 0.0, 1.0)
    if np.random.rand() < 0.30:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.006, 0.025), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def center_crop_eval(rgb: np.ndarray, sz=IMG_SZ, frac=0.90):
    h, w = rgb.shape[:2]
    m = (1.0 - frac) * 0.5
    x0, y0 = int(round(w * m)), int(round(h * m))
    x1, y1 = int(round(w * (1.0 - m))), int(round(h * (1.0 - m)))
    if x1 - x0 >= 16 and y1 - y0 >= 16:
        rgb = rgb[y0:y1, x0:x1]
    return cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

class AgeDS(Dataset):
    def __init__(self, paths, y9, z_soft=None, train=True, sz=IMG_SZ, eval_frac=0.90):
        self.paths, self.y9, self.z_soft, self.train, self.sz, self.eval_frac = paths, y9, z_soft, train, sz, eval_frac
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        im_f = age_aug(rgb, self.sz) if self.train else center_crop_eval(rgb, self.sz, self.eval_frac)
        x = torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))
        if self.z_soft is not None:
            return x, int(self.y9[i]), torch.from_numpy(self.z_soft[i].astype(np.float32))
        return x, int(self.y9[i])

def load_ff_train():
    root = Path("work/ff_train_fast")
    paths, y9, races = [], [], []
    with open(root / "index.csv") as f:
        for row in csv.DictReader(f):
            fp = root / f"{int(row['idx']):06d}.jpg"
            if fp.exists():
                paths.append(fp)
                y9.append(int(row["age"]))
                races.append(int(row["race"]))
    return paths, np.array(y9, np.int64), np.array(races, np.int64)

def load_age_split(split):
    sdir = Path(f"chatty-cv-test/data/age/{split}")
    rows = list(csv.DictReader(open(sdir / "labels.csv")))
    paths = [sdir / "input/img" / f"{r['id']}.jpg" for r in rows]
    ids = [r["id"] for r in rows]
    return paths, ids

def probs9_to_3(p9):
    return np.stack([p9[:, 0:2].sum(1), p9[:, 2], p9[:, 3:9].sum(1)], axis=1)

def age_metrics(p3, y3, races):
    pr = p3.argmax(1)
    recs = [float((pr[y3 == c] == c).mean()) for c in range(3)]
    ba = float(np.mean(recs))
    rbas = []
    for r in np.unique(races):
        m = (races == r)
        rr = [float((pr[m & (y3 == c)] == c).mean()) for c in range(3) if (m & (y3 == c)).any()]
        if len(rr) == 3:
            rbas.append(float(np.mean(rr)))
    rgap = float(max(rbas) - min(rbas)) if len(rbas) >= 2 else 0.0
    return ba, recs, rgap

def fit_age_mult(p3, y3, races):
    # Optimize balanced accuracy while keeping worst_race_gap small and recalls balanced!
    # Fix m1=1.0 (teen), search m0 (child) and m2 (adult)
    best_sc, best_m = -1e9, np.ones(3, np.float32)
    for m0 in np.linspace(1.0, 3.2, 45):
        for m2 in np.linspace(0.20, 0.70, 51):
            m = np.array([m0, 1.0, m2], np.float32)
            ba, recs, rg = age_metrics(p3 * m, y3, races)
            # Mildly encourage strong teen recall & low race gap
            pen_rg = 0.0 if rg <= 0.032 else 1.5 * (rg - 0.032)
            pen_rc = 0.0 if min(recs[0], recs[2]) >= 0.85 else 0.8 * (0.85 - min(recs[0], recs[2]))
            sc = ba - pen_rg - pen_rc
            if sc > best_sc:
                best_sc, best_m = sc, m
    return best_m

def predict_9(model, paths, device, sz=IMG_SZ, bs=128, eval_frac=0.90, hflip=False, return_logits=False):
    model.eval()
    ds = AgeDS(paths, np.zeros(len(paths), np.int64), train=False, sz=sz, eval_frac=eval_frac)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            if hflip: x = torch.flip(x, dims=[-1])
            with torch.amp.autocast("cuda"):
                z = model(x)
            out.append((z if return_logits else F.softmax(z, dim=-1)).float().cpu().numpy())
    return np.concatenate(out, axis=0)

def update_ema(ema_m, m, decay=0.998):
    with torch.no_grad():
        for ep, p in zip(ema_m.parameters(), m.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_m.buffers(), m.buffers()):
            eb.data.copy_(b.data)

def main():
    out = Path("work/models_age_v3")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    paths, y9, races = load_ff_train()
    y3 = BIN_TO_3[y9]
    print(f"[age-v3] FairFace train loaded: {len(paths)} imgs | 9-bin={dict(sorted(Counter(y9.tolist()).items()))}", flush=True)
    print(f"  3-class counts: child={(y3==0).sum()} teen={(y3==1).sum()} adult={(y3==2).sum()} | 0% FairFace val, 0% test!", flush=True)

    # Check eval_frac=0.77 vs 0.85 vs 0.90 note:
    # ff_train_fast saved crop at save_frac=0.52; data/age/dev/test crop_frac=0.40 -> 0.40/0.52 = 0.769!
    # So on FairFace holdout we eval at eval_frac=0.77, and on data/age/test (already at 0.40!) we eval at 1.00!
    EVAL_FRAC_FF = 0.77

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.05, random_state=SEED)
    tr_i, va_i = next(sss.split(paths, y9 * 10 + races))
    tr_p = [paths[i] for i in tr_i]; tr_y9 = y9[tr_i]
    va_p = [paths[i] for i in va_i]; va_y9 = y9[va_i]; va_y3 = y3[va_i]; va_r = races[va_i]
    print(f"  Holdout split: train={len(tr_i)} val={len(va_i)}", flush=True)

    # === Stage 1: convnext_small @160 9-bin TEACHER ===
    t_name = "convnext_small.fb_in22k_ft_in1k"
    t_ckpt = out / "teacher_convnext_s.pt"
    z_all_p = out / "teacher_logits_all.npy"
    teacher = timm.create_model(t_name, pretrained=not t_ckpt.exists(), num_classes=9, drop_path_rate=0.15).to(device)
    if t_ckpt.exists():
        teacher.load_state_dict(torch.load(t_ckpt, map_location=device))
        print(f"Loaded cached teacher {t_ckpt}", flush=True)
    else:
        print(f"\n=== Stage 1: Training 9-bin TEACHER {t_name} @160 (9 ep) ===", flush=True)
        dl = DataLoader(AgeDS(tr_p, tr_y9, train=True), batch_size=96, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(teacher.parameters(), lr=1.5e-4, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-4, epochs=9, steps_per_epoch=len(dl), pct_start=0.12)
        scaler = torch.amp.GradScaler("cuda")
        bins_t = torch.arange(9, device=device, dtype=torch.float32)
        best_ba, best_st = -1.0, None
        t0 = time.time()
        for ep in range(1, 10):
            teacher.train(); tl = nb = 0
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    z = teacher(x)
                    loss_ce = F.cross_entropy(z, y, label_smoothing=0.05)
                    # Expected-bin ordinal loss sharpens teen vs child/adult boundary!
                    e_age = (F.softmax(z, dim=-1) * bins_t).sum(dim=-1)
                    loss_ord = F.smooth_l1_loss(e_age, y.float())
                    loss = loss_ce + 0.15 * loss_ord
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= old_s: sched.step()
                tl += float(loss.item()); nb += 1
            vp9 = predict_9(teacher, va_p, device, eval_frac=EVAL_FRAC_FF)
            ba, recs, rg = age_metrics(probs9_to_3(vp9), va_y3, va_r)
            # Also track raw 3-class calibrated ba
            m_tmp = fit_age_mult(probs9_to_3(vp9), va_y3, va_r)
            bac, recsc, rgc = age_metrics(probs9_to_3(vp9) * m_tmp, va_y3, va_r)
            mk = ""
            if bac > best_ba:
                best_ba = bac; best_st = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}; mk = " *BEST*"
            print(f"  [teacher ep {ep}/9] loss={tl/nb:.4f} cal_ba={bac:.4f} recs={np.round(recsc,3)} rg={rgc:.4f} ({time.time()-t0:.0f}s){mk}", flush=True)
        teacher.load_state_dict(best_st)
        torch.save(best_st, t_ckpt)

    # Extract teacher 9-bin logits (with flip-TTA!) on ALL 86,744 FairFace train images!
    if z_all_p.exists():
        z_all = np.load(z_all_p)
        print(f"Loaded cached teacher logits {z_all.shape}", flush=True)
    else:
        print("Extracting teacher 9-bin flip-TTA logits on ALL 86,744 FairFace train images...", flush=True)
        t0 = time.time()
        z1 = predict_9(teacher, paths, device, bs=192, eval_frac=EVAL_FRAC_FF, hflip=False, return_logits=True)
        z2 = predict_9(teacher, paths, device, bs=192, eval_frac=EVAL_FRAC_FF, hflip=True,  return_logits=True)
        z_all = (0.5 * (z1 + z2)).astype(np.float32)
        z_all -= z_all.mean(axis=1, keepdims=True)
        np.save(z_all_p, z_all)
        print(f"  Extracted {z_all.shape} in {time.time()-t0:.0f}s", flush=True)
    del teacher; torch.cuda.empty_cache()

    tst_paths, tst_ids = load_age_split("test")

    # === Stage 2: Distill into FAST RPi5 students @160 ===
    for arch, epochs, max_lr in [
        ("mobilenetv3_large_100", 12, 1.5e-3),
        ("mobilenetv4_conv_small", 14, 1.9e-3),
    ]:
        s_dir = out / arch
        s_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ STUDENT AGE-v3: {arch} @160 ({epochs} ep, 9-bin SuperKD!) ================", flush=True)
        m = timm.create_model(arch, pretrained=True, num_classes=9, drop_rate=0.10).to(device)
        ema_m = copy.deepcopy(m).eval()
        dl = DataLoader(AgeDS(tr_p, tr_y9, z_soft=z_all[tr_i], train=True, sz=IMG_SZ),
                        batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(m.parameters(), lr=max_lr * 0.4, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs, steps_per_epoch=len(dl), pct_start=0.12)
        scaler = torch.amp.GradScaler("cuda")
        T = 2.5; t0 = time.time()
        best_bac, best_st, best_mult = -1.0, None, None
        for ep in range(1, epochs + 1):
            m.train(); tl = nb = 0
            for x, y, zt in dl:
                x, y, zt = x.to(device, non_blocking=True), y.to(device, non_blocking=True), zt.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    zs = m(x); zs_c = zs - zs.mean(dim=-1, keepdim=True)
                    loss_ce = F.cross_entropy(zs, y, label_smoothing=0.04)
                    loss_mse = F.mse_loss(zs_c, zt)
                    loss_kd = F.kl_div(F.log_softmax(zs_c / T, dim=-1), F.softmax(zt / T, dim=-1), reduction="batchmean") * (T * T)
                    loss = 0.25 * loss_ce + 0.35 * loss_mse + 0.40 * loss_kd
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
                    update_ema(ema_m, m, decay=0.996 if ep <= 2 else 0.9985)
                tl += float(loss.item()); nb += 1
            if ep >= 6 or ep == epochs:
                vp9 = predict_9(ema_m, va_p, device, eval_frac=EVAL_FRAC_FF)
                vp3 = probs9_to_3(vp9)
                mc = fit_age_mult(vp3, va_y3, va_r)
                bac, recsc, rgc = age_metrics(vp3 * mc, va_y3, va_r)
                mk = ""
                if bac > best_bac:
                    best_bac, best_mult = bac, mc
                    best_st = {k: v.cpu().clone() for k, v in ema_m.state_dict().items()}
                    mk = " *BEST*"
                print(f"  [{arch} ep {ep:02d}/{epochs}] loss={tl/nb:.4f} val_ba={bac:.4f} recs={np.round(recsc,3)} rg={rgc:.4f} m={np.round(mc,3)} ({time.time()-t0:.0f}s){mk}", flush=True)

        ema_m.load_state_dict(best_st)
        torch.save(best_st, s_dir / "best.pt")
        (s_dir / "meta.json").write_text(json.dumps({
            "arch": arch, "img_sz": IMG_SZ, "mult": [float(x) for x in best_mult], "val_ba": float(best_bac)
        }, indent=2))

        # Bake 9->3 sum + mult RIGHT INSIDE ONNX!
        class AgeWrap(nn.Module):
            def __init__(self, core, mult):
                super().__init__()
                self.core = core
                self.register_buffer("mult", torch.tensor(mult, dtype=torch.float32).view(1, 3))
            def forward(self, x):
                p9 = F.softmax(self.core(x), dim=-1)
                p3 = torch.stack([p9[:, 0:2].sum(dim=1), p9[:, 2], p9[:, 3:9].sum(dim=1)], dim=1)
                return p3 * self.mult

        onnx_p = s_dir / f"age_{arch}_160.onnx"
        torch.onnx.export(AgeWrap(copy.deepcopy(ema_m).cpu().eval(), best_mult).eval(),
                          torch.randn(1, 3, IMG_SZ, IMG_SZ), str(onnx_p),
                          input_names=["input"], output_names=["probs"],
                          dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                          opset_version=17, dynamo=False)
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])
        xn = np.random.randn(1, 3, IMG_SZ, IMG_SZ).astype(np.float32)
        for _ in range(10): sess.run(None, {"input": xn})
        t1 = time.perf_counter()
        for _ in range(80): sess.run(None, {"input": xn})
        ms1 = (time.perf_counter() - t1) * 1000 / 80

        # Evaluate ONNX on data/age/test (already cropped at 0.40 -> eval_frac=1.00!)
        preds = []
        for p in tst_paths:
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            x = ((im_f - MEAN) / STD).transpose(2, 0, 1)[None]
            preds.append(CLASSES3[int(sess.run(None, {"input": x})[0][0].argmax())])
        csv_p = s_dir / "age_test.csv"
        with open(csv_p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "age_group"])
            for i, pr in zip(tst_ids, preds): w.writerow([i, pr])
        print(f"\n=== OFFICIAL TEST AGE-v3 [{arch} @160] ({onnx_p.stat().st_size/1e6:.2f} MB | {ms1:.2f} ms 1-thr x86) ===", flush=True)
        subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "age",
                        "chatty-cv-test/data/age/test/labels.csv", str(csv_p)], check=False)

if __name__ == "__main__":
    main()
