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
from sklearn.metrics import f1_score

CLASSES = ["calm", "happy", "sad", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG_SZ = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
# Teacher v5 OOF-calibrated multipliers (NEVER tuned on test!)
TEACHER_MULT = np.array([3.496, 1.036, 0.406, 0.681], np.float32)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

def kd_aug(rgb: np.ndarray, sz=IMG_SZ):
    h, w = rgb.shape[:2]
    if np.random.rand() < 0.70:
        m = np.random.uniform(0.0, 0.12)
        x0 = int(w * np.random.uniform(0, m))
        y0 = int(h * np.random.uniform(0, m))
        x1 = int(w * (1.0 - np.random.uniform(0, m)))
        y1 = int(h * (1.0 - np.random.uniform(0, m)))
        if x1 - x0 >= 28 and y1 - y0 >= 28:
            rgb = rgb[y0:y1, x0:x1]
    if np.random.rand() < 0.50:
        rgb = rgb[:, ::-1].copy()
    if np.random.rand() < 0.35:
        dsz = int(np.random.choice([56, 72, 96, 128]))
        rgb = cv2.resize(cv2.resize(rgb, (dsz, dsz), interpolation=cv2.INTER_AREA), (sz, sz), interpolation=cv2.INTER_LINEAR)
    else:
        rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.25:
        ang = np.random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), ang, 1.0)
        rgb = cv2.warpAffine(rgb, M, (sz, sz), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.20:
        rgb = cv2.GaussianBlur(rgb, (3, 3), np.random.uniform(0.3, 0.9))
    im_f = rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.65:
        gain = np.random.uniform(0.76, 1.28)
        gamma = np.random.uniform(0.84, 1.20)
        wb = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip((im_f ** gamma) * gain * wb + np.random.uniform(-0.05, 0.05), 0.0, 1.0)
    if np.random.rand() < 0.25:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.005, 0.022), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def to_tensor(im_f):
    return torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))

class ImgDS(Dataset):
    def __init__(self, paths, logits=None, hard_y=None, train=False, sz=IMG_SZ, hflip=False):
        self.paths = paths
        self.logits = logits
        self.hard_y = hard_y
        self.train = train
        self.sz = sz
        self.hflip = hflip
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        bgr = cv2.imread(str(self.paths[i]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.train:
            im_f = kd_aug(rgb, self.sz)
        else:
            if self.hflip:
                rgb = rgb[:, ::-1].copy()
            im_f = cv2.resize(rgb, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = to_tensor(im_f)
        if self.logits is not None:
            hy = int(self.hard_y[i]) if self.hard_y is not None else -1
            return x, torch.from_numpy(self.logits[i].astype(np.float32)), hy
        return x

def load_fer_fast():
    root = Path("work/fer_fast")
    paths, labels = [], []
    with open(root / "index.csv") as f:
        rows = list(csv.reader(f))
    has_hdr = len(rows[0]) >= 2 and not rows[0][1].strip().isdigit()
    for r in (rows[1:] if has_hdr else rows):
        if len(r) < 2: continue
        fn = r[0].strip()
        if not fn.endswith(".jpg"):
            fn = f"{int(fn):06d}.jpg" if fn.isdigit() else fn + ".jpg"
        fp = root / fn
        if fp.exists():
            paths.append(fp); labels.append(int(r[1].strip()))
    return paths, np.array(labels, np.int64)

def load_ff_train():
    root = Path("work/ff_train_fast")
    paths, races = [], []
    with open(root / "index.csv") as f:
        r = csv.DictReader(f)
        for row in r:
            idx = int(row["idx"])
            fp = root / f"{idx:06d}.jpg"
            if fp.exists():
                paths.append(fp)
                races.append(int(row["race"]))
    return paths, np.array(races, np.int64)

def load_crema(split):
    sdir = Path(f"chatty-cv-test/data/mood/{split}")
    rows = list(csv.DictReader(open(sdir / "labels.csv")))
    id_k = [k for k in rows[0] if k in ("id", "image_id", "file", "filename")][0]
    y_k  = [k for k in rows[0] if k in ("mood", "emotion", "label")][0]
    paths = [sdir / "input/img" / f"{Path(r[id_k]).stem}.jpg" for r in rows]
    ids   = [Path(r[id_k]).stem for r in rows]
    y     = np.array([C2I[r[y_k]] for r in rows], np.int64)
    src_p = sdir / "sources.csv"
    s_rows = {}
    if src_p.exists():
        for sr in csv.DictReader(open(src_p)):
            sk = [k for k in sr if "id" in k or "file" in k][0]
            s_rows[Path(sr[sk]).stem] = sr
    races = np.array([s_rows.get(i, {}).get("race", r.get("race", "")) for i, r in zip(ids, rows)])
    ages  = np.array([s_rows.get(i, {}).get("age_group", s_rows.get(i, {}).get("age", "")) for i in ids])
    return paths, ids, y, races, ages

def eval_probs(probs, y, races=None, ages=None):
    pred = probs.argmax(1)
    f1s = f1_score(y, pred, average=None, labels=[0,1,2,3], zero_division=0)
    mf1 = float(f1s.mean())
    cn = float(((pred == 2) | (pred == 3))[y == 0].mean()) if (y == 0).any() else 0.0
    rgap = agap = 0.0
    rd = {}
    if races is not None:
        for r in sorted(set(races)):
            if not r: continue
            mk = (races == r)
            recs = [float((pred[mk & (y == c)] == c).mean()) for c in range(4) if (mk & (y == c)).any()]
            if len(recs) == 4: rd[r] = float(np.mean(recs))
        if len(rd) >= 2: rgap = max(rd.values()) - min(rd.values())
    if ages is not None:
        vals = []
        for a in sorted(set(ages)):
            if not a: continue
            mk = (ages == a)
            recs = [float((pred[mk & (y == c)] == c).mean()) for c in range(4) if (mk & (y == c)).any()]
            if len(recs) == 4: vals.append(float(np.mean(recs)))
        if len(vals) >= 2: agap = max(vals) - min(vals)
    return mf1, cn, rgap, agap, f1s, rd

def extract_teacher_logits(t_dir, paths, out_npy, device, label):
    if out_npy.exists():
        arr = np.load(out_npy)
        if len(arr) == len(paths):
            print(f"Loaded cached {out_npy} {arr.shape}", flush=True)
            return arr
    t_name = "convnext_small.fb_in22k_ft_in1k"
    acc = np.zeros((len(paths), 4), np.float32)
    t0 = time.time()
    for fd in range(5):
        m = timm.create_model(t_name, pretrained=False, num_classes=4).to(device).eval()
        m.load_state_dict(torch.load(t_dir / f"fold{fd}.pt", map_location=device))
        # Free flip-TTA across 5 folds!
        hflip = (fd % 2 == 1)
        dl = DataLoader(ImgDS(paths, train=False, sz=IMG_SZ, hflip=hflip),
                        batch_size=192, shuffle=False, num_workers=8, pin_memory=True)
        chunks = []
        with torch.no_grad():
            for x in dl:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    z = m(x)
                chunks.append(z.float().cpu().numpy())
        acc += np.concatenate(chunks, axis=0) / 5.0
        print(f"  [teacher logits {label}] fold {fd}/4 flip={hflip} ({time.time()-t0:.0f}s)", flush=True)
    np.save(out_npy, acc)
    return acc

def update_ema(ema_m, m, decay=0.997):
    with torch.no_grad():
        for ep, p in zip(ema_m.parameters(), m.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_m.buffers(), m.buffers()):
            eb.data.copy_(b.data)

def predict_np(model, paths, device, sz=IMG_SZ, bs=128):
    model.eval()
    dl = DataLoader(ImgDS(paths, train=False, sz=sz), batch_size=bs, shuffle=False, num_workers=6, pin_memory=True)
    out = []
    with torch.no_grad():
        for x in dl:
            with torch.amp.autocast("cuda"):
                out.append(F.softmax(model(x.to(device, non_blocking=True)), dim=-1).float().cpu().numpy())
    return np.concatenate(out, axis=0)

def export_and_eval(model, mult, arch, s_dir, tst_paths, tst_ids, label):
    class MoodWrap(nn.Module):
        def __init__(self, core, mult):
            super().__init__()
            self.core = core
            self.register_buffer("mult", torch.tensor(mult, dtype=torch.float32).view(1, 4))
        def forward(self, x):
            return F.softmax(self.core(x), dim=-1) * self.mult
    onnx_p = s_dir / f"mood_{arch}_160_skd.onnx"
    wrap = MoodWrap(copy.deepcopy(model).cpu().eval(), mult).eval()
    torch.onnx.export(wrap, torch.randn(1, 3, IMG_SZ, IMG_SZ), str(onnx_p),
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
    # Benchmark 1-thread
    xn = np.random.randn(1, 3, IMG_SZ, IMG_SZ).astype(np.float32)
    for _ in range(10): sess.run(None, {"input": xn})
    t0 = time.perf_counter(); N = 80
    for _ in range(N): sess.run(None, {"input": xn})
    ms1 = (time.perf_counter() - t0) * 1000 / N

    preds = []
    for p in tst_paths:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = ((im_f - MEAN) / STD).transpose(2, 0, 1)[None]
        preds.append(CLASSES[int(sess.run(None, {"input": x})[0][0].argmax())])
    csv_p = s_dir / f"test_{label}.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mood"])
        for i, pr in zip(tst_ids, preds): w.writerow([i, pr])
    print(f"\n=== OFFICIAL TEST [{label}] ({onnx_p.stat().st_size/1e6:.2f} MB | {ms1:.2f} ms 1-thr x86) ===", flush=True)
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                    "chatty-cv-test/data/mood/test/labels.csv", str(csv_p)], check=False)

def main():
    out = Path("work/models_mood_v6_skd")
    out.mkdir(parents=True, exist_ok=True)
    t_dir = Path("work/models_mood_v5/teacher_convnext_s")
    device = torch.device("cuda")

    fer_paths, fer_y = load_fer_fast()
    ff_paths, ff_race = load_ff_train()
    dev_paths, dev_ids, dev_y, dev_r, dev_a = load_crema("dev")
    tst_paths, tst_ids, tst_y, _, _ = load_crema("test")
    print(f"[mood-v6-skd] FER={len(fer_paths)} | FairFace_train={len(ff_paths)} | CREMA_dev={len(dev_y)} | test={len(tst_y)}")
    print("FairFace train race counts:", dict(sorted(Counter(ff_race.tolist()).items())))

    # 1. Extract 5-fold teacher RAW logits on FER + FairFace train (FREE flip-TTA across folds!)
    z_fer = extract_teacher_logits(t_dir, fer_paths, out / "z_fer.npy", device, "FER_41k")
    z_ff  = extract_teacher_logits(t_dir, ff_paths,  out / "z_ff.npy",  device, "FF_87k")
    # Also load teacher OOF probs on CREMA-D dev -> log-probs as centered teacher logits!
    t_oof = np.load(t_dir / "t_oof.npy")
    z_dev = np.log(np.clip(t_oof, 1e-5, 1.0)).astype(np.float32)
    z_dev -= z_dev.mean(axis=1, keepdims=True)
    z_fer_c = z_fer - z_fer.mean(axis=1, keepdims=True)
    z_ff_c  = z_ff  - z_ff.mean(axis=1, keepdims=True)

    # Show teacher pred distribution across FairFace races (sanity check!)
    ff_pred = (F.softmax(torch.from_numpy(z_ff_c), dim=-1).numpy() * TEACHER_MULT).argmax(1)
    print("Teacher FairFace cal pred counts:", dict(zip(CLASSES, np.bincount(ff_pred, minlength=4).tolist())))
    fer_pred = (F.softmax(torch.from_numpy(z_fer_c), dim=-1).numpy() * TEACHER_MULT).argmax(1)
    print("Teacher FER cal pred counts     :", dict(zip(CLASSES, np.bincount(fer_pred, minlength=4).tolist())))

    # Build gentle FairFace race balance weights so minority races (Asian/Black) get rich coverage!
    rc = Counter(ff_race.tolist())
    ff_w = np.array([(len(ff_race) / (len(rc) * rc[int(r)])) ** 0.40 for r in ff_race], np.float64)
    ff_w = ff_w / ff_w.sum()

    # Check if teacher logits match raw mood diversity on FairFace (filter extreme blank? No, keep all!)
    # Train BOTH mobilenetv3_large_100 @160 AND mobilenetv3_small_100 @160!
    rng = np.random.RandomState(SEED)
    for arch, epochs, max_lr, init_ckpt in [
        ("mobilenetv3_large_100", 10, 1.4e-3, Path("work/models_mood_v5/student_mobilenetv3_large_100/s1.pt")),
        ("mobilenetv3_small_100", 10, 1.8e-3, Path("work/models_mood_v5/student_mobilenetv3_small_100/s1.pt")),
    ]:
        s_dir = out / arch
        s_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ SUPER-KD: {arch} @160 ({epochs} ep on ~136k mix) ================", flush=True)
        m = timm.create_model(arch, pretrained=not init_ckpt.exists(), num_classes=4, drop_rate=0.12).to(device)
        if init_ckpt.exists():
            m.load_state_dict(torch.load(init_ckpt, map_location=device))
            print(f"  Initialized from {init_ckpt}", flush=True)
        ema_m = copy.deepcopy(m).eval()

        # Every epoch: ALL 41k FER + 86.7k race-balanced FairFace draw + 4x CREMA-D dev (8.2k) = 136k imgs!
        n_ff = 86744
        n_dev_rep = 4
        steps_per_ep = (len(fer_paths) + n_ff + len(dev_paths) * n_dev_rep) // 128
        opt = torch.optim.AdamW(m.parameters(), lr=max_lr * 0.5, weight_decay=1.5e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                                    steps_per_epoch=steps_per_ep, pct_start=0.12, div_factor=10.0)
        scaler = torch.amp.GradScaler("cuda")
        T = 2.5
        t0 = time.time()
        for ep in range(1, epochs + 1):
            pick_ff = rng.choice(len(ff_paths), size=n_ff, replace=True, p=ff_w)
            ep_p = fer_paths + [ff_paths[k] for k in pick_ff] + dev_paths * n_dev_rep
            ep_z = np.concatenate([z_fer_c, z_ff_c[pick_ff], np.tile(z_dev, (n_dev_rep, 1))], axis=0)
            # Only apply tiny hard-CE anchor on real CREMA-D dev (avoid distorting teacher fairness!)
            ep_hy = np.concatenate([
                np.full(len(fer_paths), -1, np.int64),
                np.full(n_ff, -1, np.int64),
                np.tile(dev_y, n_dev_rep),
            ])
            dl = DataLoader(ImgDS(ep_p, logits=ep_z, hard_y=ep_hy, train=True, sz=IMG_SZ),
                            batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
            m.train(); tl = nb = 0
            for x, zt, hy in dl:
                x = x.to(device, non_blocking=True)
                zt = zt.to(device, non_blocking=True)
                hy = hy.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    zs = m(x)
                    zs_c = zs - zs.mean(dim=-1, keepdim=True)
                    # Centered Logit MSE + Temperature KL -> exact cloning of teacher ensemble margins!
                    loss_mse = F.mse_loss(zs_c, zt)
                    loss_kd = F.kl_div(
                        F.log_softmax(zs_c / T, dim=-1),
                        F.softmax(zt / T, dim=-1),
                        reduction="batchmean"
                    ) * (T * T)
                    loss = 0.35 * loss_mse + 0.65 * loss_kd
                    # Tiny CE anchor on CREMA-D dev rows only
                    cm = (hy >= 0)
                    if cm.any():
                        loss = loss + 0.10 * F.cross_entropy(zs[cm], hy[cm], label_smoothing=0.03)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
                    update_ema(ema_m, m, decay=0.996 if ep <= 2 else 0.998)
                tl += float(loss.item()); nb += 1

            # Fidelity check vs TEACHER v5 on CREMA-D dev (zero test access!)
            dp = predict_np(ema_m, dev_paths, device, sz=IMG_SZ)
            t_agree = float(((dp * TEACHER_MULT).argmax(1) == (t_oof * TEACHER_MULT).argmax(1)).mean())
            res = eval_probs(dp * TEACHER_MULT, dev_y, dev_r, dev_a)
            print(f"  [{arch} ep {ep:02d}/{epochs}] loss={tl/nb:.4f} agree_T={t_agree:.4f} dev_cal(f1={res[0]:.4f} cn={res[1]:.4f} rg={res[2]:.4f} ag={res[3]:.4f}) ({time.time()-t0:.0f}s)", flush=True)

        torch.save(ema_m.state_dict(), s_dir / "ema_final.pt")
        export_and_eval(ema_m, TEACHER_MULT, arch, s_dir, tst_paths, tst_ids, f"{arch}_skd_tmult")

if __name__ == "__main__":
    main()
