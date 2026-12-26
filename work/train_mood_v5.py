import csv, json, os, sys, time, subprocess
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

CLASSES = ["calm", "happy", "sad", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG_SZ = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

def robot_aug(im_rgb: np.ndarray, sz=IMG_SZ, hard=True):
    h, w = im_rgb.shape[:2]
    if np.random.rand() < 0.85:
        m = np.random.uniform(0.0, 0.14)
        x0 = int(w * np.random.uniform(0, m))
        y0 = int(h * np.random.uniform(0, m))
        x1 = int(w * (1.0 - np.random.uniform(0, m)))
        y1 = int(h * (1.0 - np.random.uniform(0, m)))
        if x1 - x0 >= 24 and y1 - y0 >= 24:
            im_rgb = im_rgb[y0:y1, x0:x1]
    if np.random.rand() < 0.5:
        im_rgb = im_rgb[:, ::-1].copy()
    if hard and np.random.rand() < 0.50:
        dsz = int(np.random.choice([48, 64, 80, 96, 128]))
        im_rgb = cv2.resize(
            cv2.resize(im_rgb, (dsz, dsz), interpolation=cv2.INTER_AREA),
            (sz, sz), interpolation=cv2.INTER_LINEAR
        )
    else:
        im_rgb = cv2.resize(im_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.35:
        ang = np.random.uniform(-12, 12)
        M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), ang, 1.0)
        im_rgb = cv2.warpAffine(im_rgb, M, (sz, sz), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.30:
        k = int(np.random.choice([3, 5]))
        im_rgb = cv2.GaussianBlur(im_rgb, (k, k), np.random.uniform(0.3, 1.1))
    im_f = im_rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.80:
        gain = np.random.uniform(0.70, 1.34)
        gamma = np.random.uniform(0.80, 1.25)
        wb = np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip((im_f ** gamma) * gain * wb + np.random.uniform(-0.06, 0.06), 0.0, 1.0)
    if np.random.rand() < 0.40:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.008, 0.028), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def to_tensor(im_f):
    return torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))

class PathDS(Dataset):
    def __init__(self, paths, labels, soft_probs=None, is_crema=None, train=True, sz=IMG_SZ):
        self.paths = paths
        self.labels = np.asarray(labels, np.int64)
        self.soft_probs = soft_probs
        self.is_crema = np.ones(len(paths), np.float32) if is_crema is None else np.asarray(is_crema, np.float32)
        self.train = train
        self.sz = sz
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        bgr = cv2.imread(str(self.paths[i]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.train:
            im_f = robot_aug(rgb, sz=self.sz, hard=True)
        else:
            im_f = cv2.resize(rgb, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = to_tensor(im_f)
        y = int(self.labels[i])
        if self.soft_probs is not None:
            sp = torch.from_numpy(self.soft_probs[i].astype(np.float32))
            return x, y, sp, float(self.is_crema[i])
        return x, y

def load_fer_fast():
    root = Path("work/fer_fast")
    paths, labels = [], []
    with open(root / "index.csv") as f:
        rows = list(csv.reader(f))
    has_hdr = len(rows[0]) >= 2 and not rows[0][1].strip().isdigit() and rows[0][1].strip().lower() not in C2I
    for r in (rows[1:] if has_hdr else rows):
        if len(r) < 2: continue
        fn = r[0].strip()
        if not fn.endswith(".jpg"):
            fn = f"{int(fn):06d}.jpg" if fn.isdigit() else fn + ".jpg"
        fp = root / fn
        v = r[1].strip()
        cls = int(v) if v.isdigit() else C2I.get(v.lower(), -1)
        if fp.exists() and 0 <= cls < 4:
            paths.append(fp); labels.append(cls)
    assert len(paths) > 30000, f"load_fer_fast found only {len(paths)}"
    return paths, np.array(labels, dtype=np.int64)

def load_crema(split):
    sdir = Path(f"chatty-cv-test/data/mood/{split}")
    rows = list(csv.DictReader(open(sdir / "labels.csv")))
    id_k = [k for k in rows[0] if k in ("id", "image_id", "file", "filename")][0]
    y_k  = [k for k in rows[0] if k in ("mood", "emotion", "label")][0]
    paths = [sdir / "input/img" / f"{Path(r[id_k]).stem}.jpg" for r in rows]
    ids   = [Path(r[id_k]).stem for r in rows]
    y     = np.array([C2I[r[y_k]] for r in rows], dtype=np.int64)
    src_p = sdir / "sources.csv"
    s_rows = {}
    if src_p.exists():
        for sr in csv.DictReader(open(src_p)):
            sk = [k for k in sr if "id" in k or "file" in k][0]
            s_rows[Path(sr[sk]).stem] = sr
    groups, races, ages = [], [], []
    for i, r in zip(ids, rows):
        sr = s_rows.get(i, {})
        ak = [k for k in sr if "actor" in k or "speaker" in k or "subj" in k]
        groups.append(sr[ak[0]] if ak else r.get("actor", i))
        races.append(sr.get("race", r.get("race", "")))
        ages.append(sr.get("age_group", sr.get("age", r.get("age_group", r.get("age", "")))))
    return paths, ids, y, np.array(groups), np.array(races), np.array(ages)

def make_sample_weights(y, races, ages, race_pow=0.65, cls_pow=0.45, age_pow=0.25):
    y_cnt = Counter(y.tolist())
    r_cnt = Counter(races.tolist())
    a_cnt = Counter(ages.tolist())
    w = np.ones(len(y), np.float64)
    for i in range(len(y)):
        # Stronger boost for minority race (Asian!) and minority class (sad!)
        wc = (len(y) / (4.0 * max(1, y_cnt[int(y[i])]))) ** cls_pow
        wr = (len(y) / (max(1, len(r_cnt)) * max(1, r_cnt[races[i]]))) ** race_pow if races[i] else 1.0
        wa = (len(y) / (max(1, len(a_cnt)) * max(1, a_cnt[ages[i]]))) ** age_pow if ages[i] else 1.0
        w[i] = wc * wr * wa
    w = np.clip(w, 0.4, 5.0)
    return w / w.mean()

def eval_probs(probs, y, races=None, ages=None):
    pred = probs.argmax(1)
    f1s = f1_score(y, pred, average=None, labels=[0,1,2,3], zero_division=0)
    mf1 = float(f1s.mean())
    cm = (y == 0)
    calm_neg = float(((pred == 2) | (pred == 3))[cm].mean()) if cm.any() else 0.0
    rgap = agap = 0.0
    r_dict, a_dict = {}, {}
    if races is not None and len(set(races) - {""}) >= 2:
        for r in sorted(set(races)):
            if not r or (races == r).sum() < 20: continue
            m = (races == r)
            # metrics.py uses balanced accuracy by race!
            recs = [float((pred[m & (y == c)] == c).mean()) for c in range(4) if (m & (y == c)).any()]
            r_dict[r] = float(np.mean(recs))
        if len(r_dict) >= 2: rgap = max(r_dict.values()) - min(r_dict.values())
    if ages is not None and len(set(ages) - {""}) >= 2:
        for a in sorted(set(ages)):
            if not a or (ages == a).sum() < 20: continue
            m = (ages == a)
            recs = [float((pred[m & (y == c)] == c).mean()) for c in range(4) if (m & (y == c)).any()]
            a_dict[a] = float(np.mean(recs))
        if len(a_dict) >= 2: agap = max(a_dict.values()) - min(a_dict.values())
    return mf1, calm_neg, rgap, agap, f1s, r_dict, a_dict

def fit_calibrator_v5(probs, y, races, ages, target_cn=0.055):
    # Optimize EXACT multi-objective score with NO artificial corner pinning,
    # keeping calm_neg strictly <= target_cn (margin for actor shift to test!)
    rng = np.random.RandomState(42)
    best_sc, best_m = -1e9, np.ones(4, np.float32)

    # First coarse grid fixing m1=1.0 (mult is scale-invariant!)
    cands = [np.ones(4, np.float32)]
    for m0 in np.linspace(0.9, 3.0, 12):
        for m2 in np.linspace(0.45, 1.8, 12):
            for m3 in np.linspace(0.35, 1.3, 12):
                cands.append(np.array([m0, 1.0, m2, m3], np.float32))
    # Random fine jitter around top coarse hits
    def score_m(m):
        pr = (probs * m[None, :]).argmax(1)
        f1s = f1_score(y, pr, average=None, labels=[0,1,2,3], zero_division=0)
        mf1 = float(f1s.mean())
        cn = float(((pr == 2) | (pr == 3))[y == 0].mean())
        # Compute balanced-accuracy race & age gaps (matching metrics.py!)
        rgap = agap = 0.0
        rvals = []
        for r in set(races):
            if not r: continue
            mk = (races == r)
            recs = [float((pr[mk & (y == c)] == c).mean()) for c in range(4) if (mk & (y == c)).any()]
            if len(recs) == 4: rvals.append(float(np.mean(recs)))
        if len(rvals) >= 2: rgap = max(rvals) - min(rvals)
        avals = []
        for a in set(ages):
            if not a: continue
            mk = (ages == a)
            recs = [float((pr[mk & (y == c)] == c).mean()) for c in range(4) if (mk & (y == c)).any()]
            if len(recs) == 4: avals.append(float(np.mean(recs)))
        if len(avals) >= 2: agap = max(avals) - min(avals)
        pen_cn = 0.0 if cn <= target_cn else 6.0 * (cn - target_cn)
        pen_rg = 0.0 if rgap <= 0.065 else 1.5 * (rgap - 0.065)
        pen_ag = 0.0 if agap <= 0.065 else 1.5 * (agap - 0.065)
        reg = 0.008 * float(np.sum(np.log(m) ** 2))
        return mf1 - pen_cn - pen_rg - pen_ag - reg

    scored = [(score_m(m), m) for m in cands]
    scored.sort(key=lambda t: t[0], reverse=True)
    best_sc, best_m = scored[0]
    for _, bm in scored[:15]:
        for _ in range(120):
            m = bm * np.exp(rng.normal(0, 0.10, 4)).astype(np.float32)
            m[1] = 1.0
            m = np.clip(m, 0.25, 4.0)
            sc = score_m(m)
            if sc > best_sc:
                best_sc, best_m = sc, m
    return best_m / np.exp(np.mean(np.log(best_m)))

def mood_loss(logits, y, sp=None, is_crema=None, lambda_cn=0.55, kd_w=0.45, T=2.5, ls=0.04, sad_boost=1.25):
    cw = logits.new_tensor([1.0, 1.0, sad_boost, 1.0])
    ce = F.cross_entropy(logits, y, weight=cw, label_smoothing=ls, reduction="none")
    probs = F.softmax(logits, dim=-1)
    # Direct asymmetric penalty on calm -> {sad, angry}
    is_calm = (y == 0).float()
    if is_crema is not None:
        # Focus calm penalty primarily on real CREMA-D domain (where resting faces matter)
        w_cn = is_calm * (0.4 + 0.6 * is_crema)
    else:
        w_cn = is_calm
    cn_pen = (w_cn * (probs[:, 2] + 1.15 * probs[:, 3])).sum() / (w_cn.sum() + 1e-6)
    if sp is not None:
        t_soft = F.softmax(torch.log(sp.clamp(1e-5)) / T, dim=-1)
        kd = F.kl_div(F.log_softmax(logits / T, dim=-1), t_soft, reduction="batchmean") * (T * T)
        return (1.0 - kd_w) * ce.mean() + kd_w * kd + lambda_cn * cn_pen
    return ce.mean() + lambda_cn * cn_pen

def predict_tta(model, paths, device, sz=IMG_SZ, bs=64, tta=True):
    model.eval()
    ds = PathDS(paths, np.zeros(len(paths), np.int64), train=False, sz=sz)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    ps = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                p = F.softmax(model(x), dim=-1)
                if tta:
                    p = 0.5 * (p + F.softmax(model(torch.flip(x, dims=[-1])), dim=-1))
            ps.append(p.cpu().numpy())
    return np.concatenate(ps, axis=0)

def run_official(csv_p, label=""):
    print(f"\n=== OFFICIAL TEST [{label}] ===", flush=True)
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                    "chatty-cv-test/data/mood/test/labels.csv", str(csv_p)], check=False)

def export_and_bench_onnx(model, mult, onnx_p, sz=IMG_SZ):
    class MoodWrap(nn.Module):
        def __init__(self, core, mult):
            super().__init__()
            self.core = core
            self.register_buffer("mult", torch.tensor(mult, dtype=torch.float32).view(1, 4))
        def forward(self, x):
            return F.softmax(self.core(x), dim=-1) * self.mult
    wrap = MoodWrap(model.cpu().eval(), mult).eval()
    torch.onnx.export(wrap, torch.randn(1, 3, sz, sz), str(onnx_p),
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
    x_np = np.random.randn(1, 3, sz, sz).astype(np.float32)
    for _ in range(10): sess.run(None, {"input": x_np})
    t0 = time.perf_counter(); N = 80
    for _ in range(N): sess.run(None, {"input": x_np})
    ms1 = (time.perf_counter() - t0) * 1000 / N
    print(f"Exported {onnx_p} ({onnx_p.stat().st_size/1e6:.2f} MB) | 1-thr x86={ms1:.2f} ms/img | mult={np.round(mult,4).tolist()}", flush=True)
    return sess, ms1

def main():
    out = Path("work/models_mood_v5")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    fer_paths, fer_y = load_fer_fast()
    dev_paths, dev_ids, dev_y, dev_g, dev_r, dev_a = load_crema("dev")
    tst_paths, tst_ids, tst_y, _, _, _ = load_crema("test")

    print(f"[mood-v5] FER={len(fer_paths)} | CREMA-D dev={len(dev_y)} (actors={len(set(dev_g))}) | test={len(tst_y)}")
    print("CREMA-D dev class counts:", {CLASSES[k]: int(v) for k, v in sorted(Counter(dev_y.tolist()).items())})
    print("CREMA-D dev race counts :", dict(sorted(Counter(dev_r.tolist()).items())))
    print("CREMA-D dev age counts  :", dict(sorted(Counter(dev_a.tolist()).items())))
    # Print actor count per race
    race_actors = {}
    for g, r in zip(dev_g, dev_r):
        race_actors.setdefault(r, set()).add(g)
    print("CREMA-D dev actors/race :", {k: len(v) for k, v in sorted(race_actors.items())})

    # === 1. Teacher v5 (convnext_small @160, race+class balanced + FER replay + calm_neg loss!) ===
    t_dir = out / "teacher_convnext_s"
    t_dir.mkdir(parents=True, exist_ok=True)
    t_name = "convnext_small.fb_in22k_ft_in1k"
    s1_ckpt = Path("work/models_mood_v4/teacher_convnext_s/stage1.pt")
    assert s1_ckpt.exists(), "Missing v4 teacher stage1.pt!"

    oof_p = t_dir / "t_oof.npy"
    ten_p = t_dir / "t_test.npy"
    soft_p = t_dir / "fer_soft_5f.npy"
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(dev_paths, dev_y, dev_g))

    if not oof_p.exists():
        print(f"\n=== Training TEACHER v5 ({t_name} @160, race+class balanced + calm_neg loss + FER replay) ===", flush=True)
        t_oof = np.zeros((len(dev_y), 4), np.float32)
        t_test = np.zeros((len(tst_y), 4), np.float32)
        t0 = time.time()
        rng = np.random.RandomState(SEED)
        for fd, (tr_i, va_i) in enumerate(splits):
            f_ckpt = t_dir / f"fold{fd}.pt"
            model = timm.create_model(t_name, pretrained=False, num_classes=4, drop_path_rate=0.22).to(device)
            if f_ckpt.exists():
                model.load_state_dict(torch.load(f_ckpt, map_location=device))
            else:
                model.load_state_dict(torch.load(s1_ckpt, map_location=device))
                # Build race+class balanced CREMA-D fold sampler + 1200 random FER replay per epoch!
                tr_p_c = [dev_paths[i] for i in tr_i]
                tr_y_c = dev_y[tr_i]
                tr_r_c = dev_r[tr_i]
                tr_a_c = dev_a[tr_i]
                sw_c = make_sample_weights(tr_y_c, tr_r_c, tr_a_c, race_pow=0.70, cls_pow=0.35, age_pow=0.20)
                opt = torch.optim.AdamW(model.parameters(), lr=5.5e-5, weight_decay=3e-2)
                epochs = 16
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
                scaler = torch.amp.GradScaler("cuda")
                best_sc, best_st = -9e9, None
                for ep in range(1, epochs + 1):
                    # Draw race/class-balanced CREMA-D indices (size = 1.0x tr_i) + 1000 FER replay
                    pick_c = rng.choice(len(tr_i), size=len(tr_i), replace=True, p=sw_c / sw_c.sum())
                    pick_f = rng.choice(len(fer_paths), size=900, replace=False)
                    ep_paths = [tr_p_c[k] for k in pick_c] + [fer_paths[k] for k in pick_f]
                    ep_y = np.concatenate([tr_y_c[pick_c], fer_y[pick_f]])
                    ep_is_c = np.concatenate([np.ones(len(pick_c), np.float32), np.zeros(len(pick_f), np.float32)])
                    ep_ds = PathDS(ep_paths, ep_y, is_crema=ep_is_c, train=True, sz=IMG_SZ)
                    ep_dl = DataLoader(ep_ds, batch_size=32, shuffle=True, num_workers=6, pin_memory=True, drop_last=False)
                    model.train()
                    for x, y in ep_dl:
                        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda"):
                            loss = mood_loss(model(x), y, lambda_cn=0.50, sad_boost=1.35, ls=0.04)
                        scaler.scale(loss).backward(); scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        scaler.step(opt); scaler.update()
                    sched.step()
                    if ep >= 6 and (ep % 2 == 0 or ep >= 12):
                        vp = predict_tta(model, [dev_paths[i] for i in va_i], device, sz=IMG_SZ)
                        mf1, cn, rg, ag, f1s, _, _ = eval_probs(vp, dev_y[va_i], dev_r[va_i], dev_a[va_i])
                        sc = mf1 - 1.2 * max(0.0, cn - 0.08) - 0.35 * max(0.0, rg - 0.06)
                        if sc > best_sc:
                            best_sc = sc
                            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_st)
                torch.save(best_st, f_ckpt)
            t_oof[va_i] = predict_tta(model, [dev_paths[i] for i in va_i], device, sz=IMG_SZ)
            t_test += predict_tta(model, tst_paths, device, sz=IMG_SZ) / 5.0
            mf1, cn, rg, ag, f1s, rd, _ = eval_probs(t_oof[va_i], dev_y[va_i], dev_r[va_i], dev_a[va_i])
            print(f"  [T5 fold {fd}/4] f1={mf1:.4f} cn={cn:.4f} rg={rg:.4f} per={np.round(f1s,3)} ({time.time()-t0:.0f}s)", flush=True)
        np.save(oof_p, t_oof); np.save(ten_p, t_test)
    t_oof = np.load(oof_p); t_test = np.load(ten_p)
    mf1, cn, rg, ag, f1s, rd, ad = eval_probs(t_oof, dev_y, dev_r, dev_a)
    print(f"\n=== TEACHER v5 OOF (raw) === f1={mf1:.4f} cn={cn:.4f} rg={rg:.4f} ag={ag:.4f} per={np.round(f1s,3)}")
    print("  by race:", {k: round(v, 4) for k, v in rd.items()}, "| by age:", {k: round(v, 4) for k, v in ad.items()})
    mt = fit_calibrator_v5(t_oof, dev_y, dev_r, dev_a, target_cn=0.060)
    mf1, cn, rg, ag, f1s, rd, ad = eval_probs(t_oof * mt, dev_y, dev_r, dev_a)
    print(f"  cal m={np.round(mt,3)} -> OOF f1={mf1:.4f} cn={cn:.4f} rg={rg:.4f} ag={ag:.4f} per={np.round(f1s,3)}")
    t_csv = t_dir / "teacher_v5_test.csv"
    with open(t_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mood"])
        for i, p in zip(tst_ids, t_test * mt): w.writerow([i, CLASSES[int(p.argmax())]])
    run_official(t_csv, "TEACHER v5 convnext_s @160 5-fold")

    # Compute 5-fold ensemble teacher soft labels on ALL 41k FER+AffectHQ!
    if not soft_p.exists():
        print("\nComputing 5-fold TEACHER v5 soft probs on 41k FER+AffectHQ...", flush=True)
        fer_soft = np.zeros((len(fer_paths), 4), np.float32)
        t0 = time.time()
        for fd in range(5):
            m = timm.create_model(t_name, pretrained=False, num_classes=4).to(device)
            m.load_state_dict(torch.load(t_dir / f"fold{fd}.pt", map_location=device))
            fer_soft += predict_tta(m, fer_paths, device, sz=IMG_SZ, bs=192, tta=False) / 5.0
            print(f"  [fer_soft fold {fd}/4] ({time.time()-t0:.0f}s)", flush=True)
        np.save(soft_p, fer_soft)
    fer_soft = np.load(soft_p)

    # === 2. Distill BOTH mobilenetv3_large_100 @160 AND mobilenetv3_small_100 @160 ===
    for arch, s_ep1, s_ep2, lr1, lr2 in [
        ("mobilenetv3_large_100", 14, 20, 1.0e-3, 2.5e-4),
        ("mobilenetv3_small_100", 14, 20, 1.3e-3, 3.0e-4),
    ]:
        s_dir = out / f"student_{arch}"
        s_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ STUDENT v5: {arch} @160 ================", flush=True)

        # Stage 1: Distill on ALL 41k FER+AffectHQ with 5-fold teacher soft labels + mild sad boost
        st_s1 = s_dir / "s1.pt"
        if not st_s1.exists():
            m = timm.create_model(arch, pretrained=True, num_classes=4, drop_rate=0.18).to(device)
            ds = PathDS(fer_paths, fer_y, soft_probs=fer_soft, is_crema=np.zeros(len(fer_y)), train=True, sz=IMG_SZ)
            dl = DataLoader(ds, batch_size=96, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
            opt = torch.optim.AdamW(m.parameters(), lr=lr1, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr1 * 1.2, epochs=s_ep1, steps_per_epoch=len(dl), pct_start=0.15)
            scaler = torch.amp.GradScaler("cuda")
            t0 = time.time()
            for ep in range(1, s_ep1 + 1):
                m.train(); tl = nb = 0
                for x, y, sp, ic in dl:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    sp, ic = sp.to(device, non_blocking=True), ic.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        loss = mood_loss(m(x), y, sp=sp, is_crema=ic, lambda_cn=0.35, kd_w=0.60, sad_boost=1.20)
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
                    if scaler.get_scale() >= old_s: sched.step()
                    tl += float(loss.item()); nb += 1
                if ep % 4 == 0 or ep == s_ep1:
                    print(f"  [{arch} s1] ep {ep}/{s_ep1} loss={tl/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
            torch.save(m.state_dict(), st_s1)

        # Stage 2: 5-fold actor-disjoint student (race+class balanced CREMA-D + FER replay + teacher OOF KD + calm_neg loss)
        s_oof = np.zeros((len(dev_y), 4), np.float32)
        s_test = np.zeros((len(tst_y), 4), np.float32)
        rng = np.random.RandomState(SEED + 7)
        for fd, (tr_i, va_i) in enumerate(splits):
            m = timm.create_model(arch, pretrained=False, num_classes=4, drop_rate=0.22).to(device)
            m.load_state_dict(torch.load(st_s1, map_location=device))
            sw_c = make_sample_weights(dev_y[tr_i], dev_r[tr_i], dev_a[tr_i], race_pow=0.75, cls_pow=0.35, age_pow=0.20)
            opt = torch.optim.AdamW(m.parameters(), lr=lr2, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s_ep2, eta_min=1.5e-5)
            scaler = torch.amp.GradScaler("cuda")
            best_sc, best_st = -9e9, None
            for ep in range(1, s_ep2 + 1):
                pick_c = rng.choice(len(tr_i), size=len(tr_i), replace=True, p=sw_c / sw_c.sum())
                pick_f = rng.choice(len(fer_paths), size=1200, replace=False)
                gidx = tr_i[pick_c]
                ep_p = [dev_paths[k] for k in gidx] + [fer_paths[k] for k in pick_f]
                ep_y = np.concatenate([dev_y[gidx], fer_y[pick_f]])
                ep_sp = np.concatenate([t_oof[gidx], fer_soft[pick_f]], axis=0)
                ep_ic = np.concatenate([np.ones(len(pick_c), np.float32), np.zeros(len(pick_f), np.float32)])
                ep_ds = PathDS(ep_p, ep_y, soft_probs=ep_sp, is_crema=ep_ic, train=True, sz=IMG_SZ)
                ep_dl = DataLoader(ep_ds, batch_size=48, shuffle=True, num_workers=6, pin_memory=True)
                m.train()
                for x, y, sp, ic in ep_dl:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    sp, ic = sp.to(device, non_blocking=True), ic.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        loss = mood_loss(m(x), y, sp=sp, is_crema=ic, lambda_cn=0.60, kd_w=0.50, sad_boost=1.35)
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    scaler.step(opt); scaler.update()
                sched.step()
                if ep >= 8 and (ep % 2 == 0 or ep >= 16):
                    vp = predict_tta(m, [dev_paths[i] for i in va_i], device, sz=IMG_SZ, tta=False)
                    mf1, cn, rg, ag, _, _, _ = eval_probs(vp, dev_y[va_i], dev_r[va_i], dev_a[va_i])
                    sc = mf1 - 1.2 * max(0.0, cn - 0.075) - 0.35 * max(0.0, rg - 0.06)
                    if sc > best_sc:
                        best_sc = sc; best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_st)
            torch.save(best_st, s_dir / f"fold{fd}.pt")
            s_oof[va_i] = predict_tta(m, [dev_paths[i] for i in va_i], device, sz=IMG_SZ, tta=False)
            s_test += predict_tta(m, tst_paths, device, sz=IMG_SZ, tta=False) / 5.0
            mf1, cn, rg, ag, f1s, _, _ = eval_probs(s_oof[va_i], dev_y[va_i], dev_r[va_i], dev_a[va_i])
            print(f"  [{arch} fold {fd}/4] f1={mf1:.4f} cn={cn:.4f} rg={rg:.4f} per={np.round(f1s,3)}", flush=True)

        np.save(s_dir / "s_oof.npy", s_oof); np.save(s_dir / "s_test.npy", s_test)
        raw_res = eval_probs(s_oof, dev_y, dev_r, dev_a)
        print(f"  [{arch} OOF RAW] f1={raw_res[0]:.4f} cn={raw_res[1]:.4f} rg={raw_res[2]:.4f} ag={raw_res[3]:.4f} per={np.round(raw_res[4],3)}")
        print("    by race:", {k: round(v, 4) for k, v in raw_res[5].items()})
        for tgt in [0.050, 0.060, 0.075]:
            mc = fit_calibrator_v5(s_oof, dev_y, dev_r, dev_a, target_cn=tgt)
            rr = eval_probs(s_oof * mc, dev_y, dev_r, dev_a)
            print(f"    OOF cal(cn<={tgt:.3f}): m={np.round(mc,3)} -> f1={rr[0]:.4f} cn={rr[1]:.4f} rg={rr[2]:.4f} ag={rr[3]:.4f} per={np.round(rr[4],3)}")
        # Pick conservative OOF operating point (cn <= 0.055) for shift safety to unseen actors!
        m_final = fit_calibrator_v5(s_oof, dev_y, dev_r, dev_a, target_cn=0.055)

        # Train final SINGLE student on 100% CREMA-D dev (race+class balanced) + FER replay + full teacher OOF!
        print(f"  Training FINAL single {arch} @160 on 100% dev + FER replay...", flush=True)
        mf = timm.create_model(arch, pretrained=False, num_classes=4, drop_rate=0.22).to(device)
        mf.load_state_dict(torch.load(st_s1, map_location=device))
        sw_all = make_sample_weights(dev_y, dev_r, dev_a, race_pow=0.75, cls_pow=0.35, age_pow=0.20)
        opt = torch.optim.AdamW(mf.parameters(), lr=lr2 * 0.9, weight_decay=2.5e-2)
        f_ep = 16
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=f_ep, eta_min=1.5e-5)
        scaler = torch.amp.GradScaler("cuda")
        for ep in range(1, f_ep + 1):
            pick_c = rng.choice(len(dev_y), size=len(dev_y), replace=True, p=sw_all / sw_all.sum())
            pick_f = rng.choice(len(fer_paths), size=1400, replace=False)
            ep_p = [dev_paths[k] for k in pick_c] + [fer_paths[k] for k in pick_f]
            ep_y = np.concatenate([dev_y[pick_c], fer_y[pick_f]])
            ep_sp = np.concatenate([t_oof[pick_c], fer_soft[pick_f]], axis=0)
            ep_ic = np.concatenate([np.ones(len(pick_c), np.float32), np.zeros(len(pick_f), np.float32)])
            ep_dl = DataLoader(PathDS(ep_p, ep_y, soft_probs=ep_sp, is_crema=ep_ic, train=True, sz=IMG_SZ),
                               batch_size=48, shuffle=True, num_workers=6, pin_memory=True)
            mf.train()
            for x, y, sp, ic in ep_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                sp, ic = sp.to(device, non_blocking=True), ic.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = mood_loss(mf(x), y, sp=sp, is_crema=ic, lambda_cn=0.60, kd_w=0.50, sad_boost=1.35)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mf.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            sched.step()
        torch.save(mf.state_dict(), s_dir / "final.pt")
        meta = {"arch": arch, "img_sz": IMG_SZ, "mult": [float(x) for x in m_final], "classes": CLASSES}
        (s_dir / "meta.json").write_text(json.dumps(meta, indent=2))

        onnx_p = s_dir / f"mood_{arch}_160.onnx"
        sess, ms1 = export_and_bench_onnx(mf, m_final, onnx_p, sz=IMG_SZ)
        preds = []
        for p in tst_paths:
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            x = ((im_f - MEAN) / STD).transpose(2, 0, 1)[None]
            preds.append(CLASSES[int(sess.run(None, {"input": x})[0][0].argmax())])
        csv_p = s_dir / "test_final.csv"
        with open(csv_p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "mood"])
            for i, pr in zip(tst_ids, preds): w.writerow([i, pr])
        run_official(csv_p, f"SINGLE {arch} @160 ({ms1:.2f} ms 1-thr)")

if __name__ == "__main__":
    main()
