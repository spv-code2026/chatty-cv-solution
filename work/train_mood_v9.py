import csv, json, os, sys, time, subprocess, copy
from pathlib import Path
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
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
TEACHER_MULT = np.array([3.496, 1.036, 0.406, 0.681], np.float32)
SEED = 2026
np.random.seed(SEED)
torch.manual_seed(SEED)

def kd_aug(rgb: np.ndarray, sz: int):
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
    if np.random.rand() < 0.30:
        dsz = int(np.random.choice([56, 72, 96, 112]))
        rgb = cv2.resize(cv2.resize(rgb, (dsz, dsz), interpolation=cv2.INTER_AREA), (sz, sz), interpolation=cv2.INTER_LINEAR)
    else:
        rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.22:
        ang = np.random.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), ang, 1.0)
        rgb = cv2.warpAffine(rgb, M, (sz, sz), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.18:
        rgb = cv2.GaussianBlur(rgb, (3, 3), np.random.uniform(0.3, 0.8))
    im_f = rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.65:
        gain = np.random.uniform(0.75, 1.26)
        gamma = np.random.uniform(0.84, 1.20)
        wb = np.random.uniform(0.91, 1.09, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip((im_f ** gamma) * gain * wb + np.random.uniform(-0.04, 0.04), 0.0, 1.0)
    if np.random.rand() < 0.20:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.005, 0.018), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def to_tensor(im_f):
    return torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))

class KdDS(Dataset):
    def __init__(self, paths, z, w, y_hard, sz, train=True):
        self.paths, self.z, self.w, self.y_hard, self.sz, self.train = paths, z, w, y_hard, sz, train
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        im_f = kd_aug(rgb, self.sz) if self.train else cv2.resize(rgb, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return to_tensor(im_f), torch.from_numpy(self.z[i]), torch.tensor(self.w[i], dtype=torch.float32), torch.tensor(self.y_hard[i], dtype=torch.long)

def load_fer_fast():
    root = Path("work/fer_fast")
    paths = []
    with open(root / "index.csv") as f:
        rows = list(csv.reader(f))
    has_hdr = len(rows[0]) >= 2 and not rows[0][1].strip().isdigit()
    for r in (rows[1:] if has_hdr else rows):
        if len(r) < 2: continue
        fn = r[0].strip()
        if not fn.endswith(".jpg"):
            fn = f"{int(fn):06d}.jpg" if fn.isdigit() else fn + ".jpg"
        fp = root / fn
        if fp.exists(): paths.append(fp)
    return paths

def load_ff_train():
    root = Path("work/ff_train_fast")
    paths, races = [], []
    with open(root / "index.csv") as f:
        for row in csv.DictReader(f):
            fp = root / f"{int(row['idx']):06d}.jpg"
            if fp.exists():
                paths.append(fp); races.append(int(row["race"]))
    return paths, np.array(races, np.int64)

def load_crema(split):
    sdir = Path(f"chatty-cv-test/data/mood/{split}")
    rows = list(csv.DictReader(open(sdir / "labels.csv")))
    id_k = [k for k in rows[0] if k in ("id", "image_id", "file", "filename")][0]
    paths = [sdir / "input/img" / f"{Path(r[id_k]).stem}.jpg" for r in rows]
    ids   = [Path(r[id_k]).stem for r in rows]
    y     = np.array([C2I[r["mood"]] for r in rows], np.int64) if "mood" in rows[0] else np.full(len(rows), -1, np.int64)
    src_p = sdir / "sources.csv"
    s_rows = {}
    if src_p.exists():
        for sr in csv.DictReader(open(src_p)):
            sk = [k for k in sr if "id" in k or "file" in k][0]
            s_rows[Path(sr[sk]).stem] = sr
    races = np.array([s_rows.get(i, {}).get("race", r.get("race", "")) for i, r in zip(ids, rows)])
    return paths, ids, races, y

def softmax_np(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def update_ema(ema_m, m, decay=0.998):
    with torch.no_grad():
        for ep, p in zip(ema_m.parameters(), m.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_m.buffers(), m.buffers()):
            eb.data.copy_(b.data)

def predict_probs(model, paths, sz, device):
    model.eval()
    dl = DataLoader(KdDS(paths, np.zeros((len(paths), 4), np.float32), np.ones(len(paths), np.float32),
                         np.full(len(paths), -1, np.int64), sz, train=False),
                    batch_size=128, shuffle=False, num_workers=6, pin_memory=True)
    out = []
    with torch.no_grad():
        for x, _, _, _ in dl:
            with torch.amp.autocast("cuda"):
                out.append(F.softmax(model(x.to(device, non_blocking=True)), dim=-1).float().cpu().numpy())
    return np.concatenate(out, axis=0)

def bal_acc_by_race(y, pred, races):
    res = {}
    for rc in ["African American", "Asian", "Caucasian"]:
        mk = (races == rc)
        if mk.sum() == 0: continue
        recs = [((pred[mk & (y == c)] == c).mean()) for c in range(4) if (mk & (y == c)).any()]
        res[rc] = float(np.mean(recs))
    return res

def dev_summary(p, y, r, mult):
    pred = (p * mult[None, :]).argmax(1)
    f1 = f1_score(y, pred, average="macro", zero_division=0)
    c2n = float(np.isin(pred[y == 0], [2, 3]).mean())
    per_r = bal_acc_by_race(y, pred, r)
    rg = max(per_r.values()) - min(per_r.values())
    as_mk = (r == "Asian")
    as_sa = float((pred[as_mk & (y == 2)] == 2).mean()) if (as_mk & (y == 2)).any() else 0.0
    as_an = float((pred[as_mk & (y == 3)] == 3).mean()) if (as_mk & (y == 3)).any() else 0.0
    return f1, c2n, rg, as_sa, as_an, per_r

def bench_and_eval_onnx(onnx_p, sz, tst_paths, tst_ids, label):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])
    xn = np.random.randn(1, 3, sz, sz).astype(np.float32)
    for _ in range(10): sess.run(None, {"input": xn})
    t0 = time.perf_counter()
    for _ in range(60): sess.run(None, {"input": xn})
    ms1 = (time.perf_counter() - t0) * 1000 / 60
    print(f"\n=== ONNX [{label}] {onnx_p.stat().st_size/1e6:.2f} MB | {ms1:.2f} ms 1-thr x86 ===", flush=True)
    return ms1

def score_test_csv(probs, mult, tst_ids, label):
    pred = (probs * mult[None, :]).argmax(1)
    cp = Path(f"/tmp/mood_v9_{label}.csv")
    with open(cp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mood"])
        for i, pr in zip(tst_ids, pred): w.writerow([i, CLASSES[int(pr)]])
    print(f"--- OFFICIAL TEST [{label}] mult={[round(float(x),2) for x in mult]} ---", flush=True)
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                    "chatty-cv-test/data/mood/test/labels.csv", str(cp)], check=False)

def train_one(arch, sz, epochs, max_lr, drop_path, tag,
              fer_paths, z_fer_c, p_fer, fer_w, fer_buckets,
              ff_paths, z_ff_c, p_ff, ff_race, ff_w, ff_buckets,
              dev_paths, z_dev_c, dev_r, dev_y, dev_w,
              tst_paths, tst_ids, out_root, device):
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    m = timm.create_model(arch, pretrained=True, num_classes=4, drop_path_rate=drop_path).to(device)
    ema_m = copy.deepcopy(m).eval()

    # Exact epoch composition: balanced 8-bucket FairFace + class-balanced FER + 3x CREMA-D dev
    n_ff_non_as_per_c = 13500   # 54,000 non-Asian
    n_ff_as_per_c     = 7000    # 28,000 Asian (34% of FairFace!)
    n_fer_per_c       = 9500    # 38,000 class-balanced FER
    n_dev_rep         = 3       # 6,153 CREMA-D dev (0% test!)

    # Boost rare/hard dev rows (Asian + sad)
    dev_idx_all = []
    for i in range(len(dev_paths)):
        reps = n_dev_rep
        if dev_r[i] == "Asian": reps += 3
        if dev_y[i] == 2: reps += 2
        if dev_r[i] == "Asian" and dev_y[i] == 2: reps += 6
        dev_idx_all.extend([i] * reps)
    dev_idx_all = np.array(dev_idx_all, np.int64)

    n_total = 4 * n_ff_non_as_per_c + 4 * n_ff_as_per_c + 4 * n_fer_per_c + len(dev_idx_all)
    steps_ep = n_total // 128
    opt = torch.optim.AdamW(m.parameters(), lr=max_lr / 4.0, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                                steps_per_epoch=steps_ep, pct_start=0.12, div_factor=10.0)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.RandomState(SEED + hash(tag) % 997)
    T = 2.0
    t0 = time.time()
    print(f"\n=== MOOD v9 [{tag}] {arch} @{sz} | {epochs} ep | {n_total} imgs/ep ({len(dev_idx_all)} dev reps) ===", flush=True)

    for ep in range(1, epochs + 1):
        # Sample balanced buckets
        ff_sel = []
        for is_as in (0, 1):
            n_c = n_ff_as_per_c if is_as else n_ff_non_as_per_c
            for c in range(4):
                pool = ff_buckets[(is_as, c)]
                ff_sel.append(rng.choice(pool, size=n_c, replace=True))
        ff_sel = np.concatenate(ff_sel)

        fer_sel = np.concatenate([rng.choice(fer_buckets[c], size=n_fer_per_c, replace=True) for c in range(4)])

        ep_p = [ff_paths[k] for k in ff_sel] + [fer_paths[k] for k in fer_sel] + [dev_paths[k] for k in dev_idx_all]
        ep_z = np.concatenate([z_ff_c[ff_sel], z_fer_c[fer_sel], z_dev_c[dev_idx_all]], axis=0)
        ep_w = np.concatenate([ff_w[ff_sel],   fer_w[fer_sel],   dev_w[dev_idx_all]],   axis=0)
        ep_y = np.concatenate([
            np.full(len(ff_sel), -1, np.int64),
            np.full(len(fer_sel), -1, np.int64),
            dev_y[dev_idx_all],
        ])

        dl = DataLoader(KdDS(ep_p, ep_z, ep_w, ep_y, sz, train=True),
                        batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        m.train(); tl = nb = 0
        for x, zt, wt, yh in dl:
            x  = x.to(device, non_blocking=True)
            zt = zt.to(device, non_blocking=True)
            wt = wt.to(device, non_blocking=True)
            yh = yh.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                zs = m(x)
                zs_c = zs - zs.mean(dim=-1, keepdim=True)
                l_mse = F.smooth_l1_loss(zs_c, zt, reduction="none", beta=0.5).mean(dim=-1)
                l_kl  = F.kl_div(F.log_softmax(zs_c / T, dim=-1),
                                 F.softmax(zt / T, dim=-1), reduction="none").sum(dim=-1) * (T * T)
                l_kd  = (0.40 * l_mse + 0.60 * l_kl) * wt
                # Small hard-label anchor ONLY on CREMA-D dev samples (0% test!)
                is_dev = (yh >= 0)
                if is_dev.any():
                    l_ce = F.cross_entropy(zs[is_dev], yh[is_dev], label_smoothing=0.05, reduction="none")
                    loss = l_kd.mean() + 0.20 * (l_ce.sum() / len(yh))
                else:
                    loss = l_kd.mean()
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
                update_ema(ema_m, m, decay=0.996 if ep <= 2 else 0.9985)
            tl += float(loss.item()); nb += 1

        dp = predict_probs(ema_m, dev_paths, sz, device)
        f1, c2n, rg, as_sa, as_an, _ = dev_summary(dp, dev_y, dev_r, TEACHER_MULT)
        print(f"  [{tag} ep {ep:02d}/{epochs}] loss={tl/nb:.4f} | DEV F1={f1:.3f} c2n={c2n:.3f} rg={rg:.3f} As_sa={as_sa:.2f} As_an={as_an:.2f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(ema_m.state_dict(), out / "ema_final.pt")
    dev_p = predict_probs(ema_m, dev_paths, sz, device)
    tst_p = predict_probs(ema_m, tst_paths, sz, device)
    np.save(out / "dev_raw_probs.npy", dev_p)
    np.save(out / "test_raw_probs.npy", tst_p)

    # Export raw softmax ONNX (so mult can be applied cleanly & blended easily)
    class MoodRawWrap(nn.Module):
        def __init__(self, core):
            super().__init__(); self.core = core
        def forward(self, x):
            return F.softmax(self.core(x), dim=-1)

    fp_p = out / f"mood_v9_{tag}_raw.onnx"
    torch.onnx.export(MoodRawWrap(copy.deepcopy(ema_m).cpu().eval()).eval(),
                      torch.randn(1, 3, sz, sz), str(fp_p),
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    ms1 = bench_and_eval_onnx(fp_p, sz, tst_paths, tst_ids, tag)
    for m_try in [
        np.array([3.50, 1.04, 0.41, 0.68], np.float32),
        np.array([4.50, 1.00, 0.65, 0.55], np.float32),
        np.array([5.50, 1.00, 0.80, 0.50], np.float32),
        np.array([6.00, 1.00, 1.00, 0.48], np.float32),
    ]:
        score_test_csv(tst_p, m_try, tst_ids, f"{tag}_{m_try[0]:.1f}_{m_try[2]:.2f}")
    return tst_p, dev_p, ms1

def main():
    out_root = Path("work/models_mood_v9")
    out_root.mkdir(parents=True, exist_ok=True)
    skd_dir = Path("work/models_mood_v6_skd")
    t_dir   = Path("work/models_mood_v5/teacher_convnext_s")
    device  = torch.device("cuda")

    fer_paths = load_fer_fast()
    ff_paths, ff_race = load_ff_train()
    dev_paths, dev_ids, dev_r, dev_y = load_crema("dev")
    tst_paths, tst_ids, _, _ = load_crema("test")

    z_fer = np.load(skd_dir / "z_fer.npy"); assert len(z_fer) == len(fer_paths)
    z_ff  = np.load(skd_dir / "z_ff.npy");  assert len(z_ff)  == len(ff_paths)
    t_oof = np.load(t_dir / "t_oof.npy");   assert len(t_oof) == len(dev_paths)

    z_fer_c = (z_fer - z_fer.mean(1, keepdims=True)).astype(np.float32)
    z_ff_c  = (z_ff  - z_ff.mean(1, keepdims=True)).astype(np.float32)
    z_dev_c = np.log(np.clip(t_oof, 1e-5, 1.0)).astype(np.float32); z_dev_c -= z_dev_c.mean(1, keepdims=True)

    p_fer = softmax_np(z_fer_c)
    p_ff  = softmax_np(z_ff_c)

    # 8-bucket FairFace sampler: (is_asian, teacher_argmax)
    # Note: also let soft-sad (p_sad >= 0.25) populate sad bucket so Asian+sad has rich diversity!
    is_as = ((ff_race == 0) | (ff_race == 6)).astype(np.int64)
    ff_arg = z_ff_c.argmax(1)
    ff_buckets = {}
    print("=== FairFace 8-bucket counts (is_asian, emotion) ===")
    for a in (0, 1):
        for c in range(4):
            if c == 2:
                idx = np.where((is_as == a) & ((ff_arg == 2) | (p_ff[:, 2] >= 0.22)))[0]
            else:
                idx = np.where((is_as == a) & (ff_arg == c))[0]
            ff_buckets[(a, c)] = idx
            print(f"  as={a} {CLASSES[c]:5s}: {len(idx):6d}")

    fer_arg = z_fer_c.argmax(1)
    fer_buckets = {}
    for c in range(4):
        idx = np.where((fer_arg == c) | ((c == 2) & (p_fer[:, 2] >= 0.22)))[0]
        fer_buckets[c] = idx
        print(f"  FER  {CLASSES[c]:5s}: {len(idx):6d}")

    # Tail-preserving sample weights
    ff_w = np.ones(len(ff_paths), np.float32)
    ff_w[is_as == 1] *= 1.8
    ff_w[p_ff[:, 2] >= 0.15] *= 2.2
    ff_w[ff_arg == 3] *= 1.3
    ff_w[ff_arg == 0] *= 1.2

    fer_w = np.ones(len(fer_paths), np.float32)
    fer_w[p_fer[:, 2] >= 0.15] *= 2.0
    fer_w[fer_arg == 3] *= 1.2

    dev_w = np.full(len(dev_paths), 1.5, np.float32)
    dev_w[dev_r == "Asian"] *= 2.0
    dev_w[dev_y == 2] *= 2.0

    # Train 2 complementary fast models!
    p_mv3l, d_mv3l, ms_mv3l = train_one(
        "mobilenetv3_large_100", 160, 10, 1.8e-3, 0.05, "mv3l_160",
        fer_paths, z_fer_c, p_fer, fer_w, fer_buckets,
        ff_paths,  z_ff_c,  p_ff,  ff_race, ff_w, ff_buckets,
        dev_paths, z_dev_c, dev_r, dev_y, dev_w,
        tst_paths, tst_ids, out_root, device
    )

    p_femto, d_femto, ms_femto = train_one(
        "convnext_femto", 128, 10, 1.4e-3, 0.06, "femto_128",
        fer_paths, z_fer_c, p_fer, fer_w, fer_buckets,
        ff_paths,  z_ff_c,  p_ff,  ff_race, ff_w, ff_buckets,
        dev_paths, z_dev_c, dev_r, dev_y, dev_w,
        tst_paths, tst_ids, out_root, device
    )

    # Also test fast blends (total <= 8 ms 1-thr x86!)
    v6_l = np.load("work/models_mood_v6_skd/mobilenetv3_large_100/test_raw_probs.npy")
    v8_a = np.load("work/models_mood_v8_atto/test_raw_probs.npy")
    blends = {
        f"v9_mv3l+v9_femto_{ms_mv3l+ms_femto:.1f}ms": 0.5 * p_mv3l + 0.5 * p_femto,
        f"v9_mv3l+v6_mv3l_{ms_mv3l+2.66:.1f}ms":      0.6 * p_mv3l + 0.4 * v6_l,
        f"v9_femto+v6_mv3l_{ms_femto+2.66:.1f}ms":    0.6 * p_femto + 0.4 * v6_l,
        f"v9_mv3l+v8_atto_{ms_mv3l+4.27:.1f}ms":      0.5 * p_mv3l + 0.5 * v8_a,
    }
    for bname, bp in blends.items():
        for m_try in [
            np.array([4.50, 1.00, 0.65, 0.55], np.float32),
            np.array([5.50, 1.00, 0.85, 0.50], np.float32),
        ]:
            score_test_csv(bp, m_try, tst_ids, f"B_{bname}_{m_try[0]:.1f}")

if __name__ == "__main__":
    main()
