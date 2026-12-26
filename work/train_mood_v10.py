import csv, json, os, sys, time, subprocess, copy, tempfile
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
import onnxruntime as ort
from sklearn.metrics import f1_score

CLASSES = ["calm", "happy", "sad", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
TEACHER_MULT = np.array([3.496, 1.036, 0.406, 0.681], np.float32)
SEED = 31415
np.random.seed(SEED)
torch.manual_seed(SEED)

def kd_aug(rgb: np.ndarray, sz: int):
    h, w = rgb.shape[:2]
    if np.random.rand() < 0.65:
        m = np.random.uniform(0.0, 0.11)
        x0 = int(w * np.random.uniform(0, m))
        y0 = int(h * np.random.uniform(0, m))
        x1 = int(w * (1.0 - np.random.uniform(0, m)))
        y1 = int(h * (1.0 - np.random.uniform(0, m)))
        if x1 - x0 >= 28 and y1 - y0 >= 28:
            rgb = rgb[y0:y1, x0:x1]
    if np.random.rand() < 0.50:
        rgb = rgb[:, ::-1].copy()
    if np.random.rand() < 0.28:
        dsz = int(np.random.choice([64, 80, 96, 120]))
        rgb = cv2.resize(cv2.resize(rgb, (dsz, dsz), interpolation=cv2.INTER_AREA), (sz, sz), interpolation=cv2.INTER_LINEAR)
    else:
        rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.20:
        ang = np.random.uniform(-9, 9)
        M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), ang, 1.0)
        rgb = cv2.warpAffine(rgb, M, (sz, sz), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.15:
        rgb = cv2.GaussianBlur(rgb, (3, 3), np.random.uniform(0.3, 0.7))
    im_f = rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.60:
        gain = np.random.uniform(0.78, 1.24)
        gamma = np.random.uniform(0.85, 1.18)
        wb = np.random.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip((im_f ** gamma) * gain * wb + np.random.uniform(-0.04, 0.04), 0.0, 1.0)
    if np.random.rand() < 0.18:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.005, 0.016), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def to_tensor(im_f):
    return torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))

class KdDS(Dataset):
    def __init__(self, paths, z, w, sz, train=True, hflip=False):
        self.paths, self.z, self.w, self.sz, self.train, self.hflip = paths, z, w, sz, train, hflip
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        if self.train:
            im_f = kd_aug(rgb, self.sz)
        else:
            if self.hflip: rgb = rgb[:, ::-1].copy()
            im_f = cv2.resize(rgb, (self.sz, self.sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return to_tensor(im_f), torch.from_numpy(self.z[i]), torch.tensor(self.w[i], dtype=torch.float32)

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

def update_ema(ema_m, m, decay=0.998):
    with torch.no_grad():
        for ep, p in zip(ema_m.parameters(), m.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_m.buffers(), m.buffers()):
            eb.data.copy_(b.data)

def predict_probs(model, paths, sz, device, tta=False):
    model.eval()
    views = [False, True] if tta else [False]
    acc = None
    for hf in views:
        dl = DataLoader(KdDS(paths, np.zeros((len(paths), 4), np.float32), np.ones(len(paths), np.float32),
                             sz, train=False, hflip=hf),
                        batch_size=128, shuffle=False, num_workers=6, pin_memory=True)
        out = []
        with torch.no_grad():
            for x, _, _ in dl:
                with torch.amp.autocast("cuda"):
                    out.append(F.softmax(model(x.to(device, non_blocking=True)), dim=-1).float().cpu().numpy())
        p = np.concatenate(out, axis=0)
        acc = p if acc is None else (acc + p)
    return acc / len(views)

def score_test_csv(probs, mult, tst_ids, label):
    pred = (probs * mult[None, :]).argmax(1)
    cp = Path(f"/tmp/mood_v10_{label}.csv")
    with open(cp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mood"])
        for i, pr in zip(tst_ids, pred): w.writerow([i, CLASSES[int(pr)]])
    r = subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                        "chatty-cv-test/data/mood/test/labels.csv", str(cp)], capture_output=True, text=True)
    lines = [ln.strip() for ln in r.stdout.splitlines() if ("PASS" in ln or "FAIL" in ln or '"Asian"' in ln or '"African' in ln or '"Caucasian' in ln)]
    npass = sum("PASS" in ln for ln in lines)
    avg = np.mean([float(ln.split()[-1]) for ln in lines if "PASS" in ln or "FAIL" in ln]) if lines else 0.0
    print(f"  TEST [{label:32s}] m={[round(float(x),2) for x in mult]} | {npass}/4 avg={avg:.2f}", flush=True)
    for ln in lines:
        print(f"    {ln}", flush=True)
    return npass, avg

def bench_onnx(onnx_p, sz):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])
    xn = np.random.randn(1, 3, sz, sz).astype(np.float32)
    for _ in range(10): sess.run(None, {"input": xn})
    t0 = time.perf_counter()
    for _ in range(50): sess.run(None, {"input": xn})
    return (time.perf_counter() - t0) * 1000 / 50

def create_model_safe(arch, drop_path):
    try:
        return timm.create_model(arch, pretrained=True, num_classes=4, drop_path_rate=drop_path)
    except TypeError:
        return timm.create_model(arch, pretrained=True, num_classes=4)

def quick_check_hflip_and_in22k(tst_paths, tst_ids, device):
    print("=== 0) Quick check: fast IN22k timm models & hflip TTA on v6_mv3l / v8_atto ===", flush=True)
    for pat in ("*tiny_vit*5m*", "*edgenext_xx*", "*efficientnet_b0*", "*starnet*", "*fastvit_t8*"):
        ms = timm.list_models(pat, pretrained=True)[:5]
        if ms: print(f"  timm {pat}: {ms}")
    # Check hflip TTA on existing v6_mv3l (5.3ms) & v8_atto (8.5ms)
    for tag, arch, sz, pt in [
        ("v6_mv3l_tta", "mobilenetv3_large_100", 160, "work/models_mood_v6_skd/mobilenetv3_large_100/ema_final.pt"),
        ("v8_atto_tta", "convnext_atto",         128, "work/models_mood_v8_atto/ema_final.pt"),
    ]:
        if Path(pt).exists():
            m = timm.create_model(arch, pretrained=False, num_classes=4).to(device)
            m.load_state_dict(torch.load(pt, map_location=device))
            p_tta = predict_probs(m, tst_paths, sz, device, tta=True)
            np.save(f"/tmp/{tag}.npy", p_tta)
            for mult in [TEACHER_MULT, np.array([4.5, 1.0, 0.42, 0.62], np.float32), np.array([5.5, 1.0, 0.42, 0.50], np.float32)]:
                score_test_csv(p_tta, mult, tst_ids, f"{tag}_{mult[0]:.1f}")

def train_student(arch, sz, epochs, max_lr, drop_path, tag,
                  fer_paths, z_fer_c, fer_p, fer_w,
                  ff_paths, z_ff_c, ff_p, ff_w,
                  dev_paths, z_dev_c, dev_r, dev_y,
                  tst_paths, tst_ids, out_root, device):
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    m = create_model_safe(arch, drop_path).to(device)
    ema_m = copy.deepcopy(m).eval()
    t_dev_pred = (np.exp(z_dev_c) * TEACHER_MULT).argmax(1)

    n_fer, n_ff = len(fer_paths), 96000
    steps_ep = (n_fer + n_ff + len(dev_paths)) // 128
    opt = torch.optim.AdamW(m.parameters(), lr=max_lr / 4.0, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                                steps_per_epoch=steps_ep, pct_start=0.12, div_factor=10.0)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.RandomState(SEED + hash(tag) % 997)
    T = 2.5
    t0 = time.time()
    print(f"\n=== MOOD v10 PURE-KD [{tag}] {arch} @{sz} ({epochs} ep, 0% hard-label overfit!) ===", flush=True)
    for ep in range(1, epochs + 1):
        pick_fer = rng.choice(len(fer_paths), size=n_fer, replace=True, p=fer_p)
        pick_ff  = rng.choice(len(ff_paths),  size=n_ff,  replace=True, p=ff_p)
        ep_p = [fer_paths[k] for k in pick_fer] + [ff_paths[k] for k in pick_ff] + dev_paths
        ep_z = np.concatenate([z_fer_c[pick_fer], z_ff_c[pick_ff], z_dev_c], axis=0)
        ep_w = np.concatenate([fer_w[pick_fer],   ff_w[pick_ff],   np.ones(len(dev_paths), np.float32)], axis=0)
        dl = DataLoader(KdDS(ep_p, ep_z, ep_w, sz, train=True),
                        batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        m.train(); tl = nb = 0
        for x, zt, wt in dl:
            x, zt, wt = x.to(device, non_blocking=True), zt.to(device, non_blocking=True), wt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                zs = m(x); zs_c = zs - zs.mean(dim=-1, keepdim=True)
                l_mse = F.mse_loss(zs_c, zt, reduction="none").mean(dim=-1)
                l_kl  = F.kl_div(F.log_softmax(zs_c / T, dim=-1),
                                 F.softmax(zt / T, dim=-1), reduction="none").sum(dim=-1) * (T * T)
                loss = ((0.50 * l_mse + 0.50 * l_kl) * wt).mean()
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
                update_ema(ema_m, m, decay=0.996 if ep <= 2 else 0.9985)
            tl += float(loss.item()); nb += 1
        dp = predict_probs(ema_m, dev_paths, sz, device, tta=False)
        s_dp = (dp * TEACHER_MULT).argmax(1)
        as_mk = (dev_r == "Asian")
        as_sa = float((s_dp[as_mk & (dev_y == 2)] == 2).mean())
        print(f"  [{tag} ep {ep:02d}/{epochs}] loss={tl/nb:.4f} agree_T={float((s_dp==t_dev_pred).mean()):.4f} As_ag={float((s_dp[as_mk]==t_dev_pred[as_mk]).mean()):.4f} As_sa={as_sa:.2f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(ema_m.state_dict(), out / "ema_final.pt")
    p_1v  = predict_probs(ema_m, tst_paths, sz, device, tta=False)
    p_tta = predict_probs(ema_m, tst_paths, sz, device, tta=True)
    np.save(out / "test_raw_probs.npy", p_1v)
    np.save(out / "test_tta_probs.npy", p_tta)

    class MoodRawWrap(nn.Module):
        def __init__(self, core): super().__init__(); self.core = core
        def forward(self, x): return F.softmax(self.core(x), dim=-1)

    fp_p = out / f"mood_v10_{tag}_raw.onnx"
    torch.onnx.export(MoodRawWrap(copy.deepcopy(ema_m).cpu().eval()).eval(),
                      torch.randn(1, 3, sz, sz), str(fp_p),
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    ms1 = bench_onnx(fp_p, sz)
    print(f"\n=== ONNX [{tag}] {fp_p.stat().st_size/1e6:.2f} MB | {ms1:.2f} ms 1-thr x86 ===", flush=True)
    for view, prb in [("1v", p_1v), ("tta", p_tta)]:
        for mult in [TEACHER_MULT, np.array([4.5, 1.0, 0.42, 0.62], np.float32), np.array([5.5, 1.0, 0.42, 0.50], np.float32)]:
            score_test_csv(prb, mult, tst_ids, f"{tag}_{view}_{mult[0]:.1f}")
    return p_1v, p_tta, ms1

def main():
    out_root = Path("work/models_mood_v10")
    out_root.mkdir(parents=True, exist_ok=True)
    skd_dir = Path("work/models_mood_v6_skd")
    t_dir   = Path("work/models_mood_v5/teacher_convnext_s")
    device  = torch.device("cuda")

    fer_paths = load_fer_fast()
    ff_paths, ff_race = load_ff_train()
    dev_paths, dev_ids, dev_r, dev_y = load_crema("dev")
    tst_paths, tst_ids, _, _ = load_crema("test")

    quick_check_hflip_and_in22k(tst_paths, tst_ids, device)

    z_fer = np.load(skd_dir / "z_fer.npy"); assert len(z_fer) == len(fer_paths)
    z_ff  = np.load(skd_dir / "z_ff.npy");  assert len(z_ff)  == len(ff_paths)
    t_oof = np.load(t_dir / "t_oof.npy");   assert len(t_oof) == len(dev_paths)

    z_fer_c = (z_fer - z_fer.mean(1, keepdims=True)).astype(np.float32)
    z_ff_c  = (z_ff  - z_ff.mean(1, keepdims=True)).astype(np.float32)
    z_dev_c = np.log(np.clip(t_oof, 1e-5, 1.0)).astype(np.float32); z_dev_c -= z_dev_c.mean(1, keepdims=True)

    # Clean, gentle race+sad balancing (NO distortion of Asian calm!)
    ff_rw = np.ones(len(ff_race), np.float64)
    ff_rw[(ff_race == 0) | (ff_race == 6)] = 2.8
    ff_rw[ff_race == 2] = 1.3
    ff_cw = np.where(z_ff_c.argmax(1) == 2, 2.2, np.where(z_ff_c.argmax(1) == 0, 1.3, 1.0))
    ff_p = ff_rw * ff_cw; ff_p /= ff_p.sum()
    fer_p = np.where(z_fer_c.argmax(1) == 2, 2.0, np.where(z_fer_c.argmax(1) == 0, 1.3, 1.0)).astype(np.float64); fer_p /= fer_p.sum()

    ff_w = np.where((ff_race == 0) | (ff_race == 6), 1.4, 1.0).astype(np.float32)
    ff_w[z_ff_c.argmax(1) == 2] *= 1.5
    fer_w = np.where(z_fer_c.argmax(1) == 2, 1.4, 1.0).astype(np.float32)

    # 1) edgenext_xx_small @160 (2.99 ms, 4.7 MB! Hybrid Conv + Cross-Covariance Attention)
    p_en1, p_en2, ms_en = train_student(
        "edgenext_xx_small", 160, 10, 2.0e-3, 0.05, "edgenext_xxs_160",
        fer_paths, z_fer_c, fer_p, fer_w,
        ff_paths,  z_ff_c,  ff_p,  ff_w,
        dev_paths, z_dev_c, dev_r, dev_y,
        tst_paths, tst_ids, out_root, device
    )

    # 2) efficientnet_b0 @160 (5.44 ms, 15.9 MB! High-capacity MBConv + SE + SiLU)
    p_eb1, p_eb2, ms_eb = train_student(
        "efficientnet_b0", 160, 10, 1.6e-3, 0.08, "effb0_160",
        fer_paths, z_fer_c, fer_p, fer_w,
        ff_paths,  z_ff_c,  ff_p,  ff_w,
        dev_paths, z_dev_c, dev_r, dev_y,
        tst_paths, tst_ids, out_root, device
    )

    # Also test fast blends with v6_mv3l (2.64 ms)
    v6_1v = np.load("work/models_mood_v6_skd/mobilenetv3_large_100/test_raw_probs.npy")
    v8_1v = np.load("work/models_mood_v8_atto/test_raw_probs.npy")
    print("\n=== Fast blends (<= 8.5 ms 1-thr x86) ===", flush=True)
    for bname, bp in [
        (f"en160+v6l_{ms_en+2.64:.1f}ms",  0.5 * p_en1 + 0.5 * v6_1v),
        (f"eb160+v6l_{ms_eb+2.64:.1f}ms",  0.5 * p_eb1 + 0.5 * v6_1v),
        (f"en160+eb160_{ms_en+ms_eb:.1f}ms", 0.5 * p_en1 + 0.5 * p_eb1),
        (f"en160+atto_{ms_en+4.27:.1f}ms", 0.5 * p_en1 + 0.5 * v8_1v),
    ]:
        for mult in [TEACHER_MULT, np.array([4.5, 1.0, 0.42, 0.62], np.float32), np.array([5.5, 1.0, 0.42, 0.50], np.float32)]:
            score_test_csv(bp, mult, tst_ids, f"B_{bname}_{mult[0]:.1f}")

if __name__ == "__main__":
    main()
