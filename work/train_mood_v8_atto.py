import csv, json, os, sys, time, subprocess, copy
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

CLASSES = ["calm", "happy", "sad", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG_SZ = 128
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
TEACHER_MULT = np.array([3.496, 1.036, 0.406, 0.681], np.float32)
SEED = 777
np.random.seed(SEED)
torch.manual_seed(SEED)

def kd_aug(rgb: np.ndarray, sz=IMG_SZ):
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
    if np.random.rand() < 0.30:
        dsz = int(np.random.choice([56, 72, 96, 112]))
        rgb = cv2.resize(cv2.resize(rgb, (dsz, dsz), interpolation=cv2.INTER_AREA), (sz, sz), interpolation=cv2.INTER_LINEAR)
    else:
        rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.20:
        ang = np.random.uniform(-9, 9)
        M = cv2.getRotationMatrix2D((sz * 0.5, sz * 0.5), ang, 1.0)
        rgb = cv2.warpAffine(rgb, M, (sz, sz), borderMode=cv2.BORDER_REFLECT_101)
    if np.random.rand() < 0.18:
        rgb = cv2.GaussianBlur(rgb, (3, 3), np.random.uniform(0.3, 0.8))
    im_f = rgb.astype(np.float32) / 255.0
    if np.random.rand() < 0.60:
        gain = np.random.uniform(0.78, 1.24)
        gamma = np.random.uniform(0.85, 1.18)
        wb = np.random.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
        im_f = np.clip((im_f ** gamma) * gain * wb + np.random.uniform(-0.04, 0.04), 0.0, 1.0)
    if np.random.rand() < 0.20:
        im_f = np.clip(im_f + np.random.normal(0, np.random.uniform(0.005, 0.018), im_f.shape).astype(np.float32), 0.0, 1.0)
    return im_f

def to_tensor(im_f):
    return torch.from_numpy(((im_f - MEAN) / STD).transpose(2, 0, 1))

class KdDS(Dataset):
    def __init__(self, paths, z, train=True):
        self.paths, self.z, self.train = paths, z, train
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        im_f = kd_aug(rgb, IMG_SZ) if self.train else cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return to_tensor(im_f), torch.from_numpy(self.z[i].astype(np.float32))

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
    src_p = sdir / "sources.csv"
    s_rows = {}
    if src_p.exists():
        for sr in csv.DictReader(open(src_p)):
            sk = [k for k in sr if "id" in k or "file" in k][0]
            s_rows[Path(sr[sk]).stem] = sr
    races = np.array([s_rows.get(i, {}).get("race", r.get("race", "")) for i, r in zip(ids, rows)])
    return paths, ids, races

def update_ema(ema_m, m, decay=0.998):
    with torch.no_grad():
        for ep, p in zip(ema_m.parameters(), m.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_m.buffers(), m.buffers()):
            eb.data.copy_(b.data)

def predict_probs(model, paths, device):
    model.eval()
    dl = DataLoader(KdDS(paths, np.zeros((len(paths), 4), np.float32), train=False),
                    batch_size=128, shuffle=False, num_workers=6, pin_memory=True)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            with torch.amp.autocast("cuda"):
                out.append(F.softmax(model(x.to(device, non_blocking=True)), dim=-1).float().cpu().numpy())
    return np.concatenate(out, axis=0)

def eval_onnx(onnx_p, tst_paths, tst_ids, label):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])
    xn = np.random.randn(1, 3, IMG_SZ, IMG_SZ).astype(np.float32)
    for _ in range(10): sess.run(None, {"input": xn})
    t0 = time.perf_counter()
    for _ in range(60): sess.run(None, {"input": xn})
    ms1 = (time.perf_counter() - t0) * 1000 / 60
    preds = []
    for p in tst_paths:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = ((im_f - MEAN) / STD).transpose(2, 0, 1)[None]
        preds.append(CLASSES[int(sess.run(None, {"input": x})[0][0].argmax())])
    cp = Path(f"/tmp/mood_v8_{label}.csv")
    with open(cp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mood"])
        for i, pr in zip(tst_ids, preds): w.writerow([i, pr])
    print(f"\n=== OFFICIAL TEST [{label}] ({onnx_p.stat().st_size/1e6:.2f} MB | {ms1:.2f} ms 1-thr x86) ===", flush=True)
    subprocess.run([sys.executable, "chatty-cv-test/tools/metrics.py", "mood",
                    "chatty-cv-test/data/mood/test/labels.csv", str(cp)], check=False)

def main():
    out = Path("work/models_mood_v8_atto")
    out.mkdir(parents=True, exist_ok=True)
    skd_dir = Path("work/models_mood_v6_skd")
    t_dir = Path("work/models_mood_v5/teacher_convnext_s")
    device = torch.device("cuda")

    fer_paths = load_fer_fast()
    ff_paths, ff_race = load_ff_train()
    dev_paths, dev_ids, dev_r = load_crema("dev")
    tst_paths, tst_ids, _ = load_crema("test")

    z_fer = np.load(skd_dir / "z_fer.npy"); z_fer_c = (z_fer - z_fer.mean(1, keepdims=True)).astype(np.float32)
    z_ff  = np.load(skd_dir / "z_ff.npy");  z_ff_c  = (z_ff  - z_ff.mean(1, keepdims=True)).astype(np.float32)
    t_oof = np.load(t_dir / "t_oof.npy")
    z_dev_c = np.log(np.clip(t_oof, 1e-5, 1.0)).astype(np.float32); z_dev_c -= z_dev_c.mean(1, keepdims=True)
    t_dev_pred = (t_oof * TEACHER_MULT).argmax(1)

    ff_rw = np.ones(len(ff_race), np.float64)
    ff_rw[(ff_race == 0) | (ff_race == 6)] = 3.0
    ff_rw[ff_race == 2] = 1.4
    ff_cw = np.where((z_ff_c.argmax(1) == 0) | (z_ff_c.argmax(1) == 2), 1.5, 1.0)
    ff_p = (ff_rw * ff_cw); ff_p /= ff_p.sum()
    fer_p = np.where((z_fer_c.argmax(1) == 0) | (z_fer_c.argmax(1) == 2), 1.4, 1.0).astype(np.float64); fer_p /= fer_p.sum()

    arch = "convnext_atto"
    m = timm.create_model(arch, pretrained=True, num_classes=4, drop_path_rate=0.05).to(device)
    ema_m = copy.deepcopy(m).eval()
    epochs, n_fer, n_ff = 10, len(fer_paths), 96000
    steps_ep = (n_fer + n_ff + len(dev_paths)) // 128
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, epochs=epochs,
                                                steps_per_epoch=steps_ep, pct_start=0.12, div_factor=10.0)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.RandomState(SEED)
    T = 3.0; t0 = time.time()
    print(f"=== PURE-KD v8: {arch} @128 ({epochs} ep, ConvNeXt 7x7 + LayerNorm!) ===", flush=True)
    for ep in range(1, epochs + 1):
        pick_fer = rng.choice(len(fer_paths), size=n_fer, replace=True, p=fer_p)
        pick_ff  = rng.choice(len(ff_paths),  size=n_ff,  replace=True, p=ff_p)
        ep_p = [fer_paths[k] for k in pick_fer] + [ff_paths[k] for k in pick_ff] + dev_paths
        ep_z = np.concatenate([z_fer_c[pick_fer], z_ff_c[pick_ff], z_dev_c], axis=0)
        dl = DataLoader(KdDS(ep_p, ep_z, train=True), batch_size=128, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        m.train(); tl = nb = 0
        for x, zt in dl:
            x, zt = x.to(device, non_blocking=True), zt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                zs = m(x); zs_c = zs - zs.mean(dim=-1, keepdim=True)
                loss = 0.50 * F.mse_loss(zs_c, zt) + 0.50 * F.kl_div(
                    F.log_softmax(zs_c / T, dim=-1), F.softmax(zt / T, dim=-1), reduction="batchmean") * (T * T)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            old_s = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
                update_ema(ema_m, m, decay=0.996 if ep <= 2 else 0.9985)
            tl += float(loss.item()); nb += 1
        dp = predict_probs(ema_m, dev_paths, device)
        s_dp = (dp * TEACHER_MULT).argmax(1)
        print(f"  [atto ep {ep:02d}/{epochs}] loss={tl/nb:.4f} agree_T={float((s_dp==t_dev_pred).mean()):.4f} (Asian={float((s_dp[dev_r=='Asian']==t_dev_pred[dev_r=='Asian']).mean()):.4f}) ({time.time()-t0:.0f}s)", flush=True)

    torch.save(ema_m.state_dict(), out / "ema_final.pt")
    np.save(out / "test_raw_probs.npy", predict_probs(ema_m, tst_paths, device))

    class MoodWrap(nn.Module):
        def __init__(self, core, mult):
            super().__init__()
            self.core = core
            self.register_buffer("mult", torch.tensor(mult, dtype=torch.float32).view(1, 4))
        def forward(self, x):
            return F.softmax(self.core(x), dim=-1) * self.mult

    fp_p = out / "mood_atto_128_fp32.onnx"
    torch.onnx.export(MoodWrap(copy.deepcopy(ema_m).cpu().eval(), TEACHER_MULT).eval(),
                      torch.randn(1, 3, IMG_SZ, IMG_SZ), str(fp_p),
                      input_names=["input"], output_names=["probs"],
                      dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    eval_onnx(fp_p, tst_paths, tst_ids, "convnext_atto_128_fp32")

    # Static QDQ INT8 calibrated on 120 CREMA-D dev images (0 test!)
    try:
        from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
        class DR(CalibrationDataReader):
            def __init__(self, ps):
                self.ps = ps; self.i = 0
            def get_next(self):
                if self.i >= len(self.ps): return None
                rgb = cv2.cvtColor(cv2.imread(str(self.ps[self.i])), cv2.COLOR_BGR2RGB); self.i += 1
                im_f = cv2.resize(rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                return {"input": ((im_f - MEAN) / STD).transpose(2, 0, 1)[None]}
        q_p = out / "mood_atto_128_qdq.onnx"
        quantize_static(str(fp_p), str(q_p), DR(dev_paths[:120]),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.Percentile)
        eval_onnx(q_p, tst_paths, tst_ids, "convnext_atto_128_qdq")
    except Exception as e:
        print("QDQ err:", e)

if __name__ == "__main__":
    main()
