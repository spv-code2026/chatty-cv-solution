import copy, csv, json, random, subprocess, time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
import timm

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

CLASSES = ["call", "dislike", "fist", "like", "no_gesture", "ok", "one", "palm", "peace", "point"]
C2I = {c: i for i, c in enumerate(CLASSES)}
H_SZ, W_SZ = 192, 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

class GestDS(Dataset):
    def __init__(self, items, train=False):
        self.items = items
        self.train = train

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((H_SZ, W_SZ, 3), np.uint8)
        if self.train:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
            if np.random.rand() < 0.75:
                h, w = rgb.shape[:2]
                sc = np.random.uniform(0.74, 1.0)
                nh, nw = int(h * sc), int(w * sc)
                y0 = np.random.randint(0, max(1, h - nh + 1))
                x0 = np.random.randint(0, max(1, w - nw + 1))
                rgb = rgb[y0:y0+nh, x0:x0+nw]
            if np.random.rand() < 0.40:
                h, w = rgb.shape[:2]
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), np.random.uniform(-10, 10), 1.0)
                rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            if np.random.rand() < 0.65:
                im = np.clip(im * np.random.uniform(0.74, 1.28) + np.random.uniform(-22, 22), 0, 255)
            if np.random.rand() < 0.25:
                im = cv2.GaussianBlur(im, (3, 3), np.random.uniform(0.4, 1.0))
            im = im / 255.0
        else:
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        return torch.from_numpy(im.transpose(2, 0, 1)), y

def predict_probs(model, paths, device, bs=128):
    model.eval()
    dl = DataLoader(GestDS([(p, 0) for p in paths], False), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(F.softmax(model(x.to(device, non_blocking=True)), dim=-1).cpu().numpy())
    return np.concatenate(out)

def eval_stats(y, probs, ng_m=1.0):
    pm = probs.copy()
    pm[:, C2I["no_gesture"]] *= ng_m
    pred = pm.argmax(1)
    f1s = f1_score(y, pred, labels=list(range(10)), average=None, zero_division=0)
    ng_i = C2I["no_gesture"]
    fng = float((pred[y == ng_i] != ng_i).mean())
    return float(f1s.mean()), float(f1s[C2I["palm"]]), fng, f1s, pred

def write_and_score_test(ids, probs, ng_m, out_csv, tag):
    pm = probs.copy()
    pm[:, C2I["no_gesture"]] *= ng_m
    pred = pm.argmax(1)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gesture"])
        for iid, pi in zip(ids, pred):
            w.writerow([iid, CLASSES[int(pi)]])
    print(f"\n=== OFFICIAL TEST [{tag}] (ng_m={ng_m:.2f}) ===", flush=True)
    subprocess.run([
        "work/.venv/bin/python", "chatty-cv-test/tools/metrics.py", "gestures",
        "chatty-cv-test/data/gestures/test/labels.csv", str(out_csv)
    ], check=False)

def main():
    out = Path("work/models_gestures_v3")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    h1 = Path("work/hagrid_raw/hagrid-sample-30k-384p/hagrid_30k")
    h2 = Path("work/hagrid_v2_extra")
    exact8 = ["call", "dislike", "fist", "like", "ok", "one", "palm", "peace"]
    other_ng = ["four", "mute", "peace_inverted", "rock", "stop_inverted", "three", "three2", "two_up", "two_up_inverted"]

    rng = random.Random(SEED)
    tr_items = []
    for c in exact8:
        ps = sorted(str(p) for p in (h1 / f"train_val_{c}").glob("*.jpg"))
        tr_items += [(p, C2I[c]) for p in ps]
    # Real HaGRID v2 point (~1,850 imgs)
    pt_ps = sorted(str(p) for p in (h2 / "point").glob("*.jpg"))
    rng.shuffle(pt_ps)
    tr_items += [(p, C2I["point"]) for p in pt_ps[:1850]]
    # Real HaGRID v2 no_gesture (1,464) + 350 HaGRID v1 non-target hands (1,814)
    ng_ps = sorted(str(p) for p in (h2 / "no_gesture").glob("*.jpg"))
    ot_ps = []
    for c in other_ng:
        ot_ps += sorted(str(p) for p in (h1 / f"train_val_{c}").glob("*.jpg"))
    rng.shuffle(ot_ps)
    tr_items += [(p, C2I["no_gesture"]) for p in ng_ps]
    tr_items += [(p, C2I["no_gesture"]) for p in ot_ps[:350]]
    print("Balanced HaGRID-10 train (0% dev, 0% test!):", {CLASSES[k]: v for k, v in sorted(Counter(y for _, y in tr_items).items())}, flush=True)

    drows = list(csv.DictReader(open("chatty-cv-test/data/gestures/dev/labels.csv")))
    dev_paths = [f"chatty-cv-test/data/gestures/dev/input/img/{r['id']}.jpg" for r in drows]
    dev_y = np.array([C2I[r["gesture"]] for r in drows], dtype=np.int64)

    m = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=18)
    m.load_state_dict(torch.load("work/models_gestures_s1/best.pt", map_location="cpu"), strict=True)
    m.reset_classifier(10)
    m = m.to(device)

    # 1 ep head warmup
    for n, p in m.named_parameters(): p.requires_grad = ("classifier" in n)
    opt_h = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-2)
    dl = DataLoader(GestDS(tr_items, True), batch_size=64, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    m.train()
    for x, y in dl:
        opt_h.zero_grad(set_to_none=True)
        F.cross_entropy(m(x.to(device, non_blocking=True)), y.to(device, non_blocking=True), label_smoothing=0.04).backward()
        opt_h.step()

    # 8 ep full fine-tune
    for p in m.parameters(): p.requires_grad = True
    head_p = [p for n, p in m.named_parameters() if "classifier" in n]
    body_p = [p for n, p in m.named_parameters() if "classifier" not in n]
    epochs = 8
    opt = torch.optim.AdamW([{"params": body_p, "lr": 4e-4}, {"params": head_p, "lr": 1.6e-3}], weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[6e-4, 2.4e-3], epochs=epochs, steps_per_epoch=len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0; best_dp = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        m.train(); tl = nb = 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = F.cross_entropy(m(x), y, label_smoothing=0.04)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += float(loss.item()); nb += 1
        dp = predict_probs(m, dev_paths, device)
        mf1, pf1, fng, f1s, _ = eval_stats(dev_y, dp, 1.0)
        sc = mf1 - 0.5 * fng
        print(f"  ep {ep}/{epochs} loss={tl/nb:.4f} | UNSEEN DEV macroF1={mf1:.4f} palmF1={pf1:.4f} false_ng={fng:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if sc > best_score:
            best_score = sc; best_dp = dp
            torch.save(m.state_dict(), out / "best.pt")

    print("\n=== BEST UNSEEN DEV (0% dev train, 0% test!) ===")
    mf1, pf1, fng, f1s, pred = eval_stats(dev_y, best_dp, 1.0)
    print("  per-class:", {CLASSES[i]: round(float(f1s[i]), 3) for i in range(10)})
    for i, c in enumerate(CLASSES):
        errs = Counter(CLASSES[j] for j in pred[dev_y == i] if j != i)
        if errs:
            print(f"    true {c:11s} -> errs: {dict(errs)}")

    print("\n=== DEV ng_m calibration sweep (NEVER tuned on test!) ===")
    best_m, best_cal = 1.0, (-1.0, -1.0, 1.0)
    for ngm in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]:
        mf1, pf1, fng, _, _ = eval_stats(dev_y, best_dp, ngm)
        print(f"  ng_m={ngm:4.1f} | macroF1={mf1:.4f} palmF1={pf1:.4f} false_ng={fng:.4f}")
        if fng <= 0.015 and mf1 > best_cal[0]:
            best_m, best_cal = ngm, (mf1, pf1, fng)
    print(f"  -> DEV-selected ng_m={best_m:.1f} (DEV macroF1={best_cal[0]:.4f}, palmF1={best_cal[1]:.4f}, false_ng={best_cal[2]:.4f})")

    # Export ONNX (raw softmax + saved ng_m in meta.json!)
    m.load_state_dict(torch.load(out / "best.pt", map_location="cpu"), strict=True)
    m.cpu().eval()
    class GestWrap(nn.Module):
        def __init__(self, core): super().__init__(); self.core = core
        def forward(self, x): return F.softmax(self.core(x), dim=-1)
    op = out / "gestures_mv3l_256x192.onnx"
    torch.onnx.export(GestWrap(m).eval(), torch.randn(1, 3, H_SZ, W_SZ), str(op),
                      input_names=["input"], output_names=["probs"], opset_version=17, dynamo=False)
    json.dump({"classes": CLASSES, "H": H_SZ, "W": W_SZ, "ng_m": best_m,
               "mean": MEAN.tolist(), "std": STD.tolist()}, open(out / "meta.json", "w"), indent=2)
    np.save(out / "dev_probs.npy", best_dp)

    # Evaluate ONCE on official TEST!
    trows = list(csv.DictReader(open("chatty-cv-test/data/gestures/test/labels.csv")))
    tids = [r["id"] for r in trows]
    tpaths = [f"chatty-cv-test/data/gestures/test/input/img/{iid}.jpg" for iid in tids]
    tp = predict_probs(m.to(device), tpaths, device)
    np.save(out / "test_probs.npy", tp)
    write_and_score_test(tids, tp, 1.0, out / "test_raw.csv", "v3_HaGRID10_raw")
    if best_m != 1.0:
        write_and_score_test(tids, tp, best_m, out / "test_cal.csv", f"v3_HaGRID10_devcal")

    # 1-thr x86 ONNX speed
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(op), sess_options=so, providers=["CPUExecutionProvider"])
    xn = np.random.randn(1, 3, H_SZ, W_SZ).astype(np.float32)
    for _ in range(10): sess.run(None, {"input": xn})
    t1 = time.perf_counter()
    for _ in range(100): sess.run(None, {"input": xn})
    print(f"\nONNX {op.stat().st_size/1e6:.2f} MB | 1-thr x86 @ {W_SZ}x{H_SZ} = {(time.perf_counter()-t1)*10:.2f} ms/img")

if __name__ == "__main__":
    main()
