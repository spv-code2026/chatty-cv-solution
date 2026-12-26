import csv, json, os, random, re, time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# Exact 4:3 aspect ratio matching 640x480 robot camera!
H_SZ, W_SZ = 192, 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

# Print exact gestures time limit from docs if present
for doc in ["chatty-cv-test/SUBMISSION.md", "chatty-cv-test/METRICS.md", "chatty-cv-test/README.md"]:
    p = Path(doc)
    if p.exists():
        for ln in p.read_text(errors="ignore").splitlines():
            if "gestur" in ln.lower() and any(k in ln.lower() for k in ("ms", "sec", "limit", "лимит", "мс", "сек")):
                print(f"[doc {p.name}] {ln.strip()}")

class HagridDS(Dataset):
    def __init__(self, items, train=False):
        self.items = items
        self.train = train

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        bgr = cv2.imread(p)
        if bgr is None:
            rgb = np.zeros((H_SZ, W_SZ, 3), np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.train:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
            # Gentle random crop (keep hands inside frame!)
            if np.random.rand() < 0.7:
                h, w = rgb.shape[:2]
                sc = np.random.uniform(0.78, 1.0)
                nh, nw = int(h * sc), int(w * sc)
                y0 = np.random.randint(0, max(1, h - nh + 1))
                x0 = np.random.randint(0, max(1, w - nw + 1))
                rgb = rgb[y0:y0+nh, x0:x0+nw]
            if np.random.rand() < 0.6:
                im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                alpha = np.random.uniform(0.75, 1.25)
                beta  = np.random.uniform(-22, 22)
                im = np.clip(im * alpha + beta, 0, 255)
                if np.random.rand() < 0.25:
                    im = cv2.GaussianBlur(im, (3, 3), np.random.uniform(0.4, 1.0))
                im = im / 255.0
            else:
                im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        else:
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        return torch.from_numpy(im.transpose(2, 0, 1)), y

def main():
    out = Path("work/models_gestures_s1")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    root = Path("work/hagrid_raw/hagrid-sample-30k-384p")
    img_root = root / "hagrid_30k"
    classes = sorted(p.name.replace("train_val_", "") for p in img_root.iterdir() if p.is_dir())
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"HaGRID classes ({len(classes)}): {classes}", flush=True)

    # Split strictly by user_id (zero user leakage!)
    df = pd.read_parquet(root / "annotations_df.parquet")
    # annotations_df index is image id (uuid)
    id_to_uid = dict(zip(df.index.astype(str), df["user_id"].astype(str)))
    all_uids = sorted(set(id_to_uid.values()))
    rng = random.Random(SEED)
    rng.shuffle(all_uids)
    val_uids = set(all_uids[:max(1, int(0.06 * len(all_uids)))])

    tr_items, va_items = [], []
    for c in classes:
        for jp in sorted((img_root / f"train_val_{c}").glob("*.jpg")):
            uid = id_to_uid.get(jp.stem, jp.stem)
            (va_items if uid in val_uids else tr_items).append((str(jp), c2i[c]))
    print(f"Split by user_id: train={len(tr_items)} val={len(va_items)}", flush=True)

    # Check both mobilenetv3_large_100 @ 256x192 speed right away (1-thr x86 ONNX)
    arch = "mobilenetv3_large_100"
    m = timm.create_model(arch, pretrained=True, num_classes=len(classes)).to(device)
    json.dump({"classes": classes, "arch": arch, "H": H_SZ, "W": W_SZ}, open(out / "meta.json", "w"), indent=2)

    tr_dl = DataLoader(HagridDS(tr_items, True), batch_size=64, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    va_dl = DataLoader(HagridDS(va_items, False), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    epochs = 10
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, epochs=epochs, steps_per_epoch=len(tr_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")

    best_acc = -1.0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        m.train(); tl = nb = 0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = F.cross_entropy(m(x), y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tl += float(loss.item()); nb += 1
        m.eval(); ok = tot = 0
        with torch.no_grad():
            for x, y in va_dl:
                p = m(x.to(device, non_blocking=True)).argmax(1).cpu()
                ok += int((p == y).sum()); tot += len(y)
        acc = ok / max(1, tot)
        print(f"  ep {ep:2d}/{epochs} loss={tl/nb:.4f} HaGRID_val_acc={acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc > best_acc:
            best_acc = acc
            torch.save(m.state_dict(), out / "best.pt")

    # Zero-shot confusion matrix on chatty-cv-test/data/gestures/dev/ (1,000 imgs, 10 classes)
    m.load_state_dict(torch.load(out / "best.pt", map_location=device))
    m.eval()
    drows = list(csv.DictReader(open("chatty-cv-test/data/gestures/dev/labels.csv")))
    ditems = [(f"chatty-cv-test/data/gestures/dev/input/img/{r['id']}.jpg", r["gesture"]) for r in drows]
    # Predict in batches
    probs = []
    with torch.no_grad():
        for i in range(0, len(ditems), 64):
            batch = []
            for p, _ in ditems[i:i+64]:
                rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                im = (cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32)/255.0 - MEAN) / STD
                batch.append(im.transpose(2, 0, 1))
            pr = F.softmax(m(torch.from_numpy(np.stack(batch)).to(device)), dim=-1).cpu().numpy()
            probs.append(pr)
    probs = np.concatenate(probs)
    np.save(out / "dev_hagrid18_probs.npy", probs)

    print("\n=== ZERO-SHOT HaGRID-18 -> Chatty DEV top-3 predicted classes per true gesture ===")
    by_g = {}
    for (_, g), pr in zip(ditems, probs):
        by_g.setdefault(g, []).append(classes[int(pr.argmax())])
    for g in sorted(by_g):
        cnt = Counter(by_g[g]).most_common(4)
        print(f"  {g:12s}: {cnt}")

    # Export dummy speed test for 256x192 1-thr x86
    import onnxruntime as ort
    op = out / "hagrid18_256x192.onnx"
    torch.onnx.export(m.cpu().eval(), torch.randn(1, 3, H_SZ, W_SZ), str(op), opset_version=17, dynamo=False)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(op), sess_options=so, providers=["CPUExecutionProvider"])
    xn = np.random.randn(1, 3, H_SZ, W_SZ).astype(np.float32)
    inp = sess.get_inputs()[0].name
    for _ in range(10): sess.run(None, {inp: xn})
    t1 = time.perf_counter()
    for _ in range(100): sess.run(None, {inp: xn})
    ms = (time.perf_counter() - t1) * 10.0
    print(f"\nONNX {op.stat().st_size/1e6:.2f} MB | 1-thr x86 @ {W_SZ}x{H_SZ} = {ms:.2f} ms/img")

if __name__ == "__main__":
    main()
