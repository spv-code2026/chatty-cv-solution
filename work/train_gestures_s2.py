import csv, json, random, time, subprocess
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import timm

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

CLASSES = ["call", "dislike", "fist", "like", "no_gesture", "ok", "one", "palm", "peace", "point"]
C2I = {c: i for i, c in enumerate(CLASSES)}
H_SZ, W_SZ = 192, 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

# Print HF datasets for point/hagrid v2 quickly
try:
    from huggingface_hub import HfApi
    api = HfApi()
    ds_list = list(api.list_datasets(search="hagrid", limit=15))
    print("[HF hagrid datasets]:", [(d.id, getattr(d, "downloads", 0)) for d in ds_list])
except Exception as e:
    print("[HF check skip]:", e)

# Check zero-shot HaGRID-18 max-prob confidence on dev no_gesture vs 8 known classes
p18 = np.load("work/models_gestures_s1/dev_hagrid18_probs.npy")
drows = list(csv.DictReader(open("chatty-cv-test/data/gestures/dev/labels.csv")))
mx = p18.max(1)
for g in ["no_gesture", "point", "palm", "one", "peace", "ok"]:
    vals = mx[[r["gesture"] == g for r in drows]]
    print(f"  ZS-18 max_prob [{g:10s}]: mean={vals.mean():.3f} med={np.median(vals):.3f} p90={np.quantile(vals,0.9):.3f}")

class GestDS(Dataset):
    def __init__(self, items, train=False, strong=False):
        self.items = items
        self.train = train
        self.strong = strong

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((H_SZ, W_SZ, 3), np.uint8)
        if self.train:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
            if np.random.rand() < 0.8:
                h, w = rgb.shape[:2]
                lo = 0.68 if self.strong else 0.78
                sc = np.random.uniform(lo, 1.0)
                nh, nw = int(h * sc), int(w * sc)
                y0 = np.random.randint(0, max(1, h - nh + 1))
                x0 = np.random.randint(0, max(1, w - nw + 1))
                rgb = rgb[y0:y0+nh, x0:x0+nw]
            if self.strong and np.random.rand() < 0.6:
                h, w = rgb.shape[:2]
                ang = np.random.uniform(-14, 14)
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, np.random.uniform(0.92, 1.08))
                rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            if np.random.rand() < 0.7:
                im = np.clip(im * np.random.uniform(0.72, 1.30) + np.random.uniform(-25, 25), 0, 255)
            if np.random.rand() < 0.35:
                # mild color shift
                im = np.clip(im * np.random.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32), 0, 255)
            if np.random.rand() < 0.25:
                im = cv2.GaussianBlur(im, (3, 3), np.random.uniform(0.4, 1.1))
            im = im / 255.0
        else:
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        return torch.from_numpy(im.transpose(2, 0, 1)), y

def build_s2_model(s1_pt, device):
    m = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=18)
    m.load_state_dict(torch.load(s1_pt, map_location="cpu"), strict=True)
    m.reset_classifier(len(CLASSES))
    return m.to(device)

def eval_probs(model, items, device):
    model.eval()
    dl = DataLoader(GestDS(items, False), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(F.softmax(model(x.to(device, non_blocking=True)), dim=-1).cpu().numpy())
    return np.concatenate(out)

def report(y, probs, tag, ng_mult=1.0):
    pm = probs.copy()
    pm[:, C2I["no_gesture"]] *= ng_mult
    pred = pm.argmax(1)
    f1s = f1_score(y, pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
    mf1 = float(f1s.mean())
    palm_f1 = float(f1s[C2I["palm"]])
    ng_mk = (y == C2I["no_gesture"])
    false_ng = float((pred[ng_mk] != C2I["no_gesture"]).mean()) if ng_mk.any() else 0.0
    print(f"  [{tag:22s}] ng_m={ng_mult:.2f} | macroF1={mf1:.4f} palmF1={palm_f1:.4f} false_ng={false_ng:.4f}")
    if ng_mult == 1.0 or tag.endswith("best"):
        print("    per-class:", {CLASSES[i]: round(float(f1s[i]), 3) for i in range(len(CLASSES))})
    return mf1, palm_f1, false_ng

def main():
    device = torch.device("cuda")
    s1_pt = Path("work/models_gestures_s1/best.pt")
    hroot = Path("work/hagrid_raw/hagrid-sample-30k-384p/hagrid_30k")
    dev_dir = Path("chatty-cv-test/data/gestures/dev/input/img")

    # Gather HaGRID pools for 8 exact matching classes + safe non-target classes -> no_gesture
    exact8 = ["call", "dislike", "fist", "like", "ok", "one", "palm", "peace"]
    other_ng = ["four", "mute", "peace_inverted", "rock", "stop_inverted", "three", "three2", "two_up", "two_up_inverted"]
    hag_by_c = {c: sorted(str(p) for p in (hroot / f"train_val_{c}").glob("*.jpg")) for c in exact8}
    hag_ng = []
    for c in other_ng:
        hag_ng += sorted(str(p) for p in (hroot / f"train_val_{c}").glob("*.jpg"))

    dev_paths = [str(dev_dir / f"{r['id']}.jpg") for r in drows]
    dev_y = np.array([C2I[r["gesture"]] for r in drows], dtype=np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.zeros((len(drows), len(CLASSES)), dtype=np.float32)

    rng = random.Random(SEED)
    t0 = time.time()
    for fold, (tr_i, va_i) in enumerate(skf.split(dev_paths, dev_y), 1):
        tr_dev_by_c = {i: [] for i in range(len(CLASSES))}
        for idx in tr_i:
            tr_dev_by_c[int(dev_y[idx])].append(dev_paths[idx])
        va_items = [(dev_paths[idx], int(dev_y[idx])) for idx in va_i]

        # Build balanced epoch list: 640 imgs per class (6,400/ep)
        def make_ep_items(seed_ep):
            rr = random.Random(seed_ep)
            items = []
            for c in exact8:
                ci = C2I[c]
                dp = tr_dev_by_c[ci]
                # 320 dev (4x) + 320 HaGRID
                items += [(p, ci) for p in dp * 4]
                items += [(p, ci) for p in rr.sample(hag_by_c[c], 320)]
            # point: 8x dev (640)
            items += [(p, C2I["point"]) for p in tr_dev_by_c[C2I["point"]] * 8]
            # no_gesture: 5x dev (400) + 240 HaGRID non-target hands
            items += [(p, C2I["no_gesture"]) for p in tr_dev_by_c[C2I["no_gesture"]] * 5]
            items += [(p, C2I["no_gesture"]) for p in rr.sample(hag_ng, 240)]
            return items

        m = build_s2_model(s1_pt, device)
        # Step 1: warm up classifier head (1 ep)
        for nm, p in m.named_parameters():
            p.requires_grad = ("classifier" in nm)
        opt_h = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-2)
        dl1 = DataLoader(GestDS(make_ep_items(1000 + fold), True, strong=True), batch_size=64, shuffle=True, num_workers=6, pin_memory=True)
        m.train()
        for x, y in dl1:
            opt_h.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x.to(device, non_blocking=True)), y.to(device, non_blocking=True), label_smoothing=0.04)
            loss.backward(); opt_h.step()

        # Step 2: full fine-tune (6 ep) with differential LR
        for p in m.parameters(): p.requires_grad = True
        head_p = [p for n, p in m.named_parameters() if "classifier" in n]
        body_p = [p for n, p in m.named_parameters() if "classifier" not in n]
        opt = torch.optim.AdamW([
            {"params": body_p, "lr": 3e-4},
            {"params": head_p, "lr": 1.5e-3},
        ], weight_decay=2e-2)
        epochs = 6
        scaler = torch.amp.GradScaler("cuda")
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (6400 // 64), eta_min=1e-5)

        best_f1 = -1.0; best_pr = None
        for ep in range(1, epochs + 1):
            dl = DataLoader(GestDS(make_ep_items(1000*fold + ep), True, strong=True), batch_size=64, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
            m.train()
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = F.cross_entropy(m(x), y, label_smoothing=0.04)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            pr = eval_probs(m, va_items, device)
            f1 = float(f1_score(dev_y[va_i], pr.argmax(1), average="macro"))
            if f1 > best_f1:
                best_f1 = f1; best_pr = pr
        oof_probs[va_i] = best_pr
        print(f"Fold {fold}/5 best macroF1={best_f1:.4f} ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== STRICT 5-FOLD OOF CV (1,000 dev imgs, 0% test!) ===")
    report(dev_y, oof_probs, "OOF raw")
    for ngm in [1.0, 1.3, 1.6, 2.0, 2.5, 3.0]:
        report(dev_y, oof_probs, "OOF cal", ngm)
    np.save("work/models_gestures_s1/oof_s2_probs.npy", oof_probs)

if __name__ == "__main__":
    main()
