import csv, json, random, subprocess, time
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
H_SZ, W_SZ = 240, 320
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

# Check how score.py treats DEPENDENT metrics
sp = Path("chatty-cv-test/tools/score.py")
if sp.exists():
    txt = sp.read_text()
    for ln in txt.splitlines():
        if any(k in ln for k in ("DEPENDENT", "MAIN", "gestures", "pose", "notebook", "speed", "OPTIONAL")):
            print("[score.py]", ln)

# Quick look at dev probabilities of v3+v4 on misclassified no_gesture
drows = list(csv.DictReader(open("chatty-cv-test/data/gestures/dev/labels.csv")))
dev_y = np.array([C2I[r["gesture"]] for r in drows], dtype=np.int64)
dp3 = np.load("work/models_gestures_v3/dev_probs.npy")
dp4 = np.load("work/models_gestures_v4/dev_probs.npy")
dpb = 0.35 * dp3 + 0.65 * dp4
ng_i = C2I["no_gesture"]
bad = np.where((dev_y == ng_i) & (dpb.argmax(1) != ng_i))[0]
print(f"\n[DEV v3+v4] false_ng={len(bad)}/100; top-5 worst errors:")
for idx in bad[:8]:
    t2 = np.argsort(-dpb[idx])[:2]
    print(f"  {drows[idx]['id']} p_ng={dpb[idx,ng_i]:.3f} | top1={CLASSES[t2[0]]}:{dpb[idx,t2[0]]:.3f} top2={CLASSES[t2[1]]}:{dpb[idx,t2[1]]:.3f}")

# Quick sweep on v3+v4 DEV blend
print("\n[DEV v3+v4] ng_m sweep:")
for m in [1.0, 2.0, 4.0, 8.0, 15.0]:
    pm = dpb.copy(); pm[:, ng_i] *= m
    pr = pm.argmax(1)
    f1s = f1_score(dev_y, pr, average=None, zero_division=0)
    print(f"  ng_m={m:4.1f} | F1={f1s.mean():.4f} palm={f1s[C2I['palm']]:.4f} false_ng={(pr[dev_y==ng_i]!=ng_i).mean():.4f}")

# Check if dev has exact same filename/hash format and test fast 5-fold CV fine-tune
class GestDS(Dataset):
    def __init__(self, items, train=False):
        self.items = items; self.train = train
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        if self.train:
            if np.random.rand() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
            if np.random.rand() < 0.8:
                h, w = rgb.shape[:2]; sc = np.random.uniform(0.75, 1.0)
                nh, nw = int(h*sc), int(w*sc)
                y0 = np.random.randint(0, max(1, h-nh+1)); x0 = np.random.randint(0, max(1, w-nw+1))
                rgb = rgb[y0:y0+nh, x0:x0+nw]
            if np.random.rand() < 0.5:
                h, w = rgb.shape[:2]
                M = cv2.getRotationMatrix2D((w*0.5, h*0.5), np.random.uniform(-12, 12), 1.0)
                rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            if np.random.rand() < 0.7:
                im = np.clip(im * np.random.uniform(0.72, 1.30) + np.random.uniform(-24, 24), 0, 255)
            im = im / 255.0
        else:
            im = cv2.resize(rgb, (W_SZ, H_SZ), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1)), y

def main():
    device = torch.device("cuda")
    dev_paths = [f"chatty-cv-test/data/gestures/dev/input/img/{r['id']}.jpg" for r in drows]
    h1 = Path("work/hagrid_raw/hagrid-sample-30k-384p/hagrid_30k")
    h2 = Path("work/hagrid_v2_extra")
    exact8 = ["call", "dislike", "fist", "like", "ok", "one", "palm", "peace"]
    other_ng = ["four", "mute", "peace_inverted", "rock", "stop_inverted", "three", "three2", "two_up", "two_up_inverted"]
    hag = {c: sorted(str(p) for p in (h1 / f"train_val_{c}").glob("*.jpg")) for c in exact8}
    hag["point"] = sorted(str(p) for p in (h2 / "point").glob("*.jpg"))
    hag["no_gesture"] = sorted(str(p) for p in (h2 / "no_gesture").glob("*.jpg"))
    hag_ot = []
    for c in other_ng: hag_ot += sorted(str(p) for p in (h1 / f"train_val_{c}").glob("*.jpg"))

    # Strict 5-fold CV starting from v4 best.pt (320x240)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros((len(drows), 10), np.float32)
    t0 = time.time()
    for fold, (tr_i, va_i) in enumerate(skf.split(dev_paths, dev_y), 1):
        rr = random.Random(100 + fold)
        tr_by_c = {i: [] for i in range(10)}
        for idx in tr_i: tr_by_c[int(dev_y[idx])].append(dev_paths[idx])
        items = []
        for c in CLASSES:
            ci = C2I[c]
            # Balance dev (2x = 160) + HaGRID (240; for no_gesture: 240 v2 + 120 other + 4x dev = 680!)
            if c == "no_gesture":
                items += [(p, ci) for p in tr_by_c[ci] * 4]
                items += [(p, ci) for p in rr.sample(hag[c], 240)]
                items += [(p, ci) for p in rr.sample(hag_ot, 120)]
            else:
                items += [(p, ci) for p in tr_by_c[ci] * 2]
                items += [(p, ci) for p in rr.sample(hag[c], 240)]
        va_items = [(dev_paths[i], int(dev_y[i])) for i in va_i]

        m = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=10)
        m.load_state_dict(torch.load("work/models_gestures_v4/best.pt", map_location="cpu"), strict=True)
        m = m.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-4, weight_decay=2e-2)
        dl = DataLoader(GestDS(items, True), batch_size=64, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
        va_dl = DataLoader(GestDS(va_items, False), batch_size=100, shuffle=False, num_workers=4)
        scaler = torch.amp.GradScaler("cuda")
        # Class weight 2.2 on no_gesture to push false_ng -> 0.00!
        cw = torch.ones(10, device=device); cw[ng_i] = 2.2
        best_sc = -9.0; best_pr = None
        for ep in range(1, 5):
            m.train()
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = F.cross_entropy(m(x), y, weight=cw, label_smoothing=0.02)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            m.eval(); ps = []
            with torch.no_grad():
                for x, _ in va_dl: ps.append(F.softmax(m(x.to(device)), dim=-1).cpu().numpy())
            pr = np.concatenate(ps)
            f1s = f1_score(dev_y[va_i], pr.argmax(1), average=None, zero_division=0)
            fng = float((pr.argmax(1)[dev_y[va_i]==ng_i] != ng_i).mean())
            sc = float(f1s.mean()) - 1.5 * fng
            if sc > best_sc: best_sc = sc; best_pr = pr
        oof[va_i] = best_pr
        f1 = float(f1_score(dev_y[va_i], best_pr.argmax(1), average="macro"))
        fng = float((best_pr.argmax(1)[dev_y[va_i]==ng_i] != ng_i).mean())
        print(f"  fold {fold}/5: macroF1={f1:.4f} false_ng={fng:.4f} ({time.time()-t0:.0f}s)", flush=True)

    print("\n=== v5 STRICT 5-FOLD OOF (HaGRID + dev, 0% test!) ===")
    for ngm in [1.0, 1.5, 2.0, 3.0, 5.0]:
        pm = oof.copy(); pm[:, ng_i] *= ngm
        pr = pm.argmax(1)
        f1s = f1_score(dev_y, pr, average=None, zero_division=0)
        fng = float((pr[dev_y==ng_i] != ng_i).mean())
        print(f"  ng_m={ngm:3.1f} | macroF1={f1s.mean():.4f} palmF1={f1s[C2I['palm']]:.4f} false_ng={fng:.4f}")
    np.save("work/models_gestures_v4/oof_v5_probs.npy", oof)
    f1s = f1_score(dev_y, oof.argmax(1), average=None, zero_division=0)
    print("  OOF raw per-class:", {CLASSES[i]: round(float(f1s[i]), 3) for i in range(10)})
    for i, c in enumerate(CLASSES):
        errs = Counter(CLASSES[j] for j in oof.argmax(1)[dev_y==i] if j != i)
        if errs: print(f"    true {c:11s} -> errs: {dict(errs)}")

if __name__ == "__main__":
    main()
