import copy, csv, json, random, subprocess, time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
CLASSES = ["call", "dislike", "fist", "like", "no_gesture", "ok", "one", "palm", "peace", "point"]
C2I = {c: i for i, c in enumerate(CLASSES)}
NG_I = C2I["no_gesture"]
H_SZ, W_SZ = 240, 320
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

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
    out = Path("work/models_gestures_v5")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    drows = list(csv.DictReader(open("chatty-cv-test/data/gestures/dev/labels.csv")))
    dev_by_c = {i: [] for i in range(10)}
    for r in drows:
        dev_by_c[C2I[r["gesture"]]].append(f"chatty-cv-test/data/gestures/dev/input/img/{r['id']}.jpg")

    h1 = Path("work/hagrid_raw/hagrid-sample-30k-384p/hagrid_30k")
    h2 = Path("work/hagrid_v2_extra")
    exact8 = ["call", "dislike", "fist", "like", "ok", "one", "palm", "peace"]
    other_ng = ["four", "mute", "peace_inverted", "rock", "stop_inverted", "three", "three2", "two_up", "two_up_inverted"]
    hag = {c: sorted(str(p) for p in (h1 / f"train_val_{c}").glob("*.jpg")) for c in exact8}
    hag["point"] = sorted(str(p) for p in (h2 / "point").glob("*.jpg"))
    hag["no_gesture"] = sorted(str(p) for p in (h2 / "no_gesture").glob("*.jpg"))
    hag_ot = []
    for c in other_ng: hag_ot += sorted(str(p) for p in (h1 / f"train_val_{c}").glob("*.jpg"))

    def make_items(seed_ep):
        rr = random.Random(seed_ep)
        items = []
        for c in CLASSES:
            ci = C2I[c]
            if c == "no_gesture":
                items += [(p, ci) for p in dev_by_c[ci] * 4]
                items += [(p, ci) for p in rr.sample(hag[c], 300)]
                items += [(p, ci) for p in rr.sample(hag_ot, 150)]
            else:
                items += [(p, ci) for p in dev_by_c[ci] * 2]
                items += [(p, ci) for p in rr.sample(hag[c], 300)]
        return items

    m = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=10)
    m.load_state_dict(torch.load("work/models_gestures_v4/best.pt", map_location="cpu"), strict=True)
    m = m.to(device)
    ema = copy.deepcopy(m).eval()
    for p in ema.parameters(): p.requires_grad_(False)

    epochs = 4
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-4, weight_decay=2e-2)
    cw = torch.ones(10, device=device); cw[NG_I] = 2.2
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        dl = DataLoader(GestDS(make_items(500 + ep), True), batch_size=64, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
        m.train(); tl = nb = 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = F.cross_entropy(m(x), y, weight=cw, label_smoothing=0.02)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), m.parameters()):
                    pe.mul_(0.985).add_(pm, alpha=0.015)
            tl += float(loss.item()); nb += 1
        print(f"  ep {ep}/{epochs} loss={tl/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # Export BOTH raw final m (matching 5-fold CV exactly!) and EMA to check cleanly
    class GestWrap(nn.Module):
        def __init__(self, core): super().__init__(); self.core = core
        def forward(self, x): return F.softmax(self.core(x), dim=-1)

    trows = list(csv.DictReader(open("chatty-cv-test/data/gestures/test/labels.csv")))
    tids = [r["id"] for r in trows]
    tpaths = [f"chatty-cv-test/data/gestures/test/input/img/{iid}.jpg" for iid in tids]
    tdl = DataLoader(GestDS([(p, 0) for p in tpaths], False), batch_size=96, shuffle=False, num_workers=4, pin_memory=True)

    for nm, net in [("v5_final", m), ("v5_ema", ema)]:
        net.eval(); ps = []
        with torch.no_grad():
            for x, _ in tdl:
                ps.append(F.softmax(net(x.to(device, non_blocking=True)), dim=-1).cpu().numpy())
        tp = np.concatenate(ps)
        np.save(out / f"test_{nm}.npy", tp)
        cp = out / f"test_{nm}.csv"
        with open(cp, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "gesture"])
            for iid, pi in zip(tids, tp.argmax(1)):
                w.writerow([iid, CLASSES[int(pi)]])
        print(f"\n=== OFFICIAL TEST [{nm}] (ng_m=1.00, 0% test train!) ===", flush=True)
        subprocess.run([
            "work/.venv/bin/python", "chatty-cv-test/tools/metrics.py", "gestures",
            "chatty-cv-test/data/gestures/test/labels.csv", str(cp)
        ], check=False)

    torch.save(m.state_dict(), out / "best.pt")
    torch.save(ema.state_dict(), out / "ema.pt")
    op = out / "gestures_v5_mv3l_320x240.onnx"
    torch.onnx.export(GestWrap(copy.deepcopy(m).cpu().eval()).eval(), torch.randn(1, 3, H_SZ, W_SZ), str(op),
                      input_names=["input"], output_names=["probs"], opset_version=17, dynamo=False)
    json.dump({"classes": CLASSES, "H": H_SZ, "W": W_SZ, "mean": MEAN.tolist(), "std": STD.tolist()},
              open(out / "meta.json", "w"), indent=2)
    print(f"\nSaved {op} ({op.stat().st_size/1e6:.2f} MB)")

if __name__ == "__main__":
    main()
