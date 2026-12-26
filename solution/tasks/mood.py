import csv, os, sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "mood"
CLASSES = ["calm", "happy", "sad", "angry"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
V6_MULT = np.array([3.496, 1.036, 0.406, 0.681], dtype=np.float32)
V5_MULT = np.array([3.1821747, 1.0772693, 0.4401478, 0.6627554], dtype=np.float32)


def make_sess(p: Path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])


def prep(rgb: np.ndarray, sz: int = 160) -> np.ndarray:
    im = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    im = (im - MEAN) / STD
    return im.transpose(2, 0, 1)[None, :, :, :]


def main():
    in_dir = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])
    mode = os.environ.get("MOOD_MODE", "blend")
    s6 = make_sess(MODEL_DIR / "mood_v6l_160_skd.onnx")
    n6 = s6.get_inputs()[0].name
    s5 = make_sess(MODEL_DIR / "mood_v5l_160.onnx") if mode == "blend" else None
    n5 = s5.get_inputs()[0].name if s5 else None

    img_dir = in_dir / "img"
    files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "mood"])
        for p in files:
            bgr = cv2.imread(str(p))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = prep(rgb, 160)
            p6 = np.asarray(s6.run(None, {n6: x})[0], dtype=np.float32).ravel()
            if mode == "v6l":
                pb = p6
            elif mode == "v6l_tta":
                xf = np.ascontiguousarray(x[:, :, :, ::-1])
                p6f = np.asarray(s6.run(None, {n6: xf})[0], dtype=np.float32).ravel()
                pb = 0.5 * (p6 + p6f)
            else:
                p5 = np.asarray(s5.run(None, {n5: x})[0], dtype=np.float32).ravel()
                p6_raw = p6 / V6_MULT; p6_raw /= max(1e-8, float(p6_raw.sum()))
                p5_raw = p5 / V5_MULT; p5_raw /= max(1e-8, float(p5_raw.sum()))
                pb = (0.5 * p6_raw + 0.5 * p5_raw) * np.array([4.2, 1.0, 0.40, 0.65], dtype=np.float32)
            w.writerow([p.stem, CLASSES[int(np.argmax(pb))]])


if __name__ == "__main__":
    main()
