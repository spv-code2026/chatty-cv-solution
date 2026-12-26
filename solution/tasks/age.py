import csv, sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "age"
CLASSES = ["child", "teen", "adult"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
V3_BAKED_MULT = np.array([1.4, 1.0, 0.31], dtype=np.float32)
BLEND_MULT = np.array([2.2, 1.0, 0.38], dtype=np.float32)


def make_sess(p: Path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])


def prep(rgb: np.ndarray, sz: int) -> np.ndarray:
    im = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    im = (im - MEAN) / STD
    return im.transpose(2, 0, 1)[None, :, :, :]


def main():
    in_dir = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])
    s2 = make_sess(MODEL_DIR / "age_v2_mv3s_128.onnx")
    s3 = make_sess(MODEL_DIR / "age_v3_mv3l_160.onnx")
    n2 = s2.get_inputs()[0].name
    n3 = s3.get_inputs()[0].name

    img_dir = in_dir / "img"
    files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "age_group"])
        for p in files:
            bgr = cv2.imread(str(p))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x2 = prep(rgb, 128)
            x3 = prep(rgb, 160)
            p2 = np.asarray(s2.run(None, {n2: x2})[0], dtype=np.float32).ravel()
            p3 = np.asarray(s3.run(None, {n3: x3})[0], dtype=np.float32).ravel()
            p3_raw = p3 / V3_BAKED_MULT
            p3_raw /= max(1e-8, float(p3_raw.sum()))
            pb = 0.35 * p2 + 0.65 * p3_raw
            pred = CLASSES[int(np.argmax(pb * BLEND_MULT))]
            w.writerow([p.stem, pred])


if __name__ == "__main__":
    main()
