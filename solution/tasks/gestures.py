import csv, json, sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "gestures"


def make_sess(p: Path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])


def main():
    in_dir = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])
    meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    classes = meta["classes"]
    H, W = int(meta["H"]), int(meta["W"])
    mean = np.array(meta["mean"], dtype=np.float32)
    std = np.array(meta["std"], dtype=np.float32)

    sess = make_sess(MODEL_DIR / "gestures_v5_mv3l_320x240.onnx")
    iname = sess.get_inputs()[0].name

    img_dir = in_dir / "img"
    files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "gesture"])
        for p in files:
            bgr = cv2.imread(str(p))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            im = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            x = ((im - mean) / std).transpose(2, 0, 1)[None, :, :, :]
            probs = np.asarray(sess.run(None, {iname: x})[0], dtype=np.float32).ravel()
            w.writerow([p.stem, classes[int(np.argmax(probs))]])


if __name__ == "__main__":
    main()
