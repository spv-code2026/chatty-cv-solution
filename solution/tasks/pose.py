import json, os, sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(2)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "pose"


def make_sess(p: Path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])


def main():
    in_dir = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    use_tiny = os.environ.get("POSE_MODEL", "s") == "t"
    model_path = MODEL_DIR / ("rtmo-t-qdq.onnx" if use_tiny else "rtmo-s-qdq.onnx")
    sz = 416 if use_tiny else 640
    score_thr = float(os.environ.get("POSE_SCORE_THR", "0.10"))

    sess = make_sess(model_path)
    iname = sess.get_inputs()[0].name

    images = json.loads((in_dir / "images.json").read_text(encoding="utf-8"))
    img_dir = in_dir / "img"

    results = []
    for rec in images:
        img_id = int(rec["id"])
        bgr = cv2.imread(str(img_dir / rec["file_name"]))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        r = min(sz / h, sz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)

        dets, kpts = sess.run(None, {iname: x})
        dets = dets[0]  # (N, 5)
        kpts = kpts[0]  # (N, 17, 3)
        for i in range(len(dets)):
            sc = float(dets[i, 4])
            if sc < score_thr:
                continue
            kp = kpts[i].copy()
            kp[:, 0] = kp[:, 0] / r
            kp[:, 1] = kp[:, 1] / r
            flat = []
            for j in range(17):
                flat.append(round(float(kp[j, 0]), 2))
                flat.append(round(float(kp[j, 1]), 2))
                flat.append(round(float(kp[j, 2]), 2))
            results.append({
                "image_id": img_id,
                "category_id": 1,
                "keypoints": flat,
                "score": round(sc, 4),
            })

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results), encoding="utf-8")
    try:
        import os as _os; _os.chmod(out_json, 0o666)
    except OSError:
        pass


if __name__ == "__main__":
    main()
