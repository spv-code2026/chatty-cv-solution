import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

sys.path.insert(0, "work")
from train_asd_v4 import CausalSyncASDV4
from train_asd_v5 import CausalSyncASDV5

class ASDStepWrap(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.use_audio = core.use_audio
        self.skip = 0.45 if isinstance(core, CausalSyncASDV4) else 0.75

    def forward(self, frames, mel, log_px, h_in):
        v = self.core.venc(frames).unsqueeze(1)
        if self.use_audio:
            a, _ = self.core.aenc(mel)
            a = a.unsqueeze(1)
            feat = self.core.fuse_feats(v, a, log_px.unsqueeze(1))
        else:
            feat = torch.cat([v, log_px.unsqueeze(1)], dim=-1)
        z = self.core.fuse(feat)
        out, h_out = self.core.gru(z, h_in)
        prob = torch.sigmoid(self.core.head(out + self.skip * z)).squeeze(-1).squeeze(-1)
        return prob, h_out

class ASDStepWrapV(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.skip = 0.45 if isinstance(core, CausalSyncASDV4) else 0.75

    def forward(self, frames, log_px, h_in):
        v = self.core.venc(frames).unsqueeze(1)
        feat = torch.cat([v, log_px.unsqueeze(1)], dim=-1)
        z = self.core.fuse(feat)
        out, h_out = self.core.gru(z, h_in)
        prob = torch.sigmoid(self.core.head(out + self.skip * z)).squeeze(-1).squeeze(-1)
        return prob, h_out

def main():
    root = Path("work/models_asd_v7")
    out_dir = root / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Real clip row stats from test meta (only counts, no labels!)
    tst_meta = json.load(open("work/asd_cache_test/meta.json"))
    by_clip = Counter(m[1] for m in tst_meta)
    avg_rows = float(np.mean(list(by_clip.values())))
    max_rows = int(np.max(list(by_clip.values())))
    print(f"TEST clip stats: {len(by_clip)} clips, avg={avg_rows:.1f} face-steps/clip, max={max_rows}")

    # Pick 1 real track of len 20 from dev cache for strict causal parity check
    dev_meta = json.load(open("work/asd_cache_dev/meta.json"))
    by_tf = {}
    for ri, cid, fid, t_s, px in dev_meta:
        by_tf.setdefault((cid, fid), []).append((t_s, ri, px))
    sample_tr = max(by_tf.values(), key=len)[:24]
    sample_tr.sort()
    idxs = [r[1] for r in sample_tr]
    dev_fr = np.load("work/asd_cache_dev/frames.npy")[idxs].astype(np.float32) / 255.0
    dev_ml = np.load("work/asd_cache_dev/logmel.npy")[idxs].astype(np.float32)
    dev_px = np.log(np.clip(np.array([r[2] for r in sample_tr], np.float32), 1.0, 2000.0))[:, None]

    specs = [
        ("small_av", lambda: CausalSyncASDV4(True),  True),
        ("small_v",  lambda: CausalSyncASDV4(False), False),
        ("large_av", lambda: CausalSyncASDV5("mobilenetv3_large_100", True),  True),
        ("large_v",  lambda: CausalSyncASDV5("mobilenetv3_large_100", False), False),
        ("res18_av", lambda: CausalSyncASDV5("resnet18d", True),  True),
        ("res18_v",  lambda: CausalSyncASDV5("resnet18d", False), False),
    ]

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    d_fr = torch.zeros(1, 5, 64, 64)
    d_ml = torch.zeros(1, 1, 40, 65)
    d_px = torch.zeros(1, 1)
    d_h  = torch.zeros(1, 1, 256)

    tot_av_ms = tot_v_ms = 0.0
    for name, ctor, use_audio in specs:
        ckpt = root / name / "best.pt"
        core = ctor()
        core.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        core.eval()
        op = out_dir / f"{name}.onnx"

        if use_audio:
            wrap = ASDStepWrap(core).eval()
            torch.onnx.export(
                wrap, (d_fr, d_ml, d_px, d_h), str(op),
                input_names=["frames", "mel", "log_px", "h_in"],
                output_names=["prob", "h_out"],
                opset_version=17, dynamo=False,
            )
        else:
            wrap = ASDStepWrapV(core).eval()
            torch.onnx.export(
                wrap, (d_fr, d_px, d_h), str(op),
                input_names=["frames", "log_px", "h_in"],
                output_names=["prob", "h_out"],
                opset_version=17, dynamo=False,
            )

        # PyTorch full-sequence reference
        with torch.no_grad():
            t_fr = torch.from_numpy(dev_fr[None])
            t_ml = torch.from_numpy(dev_ml[None, :, None])
            t_px = torch.from_numpy(dev_px[None])
            lg, _, _, _, _ = core(t_fr, t_ml, t_px)
            p_pt = torch.sigmoid(lg[0]).numpy()

        # ONNX step-by-step causal inference
        sess = ort.InferenceSession(str(op), sess_options=so, providers=["CPUExecutionProvider"])
        h = np.zeros((1, 1, 256), dtype=np.float32)
        p_ox = []
        for t in range(len(idxs)):
            feed = {"frames": dev_fr[t:t+1], "log_px": dev_px[t:t+1], "h_in": h}
            if use_audio:
                feed["mel"] = dev_ml[t:t+1, None]
            pr, h = sess.run(None, feed)
            p_ox.append(float(pr[0]))
        p_ox = np.array(p_ox, np.float32)
        diff = float(np.max(np.abs(p_pt - p_ox)))

        # 1-thread benchmark (50 steps after 10 warmup)
        h = np.zeros((1, 1, 256), dtype=np.float32)
        feed0 = {"frames": dev_fr[:1], "log_px": dev_px[:1], "h_in": h}
        if use_audio:
            feed0["mel"] = dev_ml[:1, None]
        for _ in range(10):
            sess.run(None, feed0)
        t0 = time.perf_counter()
        for _ in range(50):
            sess.run(None, feed0)
        ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        if use_audio: tot_av_ms += ms
        else: tot_v_ms += ms

        sz = op.stat().st_size / 1e6
        print(f"  {name:10s} | {sz:5.2f} MB | parity max|diff|={diff:.2e} | 1-thr={ms:6.2f} ms/step | est clip(avg={avg_rows:.0f})={ms*avg_rows/1000:.2f}s | max={ms*max_rows/1000:.2f}s")

    print(f"\nTOTAL 1-thr x86 per face-step: AV(all 6!)={tot_av_ms+tot_v_ms:.2f} ms -> avg_clip={(tot_av_ms+tot_v_ms)*avg_rows/1000:.2f}s, max_clip={(tot_av_ms+tot_v_ms)*max_rows/1000:.2f}s")
    print(f"TOTAL 1-thr x86 per face-step: V (all 3!)={tot_v_ms:.2f} ms -> avg_clip={tot_v_ms*avg_rows/1000:.2f}s, max_clip={tot_v_ms*max_rows/1000:.2f}s")

if __name__ == "__main__":
    main()
