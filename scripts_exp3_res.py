"""Exp3: input-resolution study. Depth Pro 2 B (bf16, MPS), GT focal (scaled with the image). Depth restored to native res by resizing DISPARITY."""
import json, time, numpy as np, cv2
from depthstudio import datasets as D, metrics as M, backends as K
be = K.TorchDP2("b", "bf16"); SC = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]; out = {}
for name, it, step in (("nyu", D.nyu(), 3), ("kitti", D.kitti(step=23), 1)):
    S = list(it)[::step][:30] if name == "nyu" else list(it)[:30]; res = {}
    for sc in SC:
        rows, ts, bf = [], [], []
        for s in S:
            H, W = s["gt"].shape; rgb = cv2.resize(s["rgb"], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            be.predict(rgb, s["f_gt"] * sc); o = be.predict(rgb, s["f_gt"] * sc)
            disp = cv2.resize(1.0 / np.maximum(o["depth"], 1e-3), (W, H), interpolation=cv2.INTER_LINEAR); p = M.clip_pred(1.0 / np.maximum(disp, 1e-6), s["min_depth"], s["max_depth"])
            m = M.depth_metrics(s["gt"], p, s["valid"]); ms = M.depth_metrics(s["gt"], np.clip(p * M.median_scale(s["gt"], p, s["valid"]), s["min_depth"], s["max_depth"]), s["valid"])
            rows.append(dict(**m, ms_absrel=ms["absrel"], median_scale=M.median_scale(s["gt"], p, s["valid"]), **(M.boundary_f1(s["gt"], p, s["valid"]) if s["valid"].mean() > 0.3 else {}))); ts.append(o["latency_s"])
        res[str(sc)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "n" and k != "n_gt_edge"} | dict(latency_ms=1000 * float(np.median(ts)), input_size=f"{rgb.shape[1]}x{rgb.shape[0]}")
        print(name, sc, res[str(sc)], flush=True)
    out[name] = res
json.dump(out, open("results/exp3_resolution.json", "w"), indent=1)
