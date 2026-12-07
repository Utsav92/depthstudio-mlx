"""Exp5: temporal consistency on a real video (no GT: flow-warped |d log depth| between consecutive frames, lower = steadier)."""
import json, time, sys, numpy as np, torch
from depthstudio import video as V, backends as K
frames_all, ts, info = V.read_video("vendor/ml-depth-pro-2/assets/example.mp4", max_frames=None, max_side=None)
print("frames", len(frames_all), info, frames_all[0].shape, flush=True); out = dict(video=dict(n_frames=len(frames_all), fps=info["fps"], size=list(frames_all[0].shape[:2])))
import cv2
for size in ("s", "b"):
    be = K.TorchDP2(size, "bf16"); e = be.e
    for ms in (384, 640):
        fr = [cv2.resize(f, (round(f.shape[1] * ms / max(f.shape[:2])), round(f.shape[0] * ms / max(f.shape[:2]))), interpolation=cv2.INTER_AREA) for f in frames_all]; fl = V.flows_between(fr); res = {}
        def timed(fn):
            torch.mps.synchronize(); t = time.perf_counter(); r = fn(); torch.mps.synchronize(); return r, time.perf_counter() - t
        ind, t1 = timed(lambda: V.run_independent(e.model, e.transform, fr))                                    # per-frame focal estimates
        with torch.inference_mode(): f0 = float(np.median([float(e.model.fov.focal_length_px(e.transform(f)[None])) for f in fr[:16]]))
        indf, t2 = timed(lambda: V.run_independent(e.model, e.transform, fr, f_px=f0))                           # control: one fixed focal
        buf, t3 = timed(lambda: V.run_temporal(e.model, e.transform, fr, "buffered"))
        unb, t4 = timed(lambda: V.run_temporal(e.model, e.transform, fr, "unbuffered"))
        sm = V.flicker_reduce(indf, fl)
        for k, d, t in (("independent_per_frame_focal", ind, t1), ("independent_fixed_focal", indf, t2), ("independent_fixed_focal+flow_ema", sm, t2), ("native_temporal_buffered", buf, t3), ("native_temporal_unbuffered", unb, t4)):
            ev = V.temporal_eval(d, fr, fl); med = [float(np.median(x[np.isfinite(x) & (x < 200)])) for x in d]
            res[k] = dict(**ev, seconds_per_frame=t / len(fr), median_depth_std_over_time=float(np.std(np.log(med))))
        out[f"{size}_{ms}"] = res; print(size, ms, json.dumps(res, indent=1), flush=True)
    be.release()
json.dump(out, open("results/exp5_temporal.json", "w"), indent=1)
