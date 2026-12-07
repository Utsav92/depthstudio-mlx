import json, time, numpy as np, torch, cv2
from depthstudio import video as V, backends as K, geometry as G, colormaps as C
frames, ts, info = V.read_video("data/videos/ferrari_nyc.mp4", max_frames=300, max_side=640); print(len(frames), frames[0].shape, info, flush=True)
be = K.TorchDP2("b", "bf16"); e = be.e; fl = V.flows_between(frames)
def timed(fn):
    torch.mps.synchronize(); t = time.perf_counter(); r = fn(); torch.mps.synchronize(); return r, time.perf_counter() - t
ind, t1 = timed(lambda: V.run_independent(e.model, e.transform, frames))
with torch.inference_mode(): fs = [float(e.model.fov.focal_length_px(e.transform(f)[None])) for f in frames[:16]]
f0 = float(np.median(fs)); indf, t2 = timed(lambda: V.run_independent(e.model, e.transform, frames, f_px=f0))
tb, t3 = timed(lambda: V.run_temporal(e.model, e.transform, frames, "buffered")); tu, t4 = timed(lambda: V.run_temporal(e.model, e.transform, frames, "unbuffered")); sm = V.flicker_reduce(indf, fl)
out = dict(clip="Red Ferrari LaFerrari Aperta in NYC UWS (YouTube 97MU33eWnUA), first 300 frames @640px", focal_first16_median=f0, focal_per_frame_range=[min(fs), max(fs)], methods={})
for k, d, t in (("independent_per_frame_focal", ind, t1), ("independent_fixed_focal", indf, t2), ("independent_fixed_focal+flow_ema", sm, t2), ("native_temporal_buffered", tb, t3), ("native_temporal_unbuffered", tu, t4)):
    ev = V.temporal_eval(d, frames, fl); med = [float(np.median(x[np.isfinite(x) & (x < 200)])) for x in d]; fin = np.mean([np.isfinite(x).mean() for x in d])
    out["methods"][k] = dict(**ev, seconds_per_frame=t / len(frames), median_depth_std_over_time=float(np.std(np.log(med))), finite_fraction=float(fin), median_depth_m=[float(np.median(med)), float(np.min(med)), float(np.max(med))]); print(k, out["methods"][k], flush=True)
V.write_side_by_side("outputs/ferrari_depth_temporal.mp4", frames, tb, ts, fps=info["fps"], max_depth=80); V.write_side_by_side("outputs/ferrari_depth_independent.mp4", frames, ind, ts, fps=info["fps"], max_depth=80)
rows = []
for i in (30, 120, 220):
    m = G.valid_mask(tb[i], 0.1, 80); allv = np.concatenate([tb[j][G.valid_mask(tb[j], .1, 80)] for j in (30, 120, 220)]); vis = C.colorize(tb[i], m, "turbo", np.percentile(allv, 1), np.percentile(allv, 99)); rows.append(np.hstack([frames[i], vis]))
cv2.imwrite("outputs/ferrari_montage.png", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)); json.dump(out, open("results/exp_video_ferrari.json", "w"), indent=1)
