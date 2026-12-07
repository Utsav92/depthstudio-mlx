"""Moving-car video test: crop letterbox, split at shot cuts, run every method per shot, average flicker weighted by frame pairs."""
import json, sys, time, numpy as np, torch, cv2, av
from depthstudio import video as V, backends as K, geometry as G, colormaps as C, metrics as M
path, tag, nmax, crop = sys.argv[1], sys.argv[2], int(sys.argv[3]), tuple(map(int, sys.argv[4].split(",")))
frames, ts, info = V.read_video(path, max_frames=nmax, max_side=None); frames = [f[crop[0]:crop[1]] for f in frames]; H, W = frames[0].shape[:2]; print(len(frames), (H, W), info, flush=True)
g = [cv2.cvtColor(cv2.resize(f, (96, 64)), cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]; diff = np.array([np.abs(g[i] - g[i - 1]).mean() for i in range(1, len(g))]); thr = max(25.0, 6 * np.median(diff) + 10)
cuts = [i + 1 for i, d in enumerate(diff) if d > thr]; bounds = [0] + cuts + [len(frames)]; shots = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 24]; print("cut threshold", round(float(thr), 1), "cuts at", cuts, "shots used", shots, flush=True)
be = K.TorchDP2("b", "bf16"); e = be.e; acc = {}; vis_frames = []; vis_ts = []; vis_depth = []; shotinfo = []
for a, b in shots:
    fr = frames[a:b]; fl = V.flows_between(fr)
    with torch.inference_mode(): fs = [float(e.model.fov.focal_length_px(e.transform(f)[None])) for f in fr[:16]]
    f0 = float(np.median(fs)); res = {}
    t = time.perf_counter(); ind = V.run_independent(e.model, e.transform, fr); res["independent_per_frame_focal"] = (ind, time.perf_counter() - t)
    t = time.perf_counter(); indf = V.run_independent(e.model, e.transform, fr, f_px=f0); res["independent_fixed_focal"] = (indf, time.perf_counter() - t)
    res["independent_fixed_focal+flow_ema"] = (V.flicker_reduce(indf, fl), 0)
    t = time.perf_counter(); tb = V.run_temporal(e.model, e.transform, fr, "buffered"); res["native_temporal_buffered"] = (tb, time.perf_counter() - t)
    t = time.perf_counter(); tu = V.run_temporal(e.model, e.transform, fr, "unbuffered"); res["native_temporal_unbuffered"] = (tu, time.perf_counter() - t)
    for k, (d, sec) in res.items():
        ev = V.temporal_eval(d, fr, fl); med = [float(np.median(x[np.isfinite(x) & (x < 300)])) for x in d]; n = len(fr) - 1
        s = acc.setdefault(k, dict(w=0, flow=0, raw=0, std=0, sec=0, nfr=0, med=[])); s["w"] += n; s["flow"] += ev["flow_warped_log_change"] * n; s["raw"] += ev["raw_log_change"] * n; s["std"] += float(np.std(np.log(med))) * n; s["sec"] += sec; s["nfr"] += len(fr); s["med"] += med
    shotinfo.append(dict(frames=[a, b], focal_px=f0, focal_range=[min(fs), max(fs)], median_depth_temporal_m=float(np.median([np.median(x[np.isfinite(x) & (x < 300)]) for x in tb])))); print("shot", a, b, "f", round(f0), flush=True)
    vis_frames += fr; vis_depth += tb; vis_ts += ts[a:b]
out = dict(clip=tag, crop_rows=list(crop), cuts=cuts, shots=shotinfo, methods={k: dict(flow_warped_log_change=s["flow"] / s["w"], raw_log_change=s["raw"] / s["w"], median_depth_std_over_time_per_shot=s["std"] / s["w"], seconds_per_frame=s["sec"] / s["nfr"], median_depth_m=[float(np.median(s["med"])), float(np.percentile(s["med"], 5)), float(np.percentile(s["med"], 95))]) for k, s in acc.items()})
for k, v in out["methods"].items(): print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
V.write_side_by_side(f"outputs/{tag}_depth_temporal.mp4", vis_frames, vis_depth, vis_ts, fps=info["fps"], max_depth=80)
rows = []; sel = np.linspace(5, len(vis_frames) - 5, 4).astype(int); allv = np.concatenate([vis_depth[j][G.valid_mask(vis_depth[j], .1, 80)] for j in sel]); lo, hi = np.percentile(allv, 1), np.percentile(allv, 99)
for i in sel: rows.append(np.hstack([vis_frames[i], C.colorize(vis_depth[i], G.valid_mask(vis_depth[i], .1, 80), "turbo", lo, hi)]))
cv2.imwrite(f"outputs/{tag}_montage.png", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)); json.dump(out, open(f"results/exp_video_{tag}.json", "w"), indent=1)
