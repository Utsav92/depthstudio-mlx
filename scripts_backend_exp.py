"""One backend config per process (clean peak-memory numbers). Usage: scripts_backend_exp.py <cfg>
cfg: torch-{mps,cpu}-{fp32,fp16,bf16} | mlx-{fp32,fp16,bf16} | coreml-{cpu_gpu,cpu_ne,all}
Accuracy: 30 NYU 640x360 centre crops, GT focal. Latency: model forward only (focal given), warm, median of 10, at 640x360 and 1280x720."""
import sys, json, time, resource, numpy as np, cv2
from pathlib import Path
from depthstudio import datasets as D, metrics as M, backends as K
cfg = sys.argv[1]; kind, *rest = cfg.split("-")
if kind == "torch": be = K.TorchDP2("b", rest[1], rest[0])
elif kind == "mlx":
    import mlx.core as mx; be = K.MLXDP2(dtype=None if rest[0] == "fp32" else {"fp16": mx.float16, "bf16": mx.bfloat16}[rest[0]])
elif kind == "coreml": be = K.CoreMLDP2("b", "res_640x360", rest[0])
def crop(s): return {**s, "rgb": s["rgb"][60:420], "gt": s["gt"][60:420], "valid": s["valid"][60:420]}
S = [crop(s) for s in D.nyu(limit=None)][::3][:30]
be.predict(S[0]["rgb"], S[0]["f_gt"])  # warmup
rows, preds = [], []
for i, s in enumerate(S):
    o = be.predict(s["rgb"], s["f_gt"]); p = M.clip_pred(o["depth"], 0.001, 10); m = M.depth_metrics(s["gt"], p, s["valid"]); rows.append(m)
    if i < 8: preds.append(o["depth"].astype(np.float32))
acc = {k: float(np.mean([r[k] for r in rows])) for k in ("absrel", "rmse", "silog", "d1", "d2", "d3")}
def lat(rgb, f):
    for _ in range(2): be.predict(rgb, f)
    t = [be.predict(rgb, f)["latency_s"] for _ in range(10)]; return dict(median_ms=1000 * float(np.median(t)), p10_ms=1000 * float(np.percentile(t, 10)), p90_ms=1000 * float(np.percentile(t, 90)))
L = {"640x360": lat(S[0]["rgb"], S[0]["f_gt"])}
if kind != "coreml":
    ex = cv2.cvtColor(cv2.imread("vendor/ml-depth-pro-2/assets/example.jpg"), cv2.COLOR_BGR2RGB)[180:1260]; ex = cv2.resize(ex, (1280, 720), interpolation=cv2.INTER_AREA)
    L["1280x720"] = lat(ex, 1100.0)
mem = dict(peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
if kind == "torch" and rest[0] == "mps":
    import torch; mem["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
if kind == "mlx":
    import mlx.core as mx; mem["mlx_peak_gb"] = mx.get_peak_memory() / 1e9
bpp = {"fp32": 4, "fp16": 2, "bf16": 2}.get(rest[-1], None)
if kind == "torch": size_mb = sum(p.numel() for p in be.e.model.parameters()) * bpp / 1e6
elif kind == "mlx": from mlx.utils import tree_flatten; size_mb = sum(v.size * v.dtype.size for _, v in tree_flatten(be.p.model.parameters())) / 1e6
else: size_mb = sum(f.stat().st_size for f in Path(be.path).rglob("*") if f.is_file()) / 1e6
out = dict(cfg=cfg, name=be.name, accuracy=acc, latency=L, memory=mem, params_size_mb=size_mb, n_images=len(S))
Path("results/exp2").mkdir(parents=True, exist_ok=True); json.dump(out, open(f"results/exp2/{cfg}.json", "w"), indent=1); np.savez_compressed(f"results/exp2/{cfg}_preds.npz", *preds); print(json.dumps(out, indent=1))
