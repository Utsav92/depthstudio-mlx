"""Usage: python scripts_bench.py <dataset> <backend> <focal_mode> [limit]"""
import sys, json, time
from pathlib import Path
from depthstudio import datasets as D, benchmark as B, backends as K
ds, be, fm = sys.argv[1:4]; limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
backend = {"dp2-s": lambda: K.TorchDP2("s", "bf16"), "dp2-b": lambda: K.TorchDP2("b", "bf16"), "dp2-h": lambda: K.TorchDP2("h", "bf16"), "dp2-l": lambda: K.TorchDP2("l", "bf16"),
           "dp2-b-fp32": lambda: K.TorchDP2("b", "fp32"), "dp2-b-mlx": lambda: K.MLXDP2(), "dp1": lambda: K.DepthProV1(), "unidepth": lambda: K.UniDepthV2Backend(),
           "dav2-b": lambda: K.DAv2Metric("indoor" if ds == "nyu" else "outdoor", "base"), "dav2-s": lambda: K.DAv2Metric("indoor" if ds == "nyu" else "outdoor", "small")}[be]()
kw = dict(step=7) if ds == 'kitti' else {}   # KITTI: every 7th of 697 => 100 images
rows = B.evaluate(backend, getattr(D, ds)(limit=limit, **kw), fm)
tag = f"{ds}_{be}_{fm}"; B.save(rows, f"results/{tag}.csv"); s = B.summarize(rows); s["model"] = backend.name; s["dataset"] = ds; s["focal_mode"] = fm
json.dump(s, open(f"results/{tag}.json", "w"), indent=1); print(json.dumps(s, indent=1))
