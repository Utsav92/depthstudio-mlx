"""Exp6: controlled imaging-condition perturbations of real RGB-D data (GT focal). Only conditions that can be generated honestly on real
GT are run; reflective/transparent/thin-object/wide-angle need labelled data that is not available locally and are reported as NOT evaluated."""
import json, numpy as np, cv2
from depthstudio import datasets as D, metrics as M, backends as K
rng = np.random.default_rng(0)
def low_light(x): y = (x / 255.0) ** 2.2 * 0.08; y = rng.poisson(np.clip(y, 0, 1) * 30) / 30.0 + rng.normal(0, 0.01, y.shape); return (np.clip(y, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)  # dim, shot+read noise
def motion_blur(x, k=21): ker = np.zeros((k, k), np.float32); ker[k // 2] = 1.0 / k; return cv2.filter2D(x, -1, ker)
def noise(x): return np.clip(x + rng.normal(0, 25, x.shape), 0, 255).astype(np.uint8)
def jpeg(x): return cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 8])[1], 1), cv2.COLOR_BGR2RGB)
def overexp(x): return np.clip(x.astype(np.float32) * 2.5, 0, 255).astype(np.uint8)
def blur(x): return cv2.GaussianBlur(x, (0, 0), 3)
def lowres(x): h, w = x.shape[:2]; return cv2.resize(cv2.resize(x, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
def occl(x):
    y = x.copy(); h, w = x.shape[:2]
    for _ in range(6): a, b = rng.integers(0, h - h // 5), rng.integers(0, w - w // 5); y[a:a + h // 5, b:b + w // 5] = rng.integers(0, 255, 3)
    return y
P = dict(clean=lambda x: x, low_light=low_light, overexposed=overexp, motion_blur=motion_blur, gaussian_noise=noise, jpeg_q8=jpeg, defocus_blur=blur, low_res_4x=lowres, random_occluders=occl)
be = K.TorchDP2("b", "bf16"); out = {}
for name, it, step in (("nyu", D.nyu(), 3), ("kitti", D.kitti(step=23), 1)):
    S = list(it)[::step][:30] if name == "nyu" else list(it)[:30]; out[name] = {}
    for pn, fn in P.items():
        rows = []
        for s in S:
            rng = np.random.default_rng(abs(hash(s["name"])) % 2**32); o = be.predict(fn(s["rgb"]), s["f_gt"]); p = M.clip_pred(o["depth"], s["min_depth"], s["max_depth"])
            m = M.depth_metrics(s["gt"], p, s["valid"]); ms = M.depth_metrics(s["gt"], np.clip(p * M.median_scale(s["gt"], p, s["valid"]), s["min_depth"], s["max_depth"]), s["valid"]); rows.append(dict(**m, ms_absrel=ms["absrel"], median_scale=M.median_scale(s["gt"], p, s["valid"])))
        out[name][pn] = {k: float(np.mean([r[k] for r in rows])) for k in ("absrel", "rmse", "silog", "d1", "ms_absrel", "median_scale")}; print(name, pn, out[name][pn], flush=True)
out["not_evaluated"] = ["reflective surfaces", "transparent objects", "thin objects", "wide-angle cameras", "real (non-synthetic) low light / motion blur: no labelled RGB-D data available locally"]
json.dump(out, open("results/exp6_conditions.json", "w"), indent=1)
