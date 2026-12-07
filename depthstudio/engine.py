"""Depth engine around Apple's Depth Pro 2 (PyTorch). Records latency/memory honestly (explicit sync)."""
from __future__ import annotations
import time, gc, threading, numpy as np, torch, psutil
from dataclasses import dataclass, field
from depth_pro_2 import create_model_and_transforms, load_rgb, PRESETS
from . import geometry as G

PROFILES = {  # only model-supported knobs: model size, precision, input long-side cap
    "realtime": dict(model="depthpro2-s", precision="bf16", max_side=640),
    "balanced": dict(model="depthpro2-b", precision="bf16", max_side=1280),
    "research": dict(model="depthpro2-l", precision="fp32", max_side=None),
}
_DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

def sync(dev):
    if dev.type == "mps": torch.mps.synchronize()
    elif dev.type == "cuda": torch.cuda.synchronize()

def mem_info(dev):
    d = dict(rss_gb=psutil.Process().memory_info().rss / 1e9)
    if dev.type == "mps":
        d["mps_allocated_gb"] = torch.mps.current_allocated_memory() / 1e9
        d["mps_driver_gb"] = torch.mps.driver_allocated_memory() / 1e9
    return d

@dataclass
class Result:
    depth: np.ndarray            # float32 meters (H,W), inf where infinitely far
    focal_px: float
    inverse_depth: np.ndarray
    rgb: np.ndarray
    latency_s: float
    model: str; precision: str; device: str
    focal_source: str            # "exif" | "user" | "fov-estimator"
    mem: dict = field(default_factory=dict)

class DepthEngine:
    def __init__(self, model="depthpro2-b", precision="bf16", device=None):
        self.name, self.precision = model, precision
        self.dev = torch.device(device) if device else (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
        if self.dev.type == "cpu" and precision != "fp32": self.precision = "fp32"
        self.model, self.transform = create_model_and_transforms(model, device=self.dev, precision=_DT[self.precision])
        self._lock = threading.Lock(); self.cancel = threading.Event(); self._warm = False

    def warmup(self, size=(256, 256)):
        x = np.zeros((*size, 3), np.uint8)
        with torch.inference_mode(): self.model.infer(self.transform(x), f_px=500.0)
        sync(self.dev); self._warm = True

    def predict(self, rgb, f_px=None, max_side=None, focal_source=None) -> Result:
        """rgb uint8 (H,W,3). If max_side is set the image is resized and depth is restored to the ORIGINAL
        resolution (bicubic on log-depth is avoided: we resize inverse depth, which is smooth, then invert)."""
        import cv2
        H, W = rgb.shape[:2]; s = 1.0
        inp = rgb
        if max_side and max(H, W) > max_side:
            s = max_side / max(H, W); inp = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        fin = None if f_px is None else f_px * s
        src = focal_source or ("user" if f_px is not None else "fov-estimator")
        with self._lock, torch.inference_mode():
            if self.cancel.is_set(): self.cancel.clear(); raise RuntimeError("cancelled")
            if not self._warm: self.warmup()
            x = self.transform(inp); sync(self.dev); t0 = time.perf_counter()
            out = self.model.infer(x, f_px=fin); sync(self.dev); lat = time.perf_counter() - t0
            depth = out["depth"].float().cpu().numpy(); inv = out["inverse_depth"].float().cpu().numpy()
            f = float(out["focallength_px"])
        if s != 1.0:
            invr = cv2.resize(inv, (W, H), interpolation=cv2.INTER_CUBIC)
            f = f / s
            with np.errstate(divide="ignore"): depth = (f / (W * np.maximum(invr, 0))).astype(np.float32)
            inv = invr
        return Result(depth.astype(np.float32), f, inv.astype(np.float32), rgb, lat, self.name, self.precision, str(self.dev), src, mem_info(self.dev))

    def predict_path(self, path, f_px=None, **kw) -> Result:
        rgb, f_exif = load_rgb(path)
        f = f_px if f_px is not None else f_exif
        return self.predict(rgb, f, focal_source=("user" if f_px is not None else "exif" if f_exif else None), **kw)

    def release(self):
        self.model = None; gc.collect()
        if self.dev.type == "mps": torch.mps.empty_cache()
