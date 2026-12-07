"""Uniform backend adapters: predict(rgb, f_px) -> dict(depth, focal_px, latency_s). All real inference."""
from __future__ import annotations
import time, numpy as np

class TorchDP2:
    def __init__(self, size="b", precision="bf16", device=None):
        from .engine import DepthEngine
        self.e = DepthEngine(f"depthpro2-{size}", precision, device); self.name = f"DepthPro2-{size.upper()} torch-{self.e.dev.type}-{self.e.precision}"
    def predict(self, rgb, f_px=None, max_side=None):
        r = self.e.predict(rgb, f_px, max_side=max_side); return dict(depth=r.depth, focal_px=r.focal_px, latency_s=r.latency_s, inverse_depth=r.inverse_depth)
    def release(self): self.e.release()

class MLXDP2:
    """nativ-community/DepthPro2-B via mlx-vlm (float32 weights; optional cast for compression study)."""
    def __init__(self, repo="nativ-community/DepthPro2-B", dtype=None):
        import mlx.core as mx
        from mlx_vlm import load
        from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor
        self.mx = mx; model, proc = load(repo)
        self.dtype = dtype
        if dtype is not None:
            from mlx.utils import tree_map
            model.update(tree_map(lambda p: p.astype(dtype) if isinstance(p, mx.array) and p.dtype == mx.float32 else p, model.parameters()))
        mx.eval(model.parameters()); self.p = DepthPro2Predictor(model, proc)
        self.name = f"DepthPro2-B mlx-{'fp32' if dtype is None else str(dtype).split('.')[-1]}"
    def predict(self, rgb, f_px=None, max_side=None):
        mx = self.mx
        t0 = time.perf_counter(); out = self.p.infer(rgb, f_px=f_px); mx.eval(out["depth"], out["focallength_px"]) if out["depth"] is not None else mx.eval(out["inverse_depth"]); lat = time.perf_counter() - t0
        return dict(depth=np.array(out["depth"].astype(mx.float32)), focal_px=float(out["focallength_px"]), latency_s=lat, inverse_depth=np.array(out["inverse_depth"].astype(mx.float32)))
    def release(self):
        import gc; self.p = None; gc.collect(); self.mx.clear_cache()

class DAv2Metric:
    """Depth Anything V2 Metric (HF transformers). Predicts metres directly; no focal estimate and no focal input.
    Indoor checkpoint (max 20 m) for indoor data, Outdoor (max 80 m) for outdoor — the authors' intended protocol."""
    def __init__(self, scene="indoor", size="base"):
        import torch
        from transformers import AutoModelForDepthEstimation, AutoImageProcessor
        rid = f"depth-anything/Depth-Anything-V2-Metric-{scene.capitalize()}-{size.capitalize()}-hf"
        self.t = torch; self.dev = torch.device("mps"); self.proc = AutoImageProcessor.from_pretrained(rid)
        self.m = AutoModelForDepthEstimation.from_pretrained(rid).to(self.dev).eval(); self.name = f"DAv2-Metric-{scene}-{size}"
    def predict(self, rgb, f_px=None, max_side=None):
        torch = self.t; H, W = rgb.shape[:2]
        with torch.inference_mode():
            x = self.proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.dev); torch.mps.synchronize(); t0 = time.perf_counter()
            o = self.m(pixel_values=x).predicted_depth; torch.mps.synchronize(); lat = time.perf_counter() - t0
            d = torch.nn.functional.interpolate(o[:, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return dict(depth=d, focal_px=float("nan"), latency_s=lat)
    def release(self):
        import gc; self.m = None; gc.collect(); self.t.mps.empty_cache()

class DepthProV1:
    """Apple Depth Pro (v1) via HF transformers (apple/DepthPro-hf). Same canonical-inverse-depth convention as DP2."""
    def __init__(self):
        import torch
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
        rid = "apple/DepthPro-hf"; self.t = torch; self.dev = torch.device("mps")
        self.proc = DepthProImageProcessorFast.from_pretrained(rid); self.m = DepthProForDepthEstimation.from_pretrained(rid).to(self.dev).eval(); self.name = "DepthPro-v1 torch-mps-fp32"
    def predict(self, rgb, f_px=None, max_side=None):
        torch = self.t; H, W = rgb.shape[:2]
        with torch.inference_mode():
            x = self.proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.dev); torch.mps.synchronize(); t0 = time.perf_counter()
            o = self.m(pixel_values=x); torch.mps.synchronize(); lat = time.perf_counter() - t0
            if f_px is None: fov = o.field_of_view[0].float(); f = 0.5 * W / torch.tan(0.5 * torch.deg2rad(fov)); f = float(f)
            else: f = float(f_px)
            raw = torch.nn.functional.interpolate(o.predicted_depth[:, None].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            d = (f / (W * raw.clamp(min=1e-6))).cpu().numpy()
        return dict(depth=d, focal_px=f, latency_s=lat)
    def release(self):
        import gc; self.m = None; gc.collect(); self.t.mps.empty_cache()

class CoreMLDP2:
    """Apple's official Core ML export (fp16, temporal window 4, per-size functions). Fixed input sizes; stateful."""
    def __init__(self, size="b", fn="res_640x360", units="cpu_gpu"):
        import coremltools as ct
        from huggingface_hub import snapshot_download
        root = snapshot_download("apple/DepthPro2-coreml", allow_patterns=[f"depthpro2-{size}_w4.mlpackage/*", "LICENSE"])
        import shutil, os; dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", f"depthpro2-{size}_w4.mlpackage")
        if not os.path.exists(dst): shutil.copytree(f"{root}/depthpro2-{size}_w4.mlpackage", dst, symlinks=False)   # Core ML's compiler cannot follow HF-cache symlinks
        self.path = dst; self.fn = fn; self.W, self.H = map(int, fn.split("_")[1].split("x"))
        cu = {"cpu_gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu_ne": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL, "cpu": ct.ComputeUnit.CPU_ONLY}[units]
        self.m = ct.models.MLModel(self.path, compute_units=cu, function_name=fn); self.name = f"DepthPro2-{size.upper()} coreml-fp16-{units}"
    def predict(self, rgb, f_px=None, max_side=None):
        import cv2
        H, W = rgb.shape[:2]
        assert (W, H) == (self.W, self.H), f"Core ML function {self.fn} needs {self.W}x{self.H}, got {W}x{H}"
        if f_px is None: raise ValueError("Core ML backend here requires a known focal length (FoV model not wired)")
        x = (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None].astype(np.float16); st = self.m.make_state()  # new state = independent frame
        t0 = time.perf_counter(); o = self.m.predict({"frame": x}, state=st); lat = time.perf_counter() - t0
        inv = np.array(o["inverse_depth"], dtype=np.float32).reshape(H, W)
        return dict(depth=(f_px / (W * np.maximum(inv, 1e-6))).astype(np.float32), focal_px=float(f_px), latency_s=lat, inverse_depth=inv)
    def release(self): self.m = None

class UniDepthV2Backend:
    """UniDepthV2 (CC BY-NC 4.0). Predicts metric depth + intrinsics; known intrinsics can be passed as a camera. MPS with CPU fallback for unsupported ops."""
    def __init__(self, name="unidepth-v2-vitb14", device="mps"):
        import os, sys, torch; os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "vendor" / "UniDepth"))
        from unidepth.models import UniDepthV2
        self.t = torch; self.dev = torch.device(device); self.m = UniDepthV2.from_pretrained(f"lpiccinelli/{name}").to(self.dev).eval(); self.name = f"{name} torch-{device}"
    def predict(self, rgb, f_px=None, max_side=None):
        torch = self.t; H, W = rgb.shape[:2]; x = torch.from_numpy(rgb).permute(2, 0, 1).to(self.dev)
        cam = None if f_px is None else torch.tensor([[f_px, 0, (W - 1) / 2], [0, f_px, (H - 1) / 2], [0, 0, 1]], dtype=torch.float32, device=self.dev)
        with torch.inference_mode():
            if self.dev.type == "mps": torch.mps.synchronize()
            t0 = time.perf_counter(); o = self.m.infer(x, cam); 
            if self.dev.type == "mps": torch.mps.synchronize()
            lat = time.perf_counter() - t0
        K = o["intrinsics"][0].cpu().numpy(); d = o["depth"][0, 0].float().cpu().numpy()
        return dict(depth=d, focal_px=float(K[0, 0]), latency_s=lat)
    def release(self):
        import gc; self.m = None; gc.collect()
        if self.dev.type == "mps": self.t.mps.empty_cache()
