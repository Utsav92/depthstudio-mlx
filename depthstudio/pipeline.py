"""High-level pipelines producing every Module A/D product from real model output."""
from __future__ import annotations
import json, time, uuid, numpy as np
from pathlib import Path
from . import geometry as G, colormaps as C, export as X
from .engine import DepthEngine, PROFILES

OUT = Path(__file__).resolve().parent.parent / "outputs" / "jobs"
_engines: dict = {}

def get_engine(model, precision):
    """Sequential model loading: keep only one engine resident (24 GB unified memory)."""
    key = (model, precision)
    if key not in _engines:
        for k in list(_engines): _engines.pop(k).release()
        _engines[key] = DepthEngine(model, precision)
    return _engines[key]

def run_image(rgb=None, path=None, model="depthpro2-b", precision="bf16", f_px=None, max_side=None,
              min_depth=0.1, max_depth=80.0, job_id=None, outdir=None, export=True, log=print):
    from depth_pro_2 import load_rgb
    eng = get_engine(model, precision)
    if path is not None:
        rgb, f_exif = load_rgb(path)
        src = "user" if f_px else ("exif" if f_exif else None); f_in = f_px or f_exif
    else:
        f_in, src = f_px, ("user" if f_px else None)
    log(f"model={model} precision={eng.precision} device={eng.dev} image={rgb.shape[1]}x{rgb.shape[0]} f_in={f_in}")
    r = eng.predict(rgb, f_in, max_side=max_side, focal_source=src)
    H, W = r.depth.shape
    K = G.default_intrinsics(W, H, r.focal_px)
    mask = G.valid_mask(r.depth, min_depth, max_depth)
    xyz = G.backproject(r.depth, K, mask); normals = G.surface_normals(xyz)
    stats = G.depth_stats(r.depth, mask)
    log(f"latency={r.latency_s:.3f}s f={r.focal_px:.1f}px ({r.focal_source}) valid={stats['valid_fraction']:.3f} median={stats['median']:.2f}m")
    res = dict(rgb=rgb, depth=r.depth, inverse_depth=r.inverse_depth, mask=mask, K=K, normals=normals,
               result=r, stats=stats, settings=dict(min_depth=min_depth, max_depth=max_depth, max_side=max_side))
    if export:
        job_id = job_id or uuid.uuid4().hex[:10]; d = Path(outdir) if outdir else OUT / job_id; d.mkdir(parents=True, exist_ok=True)
        info = dict(model=r.model, precision=r.precision, device=r.device, focal_source=r.focal_source, latency_s=r.latency_s, mem=r.mem)
        X.save_rgb_png(d / "rgb.png", rgb)
        X.save_npy(d / "depth_m.npy", r.depth); X.save_exr(d / "depth_m.exr", r.depth)
        sc = X.save_png16(d / "depth16.png", r.depth, mask, max_depth)
        for k in ("turbo", "gray", "thermal"): X.save_rgb_png(d / f"depth_{k}.png", C.colorize(r.depth, mask, k))
        X.save_rgb_png(d / "inverse_depth.png", C.colorize(r.depth, mask, "gray", inverse=True))
        X.save_rgb_png(d / "normals.png", G.normals_to_rgb(normals))
        edges = G.depth_discontinuities(r.depth, mask); X.save_rgb_png(d / "discontinuities.png", np.stack([edges * 255] * 3, -1).astype(np.uint8))
        X.save_intrinsics(d / "intrinsics.json", K, dict(info, **sc, units="meters", **stats, settings=res["settings"]))
        p, c = G.point_cloud(r.depth, rgb, K, mask & G.flying_pixel_mask(r.depth, K, normals), stride=2)
        X.save_ply(d / "points.ply", p, c)
        v, col, f = X.grid_mesh(r.depth, rgb, K, mask, stride=3); X.save_obj(d / "mesh_visible_surface.obj", v, col, f); X.save_glb(d / "mesh_visible_surface.glb", v, col, f)
        res["dir"] = d; res["job_id"] = job_id; res["info"] = info
        log(f"exported -> {d}")
    return res

def voxel_downsample(xyz, rgb, voxel):
    q = np.floor(xyz / voxel).astype(np.int64); _, idx = np.unique(q, axis=0, return_index=True)
    return xyz[idx], rgb[idx]

def statistical_outliers(xyz, k=16, std_ratio=2.0):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(xyz).query(xyz, k=k + 1); m = d[:, 1:].mean(1)
    return m < m.mean() + std_ratio * m.std()
