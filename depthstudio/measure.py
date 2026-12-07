"""Spatial measurement from metric depth + intrinsics. AI estimates, not certified measurements."""
from __future__ import annotations
import numpy as np
DISCLAIMER = "AI estimate from monocular depth; not a certified physical measurement."

def point_xyz(depth, K, u, v, win=2):
    """3D point at pixel (u,v): robust median depth in a (2*win+1)^2 window of finite depth."""
    h, w = depth.shape; u, v = int(round(u)), int(round(v))
    patch = depth[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if patch.size == 0: raise ValueError(f"no valid depth near ({u},{v}) (sky/invalid)")
    z = float(np.median(patch))
    return np.array([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z]), float(patch.std() / z)

def units(m): return dict(m=float(m), cm=float(m * 100), mm=float(m * 1000))

def measure_two_points(depth, K, p1, p2, scale=1.0):
    a, ua = point_xyz(depth, K, *p1); b, ub = point_xyz(depth, K, *p2); a, b = a * scale, b * scale; d = b - a
    return dict(point1=dict(uv=list(p1), xyz_m=a.tolist(), depth=units(a[2])), point2=dict(uv=list(p2), xyz_m=b.tolist(), depth=units(b[2])),
                camera_to_point1=units(np.linalg.norm(a)), camera_to_point2=units(np.linalg.norm(b)),
                point_to_point=units(np.linalg.norm(d)), horizontal=units(abs(d[0])), vertical=units(abs(d[1])), depth_difference=units(abs(d[2])),
                local_depth_spread_rel=[ua, ub], scale_applied=scale, disclaimer=DISCLAIMER)

def calibrate_scale(depth, K, p1, p2, known_m):
    """Scale factor making the estimated p1-p2 distance equal a known reference distance."""
    a, _ = point_xyz(depth, K, *p1); b, _ = point_xyz(depth, K, *p2)
    est = np.linalg.norm(b - a)
    if est <= 0: raise ValueError("reference points coincide")
    return float(known_m / est)

def object_size(depth, K, mask):
    """Width/height of a segmented object: 2nd..98th percentile extents of its 3D points (robust to mask leaks).
    Meaningful only for roughly fronto-parallel objects; otherwise a lower bound of the projected extent."""
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(u) < 20: return None
    z = depth[v, u]; x = (u - K["cx"]) * z / K["fx"]; y = (v - K["cy"]) * z / K["fy"]
    q = lambda a: np.percentile(a, 98) - np.percentile(a, 2)
    return dict(width=units(q(x)), height=units(q(y)), disclaimer=DISCLAIMER)
