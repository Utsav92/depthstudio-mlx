"""Pinhole geometry, depth validity, normals, discontinuities. Depth is z along the optical axis, meters."""
from __future__ import annotations
import numpy as np

def valid_mask(depth, min_depth=0.1, max_depth=80.0):
    """Finite, positive depth within [min_depth, max_depth]. Sky/inf/NaN are invalid."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)

def intrinsics_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

def default_intrinsics(width, height, f_px):
    """Square pixels, principal point at the image centre (pixel-centre convention: (W-1)/2)."""
    return dict(fx=float(f_px), fy=float(f_px), cx=(width - 1) / 2.0, cy=(height - 1) / 2.0,
                width=int(width), height=int(height))

def f35_to_px(width, height, f35_mm):
    """35mm-equivalent focal length -> pixels, via the image diagonal (43.27 mm full frame)."""
    return float(f35_mm) * float(np.hypot(width, height)) / float(np.hypot(36.0, 24.0))

def fov_deg(f_px, size_px):
    return float(np.degrees(2 * np.arctan(size_px / (2 * f_px))))

def backproject(depth, K, mask=None):
    """X=(u-cx)Z/fx, Y=(v-cy)Z/fy, Z=depth. Returns (H,W,3) float32; invalid -> NaN. K: dict with fx,fy,cx,cy."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth.astype(np.float64)
    xyz = np.stack([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z], -1)
    if mask is not None:
        xyz[~mask] = np.nan
    return xyz.astype(np.float32)

def project(xyz, K):
    """Inverse of backproject for (N,3) points -> (N,2) pixel coords."""
    return np.stack([K["fx"] * xyz[:, 0] / xyz[:, 2] + K["cx"], K["fy"] * xyz[:, 1] / xyz[:, 2] + K["cy"]], -1)

def surface_normals(xyz, step=None):
    """Per-pixel normals from the cross product of central differences of the back-projected grid.
    Oriented toward the camera (n_z < 0 in camera coords where +z is forward). Invalid -> NaN."""
    step = step or max(1, round(max(xyz.shape[:2]) / 400))   # wider baseline at high resolution => less noise
    s = step; dx = np.full_like(xyz, np.nan); dy = np.full_like(xyz, np.nan)
    dx[:, s:-s] = xyz[:, 2 * s:] - xyz[:, :-2 * s]
    dy[s:-s] = xyz[2 * s:] - xyz[:-2 * s]
    n = np.cross(dx, dy)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / norm
    flip = n[..., 2:3] > 0
    n = np.where(flip, -n, n)
    return n.astype(np.float32)

def normals_to_rgb(n):
    rgb = ((np.nan_to_num(n, nan=0.0) * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    rgb[~np.isfinite(n).all(-1)] = 0
    return rgb

def depth_discontinuities(depth, mask=None, rel_thresh=0.1):
    """Boolean edge map where neighbouring *relative* depth jump exceeds rel_thresh."""
    d = np.where(np.isfinite(depth), depth, np.nan)
    gx = np.abs(np.diff(d, axis=1, append=d[:, -1:])); gy = np.abs(np.diff(d, axis=0, append=d[-1:]))
    with np.errstate(invalid="ignore"):
        e = (np.maximum(gx, gy) / np.maximum(d, 1e-6)) > rel_thresh
    e = np.nan_to_num(e, nan=False).astype(bool)
    return e & mask if mask is not None else e

def flying_pixel_mask(depth, K, normals=None, grazing_deg=80.0):
    """True = keep. Drops pixels whose surface normal is nearly perpendicular to the viewing ray
    (typical of interpolated 'flying' points at depth edges)."""
    xyz = backproject(depth, K, np.isfinite(depth))
    n = normals if normals is not None else surface_normals(xyz)
    ray = xyz / np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-9)
    cosang = np.abs((n * ray).sum(-1))
    with np.errstate(invalid="ignore"):
        keep = cosang > np.cos(np.radians(grazing_deg))
    return np.nan_to_num(keep, nan=False).astype(bool)

def depth_stats(depth, mask):
    v = depth[mask]
    if v.size == 0:
        return dict(min=None, max=None, median=None, valid_fraction=0.0)
    return dict(min=float(v.min()), max=float(v.max()), median=float(np.median(v)),
                valid_fraction=float(mask.mean()))

def point_cloud(depth, rgb, K, mask, stride=1):
    """Return (N,3) float32 xyz and (N,3) uint8 colours for valid pixels, optionally subsampled."""
    xyz = backproject(depth, K, mask)
    m = mask.copy()
    if stride > 1:
        s = np.zeros_like(m); s[::stride, ::stride] = True; m &= s
    return xyz[m], rgb[m]
