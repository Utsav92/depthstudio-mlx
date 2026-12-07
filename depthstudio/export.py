"""Exports with units/scale/intrinsics/model metadata. Float depth is the source of truth."""
from __future__ import annotations
import json, numpy as np, cv2
from pathlib import Path

def meta(model, K, depth_scale_info=None, settings=None):
    return dict(units="meters", depth_convention="z along optical axis", model=model, intrinsics=K,
                settings=settings or {}, **(depth_scale_info or {}))

def save_npy(p, depth): np.save(p, depth.astype(np.float32))

def save_exr(p, depth):
    # OpenCV's EXR writer is disabled by default; flag must be set before import in some builds.
    import OpenEXR
    d = np.ascontiguousarray(depth.astype(np.float32))
    h, w = d.shape
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
                      {"Z": d}) as f:
        f.write(str(p))

def read_exr(p):
    import OpenEXR
    with OpenEXR.File(str(p)) as f:
        return np.array(f.channels()["Z"].pixels)

def save_png16(p, depth, mask, max_depth=80.0):
    """uint16 millimetre-free scale: value = depth_m * 65535/max_depth; 0 = invalid. Returns scale dict."""
    scale = 65535.0 / max_depth
    q = np.where(mask, np.clip(np.round(depth * scale), 1, 65535), 0).astype(np.uint16)
    cv2.imwrite(str(p), q)
    return dict(png16_meters_per_unit=1.0 / scale, png16_invalid_value=0, png16_max_depth_m=max_depth)

def load_png16(p, meters_per_unit):
    q = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32)
    out = q * meters_per_unit; out[q == 0] = np.nan
    return out

def save_rgb_png(p, rgb): cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

def save_ply(p, xyz, rgb, normals=None):
    n = len(xyz)
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
           "property float x", "property float y", "property float z"]
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        hdr += ["property float nx", "property float ny", "property float nz"]; dt += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    hdr += ["property uchar red", "property uchar green", "property uchar blue", "end_header"]
    dt += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    a = np.empty(n, dtype=dt); a["x"], a["y"], a["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if normals is not None: a["nx"], a["ny"], a["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    a["r"], a["g"], a["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(p, "wb") as f:
        f.write(("\n".join(hdr) + "\n").encode()); f.write(a.tobytes())

def read_ply(p):
    import open3d as o3d
    pc = o3d.io.read_point_cloud(str(p)); return np.asarray(pc.points), (np.asarray(pc.colors) * 255).round().astype(np.uint8)

def grid_mesh(depth, rgb, K, mask, max_edge_ratio=0.05, stride=2):
    """Visible-surface mesh: connect neighbouring valid pixels, dropping triangles that span depth
    discontinuities (relative edge-length > max_edge_ratio * depth). Geometry exists ONLY for visible
    surfaces; nothing is hallucinated behind occluders. Returns verts (N,3), colours (N,3) uint8, faces (M,3)."""
    from .geometry import backproject
    d = depth[::stride, ::stride]; m = mask[::stride, ::stride]; c = rgb[::stride, ::stride]
    Ks = dict(fx=K["fx"] / stride, fy=K["fy"] / stride, cx=K["cx"] / stride, cy=K["cy"] / stride)
    xyz = backproject(d, Ks, m); h, w = d.shape
    idx = np.arange(h * w).reshape(h, w)
    a, b, c_, e = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    P = xyz.reshape(-1, 3)
    def ok(i, j, k):
        pi, pj, pk = P[i.ravel()], P[j.ravel()], P[k.ravel()]
        zmean = (pi[:, 2] + pj[:, 2] + pk[:, 2]) / 3
        el = np.maximum.reduce([np.linalg.norm(pi - pj, axis=1), np.linalg.norm(pj - pk, axis=1), np.linalg.norm(pk - pi, axis=1)])
        with np.errstate(invalid="ignore"):
            return np.isfinite(el) & (el < max_edge_ratio * stride * zmean * 4)
    f1 = np.stack([a.ravel(), c_.ravel(), b.ravel()], 1); f2 = np.stack([b.ravel(), c_.ravel(), e.ravel()], 1)
    f1 = f1[ok(a, c_, b)]; f2 = f2[ok(b, c_, e)]
    faces = np.concatenate([f1, f2]); used = np.unique(faces)
    remap = -np.ones(h * w, dtype=np.int64); remap[used] = np.arange(len(used))
    return P[used], c.reshape(-1, 3)[used], remap[faces]

def save_obj(p, v, col, f):
    with open(p, "w") as fh:
        for (x, y, z), (r, g, b) in zip(v, col): fh.write(f"v {x:.5f} {y:.5f} {z:.5f} {r/255:.4f} {g/255:.4f} {b/255:.4f}\n")
        for a, b, c in f + 1: fh.write(f"f {a} {b} {c}\n")

def save_glb(p, v, col, f):
    import trimesh
    # camera space is +y down/+z forward; glTF is +y up/-z forward -> rotate 180deg about x
    R = np.diag([1, -1, -1]).astype(np.float64)
    m = trimesh.Trimesh(vertices=v.astype(np.float64) @ R.T, faces=f, vertex_colors=np.c_[col, np.full(len(col), 255)], process=False)
    m.export(str(p))

def save_intrinsics(p, K, extra=None):
    json.dump({**K, **(extra or {})}, open(p, "w"), indent=2)
