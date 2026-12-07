"""Module G (EXPERIMENTAL): multi-frame metric reconstruction from a monocular video.
Keyframes -> feature-matching visual odometry (PnP-RANSAC on metric depth) -> point-to-plane ICP refinement -> TSDF fusion.
No ground-truth trajectory is available locally, so accuracy is NOT validated; only internal consistency diagnostics are reported."""
from __future__ import annotations
import numpy as np, cv2, open3d as o3d
from . import geometry as G

def select_keyframes(frames, min_disp_px=0.04, max_gap=15):
    """Pick a new keyframe when the median ORB-match displacement since the last keyframe exceeds min_disp (fraction of width) or max_gap frames passed."""
    orb = cv2.ORB_create(1500); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True); gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]; keys = [0]; ka = orb.detectAndCompute(gray[0], None)
    for i in range(1, len(frames)):
        kb = orb.detectAndCompute(gray[i], None)
        if ka[1] is None or kb[1] is None: continue
        m = bf.match(ka[1], kb[1])
        disp = np.median([np.hypot(*(np.array(ka[0][a.queryIdx].pt) - np.array(kb[0][a.trainIdx].pt))) for a in m]) / frames[0].shape[1] if len(m) > 20 else 1.0
        if disp > min_disp_px or i - keys[-1] >= max_gap: keys.append(i); ka = kb
    return keys

def match_pose(rgb_a, depth_a, rgb_b, K, max_depth=40.0):
    """Relative pose T_ba (camera A coords -> camera B coords) from SIFT matches: 3D points from A's metric depth, 2D in B, PnP-RANSAC."""
    sift = cv2.SIFT_create(3000); ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (rgb_a, rgb_b)); ka, da = sift.detectAndCompute(ga, None); kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None: return None
    m = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.75 * b.distance]
    if len(m) < 12: return None
    pa = np.array([ka[a.queryIdx].pt for a in m]); pb = np.array([kb[a.trainIdx].pt for a in m]); z = depth_a[pa[:, 1].astype(int).clip(0, depth_a.shape[0] - 1), pa[:, 0].astype(int).clip(0, depth_a.shape[1] - 1)]
    ok = np.isfinite(z) & (z > 0.2) & (z < max_depth); pa, pb, z = pa[ok], pb[ok], z[ok]
    if len(z) < 12: return None
    X = np.stack([(pa[:, 0] - K["cx"]) * z / K["fx"], (pa[:, 1] - K["cy"]) * z / K["fy"], z], 1)
    Km = G.intrinsics_matrix(K["fx"], K["fy"], K["cx"], K["cy"]); good, rvec, tvec, inl = cv2.solvePnPRansac(X, pb, Km, None, reprojectionError=3.0, iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not good or inl is None or len(inl) < 10: return None
    rvec, tvec = cv2.solvePnPRefineLM(X[inl[:, 0]], pb[inl[:, 0]], Km, None, rvec, tvec); T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec[:, 0]
    return T, dict(n_matches=len(m), n_inliers=int(len(inl)), inlier_ratio=float(len(inl) / len(z)))

def _pcd(depth, rgb, K, max_depth, stride=4, voxel=0.05):
    mask = G.valid_mask(depth, 0.2, max_depth); p, c = G.point_cloud(depth, rgb, K, mask, stride); pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(p.astype(np.float64)); pc.colors = o3d.utility.Vector3dVector(c / 255.0)
    pc = pc.voxel_down_sample(voxel); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30)); return pc

def icp_refine(depth_a, rgb_a, depth_b, rgb_b, K, T_init, max_depth=25.0, voxel=0.08):
    """Point-to-plane ICP in a geometry-consistent sense: transform A's cloud by T_init, align to B."""
    a = _pcd(depth_a, rgb_a, K, max_depth, voxel=voxel); b = _pcd(depth_b, rgb_b, K, max_depth, voxel=voxel)
    r = o3d.pipelines.registration.registration_icp(a, b, voxel * 3, T_init, o3d.pipelines.registration.TransformationEstimationPointToPlane(), o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
    return r.transformation, dict(fitness=float(r.fitness), rmse=float(r.inlier_rmse))

def scale_consistency(depth_a, depth_b, K, T_ba, max_depth=25.0):
    """Metric-scale consistency: warp A's depth into B with T_ba, compare with B's own depth at those pixels. Ratio median ~1 => consistent scale."""
    mask = G.valid_mask(depth_a, 0.2, max_depth); xyz = G.backproject(depth_a, K, mask)[mask]; xb = (T_ba[:3, :3] @ xyz.T).T + T_ba[:3, 3]; uv = G.project(xb[xb[:, 2] > 0.1], K); xb = xb[xb[:, 2] > 0.1]
    h, w = depth_b.shape; ok = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1); uv, xb = uv[ok], xb[ok]
    if len(uv) < 100: return None
    zb = depth_b[uv[:, 1].round().astype(int), uv[:, 0].round().astype(int)]; v = np.isfinite(zb) & (zb < max_depth) & (zb > 0)
    r = zb[v] / xb[v, 2]; return dict(median_ratio=float(np.median(r)), iqr=float(np.percentile(r, 75) - np.percentile(r, 25)), n=int(v.sum()))

def depth_residual(depth_a, depth_b, K, T_ba, max_depth=25.0):
    """Self-consistency (no GT): median |log(z_B / z_proj)| of A's depth warped into B. Lower = pose explains the two depth maps better."""
    s = scale_consistency(depth_a, depth_b, K, T_ba, max_depth)
    if s is None: return float("inf")
    mask = G.valid_mask(depth_a, 0.2, max_depth); xyz = G.backproject(depth_a, K, mask)[mask]; xb = (T_ba[:3, :3] @ xyz.T).T + T_ba[:3, 3]; xb = xb[xb[:, 2] > 0.1]; uv = G.project(xb, K)
    h, w = depth_b.shape; ok = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1); uv, xb = uv[ok], xb[ok]
    zb = depth_b[uv[:, 1].round().astype(int), uv[:, 0].round().astype(int)]; v = np.isfinite(zb) & (zb < max_depth) & (zb > 0)
    return float(np.median(np.abs(np.log(zb[v] / xb[v, 2])))) if v.sum() > 100 else float("inf")

def reconstruct(frames, depths, K, keyframes, use_icp=True, voxel=0.05, max_depth=25.0, log=print):
    """Chain relative poses over keyframes (pose per pair = best of identity / PnP / ICP by depth self-consistency); fuse with a TSDF VoxelBlockGrid."""
    poses = [np.eye(4)]; diag = []
    for a, b in zip(keyframes[:-1], keyframes[1:]):
        cands = {"identity": np.eye(4)}; d = dict(vo=False); r = match_pose(frames[a], depths[a], frames[b], K)
        if r is not None:
            T, d = r; d["vo"] = True; cands["pnp"] = T; d["t_norm_pnp"] = float(np.linalg.norm(T[:3, 3]))
            if use_icp:
                T2, ic = icp_refine(depths[a], frames[a], depths[b], frames[b], K, T, min(max_depth, 12.0)); d.update(icp=ic, t_norm_icp=float(np.linalg.norm(T2[:3, 3])), icp_delta_t=float(np.linalg.norm(T2[:3, 3] - T[:3, 3]))); cands["icp"] = T2
        res = {k: depth_residual(depths[a], depths[b], K, T_, max_depth) for k, T_ in cands.items()}; best = min(res, key=res.get); T = cands[best]
        d.update(residuals=res, chosen=best, scale=scale_consistency(depths[a], depths[b], K, T, max_depth)); diag.append(d); poses.append(poses[-1] @ np.linalg.inv(T))   # world<-B = world<-A @ A<-B
        log(f"kf {a}->{b}: chosen={best} residuals={ {k: round(v, 4) for k, v in res.items()} } |t|={np.linalg.norm(T[:3, 3]):.3f} m")
    import open3d.core as o3c
    H, W = depths[0].shape; Km = o3c.Tensor(G.intrinsics_matrix(K["fx"], K["fy"], K["cx"], K["cy"])); vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32), ((1), (1), (3)), voxel, 16, 300000, o3c.Device("CPU:0"))
    for k, P in zip(keyframes, poses):
        dep = o3d.t.geometry.Image(o3c.Tensor(np.where(G.valid_mask(depths[k], 0.2, max_depth), depths[k], 0).astype(np.float32))); col = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(frames[k]).astype(np.float32)))
        ext = o3c.Tensor(np.linalg.inv(P), o3c.float64); blk = vbg.compute_unique_block_coordinates(dep, Km, ext, 1.0, max_depth); vbg.integrate(blk, dep, col, Km, ext, 1.0, max_depth)
    mesh = vbg.extract_triangle_mesh(weight_threshold=0.5).to_legacy(); pcd = vbg.extract_point_cloud(weight_threshold=0.5).to_legacy()
    for g in (mesh, pcd):
        if g.has_vertex_colors() if hasattr(g, "has_vertex_colors") else g.has_colors():
            c = np.asarray(g.vertex_colors if hasattr(g, "vertex_colors") else g.colors); (setattr(g, "vertex_colors", o3d.utility.Vector3dVector(c / 255.0)) if hasattr(g, "vertex_colors") else setattr(g, "colors", o3d.utility.Vector3dVector(c / 255.0)))
    return poses, diag, mesh, pcd

def export_all(outdir, poses, keyframes, mesh, pcd):
    import json, trimesh; from pathlib import Path
    d = Path(outdir); d.mkdir(parents=True, exist_ok=True); mesh.compute_vertex_normals()
    o3d.io.write_point_cloud(str(d / "fused_points.ply"), pcd); o3d.io.write_triangle_mesh(str(d / "tsdf_mesh.ply"), mesh); o3d.io.write_triangle_mesh(str(d / "tsdf_mesh.obj"), mesh)
    R = np.diag([1, -1, -1, 1.0]); m = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), vertex_colors=(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8), process=False); m.apply_transform(R); m.export(str(d / "tsdf_mesh.glb"))
    json.dump(dict(units="meters", frame="world = first keyframe camera (x right, y down, z forward)", keyframes=keyframes, poses_world_from_camera=[p.tolist() for p in poses]), open(d / "trajectory.json", "w"), indent=1)
