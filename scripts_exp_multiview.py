import json, numpy as np, cv2, torch
from depthstudio import video as V, multiview as MV, geometry as G, backends as K
frames, ts, info = V.read_video("vendor/ml-depth-pro-2/assets/example.mp4", max_side=640)
be = K.TorchDP2("b", "bf16"); e = be.e
with torch.inference_mode(): preds = list(e.model.infer_video((e.transform(f) for f in frames), mode="buffered"))
depths = [p["depth"].float().cpu().numpy() for p in preds]; f = float(preds[0]["focallength_px"]); H, W = depths[0].shape; Kd = G.default_intrinsics(W, H, f)
kf = MV.select_keyframes(frames); print("frames", len(frames), "keyframes", kf, "f", f, flush=True)
poses, diag, mesh, pcd = MV.reconstruct(frames, depths, Kd, kf, use_icp=True)
MV.export_all("outputs/multiview_example", poses, kf, mesh, pcd)
tr = np.array([p[:3, 3] for p in poses]); path = float(np.sum(np.linalg.norm(np.diff(tr, axis=0), axis=1)))
summ = dict(n_frames=len(frames), keyframes=kf, focal_px=f, path_length_m=path, mesh_vertices=len(mesh.vertices), mesh_triangles=len(mesh.triangles), fused_points=len(pcd.points),
            vo_success=float(np.mean([d["vo"] for d in diag])), median_inlier_ratio=float(np.median([d.get("inlier_ratio", 0) for d in diag if d["vo"]])),
            chosen=[d["chosen"] for d in diag], median_residual_by_method={k: float(np.median([d["residuals"][k] for d in diag if k in d["residuals"]])) for k in ("identity", "pnp", "icp")},
            scale_ratio_median_of_medians=float(np.median([d["scale"]["median_ratio"] for d in diag if d.get("scale")])), per_pair=diag)
json.dump(summ, open("results/exp_multiview.json", "w"), indent=1); print({k: v for k, v in summ.items() if k != "per_pair"})
