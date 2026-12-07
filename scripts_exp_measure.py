"""Measurement validation against dataset ground truth (NOT hand-measured scenes): random valid pixel pairs; GT 3D distance from GT depth + known intrinsics
vs the app's own measure_two_points on Depth Pro 2 B output. Also tests reference-scale calibration (one pair as known reference, evaluate the rest)."""
import json, numpy as np
from depthstudio import datasets as D, measure as Ms, geometry as G, backends as K
be = K.TorchDP2("b", "bf16"); rng = np.random.default_rng(0); out = {}
for name, it, step in (("nyu", D.nyu(), 3), ("kitti", D.kitti(step=23), 1)):
    S = (list(it)[::step] if name == "nyu" else list(it))[:30]
    for mode in ("gt_focal", "est_focal", "gt_focal+1ref_calibration"):
        errs, cam_errs, bins = [], [], {"<2m": [], "2-5m": [], "5-15m": [], ">15m": []}
        for s in S:
            H, W = s["gt"].shape; Kd = dict(G.default_intrinsics(W, H, s["f_gt"]))
            o = be.predict(s["rgb"], s["f_gt"] if mode != "est_focal" else None); depth = o["depth"]; Kp = G.default_intrinsics(W, H, o["focal_px"]) if mode == "est_focal" else Kd
            v = np.argwhere(s["valid"]); 
            if len(v) < 50: continue
            pairs = [(v[i], v[j]) for i, j in rng.integers(0, len(v), (22, 2)) if i != j]; res = []
            for a, b in pairs:
                try:
                    gtp = Ms.measure_two_points(s["gt"], Kd, (a[1], a[0]), (b[1], b[0]), win=0) if False else None
                except Exception: pass
                ga = np.array([(a[1] - Kd["cx"]) * s["gt"][a[0], a[1]] / Kd["fx"], (a[0] - Kd["cy"]) * s["gt"][a[0], a[1]] / Kd["fy"], s["gt"][a[0], a[1]]]); gb = np.array([(b[1] - Kd["cx"]) * s["gt"][b[0], b[1]] / Kd["fx"], (b[0] - Kd["cy"]) * s["gt"][b[0], b[1]] / Kd["fy"], s["gt"][b[0], b[1]]])
                try: m = Ms.measure_two_points(depth, Kp, (a[1], a[0]), (b[1], b[0]), win=0) if "win" in Ms.measure_two_points.__code__.co_varnames else Ms.measure_two_points(depth, Kp, (a[1], a[0]), (b[1], b[0]))
                except ValueError: continue
                res.append((np.linalg.norm(gb - ga), m["point_to_point"]["m"], np.linalg.norm(ga), m["camera_to_point1"]["m"]))
            res = [r for r in res if r[0] > 0.2]
            if len(res) < 6: continue
            scale = 1.0
            if mode.endswith("calibration"): scale = res[0][0] / res[0][1]; res = res[1:]       # first pair = the user's known reference distance
            for g, p, cg, cp in res:
                e = abs(p * scale - g) / g; errs.append(e); cam_errs.append(abs(cp * scale - cg) / cg); bins["<2m" if g < 2 else "2-5m" if g < 5 else "5-15m" if g < 15 else ">15m"].append(e)
        out.setdefault(name, {})[mode] = dict(n_pairs=len(errs), p2p_rel_err_median=float(np.median(errs)), p2p_rel_err_mean=float(np.mean(errs)), p2p_rel_err_p90=float(np.percentile(errs, 90)), cam_dist_rel_err_median=float(np.median(cam_errs)), by_distance={k: dict(n=len(v), median=float(np.median(v)) if v else None) for k, v in bins.items()})
        print(name, mode, json.dumps(out[name][mode]), flush=True)
json.dump(out, open("results/exp_measure.json", "w"), indent=1)
