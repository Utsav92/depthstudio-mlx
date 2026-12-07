"""Exp4: focal-length sensitivity. (a) Estimated vs GT focal error per dataset (from the benchmark CSVs). (b) Injected miscalibration sweep:
metric depth is exactly proportional to f (depth = f/(W*inv_depth)), verified here by one direct re-run, then swept analytically on real predictions."""
import json, glob, numpy as np, csv
from depthstudio import datasets as D, metrics as M, backends as K
be = K.TorchDP2("b", "bf16"); out = {}
for name, it in (("nyu", D.nyu()), ("kitti", D.kitti(step=23))):
    S = (list(it)[::3] if name == "nyu" else list(it))[:30]; preds = [be.predict(s["rgb"], s["f_gt"])["depth"] for s in S]
    # linearity check on one image: re-run with f*1.2 and compare to depth*1.2
    d12 = be.predict(S[0]["rgb"], S[0]["f_gt"] * 1.2)["depth"]; fin = np.isfinite(preds[0]) & (preds[0] < 80); lin = float(np.max(np.abs(d12[fin] / preds[0][fin] - 1.2)))
    sweep = {}
    for e in (-0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3):
        rows = [M.depth_metrics(s["gt"], M.clip_pred(p * (1 + e), s["min_depth"], s["max_depth"]), s["valid"]) for s, p in zip(S, preds)]
        sweep[f"{e:+.2f}"] = {k: float(np.mean([r[k] for r in rows])) for k in ("absrel", "rmse", "d1")}
    out[name] = dict(sweep=sweep, linearity_max_deviation=lin)
    rows = list(csv.DictReader(open(f"results/{name}_dp2-b_est.csv"))); fe = np.array([(float(r["focal_pred"]) / float(r["f_gt"]) - 1) for r in rows if r.get("f_gt")]); ar = np.array([float(r["absrel"]) for r in rows if r.get("f_gt")])
    out[name]["est_focal"] = dict(mean_signed_rel_err=float(fe.mean()), mean_abs_rel_err=float(np.abs(fe).mean()), std=float(fe.std()), corr_abs_focal_err_vs_absrel=float(np.corrcoef(np.abs(fe), ar)[0, 1]), n=len(fe))
    print(name, json.dumps(out[name], indent=1), flush=True)
json.dump(out, open("results/exp4_focal.json", "w"), indent=1)
