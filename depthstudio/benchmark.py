"""Zero-shot benchmark. Identical masks/ranges/protocol for every model. Primary = metric (no scaling).
Scale-aligned (median) numbers are computed from the SAME predictions and reported in separate columns."""
from __future__ import annotations
import csv, json, time, sys, numpy as np
from pathlib import Path
from . import metrics as M

def evaluate(backend, samples, focal_mode="est", log=print, max_side=None):
    """focal_mode: 'est' = model's own focal estimate (primary, no GT camera info); 'gt' = known focal passed in."""
    rows = []
    for k, s in enumerate(samples):
        f_in = s["f_gt"] if focal_mode == "gt" else None
        try:
            o = backend.predict(s["rgb"], f_in, max_side=max_side) if max_side else backend.predict(s["rgb"], f_in)
        except Exception as e:
            log(f"[{s['name']}] FAILED {e!r}"); rows.append(dict(name=s["name"], failed=True)); continue
        gt, v = s["gt"], s["valid"]
        pred = M.clip_pred(o["depth"], s["min_depth"], s["max_depth"])
        if pred.shape != gt.shape:
            import cv2; pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        m = M.depth_metrics(gt, pred, v)
        sc = M.median_scale(gt, pred, v); ms = M.depth_metrics(gt, np.clip(pred * sc, s["min_depth"], s["max_depth"]), v)
        row = dict(name=s["name"], domain=s["domain"], latency_s=o["latency_s"], focal_pred=o["focal_px"], failed=False, **m,
                   median_scale=sc, **{f"ms_{k_}": ms[k_] for k_ in ("absrel", "rmse", "silog", "d1")},
                   **(M.boundary_f1(gt, pred, v) if v.mean() > 0.3 else {}))   # edge metrics need dense GT
        if s.get("f_gt") and np.isfinite(o["focal_px"]): row.update(M.focal_error(o["focal_px"], s["f_gt"]))
        rows.append(row)
        if k % 10 == 0: log(f"[{k}] {s['name']} absrel={m['absrel']:.3f} d1={m['d1']:.3f} f={o['focal_px']:.0f} t={o['latency_s']:.2f}s")
    return rows

def summarize(rows):
    ok = [r for r in rows if not r.get("failed")]
    keys = [k for k in ok[0] if isinstance(ok[0][k], (int, float)) and k not in ("n",)]
    out = {k: float(np.nanmean([r[k] for r in ok if k in r])) for k in keys}
    out["n_images"] = len(ok); out["n_failed"] = len(rows) - len(ok)
    out["latency_median_s"] = float(np.median([r["latency_s"] for r in ok]))
    return out

def save(rows, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    ks = sorted({k for r in rows for k in r}, key=lambda k: (k != "name", k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ks); w.writeheader(); [w.writerow(r) for r in rows]
