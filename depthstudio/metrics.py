"""Depth metrics. Primary = metric (no scaling). Scale-aligned (median) reported separately."""
from __future__ import annotations
import numpy as np

def eval_mask(gt, pred, min_depth, max_depth):
    """Identical mask for every model: valid GT in range AND finite pred (pred NaN/inf counted as failure
    is handled by caller via clip_pred). Returns mask on GT validity only."""
    return np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)

def clip_pred(pred, min_depth, max_depth):
    """Sky/inf predictions are clipped into the evaluation range (same for all models)."""
    return np.clip(np.nan_to_num(pred, nan=max_depth, posinf=max_depth, neginf=min_depth), min_depth, max_depth)

def depth_metrics(gt, pred, mask):
    g = gt[mask].astype(np.float64); p = pred[mask].astype(np.float64)
    if g.size == 0: return None
    thresh = np.maximum(g / p, p / g)
    d = np.log(p) - np.log(g)
    return dict(
        absrel=float(np.mean(np.abs(g - p) / g)), sqrel=float(np.mean((g - p) ** 2 / g)),
        rmse=float(np.sqrt(np.mean((g - p) ** 2))), rmse_log=float(np.sqrt(np.mean(d ** 2))),
        silog=float(100 * np.sqrt(max(np.mean(d ** 2) - np.mean(d) ** 2, 0))),
        d1=float(np.mean(thresh < 1.25)), d2=float(np.mean(thresh < 1.25 ** 2)), d3=float(np.mean(thresh < 1.25 ** 3)),
        n=int(g.size))

def median_scale(gt, pred, mask):
    return float(np.median(gt[mask]) / np.median(pred[mask]))

def boundary_f1(gt, pred, mask, rel_thresh=0.1, tol=1):
    """Edge-based boundary F1 (Depth Pro style): edges where neighbour depth ratio > 1+rel_thresh.
    Precision/recall with pixel tolerance `tol`. Scale-invariant by construction."""
    import cv2
    def edges(d):
        d = np.where(np.isfinite(d) & (d > 0), d, np.nan)
        out = np.zeros(d.shape, bool)
        for a, b in ((d[:, 1:], d[:, :-1]), (d[1:], d[:-1])):
            with np.errstate(invalid="ignore"):
                r = np.maximum(a / b, b / a) > 1 + rel_thresh
            if a.shape[1] != d.shape[1]: out[:, 1:] |= np.nan_to_num(r, nan=False)
            else: out[1:] |= np.nan_to_num(r, nan=False)
        return out
    eg, ep = edges(np.where(mask, gt, np.nan)), edges(np.where(mask, pred, np.nan))
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    dg, dp = cv2.dilate(eg.astype(np.uint8), k).astype(bool), cv2.dilate(ep.astype(np.uint8), k).astype(bool)
    prec = (ep & dg).sum() / max(ep.sum(), 1); rec = (eg & dp).sum() / max(eg.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(boundary_f1=float(f1), boundary_precision=float(prec), boundary_recall=float(rec), n_gt_edge=int(eg.sum()))

def focal_error(f_pred, f_gt):
    return dict(f_rel_err=float(abs(f_pred - f_gt) / f_gt), f_pred=float(f_pred), f_gt=float(f_gt))

def chamfer(a, b, max_pts=20000, seed=0):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), min(len(a), max_pts), replace=False)]; b = b[rng.choice(len(b), min(len(b), max_pts), replace=False)]
    da, _ = cKDTree(b).query(a); db, _ = cKDTree(a).query(b)
    return float(da.mean() + db.mean())

def temporal_consistency(depths, flows=None):
    """Mean abs log-depth change between consecutive frames, after warping by optical flow if given
    (lower = steadier). depths: list of (H,W) float with NaN for invalid."""
    import cv2
    vals = []
    for t in range(1, len(depths)):
        a, b = np.log(np.maximum(depths[t - 1], 1e-3)), np.log(np.maximum(depths[t], 1e-3))
        if flows is not None:
            f = flows[t - 1]; h, w = a.shape
            gx, gy = np.meshgrid(np.arange(w), np.arange(h))
            a = cv2.remap(a.astype(np.float32), (gx + f[..., 0]).astype(np.float32), (gy + f[..., 1]).astype(np.float32), cv2.INTER_LINEAR)
        m = np.isfinite(a) & np.isfinite(b)
        if m.any(): vals.append(float(np.mean(np.abs(a - b)[m])))
    return float(np.mean(vals)) if vals else None
