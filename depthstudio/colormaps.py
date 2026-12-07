import numpy as np, cv2
def _norm(x, mask, lo=None, hi=None):
    v = x[mask]
    lo = np.percentile(v, 1) if lo is None and v.size else lo
    hi = np.percentile(v, 99) if hi is None and v.size else hi
    if lo is None or hi is None or hi <= lo: return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)
def colorize(depth, mask, kind="turbo", lo=None, hi=None, inverse=False):
    """Visualisation ONLY: normalised and lossy. Raw float depth is exported separately."""
    d = np.where(mask, depth, 0.0)
    t = _norm(1.0 / np.maximum(d, 1e-6) if inverse else d, mask,
              *( (None, None) if lo is None else ((1/hi, 1/lo) if inverse else (lo, hi)) ))
    if kind == "gray":
        g = (255 * (1 - t) if not inverse else 255 * t).astype(np.uint8); out = np.stack([g]*3, -1)
    else:
        cm = {"turbo": cv2.COLORMAP_TURBO, "thermal": cv2.COLORMAP_INFERNO, "viridis": cv2.COLORMAP_VIRIDIS}[kind]
        out = cv2.cvtColor(cv2.applyColorMap((255 * t).astype(np.uint8), cm), cv2.COLOR_BGR2RGB)
    out[~mask] = 0
    return out
def histogram(depth, mask, bins=64, max_depth=None):
    v = depth[mask]
    counts, edges = np.histogram(v, bins=bins, range=(0, max_depth or (v.max() if v.size else 1)))
    return counts.tolist(), edges.tolist()
