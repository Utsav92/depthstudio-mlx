"""Module B: frame extraction, independent vs temporal inference, optical-flow temporal evaluation, flicker reduction, export."""
from __future__ import annotations
import av, numpy as np, cv2, time, torch
from fractions import Fraction
from . import metrics as M, colormaps as C, geometry as G

def read_video(path, max_frames=None, max_side=None, stride=1):
    """Decode with PyAV honouring rotation (upright) and keeping exact per-frame timestamps (seconds)."""
    from depth_pro_2 import upright
    c = av.open(str(path)); st = c.streams.video[0]; frames, ts = [], []
    for i, fr in enumerate(c.decode(video=0)):
        if i % stride: continue
        a = upright(fr); H, W = a.shape[:2]
        if max_side and max(H, W) > max_side:
            s = max_side / max(H, W); a = cv2.resize(a, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        frames.append(a); ts.append(float(fr.pts * st.time_base) if fr.pts is not None else i / float(st.average_rate))
        if max_frames and len(frames) >= max_frames: break
    return frames, ts, dict(fps=float(st.average_rate), time_base=str(st.time_base), src_size=(st.codec_context.width, st.codec_context.height))

def flow(a, b):
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(ga, gb, None)

def flows_between(frames):
    """Backward flow t -> t-1 for every consecutive pair: sample prev-frame at (x + flow)."""
    return [flow(frames[t], frames[t - 1]) for t in range(1, len(frames))]

def temporal_eval(depths, frames, flows=None):
    """Flow-warped log-depth change between frames (lower=steadier) plus raw (unwarped) change."""
    flows = flows if flows is not None else flows_between(frames)
    ds = [np.where(np.isfinite(d) & (d < 200), d, np.nan) for d in depths]
    # flows[t-1] maps frame t pixels to frame t-1 (backward flow), which is what remap expects
    w = M.temporal_consistency(ds, [f for f in flows]); r = M.temporal_consistency(ds)
    return dict(flow_warped_log_change=w, raw_log_change=r)

def run_independent(model, transform, frames, f_px=None):
    out = []
    with torch.inference_mode():
        for fr in frames:
            o = model.infer(transform(fr), f_px=f_px); out.append(o["depth"].float().cpu().numpy())
    return out

def run_temporal(model, transform, frames, mode="buffered", window=16, overlap=4):
    with torch.inference_mode():
        return [p["depth"].float().cpu().numpy() for p in model.infer_video((transform(f) for f in frames), window=window, overlap=overlap, mode=mode)]

def flicker_reduce(depths, flows, alpha=0.6):
    """Optional post-filter: flow-warped exponential smoothing of log-depth. Applied to independent-frame output
    only as a baseline against native temporal inference."""
    out = [depths[0]]; h, w = depths[0].shape; gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    prev = np.log(np.clip(depths[0], 1e-3, 1e4)).astype(np.float32)
    for t in range(1, len(depths)):
        cur = np.log(np.clip(depths[t], 1e-3, 1e4)).astype(np.float32); f = flows[t - 1]
        wp = cv2.remap(prev, (gx + f[..., 0]).astype(np.float32), (gy + f[..., 1]).astype(np.float32), cv2.INTER_LINEAR)
        occl = np.abs(wp - cur) > 0.25
        sm = np.where(occl, cur, alpha * wp + (1 - alpha) * cur); prev = sm; out.append(np.exp(sm).astype(np.float32))
    return out

def write_side_by_side(path, frames, depths, timestamps, max_depth=80.0, fps=None):
    """MP4 with RGB | depth, PTS copied from the source so frame timing is preserved."""
    H, W = frames[0].shape[:2]; c = av.open(str(path), "w")
    rate = Fraction(fps).limit_denominator(1000) if fps else Fraction(30)
    s = c.add_stream("h264", rate=rate); s.width, s.height = 2 * W, H; s.pix_fmt = "yuv420p"; s.time_base = Fraction(1, 90000)
    allv = np.concatenate([d[np.isfinite(d) & (d < max_depth)].ravel() for d in depths[:: max(1, len(depths) // 8)]])
    lo, hi = np.percentile(allv, 1), np.percentile(allv, 99)   # one shared colour range => no per-frame flicker from normalisation
    for fr, d, t in zip(frames, depths, timestamps):
        m = G.valid_mask(d, 0.1, max_depth); vis = C.colorize(d, m, "turbo", lo, hi)
        vf = av.VideoFrame.from_ndarray(np.hstack([fr, vis]), format="rgb24"); vf.pts = int(round(t * 90000)); vf.time_base = Fraction(1, 90000)
        for p in s.encode(vf): c.mux(p)
    for p in s.encode(): c.mux(p)
    c.close()
