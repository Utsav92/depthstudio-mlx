"""Long demo: real per-frame Depth Pro 2 (native temporal) on a moving-car clip, with every visualisation effect applied live to the playing video
while the compare slider sweeps 0->100->0 at several clip distances. Effects are computed per frame from the float depth array."""
import sys, numpy as np, cv2, av, torch
from fractions import Fraction
from depthstudio import video as V, backends as K, geometry as G, colormaps as C
src, out = sys.argv[1], sys.argv[2]
frames, ts, info = V.read_video(src, max_side=640); H, W = frames[0].shape[:2]; n = len(frames); fps = info["fps"]; print(n, "frames", (H, W), fps, flush=True)
e = K.TorchDP2("b", "bf16").e
g = [cv2.cvtColor(cv2.resize(f, (96, 64)), cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]; diff = np.array([np.abs(g[i] - g[i - 1]).mean() for i in range(1, n)]); thr = max(25.0, 6 * np.median(diff) + 10)
cuts = [i + 1 for i, d in enumerate(diff) if d > thr]; bounds = [0] + cuts + [n]; print("shot cuts at", cuts, flush=True); depths = []; focals = []
for a_, b_ in zip(bounds[:-1], bounds[1:]):
    fr = frames[a_:b_]
    with torch.inference_mode(): f0 = float(np.median([float(e.model.fov.focal_length_px(e.transform(f)[None])) for f in fr[:16]]))
    depths += V.run_temporal(e.model, e.transform, fr, "buffered") if len(fr) >= 24 else V.run_independent(e.model, e.transform, fr, f_px=f0); focals += [f0] * len(fr)
print("depth done", flush=True)
# schedule: (mode, clip_far_m or None, number of 0->100->0 round trips); each round trip takes 3 s
CL = [10, 15, 20, 30, 50]; sched = [("thermal", c, 2) for c in CL] + [("gray", c, 1) for c in CL] + [("inverse", c, 1) for c in CL] + [("normals", None, 2), ("edges", None, 2), ("rgb", None, 2)]
RT = 3.0; frames_per_rt = int(round(RT * fps)); segs = []
for m, c, k in sched: segs += [(m, c)] * (k * frames_per_rt)
segs = (segs + [segs[-1]] * n)[:n]; seg_pos = []; i = 0
while i < n:
    j = i
    while j < n and segs[j] == segs[i]: j += 1
    seg_pos += [(t - i) / max(1, (j - i)) for t in range(i, j)]; i = j
NAMES = dict(thermal="THERMAL", gray="GRAYSCALE", inverse="INVERSE DEPTH", normals="SURFACE NORMALS", edges="DEPTH DISCONTINUITIES", rgb="ORIGINAL RGB")
def effect(rgb, d, mode, far, kk):
    if mode == "rgb": return rgb
    m = G.valid_mask(d, 0.1, far if far else 80.0)
    if mode in ("thermal", "gray", "inverse"):
        return C.colorize(d, m, "thermal" if mode == "thermal" else "gray", 0.1, far, inverse=(mode == "inverse"))
    mv = G.valid_mask(d, 0.1, 80.0)
    if mode == "normals":
        nn = G.surface_normals(G.backproject(d, G.default_intrinsics(W, H, focals[kk]), mv)); img = np.where(np.isfinite(nn), (nn * 0.5 + 0.5) * 255, 0).astype(np.uint8); return img
    ed = G.depth_discontinuities(d, mv, 0.1); base = (rgb * 0.35).astype(np.uint8); base[cv2.dilate(ed.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 40, 40); return base
c = av.open(out, "w"); s = c.add_stream("h264", rate=Fraction(fps).limit_denominator(1000)); s.width, s.height = W, H; s.pix_fmt = "yuv420p"; s.options = {"crf": "20"}
font = cv2.FONT_HERSHEY_SIMPLEX; ease = lambda t: t * t * (3 - 2 * t)
for k in range(n):
    mode, far = segs[k]; p = seg_pos[k]; rt = p * ({"thermal": 2, "gray": 1, "inverse": 1}.get(mode, 2)); ph = rt % 1.0
    tri = 2 * ph if ph < 0.5 else 2 * (1 - ph); sp = ease(min(1, tri)); x = int(sp * W)   # 0->100 then 100->0
    E = effect(frames[k], depths[k], mode, far, k); img = frames[k].copy(); img[:, x:] = E[:, x:]
    if 0 < x < W: img[:, max(0, x - 1):x + 1] = 255
    txt = f"{NAMES[mode]}  |  split {int(round(sp * 100)):3d}%"
    (tw, th), _ = cv2.getTextSize(txt, font, 0.55, 1); cv2.rectangle(img, (8, 8), (20 + tw, 16 + th + 8), (0, 0, 0), -1); cv2.putText(img, txt, (14, 14 + th), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    d = depths[k]; mv = G.valid_mask(d, 0.1, 200.0); vals = d[mv]; cy, cx = H // 2, W // 2; cen = d[cy - 4:cy + 5, cx - 4:cx + 5]; cen = float(np.median(cen[np.isfinite(cen)])) if np.isfinite(cen).any() else float("nan")
    lines = [f"nearest  {np.percentile(vals, 1):5.1f} m", f"median   {np.median(vals):5.1f} m", f"farthest {np.percentile(vals, 99):5.1f} m", f"centre   {cen:5.1f} m", f"focal    {focals[k]:5.0f} px"]
    bx, by = W - 190, 8; cv2.rectangle(img, (bx, by), (W - 8, by + 14 + 17 * len(lines)), (0, 0, 0), -1)
    for li, ln in enumerate(lines): cv2.putText(img, ln, (bx + 8, by + 17 + 17 * li), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, (cx - 8, cy), (cx + 8, cy), (255, 255, 255), 1); cv2.line(img, (cx, cy - 8), (cx, cy + 8), (255, 255, 255), 1)   # centre-distance probe
    if mode in ("thermal", "gray", "inverse"):
        bar = C.colorize(np.tile(np.linspace(0.1, 1, 160)[:, None], (1, 12)).astype(np.float32), np.ones((160, 12), bool), "thermal" if mode == "thermal" else "gray", 0.1, 1.0, inverse=(mode == "inverse"))
        img[H // 2 - 80:H // 2 + 80, 10:22] = bar; cv2.putText(img, "NEAR", (28, H // 2 - 68), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA); cv2.putText(img, "FAR", (28, H // 2 + 78), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, H - 4), (int(W * (k + 1) / n), H), (255, 255, 255), -1)
    cv2.putText(img, "left: RGB | right: depth effect (Depth Pro 2 metric depth, per frame)", (10, H - 10), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    vf = av.VideoFrame.from_ndarray(img, format="rgb24"); vf.pts = int(round(ts[k] * 90000)); vf.time_base = Fraction(1, 90000)
    for q in s.encode(vf): c.mux(q)
    if k % 300 == 0: print("render", k, mode, far, flush=True)
for q in s.encode(): c.mux(q)
c.close(); print("wrote", out)
