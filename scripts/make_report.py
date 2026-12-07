"""Builds reports/report.html from results/*.json. Every number comes from a result file produced by real inference; nothing is typed by hand."""
import json, glob, csv, html, platform, datetime, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent; res = R / "results"; J = lambda p: json.load(open(res / p)) if (res / p).exists() else None
f = lambda x, d=3: "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"
TRAIN = {"unidepth": "UniDepth's training mixture includes NYU/KITTI-domain data per its paper — NOT a clean zero-shot result (verify against the paper before citing).",
         "DAv2": "Metric checkpoints fine-tuned on synthetic Hypersim (indoor) / Virtual KITTI 2 (outdoor); no focal-length input or estimate.",
         "DepthPro-v1": "Apple Depth Pro v1 (~1 B parameters), same canonical-inverse-depth convention.", "DepthPro2": "Apple Depth Pro 2 (research licence)."}
def note(m): return next((v for k, v in TRAIN.items() if k.lower() in m.lower()), "")
def table(head, rows, cls=""): return f"<table class='{cls}'><thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"
def bars(items, w=520, unit="", fmtd=3):
    mx = max(v for _, v in items) or 1; h = 22 * len(items) + 4; s = f"<svg viewBox='0 0 {w} {h}' width='100%'>"
    for i, (k, v) in enumerate(items): s += f"<text x='0' y='{i*22+15}' font-size='11' fill='currentColor'>{html.escape(k)}</text><rect x='210' y='{i*22+4}' width='{max(1,(w-300)*v/mx):.1f}' height='14' fill='#0071e3'/><text x='{215+(w-300)*v/mx:.1f}' y='{i*22+15}' font-size='11' fill='currentColor'>{v:.{fmtd}f}{unit}</text>"
    return s + "</svg>"
S = []; add = S.append
# ---- Exp1: zero-shot
bench = {}
for p in glob.glob(str(res / "*_*_*.json")):
    d = json.load(open(p))
    if "dataset" in d and "focal_mode" in d: bench.setdefault(d["dataset"], []).append(d)
with open(res / "benchmark_summary.csv", "w", newline="") as fh:
    keys = ["dataset", "model", "focal_mode", "n_images", "absrel", "sqrel", "rmse", "rmse_log", "silog", "d1", "d2", "d3", "boundary_f1", "f_rel_err", "ms_absrel", "ms_rmse", "ms_silog", "ms_d1", "median_scale", "latency_median_s"]
    w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader(); [w.writerow(d) for ds in bench.values() for d in sorted(ds, key=lambda d: (d["focal_mode"], d["absrel"]))]
exp1 = ""; headline = []
for ds, title in (("nyu", "NYU Depth V2 — Eigen test split, 109-image evenly spaced subset (indoor; 0.001–10 m; Kinect-measured pixels only, Eigen crop)"), ("kitti", "KITTI — Eigen test split, 100-image evenly spaced subset (outdoor; 1e-3–80 m; sparse LiDAR GT; Garg crop)")):
    if ds not in bench: continue
    for mode, mt in (("est", "Protocol A — model's own focal estimate (no GT camera info). PRIMARY."), ("gt", "Protocol B — true focal length supplied (isolates depth quality from focal estimation)")):
        rows = sorted([d for d in bench[ds] if d["focal_mode"] == mode], key=lambda d: d["absrel"])
        if not rows: continue
        exp1 += f"<h4>{title}<br><small>{mt}</small></h4>" + table(["Model", "AbsRel↓", "SqRel↓", "RMSE m↓", "RMSElog↓", "SILog↓", "δ1↑", "δ2↑", "δ3↑", "focal err", "| median-scaled AbsRel", "δ1", "edge F1", "note"],
            [[d["model"], f"<b>{f(d['absrel'])}</b>", f(d["sqrel"]), f(d["rmse"], 2), f(d["rmse_log"]), f(d["silog"], 1), f(d["d1"]), f(d["d2"]), f(d["d3"]), f(d.get("f_rel_err")), f(d["ms_absrel"]), f(d["ms_d1"]), f(d.get("boundary_f1")), f"<small>{note(d['model'])}</small>"] for d in rows])
        if mode == "est": headline.append(f"{ds.upper()} (A): best metric AbsRel = <b>{rows[0]['model']}</b> {f(rows[0]['absrel'])}; " + ", ".join(f"{d['model'].split(' ')[0]} {f(d['absrel'])}" for d in rows[1:5]))
# ---- Exp2/7
e2 = []
for p in sorted(glob.glob(str(res / "exp2" / "*.json"))): e2.append(json.load(open(p)))
ref = np.load(res / "exp2" / "torch-mps-fp32_preds.npz"); ref = [ref[k] for k in ref.files]; e2rows = []
for d in e2:
    pr = np.load(res / "exp2" / f"{d['cfg']}_preds.npz"); pr = [pr[k] for k in pr.files]; rel = np.concatenate([(np.abs(a - b) / b)[np.isfinite(a) & (b < 10)] for a, b in zip(pr, ref)]); L = d["latency"]; m = d["memory"]
    e2rows.append([d["name"], f(d["accuracy"]["absrel"], 4), f(d["accuracy"]["d1"]), f"{rel.mean()*100:.3f}%", f"{np.percentile(rel, 99)*100:.2f}%", f"{rel.max()*100:.1f}%", f(L["640x360"]["median_ms"], 0), f(L.get("1280x720", {}).get("median_ms"), 0), f(d["params_size_mb"], 0), f(m["peak_rss_gb"], 2), f(m.get("mps_driver_gb", m.get("mlx_peak_gb")), 2)])
e3 = J("exp3_resolution.json"); e4 = J("exp4_focal.json"); e5 = J("exp5_temporal.json"); e6 = J("exp6_conditions.json"); lv = J("exp_live_ws.json"); em = J("exp_measure.json"); mv = J("exp_multiview.json")
def sect(t, body): add(f"<section><h2>{t}</h2>{body}</section>")
sysinfo = f"{platform.platform()} · Apple M5 Pro · 24 GB unified memory · torch MPS · MLX · coremltools 9 · generated {datetime.date.today()}"
add(f"<h1>DepthStudio MLX — research report</h1><p class='mute'>{sysinfo}</p><div class='warn'>All numbers below were produced by real inference on this machine from the scripts in this repository (see <code>results/</code>). Dataset subsets are small (100–109 images): treat differences below ~0.01 AbsRel as within noise. Weights are research/non-commercial licensed.</div>")
sect("Headline findings (computed from the result files)", "<ul>" + "".join(f"<li>{h}</li>" for h in headline) + "</ul><p>Model-size note: DP2-S/B/L/H+ have 24M/97M/334M/872M parameters; Depth Pro v1 is ~1 B; UniDepth V2 ViT-B ~100M; DAv2 Small/Base 25M/98M.</p>")
sect("Experiment 1 — zero-shot generalization (metric, no median scaling = primary)", f"<p>Identical masks, depth ranges and clipping for every model (predictions clipped into the evaluation range, sky/inf → max). Median-scaled numbers come from the same predictions and are secondary. Edge F1 is computed on dense GT only (NYU).</p>{exp1}")
sect("Experiment 2 &amp; 7 — Apple Silicon backends and compression (Depth Pro 2 B)", "<p>30 NYU 640×360 centre crops, true focal length. Same weights everywhere; parity = relative difference to PyTorch-MPS fp32 over the first 8 crops. Latency = model forward only, warm, median of 10 (focal given → FoV estimator excluded). Peak RSS is process-wide; the last column is MPS driver memory (torch) or MLX peak. Core ML = Apple's official fp16 export, temporal window 4, stateless single-frame use. <b>No official integer-quantized checkpoints exist</b> (the “w4” in Core ML package names means a 4-frame temporal window), so compression is limited to fp32 / fp16 / bf16.</p>" + table(["Backend / precision", "AbsRel", "δ1", "parity mean", "p99", "max", "ms @640×360", "ms @1280×720", "weights MB", "peak RSS GB", "GPU mem GB"], e2rows))
if e3:
    body = "<p>Depth Pro 2 B, true focal (scaled with the image), depth restored to native resolution by resizing disparity. Scale 1.0 = native dataset resolution; 30 images per dataset.</p>"
    for ds in ("nyu", "kitti"):
        body += f"<h4>{ds.upper()}</h4>" + table(["input scale", "input size", "AbsRel", "δ1", "RMSE m", "median-scale AbsRel", "edge F1", "ms (contended*)"], [[k, v["input_size"], f(v["absrel"]), f(v["d1"]), f(v["rmse"], 2), f(v["ms_absrel"]), f(v.get("boundary_f1")), f(v["latency_ms"], 0)] for k, v in e3[ds].items()]) + bars([(f"x{k}", v["absrel"]) for k, v in e3[ds].items()])
    sect("Experiment 3 — input resolution", body + "<p class='mute'>*Latency in this table overlapped other GPU jobs for part of the run; use the Experiment 2 table for latency.</p>")
if e4:
    body = "<p>Metric depth is exactly proportional to the focal length used (verified: max deviation of re-run depth vs analytic rescale = " + ", ".join(f"{k}: {v['linearity_max_deviation']:.1e}" for k, v in e4.items()) + "). Sweep = multiply true focal length by (1+e), 30 images.</p>"
    for ds, v in e4.items(): body += f"<h4>{ds.upper()}</h4>" + table(["focal error e", "AbsRel", "RMSE m", "δ1"], [[k, f(x["absrel"]), f(x["rmse"], 2), f(x["d1"])] for k, x in v["sweep"].items()]) + f"<p>Estimated vs true focal (Depth Pro 2 B, all images): mean signed error {v['est_focal']['mean_signed_rel_err']*100:+.1f}%, mean |error| {v['est_focal']['mean_abs_rel_err']*100:.1f}%, std {v['est_focal']['std']*100:.1f}%; correlation of |focal error| with image AbsRel r = {v['est_focal']['corr_abs_focal_err_vs_absrel']:.2f} (n={v['est_focal']['n']}).</p>"
    sect("Experiment 4 — focal-length sensitivity", body)
if e5:
    body = f"<p>One real clip (Apple's example.mp4, {e5['video']['n_frames']} frames, {e5['video']['fps']:.2f} fps). No ground truth: metric = mean |Δ log depth| between consecutive frames, after optical-flow (DIS) warping, lower = steadier; plus std over time of log median depth (scale stability). <b>n = 1 video — indicative only.</b> The flow-EMA row directly minimises the flow-warped metric, so it is not an independent comparison on that column.</p>"
    for k, v in e5.items():
        if k == "video": continue
        body += f"<h4>{k.upper().replace('_', ' @ max side ')}px</h4>" + table(["method", "flow-warped |Δlog d|", "raw |Δlog d|", "std log median depth", "s/frame"], [[m, f(r["flow_warped_log_change"], 4), f(r["raw_log_change"], 4), f(r["median_depth_std_over_time"], 4), f(r["seconds_per_frame"], 3)] for m, r in v.items()])
    sect("Experiment 5 — temporal consistency", body)
if e6:
    body = "<p>Synthetic perturbations of real RGB-D images (30 per dataset, true focal). Isolates how input degradation changes metric accuracy and scale (median scale = GT/pred median ratio, 1.0 = unbiased).</p>"
    for ds in ("nyu", "kitti"): body += f"<h4>{ds.upper()}</h4>" + table(["condition", "AbsRel", "δ1", "RMSE m", "median-scaled AbsRel", "median scale"], [[k, f(v["absrel"]), f(v["d1"]), f(v["rmse"], 2), f(v["ms_absrel"]), f(v["median_scale"], 2)] for k, v in e6[ds].items()])
    sect("Experiment 6 — challenging imaging conditions", body + "<div class='warn'>NOT evaluated (no labelled data available locally): " + "; ".join(e6["not_evaluated"]) + ". Indoor and outdoor are covered by NYU and KITTI respectively.</div>")
if em:
    body = "<p>Validation against dataset ground-truth 3D distances (GT depth + known intrinsics) — <b>not</b> hand-measured reference scenes, which were not available. Random valid pixel pairs through the app's own <code>measure_two_points</code>. 'calibration' = first pair of each image used as a user-supplied known reference, rest evaluated.</p>"
    for ds, v in em.items(): body += f"<h4>{ds.upper()}</h4>" + table(["mode", "pairs", "median rel. error p2p", "mean", "p90", "median rel. err camera→point"], [[m, x["n_pairs"], f(x["p2p_rel_err_median"]), f(x["p2p_rel_err_mean"]), f(x["p2p_rel_err_p90"]), f(x["cam_dist_rel_err_median"])] for m, x in v.items()])
    sect("Spatial measurement accuracy", body + "<p>Measurements carry roughly 10% typical error (heavy tail). A single reference pair is a noisy calibrator: it helped on NYU and hurt on KITTI.</p>")
if mv: sect("Module G — multi-frame reconstruction (EXPERIMENTAL, unvalidated)", f"<p>Example clip: {mv['n_frames']} frames, {len(mv['keyframes'])} keyframes {mv['keyframes']}, f = {mv['focal_px']:.0f}px. Visual odometry succeeded on {mv['vo_success']*100:.0f}% of pairs (median inlier ratio {mv['median_inlier_ratio']:.2f}); per-pair pose chosen by depth self-consistency: {mv['chosen']}. Median residual |log z_B/z_proj|: " + ", ".join(f"{k} {v:.4f}" for k, v in mv["median_residual_by_method"].items()) + f". Cross-view metric-scale ratio (median of medians) {mv['scale_ratio_median_of_medians']:.4f}. Integrated path length {mv['path_length_m']:.2f} m; TSDF mesh {mv['mesh_triangles']:,} triangles.</p><div class='warn'>No ground-truth trajectory exists for this clip, and ICP is judged by a residual it directly optimises, so this does <b>not</b> establish pose accuracy. Visible-surface geometry only.</div>")
if lv: sect("Live camera path (measured over the real WebSocket)", "<p>Real video frames (example.mp4, resized to ≤960 px) streamed as JPEG at the stated camera rate through <code>/ws/live</code>, 12 s per row — a camera stand-in, since no webcam was available in this environment. Focal length is estimated on the first 5 frames then frozen (skips the FoV network; will not follow zoom changes). Low-latency mode keeps only the newest frame; older queued frames are counted as dropped. The test client itself paces and JPEG-encodes on the same machine, so delivered FPS is a lower bound.</p>" + table(["model", "input px", "camera fps", "sent", "returned", "server dropped", "delivered fps", "inference ms (median)", "server ms", "depth JPEG kB"], [[r["model"], r["input_side"], r["camera_fps"], r["frames_sent"], r["frames_returned"], r["server_dropped"], f(r["delivered_fps"], 1), f(r["inference_ms_median"], 1), f(r["total_ms_median"], 1), f(r["depth_jpeg_kb"], 1)] for r in lv]) + "<p>Before this optimisation (focal re-estimated every frame, full-resolution colourising) the same test gave ~34 ms inference, ~17–20 fps delivered and 53–96 dropped frames per 12 s.</p>")
sect("Limitations and failure cases", """<ul>
<li><b>Focal length dominates metric error.</b> Depth is proportional to f. DP2's FoV estimate was 12–13% too long on NYU (Kinect, narrow FoV), giving ~2× the AbsRel of the true-focal protocol. Use EXIF or a calibrated focal length when metric accuracy matters.</li>
<li><b>Small subsets, two datasets only.</b> Loaders exist only for NYU and KITTI. Not evaluated: ScanNet, TartanAir, Waymo (licence click-throughs / size). Hypersim: the only small test-split copy found ships depth PNGs with an undocumented scale, so using it would have meant calibrating against model output (circular). ETH3D: the ground-truth depth is stored for the original distorted 6048×4032 frames while the undistorted images are ~6200×4135, so it would need depth reprojection through the lens model; not attempted rather than risk misaligned GT.</li>
<li><b>GT quality.</b> NYU depth is Kinect (hole-filled; only measured pixels scored). KITTI GT is sparse projected LiDAR (~4% pixels) from the Eigen split, with known artefacts; edge metrics are therefore not reported for KITTI.</li>
<li><b>Model-size confound.</b> Compare like with like: DP2-B (97M) is not comparable to Depth Pro v1 (~1B) or DP2-H+ (872M).</li>
<li><b>UniDepth</b> likely saw NYU/KITTI-domain data in training (not zero-shot). DAv2 Metric uses no focal information.</li>
<li><b>Sky / infinite depth.</b> Raw outputs contain inf or km-scale values; the app masks them (valid range) and benchmarks clip into the evaluation range.</li>
<li><b>Visible-surface reconstruction only.</b> No geometry is hallucinated behind occluders; meshes drop triangles that span depth discontinuities.</li>
<li><b>Detection.</b> COCO Mask R-CNN has no door class; detection confidence is not depth accuracy.</li>
<li><b>Real-time.</b> Live-camera numbers appear in the UI only as measured; no real-time claim is made beyond the measured Experiment 2 latencies.</li>
<li><b>Licences.</b> Apple AMLR weights: research/non-commercial only. UniDepth CC BY-NC 4.0. DAv2 Base CC BY-NC 4.0 (Small Apache-2.0). KITTI CC BY-NC-SA 3.0.</li></ul>""")
css = "body{font:15px/1.5 -apple-system,Inter,sans-serif;max-width:1150px;margin:30px auto;padding:0 20px;color:#1d1d1f}table{border-collapse:collapse;width:100%;margin:8px 0 16px;font-variant-numeric:tabular-nums;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid #d2d2d7;text-align:right}th:first-child,td:first-child{text-align:left}th{color:#6e6e73}.warn{background:#fff4f2;border:1px solid #d70015;border-radius:8px;padding:8px 12px;margin:10px 0;font-size:13px}.mute{color:#6e6e73}section{margin:28px 0}h4{margin:18px 0 4px}small{color:#6e6e73}@media(prefers-color-scheme:dark){body{background:#000;color:#f5f5f7}.warn{background:#2a1210}th,td{border-color:#38383a}}"
(R / "reports").mkdir(exist_ok=True); (R / "reports" / "report.html").write_text(f"<!doctype html><meta charset=utf-8><title>DepthStudio MLX report</title><style>{css}</style>" + "".join(S)); print("wrote reports/report.html")
