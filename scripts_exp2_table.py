import json, glob, numpy as np
ref = np.load("results/exp2/torch-mps-fp32_preds.npz"); ref = [ref[k] for k in ref.files]
print(f"{'config':18s} {'AbsRel':>7s} {'d1':>6s} {'RMSE':>6s} | parity vs torch-mps-fp32: mean rel / p99 rel / max | {'ms@640x360':>10s} {'ms@1280x720':>11s} | {'MB':>5s} {'peakRSS GB':>10s} {'mps/mlx GB':>10s}")
for p in sorted(glob.glob("results/exp2/*.json")):
    d = json.load(open(p)); pr = np.load(p.replace(".json", "_preds.npz")); pr = [pr[k] for k in pr.files]; rel = np.concatenate([(np.abs(a - b) / b)[np.isfinite(a) & (b < 10)] for a, b in zip(pr, ref)])
    L = d["latency"]; m = d["memory"]; a = d["accuracy"]
    print(f"{d['cfg']:18s} {a['absrel']:7.4f} {a['d1']:6.3f} {a['rmse']:6.3f} | {rel.mean():.4f} / {np.percentile(rel,99):.4f} / {rel.max():.3f} | {L['640x360']['median_ms']:10.0f} {L.get('1280x720',{}).get('median_ms',float('nan')):11.0f} | {d['params_size_mb']:5.0f} {m['peak_rss_gb']:10.2f} {m.get('mps_driver_gb',m.get('mlx_peak_gb',float('nan'))):10.2f}")
