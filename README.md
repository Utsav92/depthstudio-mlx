# DepthStudio MLX

Local, research-grade monocular **metric** depth platform for Apple Silicon, built around Apple's Depth Pro 2 (plus Depth Pro v1, UniDepth V2, Depth Anything V2 Metric baselines).
Image/video/webcam depth, point clouds, measurement, object distance, benchmarking, an experimental multi-frame reconstruction, FastAPI backend and a React/TypeScript/Three.js dashboard.
**Everything is real inference — no simulated depth, geometry or benchmark numbers.** See `reports/report.html` (generated from `results/`) for measured results and limitations.

> **Licences.** Depth Pro 2 / Core ML / MLX weights: Apple AMLR — *research, non-commercial only*. UniDepth: CC BY-NC 4.0. DAv2 Metric Base: CC BY-NC 4.0 (Small: Apache-2.0). KITTI: CC BY-NC-SA 3.0. Do not use this repo's outputs commercially.

## Install & run
```bash
./install.sh                                   # uv env, clones vendor repos, builds frontend (needs uv, Node ≥ 20)
uv run python scripts/download_models.py       # S+B, MLX-B, detector  (--large, --baselines, --coreml for more)
uv run python scripts/download_datasets.py --kitti   # subsets only (NYU Eigen-test subset, KITTI Eigen-test)
./run.sh                                       # http://127.0.0.1:8000  (API + dashboard)   |  dev UI: cd frontend && npm run dev
uv run pytest                                  # 30 tests (needs models downloaded; uses real inference)
```
Disk: ~12 GB for env + small models; datasets and large models more. The macOS Open3D wheel needs libusb: `scripts/fix_open3d_libusb.py` handles a missing Homebrew copy.

## Layout
| Path | What |
|---|---|
| `depthstudio/engine.py` | Depth Pro 2 (PyTorch/MPS) engine: explicit sync timing, warm-up, cancel flag, adaptive input size, execution profiles (real-time = S ≤640px, balanced = B ≤1280px, research = L fp32 full-res) |
| `depthstudio/backends.py` | Uniform adapters: PyTorch-MPS/CPU, **MLX** (`nativ-community/DepthPro2-B`, fp32/fp16/bf16), **Core ML** (Apple fp16 export), Depth Pro v1, DAv2 Metric, UniDepth V2 |
| `depthstudio/geometry.py` | validity masks, pinhole back-projection `X=(u-cx)Z/fx, Y=(v-cy)Z/fy, Z=depth`, normals, discontinuities |
| `depthstudio/export.py` | NPY, EXR, 16-bit PNG (scale recorded in `intrinsics.json`), PLY, OBJ, GLB, intrinsics JSON (+units/model/settings) |
| `depthstudio/{metrics,benchmark,datasets}.py` | AbsRel, SqRel, RMSE, RMSElog, SILog, δ1-3, edge F1, focal error, Chamfer, temporal consistency; NYU & KITTI loaders |
| `depthstudio/{measure,detect,video,multiview}.py` | two-point measurement + calibration; Mask R-CNN + robust per-object depth; video temporal/flow/flicker/export; keyframes→VO→ICP→TSDF |
| `server/app.py` | FastAPI: `POST /api/depth/image, /api/depth/video, /api/reconstruct, /api/measure, /api/detect, /api/benchmark`, `GET /api/models, /api/system, /api/jobs/{id}, /api/export/{id}`, WebSockets `/ws/live` (frame-dropping low-latency camera) and `/ws/status` |
| `frontend/` | 8 tabs: Image Depth · Video Depth · Live Camera · 3D Reconstruction · Spatial Measurement · Object Distance · Model Benchmark · System Performance; dark/light |
| `scripts_*.py`, `run_*.sh` | benchmark and experiment runners (Exp 1–7, measurement validation, multi-view) → `results/` |
| `scripts/make_report.py` | builds `reports/report.html` + `results/benchmark_summary.csv` |
| `blender/import_depthstudio.py` | Blender workflow (GLB/PLY + camera trajectory, metres) |
| `notebooks/research.ipynb` | analysis notebook over `results/` |

## Conventions
* `depth` = metres along the optical axis (z), float32; sky/∞ stays ∞/huge in the raw array and is masked (default valid range 0.1–80 m) for visualisation, point clouds and benchmarks. Visualisations are normalised and lossy; the float arrays are the source of truth.
* Metric depth ∝ focal length. Focal source is always recorded: `exif`, `user`, or `fov-estimator`.
* Primary benchmark protocol = metric, no median scaling; scale-aligned numbers are reported separately from the same predictions.
* Measurements are **AI estimates, not certified physical measurements**. Reconstructions are **visible-surface only**.

## Licences and what is not in this repository
- The DepthStudio code in this repository is MIT licensed (see `LICENSE`). The MIT licence covers only this code, not the third-party models, datasets or footage below.
- This repo contains only the DepthStudio code, tests, result tables and report. It does **not** include model weights, datasets, test videos, `vendor/` clones or generated outputs; `install.sh` and `scripts/download_*.py` fetch them.
- **Depth Pro 2** (apple-aiml-research/ml-depth-pro-2) weights and code are released for **research use only** under Apple's licence. **UniDepth V2** is CC BY-NC. NYU Depth V2 and KITTI have their own terms. Check each before any other use.
- Demo videos were made from third-party footage downloaded for local testing and are deliberately not published here.
