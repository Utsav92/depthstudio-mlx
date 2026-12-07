"""DepthStudio FastAPI backend. All results come from real model inference; nothing is simulated."""
from __future__ import annotations
import asyncio, io, json, time, uuid, threading, traceback, zipfile, glob, os
from pathlib import Path
import numpy as np, psutil, cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from depthstudio import pipeline as P, geometry as G, export as X, measure as Ms, colormaps as C
from depthstudio.engine import PROFILES, mem_info

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="DepthStudio MLX", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODELS = [
 dict(id="depthpro2-s", name="Depth Pro 2 S", params="24M", backend="torch-mps", metric=True, license="Apple AMLR (research only)"),
 dict(id="depthpro2-b", name="Depth Pro 2 B", params="97M", backend="torch-mps", metric=True, license="Apple AMLR (research only)"),
 dict(id="depthpro2-l", name="Depth Pro 2 L", params="334M", backend="torch-mps", metric=True, license="Apple AMLR (research only)"),
 dict(id="depthpro2-b-mlx", name="Depth Pro 2 B (MLX)", params="97M", backend="mlx", metric=True, license="Apple AMLR (research only)"),
]

class Job:
    def __init__(self, kind): self.id = uuid.uuid4().hex[:10]; self.kind = kind; self.status = "queued"; self.logs = []; self.progress = 0.0; self.result = None; self.error = None; self.t0 = time.time(); self.cancel = threading.Event(); self.dir = P.OUT / self.id; self.dir.mkdir(parents=True, exist_ok=True)
    def log(self, m): self.logs.append(f"{time.strftime('%H:%M:%S')} {m}")
    def public(self): return dict(id=self.id, kind=self.kind, status=self.status, progress=self.progress, logs=self.logs[-200:], result=self.result, error=self.error, elapsed_s=time.time() - self.t0)
JOBS: dict[str, Job] = {}; _pool_lock = threading.Lock()   # one GPU job at a time (24 GB unified memory)

def submit(kind, fn):
    j = Job(kind); JOBS[j.id] = j
    def run():
        with _pool_lock:
            if j.cancel.is_set(): j.status = "cancelled"; return
            j.status = "running"
            try: j.result = fn(j); j.status = "done" if not j.cancel.is_set() else "cancelled"; j.progress = 1.0
            except Exception as e: j.status = "failed"; j.error = f"{type(e).__name__}: {e}"; j.log(traceback.format_exc(limit=3))
    threading.Thread(target=run, daemon=True).start(); return j

def _decode_image(data: bytes):
    import pillow_heif; pillow_heif.register_heif_opener()
    from PIL import Image, ImageOps, ExifTags
    im = Image.open(io.BytesIO(data)); ex = im.getexif(); f35 = ex.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.FocalLengthIn35mmFilm)
    exif = {ExifTags.TAGS.get(k, str(k)): str(v)[:80] for k, v in ex.items() if k in ExifTags.TAGS and k not in (0x927C,)}
    im = ImageOps.exif_transpose(im).convert("RGB"); rgb = np.array(im)
    f_px = G.f35_to_px(rgb.shape[1], rgb.shape[0], float(f35)) if isinstance(f35, (int, float)) and f35 > 0 else None
    return rgb, f_px, exif

def _files(j): return {p.name: f"/api/files/{j.id}/{p.name}" for p in sorted(j.dir.iterdir())}

@app.get("/api/models")
def models(): return dict(models=MODELS, profiles=PROFILES, resident=[f"{k[0]}:{k[1]}" for k in P._engines])

@app.get("/api/system")
def system():
    import torch, platform
    d = dict(platform=platform.platform(), cpu=platform.processor(), cpu_percent=psutil.cpu_percent(), mem_total_gb=psutil.virtual_memory().total / 1e9, mem_used_gb=psutil.virtual_memory().used / 1e9,
             mps=torch.backends.mps.is_available(), torch=torch.__version__, process_rss_gb=psutil.Process().memory_info().rss / 1e9)
    if torch.backends.mps.is_available(): d.update(mps_allocated_gb=torch.mps.current_allocated_memory() / 1e9, mps_driver_gb=torch.mps.driver_allocated_memory() / 1e9)
    try: import mlx.core as mx; d.update(mlx_active_gb=mx.get_active_memory() / 1e9, mlx_peak_gb=mx.get_peak_memory() / 1e9)
    except Exception: pass
    return d

@app.post("/api/depth/image")
async def depth_image(file: UploadFile = File(...), model: str = Form("depthpro2-b"), precision: str = Form("bf16"), profile: str = Form(""),
                      f_px: float | None = Form(None), min_depth: float = Form(0.1), max_depth: float = Form(80.0)):
    data = await file.read(); rgb, f_exif, exif = _decode_image(data)
    prof = PROFILES.get(profile); m = prof["model"] if prof else model; pr = prof["precision"] if prof else precision; ms = prof["max_side"] if prof else None
    def fn(j):
        res = P.run_image(rgb=rgb, model=m, precision=pr, f_px=f_px or f_exif, max_side=ms, min_depth=min_depth, max_depth=max_depth, job_id=j.id, outdir=j.dir, log=j.log)
        if f_px is None and f_exif is None: pass
        v = res["depth"]; mask = res["mask"]; counts, edges = C.histogram(v, mask, 64, max_depth)
        return dict(width=v.shape[1], height=v.shape[0], intrinsics=res["K"], stats=res["stats"], exif=exif, focal_source=res["result"].focal_source, model=res["info"]["model"], precision=res["info"]["precision"],
                    device=res["info"]["device"], latency_s=res["result"].latency_s, memory=res["info"]["mem"], histogram=dict(counts=counts, edges=edges), files=_files(j), settings=res["settings"])
    return submit("depth_image", fn).public()

@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = JOBS.get(jid) or HTTPException(404, "no such job")
    if isinstance(j, HTTPException): raise j
    pub = j.public()
    if pub["result"] and "files" in pub["result"]: pub["result"]["files"] = _files(j)
    return pub

@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    j = JOBS[jid]; j.cancel.set(); return dict(id=jid, cancel_requested=True)

@app.get("/api/files/{jid}/{name}")
def files(jid: str, name: str):
    p = (P.OUT / jid / name).resolve()
    if P.OUT.resolve() not in p.parents or not p.exists(): raise HTTPException(404)
    return FileResponse(p)

@app.get("/api/depth_raw/{jid}")
def depth_raw(jid: str):
    """Raw float32 metric depth (row-major, little-endian; non-finite => 3.4e38) for client-side pixel inspection."""
    d = np.load(P.OUT / jid / "depth_m.npy"); d = np.where(np.isfinite(d), d, np.float32(3.4e38)).astype("<f4")
    return Response(d.tobytes(), media_type="application/octet-stream", headers={"X-Width": str(d.shape[1]), "X-Height": str(d.shape[0]), "X-Units": "meters", "Access-Control-Expose-Headers": "X-Width,X-Height,X-Units"})

@app.get("/api/export/{jid}")
def export(jid: str):
    d = P.OUT / jid
    if not d.exists(): raise HTTPException(404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in d.iterdir(): z.write(p, p.name)
    return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": f"attachment; filename=depthstudio_{jid}.zip"})

def _load_job(jid):
    d = P.OUT / jid
    if not (d / "depth_m.npy").exists(): raise HTTPException(404, "job has no depth")
    import imageio.v3 as iio
    meta = json.load(open(d / "intrinsics.json")); K = {k: meta[k] for k in ("fx", "fy", "cx", "cy", "width", "height")}
    return np.load(d / "depth_m.npy"), iio.imread(d / "rgb.png"), K, meta

@app.post("/api/reconstruct")
def reconstruct(job_id: str = Form(...), stride: int = Form(2), voxel: float = Form(0.0), remove_outliers: bool = Form(True), mesh: bool = Form(False),
                min_depth: float = Form(0.1), max_depth: float = Form(80.0), f_scale: float = Form(1.0)):
    """Visible-surface reconstruction only. f_scale rescales focal length (intrinsic controls); depth is rescaled proportionally."""
    depth, rgb, K, meta = _load_job(job_id)
    K2 = dict(K); K2["fx"] *= f_scale; K2["fy"] *= f_scale
    depth = depth * f_scale   # metric depth is proportional to the focal length used
    mask = G.valid_mask(depth, min_depth, max_depth); xyz = G.backproject(depth, K2, mask); n = G.surface_normals(xyz); mask &= G.flying_pixel_mask(depth, K2, n)
    p, c = G.point_cloud(depth, rgb, K2, mask, stride); nn = n[::1][mask & (np.arange(mask.shape[0])[:, None] % stride == 0) & (np.arange(mask.shape[1])[None] % stride == 0)]
    n0 = len(p)
    if voxel > 0: p, c = P.voxel_downsample(p, c, voxel); nn = None
    if remove_outliers and len(p) > 100: k = P.statistical_outliers(p); p, c = p[k], c[k]; nn = None if nn is None or len(nn) != len(k) else nn[k]
    out = dict(job_id=job_id, points_before=n0, points_after=len(p), note="Visible-surface reconstruction from one view; occluded/behind-object geometry is NOT reconstructed.")
    name = f"recon_{uuid.uuid4().hex[:6]}"; X.save_ply(P.OUT / job_id / f"{name}.ply", p, c, nn); out["ply"] = f"/api/files/{job_id}/{name}.ply"
    if mesh:
        v, col, f = X.grid_mesh(depth, rgb, K2, mask, stride=max(stride, 2)); X.save_obj(P.OUT / job_id / f"{name}.obj", v, col, f); X.save_glb(P.OUT / job_id / f"{name}.glb", v, col, f)
        out.update(obj=f"/api/files/{job_id}/{name}.obj", glb=f"/api/files/{job_id}/{name}.glb", faces=len(f))
    return out

@app.post("/api/measure")
def measure(job_id: str = Form(...), u1: float = Form(...), v1: float = Form(...), u2: float = Form(...), v2: float = Form(...),
            ref_u1: float | None = Form(None), ref_v1: float | None = Form(None), ref_u2: float | None = Form(None), ref_v2: float | None = Form(None), ref_distance_m: float | None = Form(None),
            f_px: float | None = Form(None)):
    depth, rgb, K, meta = _load_job(job_id); scale = 1.0
    if f_px: K = dict(K, fx=f_px, fy=f_px); depth = depth * (f_px / meta["fx"])
    if ref_distance_m and None not in (ref_u1, ref_v1, ref_u2, ref_v2): scale = Ms.calibrate_scale(depth, K, (ref_u1, ref_v1), (ref_u2, ref_v2), ref_distance_m)
    try: return Ms.measure_two_points(depth, K, (u1, v1), (u2, v2), scale)
    except ValueError as e: raise HTTPException(422, str(e))

_det = {}
@app.post("/api/detect")
def detect(job_id: str = Form(...), score: float = Form(0.5)):
    from depthstudio.detect import Detector
    depth, rgb, K, meta = _load_job(job_id)
    def fn(j):
        d = _det.setdefault("d", Detector("cpu", score)); d.score = score; mask = G.valid_mask(depth)
        r = d.detect(rgb, depth, K, mask); j.log(f"{len(r)} objects"); return dict(objects=r, note="detection_confidence is the detector's score and says nothing about depth accuracy")
    return submit("detect", fn).public()

@app.get("/api/benchmark")
def benchmark_results():
    out = []
    for p in sorted(glob.glob(str(ROOT / "results" / "*.json"))):
        try: d = json.load(open(p)); out.append({k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}) if "model" in d and "dataset" in d else None   # NaN is not valid JSON
        except Exception: pass
    return dict(results=out)

@app.post("/api/benchmark")
def benchmark_run(dataset: str = Form("nyu"), backend: str = Form("dp2-b"), focal_mode: str = Form("est"), limit: int = Form(20)):
    from depthstudio import datasets as D, benchmark as B, backends as K
    mk = {"dp2-s": lambda: K.TorchDP2("s", "bf16"), "dp2-b": lambda: K.TorchDP2("b", "bf16"), "dp2-b-mlx": lambda: K.MLXDP2()}
    if backend not in mk or dataset not in ("nyu", "kitti"): raise HTTPException(400, "unsupported dataset/backend")
    def fn(j):
        P._engines.clear(); be = mk[backend](); rows = B.evaluate(be, getattr(D, dataset)(limit=limit), focal_mode, log=j.log)
        s = B.summarize(rows); s.update(model=be.name, dataset=dataset, focal_mode=focal_mode, limit=limit); be.release(); return s
    return submit("benchmark", fn).public()

# ---- video -------------------------------------------------------------------------------------------------
@app.post("/api/depth/video")
async def depth_video(file: UploadFile = File(...), model: str = Form("depthpro2-b"), precision: str = Form("bf16"), max_side: int = Form(640),
                      max_frames: int = Form(48), mode: str = Form("buffered"), window: int = Form(16), overlap: int = Form(4)):
    suffix = Path(file.filename or "v.mp4").suffix or ".mp4"; tmp = P.OUT / f"upload_{uuid.uuid4().hex[:6]}{suffix}"; tmp.write_bytes(await file.read())
    def fn(j):
        from depthstudio import video as V
        eng = P.get_engine(model, precision); frames, ts, info = V.read_video(tmp, max_frames, max_side); j.log(f"{len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]} fps={info['fps']:.2f}")
        t0 = time.perf_counter(); ind = V.run_independent(eng.model, eng.transform, frames); t_ind = time.perf_counter() - t0; j.progress = 0.4
        t0 = time.perf_counter(); tmp_d = V.run_temporal(eng.model, eng.transform, frames, mode, window, overlap); t_tmp = time.perf_counter() - t0; j.progress = 0.7
        fl = V.flows_between(frames); red = V.flicker_reduce(ind, fl)
        ev = dict(independent=V.temporal_eval(ind, frames, fl), independent_flow_smoothed=V.temporal_eval(red, frames, fl), temporal=V.temporal_eval(tmp_d, frames, fl))
        V.write_side_by_side(j.dir / "depth_temporal.mp4", frames, tmp_d, ts, fps=info["fps"]); V.write_side_by_side(j.dir / "depth_independent.mp4", frames, ind, ts, fps=info["fps"])
        np.save(j.dir / "depth_temporal.npy", np.stack(tmp_d).astype(np.float32))
        return dict(n_frames=len(frames), fps=info["fps"], timestamps=ts, evaluation=ev, seconds=dict(independent=t_ind, temporal=t_tmp), files=_files(j),
                    note="temporal metrics = mean |Δ log depth| after optical-flow warping (lower = steadier); no ground truth is involved")
    return submit("depth_video", fn).public()

# ---- live --------------------------------------------------------------------------------------------------
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    """Client sends JPEG frames (binary) and JSON config text; server replies with a JSON header + JPEG of coloured depth.
    Low-latency mode: only the newest frame is processed, older queued frames are dropped (counted)."""
    await ws.accept(); cfg = dict(model="depthpro2-s", precision="bf16", max_side=480, min_depth=0.2, max_depth=20.0, f_px=None); dropped = 0; frames = 0; loop = asyncio.get_running_loop()
    pending: asyncio.Queue = asyncio.Queue(maxsize=1); focals: list = []
    async def reader():
        nonlocal dropped
        try:
            while True:
                m = await ws.receive()
                if m.get("text"): cfg.update(json.loads(m["text"]))
                elif m.get("bytes"):
                    if pending.full(): pending.get_nowait(); dropped += 1
                    pending.put_nowait(m["bytes"])
        except (WebSocketDisconnect, RuntimeError): await pending.put(None)
    rt = asyncio.create_task(reader()); ema = None
    try:
        while True:
            b = await pending.get()
            if b is None: break
            def work():
                rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                eng = P.get_engine(cfg["model"], cfg["precision"]); t0 = time.perf_counter()
                # focal: estimate on the first 5 frames, then freeze the median (skips the FoV network => faster, steadier scale); user-supplied f_px wins
                fx = cfg.get("f_px") or (float(np.median(focals)) if len(focals) >= 5 else None); r = eng.predict(rgb, fx, max_side=cfg["max_side"]); total = time.perf_counter() - t0
                if fx is None: focals.append(r.focal_px)
                dd = cv2.resize(r.depth, (r.depth.shape[1] // 2, r.depth.shape[0] // 2), interpolation=cv2.INTER_NEAREST)   # colourise at half size: cheaper encode, same information for a preview
                m = G.valid_mask(dd, cfg["min_depth"], cfg["max_depth"]); vis = C.colorize(dd, m, "turbo", cfg["min_depth"], cfg["max_depth"])
                h, w = r.depth.shape; ctr = r.depth[h // 2 - 5:h // 2 + 6, w // 2 - 5:w // 2 + 6]; ctr = ctr[np.isfinite(ctr)]
                ok, jp = cv2.imencode(".jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                return jp.tobytes(), dict(inference_ms=r.latency_s * 1000, total_ms=total * 1000, focal_px=r.focal_px, size=[w, h], center_depth_m=float(np.median(ctr)) if ctr.size else None, model=r.model)
            jpg, info = await loop.run_in_executor(None, work); frames += 1
            await ws.send_text(json.dumps(dict(info, frames=frames, dropped=dropped))); await ws.send_bytes(jpg)
    finally: rt.cancel()

@app.websocket("/ws/status")
async def ws_status(ws: WebSocket):
    await ws.accept()
    try:
        while True: await ws.send_json(system() | dict(jobs=[j.public() | dict(logs=j.logs[-3:]) for j in list(JOBS.values())[-5:]])); await asyncio.sleep(1.0)
    except (WebSocketDisconnect, RuntimeError): pass

web = ROOT / "frontend" / "dist"
if web.exists(): app.mount("/", StaticFiles(directory=web, html=True), name="web")
