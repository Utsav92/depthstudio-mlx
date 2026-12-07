"""Streams real video frames over /ws/live at the source frame rate (camera stand-in), measures delivered FPS, latency and server-side frame dropping."""
import asyncio, json, time, sys, numpy as np, cv2, websockets
from depthstudio import video as V
async def run(model, side, send_fps, seconds=12):
    frames, ts, info = V.read_video("vendor/ml-depth-pro-2/assets/example.mp4", max_side=960)
    async with websockets.connect("ws://127.0.0.1:8000/ws/live", max_size=2**26) as ws:
        await ws.send(json.dumps(dict(model=model, max_side=side, min_depth=0.2, max_depth=60))); got = []; t0 = time.time(); i = 0; sent = 0; sent_t = []
        async def sender():
            nonlocal i, sent
            while time.time() - t0 < seconds:
                ok, jp = cv2.imencode(".jpg", cv2.cvtColor(frames[i % len(frames)], cv2.COLOR_RGB2BGR)); i += 1; await ws.send(jp.tobytes()); sent += 1; sent_t.append(time.time()); await asyncio.sleep(1 / send_fps)
        async def receiver():
            hdr = None
            while time.time() - t0 < seconds + 3:
                try: m = await asyncio.wait_for(ws.recv(), 3)
                except asyncio.TimeoutError: break
                if isinstance(m, str): hdr = json.loads(m)
                else: got.append((time.time(), hdr, len(m)))
        await asyncio.gather(sender(), receiver())
    ts_ = [g[0] for g in got[3:]]; fps = (len(ts_) - 1) / (ts_[-1] - ts_[0]) if len(ts_) > 2 else 0; h = [g[1] for g in got[3:]]
    return dict(model=model, input_side=side, camera_fps=send_fps, frames_sent=sent, frames_returned=len(got), server_dropped=h[-1]["dropped"] if h else None, delivered_fps=fps,
                inference_ms_median=float(np.median([x["inference_ms"] for x in h])), total_ms_median=float(np.median([x["total_ms"] for x in h])), depth_jpeg_kb=float(np.mean([g[2] for g in got]) / 1e3))
out = []
for model, side, fps in (("depthpro2-s", 256, 30), ("depthpro2-s", 384, 30), ("depthpro2-s", 640, 30), ("depthpro2-b", 384, 30), ("depthpro2-s", 384, 5)):
    r = asyncio.run(run(model, side, fps)); print(json.dumps(r), flush=True); out.append(r)
json.dump(out, open("results/exp_live_ws.json", "w"), indent=1)
