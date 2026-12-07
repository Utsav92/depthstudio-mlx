"""Measurement, detection maths, memory management, backend parity, invalid-depth handling, server contract. Uses the small model for speed."""
import gc, numpy as np, pytest
from depthstudio import geometry as G, measure as Ms, metrics as M

K = G.default_intrinsics(640, 480, 500.0)

def test_measure_known_geometry():
    # two points on a fronto-parallel plane z=3 m, 100 px apart horizontally => 0.6 m
    d = np.full((480, 640), 3.0, np.float32); r = Ms.measure_two_points(d, K, (200, 240), (300, 240))
    assert r["point_to_point"]["m"] == pytest.approx(0.6, abs=1e-6) and r["point_to_point"]["cm"] == pytest.approx(60, abs=1e-4) and r["point_to_point"]["mm"] == pytest.approx(600, abs=1e-3)
    assert r["vertical"]["m"] == pytest.approx(0, abs=1e-9) and r["depth_difference"]["m"] == 0 and "not a certified" in r["disclaimer"]

def test_measure_camera_distance_is_euclidean_not_z():
    d = np.full((480, 640), 4.0, np.float32); u = 620; r = Ms.measure_two_points(d, K, (u, 240), (320, 240))
    assert r["camera_to_point1"]["m"] == pytest.approx(np.hypot(4.0, np.hypot((u - K["cx"]) * 4 / 500, (240 - K["cy"]) * 4 / 500)), rel=1e-6) and r["camera_to_point1"]["m"] > 4.0

def test_measure_calibration_scales_everything():
    d = np.full((480, 640), 3.0, np.float32); s = Ms.calibrate_scale(d, K, (200, 240), (300, 240), 1.2)  # truth says 1.2 m, estimate 0.6 m
    assert s == pytest.approx(2.0); r = Ms.measure_two_points(d, K, (200, 240), (300, 240), s); assert r["point_to_point"]["m"] == pytest.approx(1.2)

def test_measure_rejects_sky_and_survives_holes():
    d = np.full((480, 640), np.inf, np.float32)
    with pytest.raises(ValueError): Ms.measure_two_points(d, K, (10, 10), (20, 20))
    d[100:105, 100:105] = 2.0; d[102, 102] = np.nan; assert Ms.point_xyz(d, K, 102, 102)[0][2] == pytest.approx(2.0)

def test_object_size_robust_to_leaked_mask_pixels():
    d = np.full((480, 640), 5.0, np.float32); m = np.zeros_like(d, bool); m[200:300, 300:400] = True; m[10, 10] = True  # one leaked pixel far away
    s = Ms.object_size(d, K, m); assert s["width"]["m"] == pytest.approx(100 * 5 / 500, rel=0.05)

def test_object_depth_uses_median_not_centre():
    from depthstudio.detect import object_depth
    d = np.full((100, 100), 10.0, np.float32); m = np.zeros((100, 100), bool); m[20:80, 20:80] = True; d[50, 50] = 0.5; d[40:60, 40:60] = 10.0; d[50, 50] = 0.5
    r = object_depth(d, G.default_intrinsics(100, 100, 100.0), m); assert r["depth_median_m"] == pytest.approx(10.0)

def test_invalid_depth_handling_everywhere():
    d = np.array([[np.nan, np.inf, -3, 1.0]], np.float32); m = G.valid_mask(d); assert m.tolist() == [[False, False, False, True]]
    xyz = G.backproject(d, G.default_intrinsics(4, 1, 10.0), m); assert np.isnan(xyz[0, :3]).all() and np.isfinite(xyz[0, 3]).all()
    assert G.depth_stats(d, np.zeros_like(m))["median"] is None

def test_rgb_pipeline_orientation_shapes(tmp_path):
    # preprocess: load -> transform keeps (3,H,W) normalised float
    import torch; from depth_pro_2.model import to_normalized_tensor
    x = to_normalized_tensor(np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8), torch.device("cpu"))
    assert x.shape == (3, 48, 64) and x.dtype == torch.float32 and -3 < float(x.min()) and float(x.max()) < 3

@pytest.fixture(scope="module")
def engine_s():
    from depthstudio.engine import DepthEngine; e = DepthEngine("depthpro2-s", "bf16"); yield e; e.release()

def _img():
    from depth_pro_2 import load_rgb; return load_rgb("vendor/ml-depth-pro-2/assets/example.jpg")[0][::4, ::4].copy()

def test_real_inference_units_and_known_focal_scaling(engine_s):
    rgb = _img(); a = engine_s.predict(rgb, 400.0); b = engine_s.predict(rgb, 800.0)
    v = np.isfinite(a.depth) & (a.depth < 200); assert v.mean() > 0.3 and a.depth[v].min() > 0.3
    assert np.allclose(b.depth[v] / a.depth[v], 2.0, rtol=2e-2)   # depth is proportional to focal length
    assert a.focal_source == "user" and a.device in ("mps", "cpu") and a.latency_s > 0

def test_adaptive_resolution_restores_original_size(engine_s):
    rgb = _img(); r = engine_s.predict(rgb, 400.0, max_side=160); assert r.depth.shape == rgb.shape[:2] and r.inverse_depth.shape == rgb.shape[:2]

def test_backend_parity_torch_vs_mlx():
    from depthstudio.backends import MLXDP2, TorchDP2
    rgb = _img(); t = TorchDP2("b", "fp32"); a = t.predict(rgb, 400.0)["depth"]; t.release(); m = MLXDP2(); b = m.predict(rgb, 400.0)["depth"]; m.release()
    v = np.isfinite(a) & np.isfinite(b) & (a < 80); rel = np.abs(a[v] - b[v]) / a[v]
    assert rel.mean() < 0.01 and np.percentile(rel, 99) < 0.1

def test_memory_recovery_after_release():
    import torch, psutil; from depthstudio.engine import DepthEngine
    if not torch.backends.mps.is_available(): pytest.skip("no MPS")
    gc.collect(); torch.mps.empty_cache(); base = torch.mps.driver_allocated_memory(); e = DepthEngine("depthpro2-s", "bf16"); e.predict(_img(), 400.0); used = torch.mps.driver_allocated_memory()
    e.release(); gc.collect(); torch.mps.empty_cache(); after = torch.mps.driver_allocated_memory()
    assert used > base and after < used * 0.5   # most GPU memory is returned after release + cache flush

def test_cancellation_flag(engine_s):
    engine_s.cancel.set()
    with pytest.raises(RuntimeError, match="cancelled"): engine_s.predict(_img(), 400.0)
    assert not engine_s.cancel.is_set()
    engine_s.predict(_img(), 400.0)  # usable afterwards

def test_server_contract(tmp_path):
    from fastapi.testclient import TestClient; import time, struct
    from server.app import app; c = TestClient(app)
    assert c.get("/api/models").status_code == 200 and "depthpro2-b" in str(c.get("/api/models").json()); s = c.get("/api/system").json(); assert s["mem_total_gb"] > 1
    with open("vendor/ml-depth-pro-2/assets/example.jpg", "rb") as f: j = c.post("/api/depth/image", files={"file": ("a.jpg", f, "image/jpeg")}, data={"model": "depthpro2-s", "max_depth": "80"}).json()
    for _ in range(120):
        d = c.get(f"/api/jobs/{j['id']}").json()
        if d["status"] in ("done", "failed"): break
        time.sleep(1)
    assert d["status"] == "done", d["error"]; r = d["result"]; assert r["intrinsics"]["width"] == 1920 and r["stats"]["median"] > 1
    raw = c.get(f"/api/depth_raw/{j['id']}"); assert raw.headers["x-units"] == "meters" and len(raw.content) == 1920 * 1440 * 4
    m = c.post("/api/measure", data=dict(job_id=j["id"], u1=700, v1=1100, u2=1500, v2=1000)).json(); assert m["point_to_point"]["m"] > 0 and "disclaimer" in m
    assert c.post("/api/measure", data=dict(job_id=j["id"], u1=100, v1=50, u2=1500, v2=1000)).status_code == 422
    z = c.get(f"/api/export/{j['id']}"); assert z.headers["content-type"] == "application/zip" and len(z.content) > 1e6
