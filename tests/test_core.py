import numpy as np, pytest, json
from PIL import Image
from depthstudio import geometry as G, metrics as M, export as X

K = G.default_intrinsics(64, 48, 50.0)

def test_valid_mask_handles_inf_nan_neg_range():
    d = np.array([[np.inf, np.nan, -1, 0.05], [1, 10, 80, 81]])
    assert G.valid_mask(d).tolist() == [[False]*4, [True, True, True, False]]

def test_backprojection_math_and_roundtrip():
    d = np.full((48, 64), 4.0, np.float32); xyz = G.backproject(d, K)
    assert np.allclose(xyz[..., 2], 4.0)
    u, v = 10, 5
    assert np.isclose(xyz[v, u, 0], (u - K["cx"]) * 4 / 50) and np.isclose(xyz[v, u, 1], (v - K["cy"]) * 4 / 50)
    pts = xyz.reshape(-1, 3); uv = G.project(pts, K)
    gu, gv = np.meshgrid(np.arange(64), np.arange(48))
    assert np.allclose(uv[:, 0], gu.ravel(), atol=1e-3) and np.allclose(uv[:, 1], gv.ravel(), atol=1e-3)

def test_depth_units_metric_plane_distance():
    # fronto-parallel plane at 2 m: two pixels 10 px apart are 10*2/50 = 0.4 m apart
    xyz = G.backproject(np.full((48, 64), 2.0, np.float32), K)
    assert np.isclose(np.linalg.norm(xyz[20, 30] - xyz[20, 40]), 0.4, atol=1e-5)

def test_normals_of_fronto_parallel_plane_and_tilted():
    n = G.surface_normals(G.backproject(np.full((48, 64), 3.0, np.float32), K))
    assert np.allclose(n[10:-10, 10:-10], [0, 0, -1], atol=1e-4)
    u, _ = np.meshgrid(np.arange(64), np.arange(48))
    xyz = G.backproject(3.0 + 0.01 * u.astype(np.float32), K)  # slope in x
    n = G.surface_normals(xyz)[24, 32]
    assert abs(n[0]) > 0.05 and n[2] < 0

def test_f35_to_px_and_fov():
    assert np.isclose(G.f35_to_px(4032, 3024, 26.0), 26 * 5040 / 43.2666, rtol=1e-4)
    assert np.isclose(G.fov_deg(50, 100), 90.0)

def test_point_cloud_excludes_invalid():
    d = np.full((48, 64), 2.0, np.float32); d[:10] = np.inf
    rgb = np.zeros((48, 64, 3), np.uint8); m = G.valid_mask(d)
    p, c = G.point_cloud(d, rgb, K, m)
    assert len(p) == 38 * 64 and np.isfinite(p).all()

def test_discontinuity_detected():
    d = np.full((20, 20), 2.0, np.float32); d[:, 10:] = 6.0
    e = G.depth_discontinuities(d, rel_thresh=0.2)
    assert e[:, 9].all() and not e[:, :8].any()

def test_exif_orientation(tmp_path):
    from depth_pro_2 import load_rgb
    im = Image.new("RGB", (40, 20)); im.putpixel((0, 0), (255, 0, 0))
    ex = Image.Exif(); ex[0x0112] = 6  # rotate 90 CW to display
    p = tmp_path / "a.jpg"; im.save(p, exif=ex, quality=100)
    rgb, f = load_rgb(p)
    assert rgb.shape[:2] == (40, 20) and f is None

def test_exif_focal_length_to_pixels(tmp_path):
    from depth_pro_2 import load_rgb
    im = Image.new("RGB", (400, 300)); ex = Image.Exif()
    ex.get_ifd(0x8769)[0xA405] = 28  # FocalLengthIn35mmFilm
    p = tmp_path / "b.jpg"; im.save(p, exif=ex)
    _, f = load_rgb(p)
    assert np.isclose(f, G.f35_to_px(400, 300, 28), rtol=2e-2)

def test_exports_roundtrip(tmp_path):
    rng = np.random.default_rng(0); d = rng.uniform(0.5, 30, (48, 64)).astype(np.float32); m = np.ones_like(d, bool); d[0, 0] = np.inf; m[0, 0] = False
    X.save_npy(tmp_path / "d.npy", d); assert np.array_equal(np.load(tmp_path / "d.npy"), d, equal_nan=False)
    X.save_exr(tmp_path / "d.exr", d); assert np.array_equal(X.read_exr(tmp_path / "d.exr"), d)
    sc = X.save_png16(tmp_path / "d.png", d, m, 80.0); r = X.load_png16(tmp_path / "d.png", sc["png16_meters_per_unit"])
    assert np.isnan(r[0, 0]) and np.abs(r[m] - d[m]).max() < 80 / 65535 + 1e-6
    rgb = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8); xyz, c = G.point_cloud(d, rgb, K, m)
    X.save_ply(tmp_path / "p.ply", xyz, c); p2, c2 = X.read_ply(tmp_path / "p.ply")
    assert np.allclose(p2, xyz, atol=1e-5) and np.array_equal(c2, c)
    v, col, f = X.grid_mesh(np.full((48, 64), 2.0, np.float32), rgb, K, np.ones((48, 64), bool), stride=2)
    assert len(f) == 2 * 23 * 31 and f.max() < len(v)
    X.save_obj(tmp_path / "m.obj", v, col, f); X.save_glb(tmp_path / "m.glb", v, col, f)
    assert (tmp_path / "m.glb").stat().st_size > 100

def test_mesh_does_not_bridge_depth_gap():
    d = np.full((48, 64), 2.0, np.float32); d[:, 32:] = 20.0
    v, col, f = X.grid_mesh(d, np.zeros((48, 64, 3), np.uint8), K, np.ones((48, 64), bool), stride=1)
    z = v[f][:, :, 2]; assert (z.max(1) - z.min(1)).max() < 1.0

def test_metrics_known_values():
    gt = np.array([[1., 2., 4.]]); pr = np.array([[1.1, 2.0, 2.0]]); m = np.ones_like(gt, bool)
    r = M.depth_metrics(gt, pr, m)
    assert np.isclose(r["absrel"], (0.1 + 0 + 0.5) / 3) and np.isclose(r["rmse"], np.sqrt((0.01 + 0 + 4) / 3))
    assert r["d1"] == pytest.approx(2 / 3) and r["d2"] == pytest.approx(2 / 3) and r["d3"] == pytest.approx(2 / 3)
    assert M.depth_metrics(gt, gt, m)["silog"] == 0
    # scale invariance of SILog, scale variance of AbsRel
    assert np.isclose(M.depth_metrics(gt, gt * 3, m)["silog"], 0, atol=1e-9) and M.depth_metrics(gt, gt * 3, m)["absrel"] == pytest.approx(2)
    assert np.isclose(M.median_scale(gt, gt * 3, m), 1 / 3)

def test_metrics_mask_and_clip():
    gt = np.array([[0., 5., np.nan, 100.]]); assert M.eval_mask(gt, None, 0.001, 80).tolist() == [[False, True, False, False]]
    assert M.clip_pred(np.array([np.inf, np.nan, 0.0, 5]), 0.5, 80).tolist() == [80, 80, 0.5, 5]

def test_boundary_f1_perfect_and_blurred():
    gt = np.full((40, 40), 2.0); gt[:, 20:] = 6.0; m = np.ones_like(gt, bool)
    assert M.boundary_f1(gt, gt, m)["boundary_f1"] == pytest.approx(1.0)
    blur = np.tile(np.linspace(2, 6, 40), (40, 1))
    assert M.boundary_f1(gt, blur, m)["boundary_f1"] < 0.5

def test_chamfer_zero_and_shift():
    a = np.random.default_rng(1).normal(size=(500, 3)); assert M.chamfer(a, a) == 0
    assert M.chamfer(a, a + [1, 0, 0]) > 0.5

def test_temporal_consistency_static_vs_flicker():
    base = np.full((8, 8), 3.0); s = [base] * 4; f = [base * (1.2 if i % 2 else 1) for i in range(4)]
    assert M.temporal_consistency(s) == 0 and M.temporal_consistency(f) > 0.15
