"""Dataset loaders. Each sample: dict(name, rgb, gt, valid, f_gt (px or None), min_depth, max_depth, domain)."""
from __future__ import annotations
import json, glob, tarfile, io, numpy as np
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data"

NYU_K = dict(fx=518.8579, fy=519.4696, cx=325.5824, cy=253.7362)   # standard NYU Kinect RGB intrinsics (640x480)

def nyu(root=DATA / "nyu", limit=None):
    """NYU Depth V2, Eigen test split (GeoNet-format .mat), evenly spaced subset in subset.json.
    Valid = Kinect raw-depth mask (no hole-filled pixels) & depth in (0.001,10) & Eigen crop [45:471,41:601].
    NOTE: GT 'depth' is the dataset's inpainted depth; only pixels with a real measurement are scored."""
    import scipy.io as sio
    files = [root / f for f in json.load(open(root / "subset.json"))][:limit]
    for f in files:
        m = sio.loadmat(f)
        gt, mk = m["depth"].T.astype(np.float32), m["mask"].T > 0.5
        crop = np.zeros_like(mk); crop[45:471, 41:601] = True
        valid = mk & crop & (gt > 0.001) & (gt < 10)
        yield dict(name=f"nyu/{f.stem}", rgb=m["img"], gt=gt, valid=valid, f_gt=NYU_K["fx"], min_depth=0.001, max_depth=10.0, domain="indoor")

# KITTI raw calibration (cam2 fx at native resolution) per recording date, from the official calib_cam_to_cam.txt files.
KITTI_FX = {"2011_09_26": 721.5377, "2011_09_28": 707.0493, "2011_09_29": 718.3351, "2011_09_30": 707.0912, "2011_10_03": 718.856}

def kitti(root=DATA / "kitti", limit=None, step=1):
    """KITTI Eigen test split (697 images). GT = projected raw LiDAR from Monodepth2's gt_depths.npy, which is indexed in
    the ORDER OF eigen_test_files.txt (not alphabetical) -> images are mapped by name through that list.
    Valid = GT in (1e-3,80) & Garg crop. f_gt = per-date calibration fx scaled to the image width (native 1242 px)."""
    import cv2
    from PIL import Image
    gt_all = np.load(root / "gt_depths.npy", allow_pickle=True)
    names = [l.split() for l in open(root / "eigen_test_files.txt")]
    with tarfile.open(root / "kitti_eigen_split_test.tar") as tf:
        idx = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}
        for i in list(range(len(names)))[::step][:limit]:
            seq, fr, _ = names[i]; date = seq.split("/")[0]
            rgb = np.array(Image.open(io.BytesIO(tf.extractfile(idx[f"{seq}/image_02/data/{int(fr):010d}.png"]).read())).convert("RGB"))
            gt = np.array(gt_all[i], dtype=np.float32); H, W = gt.shape
            if rgb.shape[:2] != (H, W): rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
            valid = (gt > 1e-3) & (gt < 80)
            crop = np.zeros_like(valid); crop[int(0.40810811 * H):int(0.99189189 * H), int(0.03594771 * W):int(0.96405229 * W)] = True
            yield dict(name=f"kitti/{i:04d}", rgb=rgb, gt=gt, valid=valid & crop, f_gt=KITTI_FX[date] * W / 1242.0, min_depth=1e-3, max_depth=80.0, domain="outdoor", date=date)
