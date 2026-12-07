"""Subset downloads (full datasets will not fit a 24 GB laptop workflow). Respect each dataset's licence/terms.
NYU Depth V2: Eigen test split (654 .mat) from ema-ioana-xyz/nyu-v2-geonet-test, evenly spaced subset (--nyu-step).
KITTI Eigen test split + Monodepth2 gt_depths: exander/kitti-depth-gt; split list from nianticlabs/monodepth2 (KITTI terms: CC BY-NC-SA 3.0).
Not automated (registration / size / licence): ScanNet (ToS form), Hypersim (CC-BY-SA, 1.9 TB), TartanAir, Waymo Open Dataset (licence click-through), ETH3D (large)."""
import argparse, json, subprocess; from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--nyu-step", type=int, default=6); ap.add_argument("--kitti", action="store_true"); a = ap.parse_args()
from huggingface_hub import HfApi, hf_hub_download
D = Path(__file__).resolve().parent.parent / "data"; (D / "nyu").mkdir(parents=True, exist_ok=True)
files = sorted(f for f in HfApi().list_repo_files("ema-ioana-xyz/nyu-v2-geonet-test", repo_type="dataset") if f.endswith(".mat"))[::a.nyu_step]
for f in files: hf_hub_download("ema-ioana-xyz/nyu-v2-geonet-test", f, repo_type="dataset", local_dir=D / "nyu")
json.dump(files, open(D / "nyu" / "subset.json", "w"))
if a.kitti:
    (D / "kitti").mkdir(exist_ok=True)
    for f in ("kitti_eigen_split_test.tar", "gt_depths.npy"): hf_hub_download("exander/kitti-depth-gt", f, repo_type="dataset", local_dir=D / "kitti")
    subprocess.check_call(["curl", "-sL", "https://raw.githubusercontent.com/nianticlabs/monodepth2/master/splits/eigen/test_files.txt", "-o", str(D / "kitti" / "eigen_test_files.txt")])
