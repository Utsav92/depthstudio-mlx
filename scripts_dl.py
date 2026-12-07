import sys, json
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
which = sys.argv[1]
if which == "nyu":
    files = sorted(f for f in api.list_repo_files("ema-ioana-xyz/nyu-v2-geonet-test", repo_type="dataset") if f.endswith(".mat"))
    sub = files[::6]
    for i, f in enumerate(sub):
        hf_hub_download("ema-ioana-xyz/nyu-v2-geonet-test", f, repo_type="dataset", local_dir="data/nyu")
    json.dump(sub, open("data/nyu/subset.json", "w")); print("nyu", len(sub), "of", len(files))
else:
    for f in ["kitti_eigen_split_test.tar", "gt_depths.npy"]:
        hf_hub_download("exander/kitti-depth-gt", f, repo_type="dataset", local_dir="data/kitti")
    print("kitti done")
