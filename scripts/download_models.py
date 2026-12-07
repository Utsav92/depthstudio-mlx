"""Download model weights. Licences: Depth Pro / Depth Pro 2 / Core ML / MLX derivative = Apple AMLR (research, non-commercial);
UniDepth = CC BY-NC 4.0; Depth Anything V2 Metric Small = Apache-2.0, Base/Large = CC BY-NC 4.0; torchvision Mask R-CNN weights = BSD-3 code, COCO-trained.
Usage: download_models.py [--all] [--large] [--baselines]  (default: Depth Pro 2 S+B, FoV, MLX-B, detector)"""
import sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--large", action="store_true", help="also Depth Pro 2 L (1.3 GB)"); ap.add_argument("--baselines", action="store_true", help="Depth Pro v1 (1.9 GB), DAv2 metric, UniDepth V2"); ap.add_argument("--coreml", action="store_true"); a = ap.parse_args()
from depth_pro_2.model import PRESETS, resolve_checkpoint
for n in ["depthpro2-s", "depthpro2-b"] + (["depthpro2-l"] if a.large else []):
    c = PRESETS[n]; print("fetch", n); resolve_checkpoint(c.checkpoint_uri); c.fov_checkpoint_uri and resolve_checkpoint(c.fov_checkpoint_uri)
from huggingface_hub import snapshot_download
print("fetch MLX Depth Pro 2 B"); snapshot_download("nativ-community/DepthPro2-B")
if a.coreml or a.baselines: print("fetch Core ML B"); snapshot_download("apple/DepthPro2-coreml", allow_patterns=["depthpro2-b_w4.mlpackage/*", "depthpro2-fov_512x896.mlpackage/*", "LICENSE"])
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights; print("fetch detector"); maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
if a.baselines:
    for r in ["apple/DepthPro-hf"] + [f"depth-anything/Depth-Anything-V2-Metric-{s}-{z}-hf" for s in ("Indoor", "Outdoor") for z in ("Small", "Base")] + ["lpiccinelli/unidepth-v2-vitb14"]: print("fetch", r); snapshot_download(r)
print("done")
