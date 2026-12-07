"""Object detection + segmentation (torchvision Mask R-CNN, COCO) and robust per-object depth.
Detection confidence is NOT depth accuracy; they are reported separately."""
from __future__ import annotations
import numpy as np, torch
from . import measure as Ms
KEEP = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "bench", "chair", "couch", "bed", "dining table", "tv", "potted plant",
        "refrigerator", "traffic light", "stop sign", "fire hydrant", "toilet", "laptop", "backpack", "suitcase", "oven", "sink", "microwave"}
# COCO has no 'door' class: doors are NOT detected by this model (documented limitation).

class Detector:
    def __init__(self, device="cpu", score=0.5):
        from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
        w = MaskRCNN_ResNet50_FPN_Weights.DEFAULT; self.cats = w.meta["categories"]; self.score = score
        self.dev = torch.device(device); self.m = maskrcnn_resnet50_fpn(weights=w).eval().to(self.dev)

    @torch.inference_mode()
    def detect(self, rgb, depth, K, valid=None):
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.dev)
        out = self.m([x])[0]; res = []
        for b, l, s, m in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(), out["scores"].cpu().numpy(), out["masks"].cpu().numpy()):
            name = self.cats[l]
            if s < self.score or name not in KEEP: continue
            mask = m[0] > 0.5
            res.append(dict(cls=name, detection_confidence=float(s), box=[float(v) for v in b], **object_depth(depth, K, mask, valid)))
        return res

def object_depth(depth, K, mask, valid=None):
    """Robust distance: median over mask pixels with valid depth after eroding the mask to avoid boundary bleed."""
    import cv2
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    m = (inner if inner.sum() > 50 else mask) & np.isfinite(depth) & (depth > 0)
    if valid is not None: m &= valid
    if m.sum() < 10: return dict(depth_median_m=None, depth_p10_m=None, depth_p90_m=None, mask_pixels=int(mask.sum()))
    d = depth[m]
    return dict(depth_median_m=float(np.median(d)), depth_p10_m=float(np.percentile(d, 10)), depth_p90_m=float(np.percentile(d, 90)),
                depth_iqr_m=float(np.percentile(d, 75) - np.percentile(d, 25)), mask_pixels=int(mask.sum()), size=Ms.object_size(depth, K, m))
