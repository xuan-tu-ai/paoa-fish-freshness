"""Eye detector: Faster R-CNN with a MobileNetV3-Large FPN backbone, one class (eye)."""

from __future__ import annotations

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.transforms.functional import to_tensor


def build_detector() -> torch.nn.Module:
    return fasterrcnn_mobilenet_v3_large_fpn(num_classes=2, min_size=320, max_size=640)


def load_detector(weights: str, device: str = "cuda") -> torch.nn.Module:
    model = build_detector()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def detect(model: torch.nn.Module, img: Image.Image,
           device: str = "cuda") -> tuple[list[float], float]:
    """Highest-scoring eye box (x0, y0, x1, y1) in pixels and its score; the whole image if none."""
    out = model([to_tensor(img).to(device)])[0]
    if len(out["boxes"]):
        return out["boxes"][0].tolist(), float(out["scores"][0])
    w, h = img.size
    return [0.0, 0.0, float(w), float(h)], 0.0
