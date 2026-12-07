"""Grayscale eye features of frozen backbones: mean patch token in the eye box and a 1.5x box."""

from __future__ import annotations

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

BACKBONES = {
    "dinov2_l": ("timm", "vit_large_patch14_reg4_dinov2.lvd142m", 224),
    "dinov2_g": ("timm", "vit_giant_patch14_reg4_dinov2.lvd142m", 224),
    "dinov3_l": ("timm", "vit_large_patch16_dinov3.lvd1689m", 320),
    "pe_l": ("timm", "vit_pe_spatial_large_patch14_448.fb", 448),
    "radio_l": ("hf", "nvidia/C-RADIOv3-L", 448),
}
RADIO_REVISION = "9d0413465e8a91e67bbf2c1ad342815478d1b906"
LUMA = (0.299, 0.587, 0.114)
BOX_FACTORS = {"mean_eye": 1.0, "mean_eye15": 1.5}


def load_backbone(name: str) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    """Frozen backbone in eval mode with its input mean and std, shape (1, 3, 1, 1)."""
    kind, model_id, size = BACKBONES[name]
    if kind == "hf":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(model_id, trust_remote_code=True, revision=RADIO_REVISION)
        return m.float().eval(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    m = timm.create_model(model_id, pretrained=True, num_classes=0, img_size=size).float().eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    return m, mean, torch.tensor(cfg["std"]).view(1, 3, 1, 1)


def eye_masks(boxes: np.ndarray, grid: int, factor: float) -> np.ndarray:
    """Patches whose centre lies inside the box scaled by factor; the nearest patch if none."""
    c = (np.arange(grid) + 0.5) / grid
    cx, cy = np.meshgrid(c, c)
    out = np.zeros((len(boxes), grid * grid), bool)
    for n, (x0, y0, x1, y1) in enumerate(boxes):
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = factor * (x1 - x0) / 2, factor * (y1 - y0) / 2
        m = (np.abs(cx - mx) <= hw) & (np.abs(cy - my) <= hh)
        if not m.any():
            m.flat[np.argmin((cx - mx) ** 2 + (cy - my) ** 2)] = True
        out[n] = m.ravel()
    return out


def patch_tokens(name: str, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if BACKBONES[name][0] == "hf":
        return model(x)[1].float()
    return model.forward_features(x).float()[:, model.num_prefix_tokens:]


def gray_pil(images: np.ndarray, size: int) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(im).convert("L").resize((size, size), Image.BICUBIC)
                                .convert("RGB")) for im in images])


@torch.no_grad()
def extract(name: str, backbone: tuple, images: np.ndarray, boxes: np.ndarray,
            device: str = "cuda") -> dict:
    """Features of uint8 (n, 448, 448, 3) images with eye boxes as fractions of the image.

    DINOv2-L is resized on the GPU (bicubic, antialiased), converted to luma and stored in float16;
    the other backbones convert to gray and resize with PIL and are stored in float32.
    """
    model, mean, std = backbone
    model.to(device)
    mean, std = mean.to(device), std.to(device)
    size = BACKBONES[name][2]
    on_gpu = name == "dinov2_l"
    bs = 32 if on_gpu else 16
    boxes = np.asarray(boxes, np.float32 if on_gpu else np.float64)
    out = {k: [] for k in BOX_FACTORS}
    for s in range(0, len(images), bs):
        batch = np.asarray(images[s:s + bs])
        if on_gpu:
            x = torch.from_numpy(batch.copy()).permute(0, 3, 1, 2).float().to(device) / 255
            x = F.interpolate(x, size=(size, size), mode="bicubic", antialias=True,
                              align_corners=False).clamp(0, 1)
            luma = torch.tensor(LUMA, device=device)[None, :, None, None]
            x = (x * luma).sum(1, True).repeat(1, 3, 1, 1)
        else:
            x = torch.from_numpy(gray_pil(batch, size)).to(device).permute(0, 3, 1, 2).float() / 255
        tok = patch_tokens(name, model, (x - mean) / std)
        grid = int(round(tok.shape[1] ** 0.5))
        assert grid * grid == tok.shape[1], tok.shape
        if on_gpu:
            tok = tok.cpu()
        for k, f in BOX_FACTORS.items():
            m = torch.from_numpy(eye_masks(boxes[s:s + bs], grid, f)).float().to(tok.device)
            den = m.sum(1, keepdim=True).clamp(min=1) if on_gpu else m.sum(1, keepdim=True)
            out[k].append(((tok * m[..., None]).sum(1) / den).cpu().numpy())
    dtype = np.float16 if on_gpu else np.float32
    return {k: np.concatenate(v).astype(dtype) for k, v in out.items()}
