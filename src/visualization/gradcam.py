"""Grad-CAM for the shared EfficientNet-B0 model (no extra dependencies)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on one convolutional layer.

    Usage:
        cam = GradCAM(model, model.features[-1])
        heatmap, pred, conf = cam(image_tensor)          # explains the predicted class
        heatmap, pred, conf = cam(image_tensor, target=3) # explains class 3
        cam.close()

    ``heatmap`` is a float32 array in [0, 1] with the input's height and width.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model.eval()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __call__(self, image: torch.Tensor, target: int | None = None):
        """image: normalised tensor of shape (3, H, W) or (1, 3, H, W)."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        height, width = image.shape[-2:]

        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            image = image.clone().requires_grad_(True)
            logits = self.model(image)
            probs = logits.softmax(dim=1)[0].detach()
            pred = int(probs.argmax())
            class_idx = pred if target is None else int(target)
            logits[0, class_idx].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam - cam.min()
        peak = cam.max()
        if peak > 0:
            cam = cam / peak
        return cam.cpu().numpy().astype(np.float32), pred, float(probs[pred])


def gradcam_batch(cam: GradCAM, images: torch.Tensor, targets: torch.Tensor | None = None):
    """Grad-CAM for a batch (B, 3, H, W). Returns (heatmaps (B,H,W), preds (B,), confs (B,)).

    Samples are independent in eval mode, so backpropagating the sum of the
    selected logits gives each sample its own gradient.
    """
    model = cam.model
    height, width = images.shape[-2:]
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        images = images.clone().requires_grad_(True)
        logits = model(images)
        probs = logits.softmax(dim=1).detach()
        preds = probs.argmax(dim=1)
        chosen = preds if targets is None else targets.to(preds.device)
        logits.gather(1, chosen[:, None]).sum().backward()

    weights = cam._gradients.mean(dim=(2, 3), keepdim=True)
    maps = F.relu((weights * cam._activations).sum(dim=1, keepdim=True))
    maps = F.interpolate(maps, size=(height, width), mode="bilinear", align_corners=False)[:, 0]
    flat = maps.flatten(1)
    flat = flat - flat.min(dim=1, keepdim=True).values
    peak = flat.max(dim=1, keepdim=True).values.clamp_min(1e-12)
    maps = (flat / peak).view(-1, height, width)
    confs = probs.gather(1, preds[:, None])[:, 0]
    return maps.cpu(), preds.cpu(), confs.cpu()


def _jet(values: np.ndarray) -> np.ndarray:
    """Small jet-style colormap, returns uint8 RGB with shape (..., 3)."""
    r = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0,1] heatmap over a PIL image of the same size."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    colored = _jet(heatmap).astype(np.float32)
    blended = (1 - alpha) * base + alpha * colored
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def border_mass(heatmap: np.ndarray, margin: float = 0.25) -> float:
    """Share of total CAM energy that falls in the outer frame of the image.

    The frame is the area outside the central (1 - 2*margin) window, i.e. 75%
    of the pixels for margin=0.25. A value near 0.75 means the CAM is spread
    uniformly; larger means the model attends to the borders. Photos are
    usually framed around the plant, so this is only a coarse proxy for
    "looks at the background". Always check it against the overlays.
    """
    total = float(heatmap.sum())
    if total <= 0:
        return float("nan")
    h, w = heatmap.shape
    top, left = int(h * margin), int(w * margin)
    centre = heatmap[top : h - top, left : w - left].sum()
    return float(1.0 - centre / total)
