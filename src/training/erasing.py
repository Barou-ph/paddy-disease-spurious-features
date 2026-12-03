"""Evidence-erasing augmentation, applied to training batches only.

Motivation (see the analysis report): the baseline relies on a narrow image
region -- deleting its Grad-CAM hot spot costs far more accuracy than deleting
an equal random area -- and it is very fragile to local occlusion. Erasing the
region the model currently relies on forces it to find more of the disease
evidence elsewhere in the image (adversarial erasing / Hide-and-Seek idea).
Only images and labels are used; no metadata.

Modes
    cam      erase the hottest `area` fraction of the Grad-CAM of the TRUE class
    random   erase a random square of the same area (the ablation control)

Erased pixels are set to 0 after normalisation (= the ImageNet mean colour).
The evaluation scripts occlude with a blurred copy instead, so the training
fill does not coincide with the measuring fill.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class BatchEraser:
    def __init__(self, model, mode: str = "cam", p: float = 0.5,
                 area_min: float = 0.03, area_max: float = 0.12,
                 target_layer=None, seed: int = 0):
        if mode not in ("cam", "random"):
            raise ValueError(f"mode must be 'cam' or 'random', got {mode!r}")
        self.model = model
        self.mode = mode
        self.p = float(p)
        self.area_min = float(area_min)
        self.area_max = float(area_max)
        self.target_layer = target_layer if target_layer is not None else model.features[-1]
        self.gen = torch.Generator().manual_seed(seed)

    # -- masks -----------------------------------------------------------
    def _areas(self, n: int) -> torch.Tensor:
        u = torch.rand(n, generator=self.gen)
        return self.area_min + (self.area_max - self.area_min) * u

    def _random_square(self, n: int, h: int, w: int, areas: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(n, h, w, dtype=torch.bool)
        for i in range(n):
            sh = max(1, int(round(h * math.sqrt(float(areas[i])))))
            sw = max(1, int(round(w * math.sqrt(float(areas[i])))))
            top = int(torch.randint(0, h - sh + 1, (1,), generator=self.gen))
            left = int(torch.randint(0, w - sw + 1, (1,), generator=self.gen))
            mask[i, top:top + sh, left:left + sw] = True
        return mask

    def _cam(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Grad-CAM of the true class, shape (n, H, W). Model is put in eval mode."""
        model = self.model
        was_training = model.training
        model.eval()
        store = {}
        handle = self.target_layer.register_forward_hook(
            lambda _m, _i, out: store.__setitem__("act", out))
        try:
            with torch.enable_grad():
                logits = model(images)
                score = logits.gather(1, labels[:, None]).sum()
                grads = torch.autograd.grad(score, store["act"])[0]
        finally:
            handle.remove()
            model.train(was_training)
        act = store["act"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        return F.interpolate(cam, size=images.shape[-2:], mode="bilinear",
                             align_corners=False)[:, 0]

    @staticmethod
    def _hottest(cam: torch.Tensor, areas: torch.Tensor) -> torch.Tensor:
        n, h, w = cam.shape
        flat = cam.flatten(1)
        order = flat.argsort(dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(h * w, device=cam.device).expand(n, -1))
        k = (areas.to(cam.device) * h * w).round().clamp_min(1).long()
        return (ranks < k[:, None]).view(n, h, w)

    # -- call ------------------------------------------------------------
    def __call__(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        n, _, h, w = images.shape
        chosen = (torch.rand(n, generator=self.gen) < self.p).nonzero(as_tuple=True)[0]
        if len(chosen) == 0:
            return images
        idx = chosen.to(images.device)
        areas = self._areas(len(chosen))

        if self.mode == "cam":
            cam = self._cam(images[idx].detach(), labels[idx])
            mask = self._hottest(cam, areas)
        else:
            mask = self._random_square(len(chosen), h, w, areas).to(images.device)

        out = images.clone()
        out[idx] = torch.where(mask[:, None], torch.zeros_like(out[idx]), out[idx])
        return out


def build_batch_eraser(model, cfg: dict):
    """BatchEraser from cfg['augmentation'], or None when disabled."""
    aug = cfg.get("augmentation") or {}
    mode = str(aug.get("method", "none")).lower()
    if mode in ("none", ""):
        return None
    return BatchEraser(
        model,
        mode=mode,
        p=float(aug.get("p", 0.5)),
        area_min=float(aug.get("area_min", 0.03)),
        area_max=float(aug.get("area_max", 0.12)),
        seed=int(cfg.get("seed", 42)),
    )
