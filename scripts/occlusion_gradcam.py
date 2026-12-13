"""Hot-region occlusion test: does the model rely on what Grad-CAM highlights?

For every image the Grad-CAM of the predicted class is computed, then a region
covering a fraction f of the pixels is replaced by a strongly blurred copy of
the same image and the image is re-classified:

    delete_hot      the f hottest pixels (what Grad-CAM says matters)
    delete_cold     the f coldest pixels (control: least relevant region)
    delete_random   a random square covering f of the image (control)

If the model relies on the highlighted region, delete_hot must hurt clearly
more than delete_random and delete_cold at the same f. Compare test with
test_ood. Several small fractions are used on purpose: this model is so
fragile to occlusion that f=0.25 already breaks every condition equally
(measured: random 25% blur takes accuracy from 0.98 to 0.19), which says
nothing about where the model looks.

Example:
    python scripts/occlusion_gradcam.py --split variety \
        --checkpoint experiments/runs/baseline_variety/best.pt \
        --image-root D:/.../train_images --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torchvision.transforms.functional import gaussian_blur

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.device import get_device
from src.core.seed import set_seed
from src.data.dataloader import build_dataloader
from src.data.paddy import build_split_datasets
from src.data.transforms import build_transforms, resolve_image_size
from src.evaluation.metrics import compute_metrics
from src.models.factory import build_model
from src.visualization.gradcam import GradCAM, gradcam_batch

KINDS = ("delete_hot", "delete_cold", "delete_random")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True,
                   choices=["random", "variety", "age_old", "age_young"])
    p.add_argument("--subsets", nargs="+", default=["test", "test_ood"])
    p.add_argument("--fractions", type=float, nargs="+", default=[0.02, 0.05, 0.10],
                   help="Shares of pixels to occlude.")
    p.add_argument("--max-samples", type=int, default=800,
                   help="Random subsample per subset (0 = all).")
    p.add_argument("--fill", choices=["blur", "mean"], default="blur",
                   help="What replaces the occluded pixels.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default="reports/occlusion")
    return p.parse_args()


def hot_mask(heat: torch.Tensor, fraction: float, cold: bool = False) -> torch.Tensor:
    """Boolean (B,H,W) mask of each image's `fraction` hottest (or coldest) pixels.

    Ranked by index so exactly k pixels are selected even when the CAM has ties
    (large zero areas), which would otherwise over-select.
    """
    flat = heat.flatten(1)
    k = max(1, int(round(fraction * flat.shape[1])))
    order = flat.argsort(dim=1, descending=not cold)[:, :k]
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask.scatter_(1, order, True)
    return mask.view_as(heat)


def random_patch_mask(batch: int, height: int, width: int, fraction: float,
                      rng: np.random.Generator) -> torch.Tensor:
    side_h = max(1, int(round(height * fraction ** 0.5)))
    side_w = max(1, int(round(width * fraction ** 0.5)))
    mask = torch.zeros(batch, height, width, dtype=torch.bool)
    for i in range(batch):
        top = int(rng.integers(0, height - side_h + 1))
        left = int(rng.integers(0, width - side_w + 1))
        mask[i, top : top + side_h, left : left + side_w] = True
    return mask


@torch.no_grad()
def classify(model, images: torch.Tensor) -> torch.Tensor:
    return model(images).argmax(dim=1).cpu()


def run_subset(model, cam, ds, args, device, rng, seed) -> pd.DataFrame:
    if args.max_samples and len(ds) > args.max_samples:
        ds.df = ds.df.sample(n=args.max_samples, random_state=seed).reset_index(drop=True)

    loader = build_dataloader(ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    rows = []
    for step, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"]
        b, _, h, w = images.shape

        heat, pred0, conf0 = gradcam_batch(cam, images)

        if args.fill == "blur":
            fill = gaussian_blur(images, kernel_size=[61, 61], sigma=[20.0, 20.0])
        else:
            fill = torch.zeros_like(images)  # 0 when normalised == ImageNet mean

        preds = {"original": pred0}
        for frac in args.fractions:
            masks = {
                "delete_hot": hot_mask(heat, frac),
                "delete_cold": hot_mask(heat, frac, cold=True),
                "delete_random": random_patch_mask(b, h, w, frac, rng),
            }
            for kind, mask in masks.items():
                occluded = torch.where(mask.to(device)[:, None], fill, images)
                preds[f"{kind}@{frac}"] = classify(model, occluded)

        for i in range(b):
            rec = {"index": int(batch["index"][i]), "label": int(labels[i]),
                   "conf_original": float(conf0[i])}
            for name, values in preds.items():
                rec[f"pred_{name}"] = int(values[i])
            rows.append(rec)
        if (step + 1) % 10 == 0:
            print(f"  {len(rows)} images", flush=True)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, fractions) -> dict:
    names = ["original"] + [f"{k}@{f}" for f in fractions for k in KINDS]
    out = {"n": len(df)}
    for name in names:
        m = compute_metrics(df["label"], df[f"pred_{name}"])
        out[f"{name}_acc"] = round(m["accuracy"], 4)
        out[f"{name}_f1"] = round(m["f1_macro"], 4)
    return out


def main():
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    cfg["data"]["split"] = args.split
    if args.image_root:
        cfg["data"]["image_root"] = args.image_root
    if args.device:
        cfg["device"] = args.device

    seed = int(cfg["seed"])
    set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))
    rng = np.random.default_rng(seed)
    device = get_device(cfg)
    size = resolve_image_size(cfg["data"])

    datasets = build_split_datasets(cfg, eval_transform=build_transforms(size, train=False))

    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(device)
    load_checkpoint(ROOT / args.checkpoint, model, device=device)
    model.eval()
    cam = GradCAM(model, model.features[-1])

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for subset in args.subsets:
        if subset not in datasets:
            print(f"skip {subset}: not in this split")
            continue
        print(f"[{args.split}/{subset}]", flush=True)
        df = run_subset(model, cam, datasets[subset], args, device, rng, seed)
        df.to_csv(out_dir / f"{args.split}_{subset}_predictions.csv", index=False)
        summary[subset] = summarise(df, args.fractions)
        print(json.dumps(summary[subset], indent=2), flush=True)

    meta = {"split": args.split, "fractions": args.fractions,
            "fill": args.fill, "max_samples": args.max_samples, "seed": seed, "results": summary}
    (out_dir / f"{args.split}_summary.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    cam.close()


if __name__ == "__main__":
    main()
