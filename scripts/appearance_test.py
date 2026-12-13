"""Appearance test: which image properties does the model depend on?

Each test image is re-classified after one change to its appearance. Compare
the drop of macro-F1 on `test` (seen domain) and `test_ood` (held-out domain):

    grayscale      colour removed, shape/texture kept
    hue_shift      colours rotated by half the hue circle (structure kept)
    blur           fine texture removed (gaussian), colour/shape kept
    dark, bright   brightness x0.6 / x1.5 (lighting)
    low_contrast   contrast x0.5
    blur_outside   everything outside the central rectangle (half of the area)
                   blurred: the border/background is less informative
    blur_centre    the central half blurred instead (control for blur_outside)

How to read it: a property matters for the model when its change costs a lot of
F1. If grayscale/hue_shift cost much more on test_ood than on test, colour is
a likely part of the OOD gap; if blur_outside costs little but blur_centre
costs much, the model reads the centre (the plant) rather than the background.
This is a probe of dependence, not proof of a shortcut: a model can depend on
colour legitimately (disease lesions are coloured).

Example:
    python scripts/appearance_test.py --split variety \
        --checkpoint experiments/runs/baseline_variety/best.pt \
        --image-root D:/Assignment/paddy-disease-classification/train_images --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch
from torchvision.transforms import functional as TF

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

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def centre_mask(h: int, w: int, area: float = 0.5) -> torch.Tensor:
    """Boolean (H,W) mask of a centred rectangle covering `area` of the image."""
    sh, sw = int(round(h * area ** 0.5)), int(round(w * area ** 0.5))
    top, left = (h - sh) // 2, (w - sw) // 2
    m = torch.zeros(h, w, dtype=torch.bool)
    m[top:top + sh, left:left + sw] = True
    return m


def perturbations(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """x: (B,3,H,W) in [0,1]. Returns name -> changed images in [0,1]."""
    h, w = x.shape[-2:]
    centre = centre_mask(h, w).to(x.device)[None, None]
    blurred = TF.gaussian_blur(x, kernel_size=[61, 61], sigma=[20.0, 20.0])
    return {
        "original": x,
        "grayscale": TF.rgb_to_grayscale(x, num_output_channels=3),
        "hue_shift": TF.adjust_hue(x, 0.5),
        "blur": TF.gaussian_blur(x, kernel_size=[15, 15], sigma=[4.0, 4.0]),
        "dark": (x * 0.6).clamp(0, 1),
        "bright": (x * 1.5).clamp(0, 1),
        "low_contrast": TF.adjust_contrast(x, 0.5),
        "blur_outside": torch.where(centre, x, blurred),
        "blur_centre": torch.where(centre, blurred, x),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True,
                   choices=["random", "variety", "age_old", "age_young"])
    p.add_argument("--subsets", nargs="+", default=["test", "test_ood"])
    p.add_argument("--max-samples", type=int, default=800,
                   help="Random subsample per subset (0 = all).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default="reports/appearance")
    p.add_argument("--tag", help="Name used in output files (default: split).")
    return p.parse_args()


@torch.no_grad()
def run_subset(model, ds, args, device, seed) -> pd.DataFrame:
    if args.max_samples and len(ds) > args.max_samples:
        ds.df = ds.df.sample(n=args.max_samples, random_state=seed).reset_index(drop=True)
    loader = build_dataloader(ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    mean, std = MEAN.to(device), STD.to(device)
    rows = []
    for step, batch in enumerate(loader):
        x = (batch["image"].to(device) * std + mean).clamp(0, 1)  # back to [0,1]
        preds = {name: model((img - mean) / std).argmax(1).cpu()
                 for name, img in perturbations(x).items()}
        for i in range(x.shape[0]):
            rec = {"index": int(batch["index"][i]), "label": int(batch["label"][i])}
            rec.update({f"pred_{k}": int(v[i]) for k, v in preds.items()})
            rows.append(rec)
        if (step + 1) % 10 == 0:
            print(f"  {len(rows)} images", flush=True)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    out = {"n": len(df)}
    base = None
    for col in [c for c in df.columns if c.startswith("pred_")]:
        name = col[len("pred_"):]
        m = compute_metrics(df["label"], df[col])
        out[f"{name}_f1"] = round(m["f1_macro"], 4)
        out[f"{name}_acc"] = round(m["accuracy"], 4)
        if name == "original":
            base = m["f1_macro"]
        else:
            out[f"{name}_f1_drop"] = round(base - m["f1_macro"], 4)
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
    device = get_device(cfg)
    size = resolve_image_size(cfg["data"])
    datasets = build_split_datasets(cfg, eval_transform=build_transforms(size, train=False))

    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(device)
    load_checkpoint(ROOT / args.checkpoint, model, device=device)
    model.eval()

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.split
    summary = {}
    for subset in args.subsets:
        if subset not in datasets:
            print(f"skip {subset}: not in this split")
            continue
        print(f"[{tag}/{subset}]", flush=True)
        df = run_subset(model, datasets[subset], args, device, seed)
        df.to_csv(out_dir / f"{tag}_{subset}_predictions.csv", index=False)
        summary[subset] = summarise(df)
        print(json.dumps(summary[subset], indent=2), flush=True)

    meta = {"split": args.split, "checkpoint": args.checkpoint,
            "max_samples": args.max_samples, "seed": seed, "results": summary}
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
