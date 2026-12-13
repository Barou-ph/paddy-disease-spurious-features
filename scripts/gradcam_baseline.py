"""Grad-CAM of a trained baseline checkpoint.

Example:
    python scripts/gradcam_baseline.py --split variety --subset test_ood \
        --checkpoint experiments/runs/baseline_variety/best.pt \
        --per-class 4 --output-dir reports/gradcam/variety_test_ood

Writes, per class, a grid of [original | Grad-CAM overlay] rows plus
gradcam_samples.csv (true label, prediction, confidence, border_mass,
variety, age, meta_aligned when present).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.device import get_device
from src.core.seed import set_seed
from src.data.paddy import CLASSES, build_split_datasets
from src.data.transforms import build_transforms, resolve_image_size
from src.models.factory import build_model
from src.visualization.gradcam import GradCAM, border_mass, overlay


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["random", "variety", "age_old", "age_young"])
    p.add_argument("--subset", default="test", help="test, test_ood, val ...")
    p.add_argument("--per-class", type=int, default=4)
    p.add_argument("--only-errors", action="store_true",
                   help="Keep only misclassified samples.")
    p.add_argument("--image-root", help="Override data.image_root.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default="reports/gradcam")
    return p.parse_args()


def tile(image: Image.Image, heatmap, text: str) -> Image.Image:
    """Original on top of its overlay, with a caption bar."""
    cam = overlay(image, heatmap)
    out = Image.new("RGB", (image.width * 2, image.height + 16), "white")
    out.paste(image, (0, 16))
    out.paste(cam, (image.width, 16))
    ImageDraw.Draw(out).text((2, 2), text, fill="black")
    return out


def main():
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    if args.split:
        cfg.setdefault("data", {})["split"] = args.split
    if args.image_root:
        cfg["data"]["image_root"] = args.image_root
    if args.device:
        cfg["device"] = args.device

    set_seed(int(cfg["seed"]), deterministic=bool(cfg.get("deterministic", True)))
    device = get_device(cfg)
    size = resolve_image_size(cfg["data"])  # int or (height, width)
    height, width = (size, size) if isinstance(size, int) else size

    eval_tf = build_transforms(size, train=False)
    datasets = build_split_datasets(cfg, eval_transform=eval_tf)
    if args.subset not in datasets:
        raise ValueError(f"Subset '{args.subset}' not in {sorted(datasets)}")
    ds = datasets[args.subset]

    cfg["model"]["pretrained"] = False  # weights come from the checkpoint
    model = build_model(cfg).to(device)
    load_checkpoint(ROOT / args.checkpoint, model, device=device)
    model.eval()

    # Pick up to --per-class samples per class, reproducibly.
    df = ds.df
    chosen = []
    for label in CLASSES:
        rows = df[df["label"] == label]
        chosen.extend(rows.sample(n=min(len(rows), args.per_class * 3
                                        if args.only_errors else args.per_class),
                                  random_state=int(cfg["seed"])).index.tolist())

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = GradCAM(model, model.features[-1])

    records, tiles = [], {label: [] for label in CLASSES}
    for idx in chosen:
        item = ds[idx]
        true_label = CLASSES[item["label"]]
        if args.only_errors and len(tiles[true_label]) >= args.per_class:
            continue
        heat, pred, conf = cam(item["image"].to(device))
        if args.only_errors and pred == item["label"]:
            continue

        row = ds.df.iloc[idx]
        raw = Image.open(ds._image_path(str(row["image_path"]))).convert("RGB")
        raw = raw.resize((width, height))
        pred_label = CLASSES[pred]
        mass = border_mass(heat)
        tiles[true_label].append(
            tile(raw, heat, f"{true_label[:14]} -> {pred_label[:14]} {conf:.2f}")
        )
        record = {
            "image_path": row["image_path"], "label": true_label,
            "pred": pred_label, "correct": pred == item["label"],
            "confidence": round(conf, 4), "border_mass": round(mass, 4),
        }
        for col in ("variety", "age", "meta_aligned"):
            if col in ds.df.columns:
                record[col] = row[col]
        records.append(record)
    cam.close()

    for label, imgs in tiles.items():
        if not imgs:
            continue
        w, h = imgs[0].size
        grid = Image.new("RGB", (w * 2, h * ((len(imgs) + 1) // 2)), "white")
        for i, img in enumerate(imgs):
            grid.paste(img, ((i % 2) * w, (i // 2) * h))
        grid.save(out_dir / f"{label}.png")

    result = pd.DataFrame(records)
    result.to_csv(out_dir / "gradcam_samples.csv", index=False)
    if not result.empty:
        print(f"Saved {len(result)} samples to {out_dir}")
        print(f"accuracy on shown samples: {result['correct'].mean():.3f}")
        print(f"mean border_mass: {result['border_mass'].mean():.3f} "
              "(0.75 = uniform CAM)")
    else:
        print("No samples selected.")


if __name__ == "__main__":
    main()
