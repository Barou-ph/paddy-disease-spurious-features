"""Does the model look at the lesion? Compare Grad-CAM with human lesion masks.

Input: an annotation set made by scripts/make_annotation_set.py whose images
were annotated with LabelMe (one JSON next to each image, shapes labelled
"lesion"; polygon, rectangle and circle shapes are read).

For every annotated image the Grad-CAM of the PREDICTED class is computed (it
explains the decision the model actually took), then:

    lesion_frac     share of the image covered by the annotated lesion
    cam_mass_in     share of the total CAM energy inside the lesion
    top10_in        share of the 10% hottest pixels that lie inside the lesion
    enrich_mass     cam_mass_in / lesion_frac     (1.0 = chance)
    enrich_top10    top10_in    / lesion_frac     (1.0 = chance)
    point_hit       1 if the hottest pixel lies inside the lesion

Enrichment is the key number: it is 1 when the model's attention ignores where
the lesion is, and above 1 when it concentrates on the lesion, independently of
how large the lesion is. Results are split by prediction correctness
(from key.csv) so that "attends to the lesion when right, elsewhere when wrong"
can be tested, with a bootstrap 95% interval on every group mean.

Images where the annotators drew nothing (no visible lesion) are listed and
left out of the overlap statistics.

Example:
    python scripts/lesion_overlap.py --split variety \
        --checkpoint C:/.../baseline_variety/best.pt \
        --annotation-dir annotation_set \
        --image-root D:/Assignment/paddy-disease-classification/train_images --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.device import get_device
from src.core.seed import set_seed
from src.data.transforms import build_transforms, resolve_image_size
from src.models.factory import build_model
from src.visualization.gradcam import GradCAM, overlay


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True, choices=["variety", "age_old", "age_young"])
    p.add_argument("--annotation-dir", default="annotation_set")
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--top-fraction", type=float, default=0.10)
    p.add_argument("--output-dir", default="reports/lesion")
    p.add_argument("--tag")
    return p.parse_args()


def labelme_mask(data: dict) -> np.ndarray:
    """Boolean (H, W) mask of all annotated shapes of a LabelMe JSON."""
    h, w = int(data["imageHeight"]), int(data["imageWidth"])
    mask = np.zeros((h, w), dtype=np.uint8)
    for shape in data.get("shapes", []):
        pts = np.array(shape["points"], dtype=np.float32)
        kind = shape.get("shape_type", "polygon")
        if kind == "rectangle" and len(pts) >= 2:
            (x1, y1), (x2, y2) = pts[0], pts[1]
            cv2.rectangle(mask, (int(round(min(x1, x2))), int(round(min(y1, y2)))),
                          (int(round(max(x1, x2))), int(round(max(y1, y2)))), 1, -1)
        elif kind == "circle" and len(pts) >= 2:
            centre, edge = pts[0], pts[1]
            cv2.circle(mask, (int(round(centre[0])), int(round(centre[1]))),
                       int(round(float(np.linalg.norm(edge - centre)))), 1, -1)
        elif len(pts) >= 3:
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def metrics(cam: np.ndarray, mask: np.ndarray, top_fraction: float) -> dict:
    lesion_frac = float(mask.mean())
    total = float(cam.sum())
    mass_in = float(cam[mask].sum() / total) if total > 0 else float("nan")
    k = max(1, int(round(top_fraction * cam.size)))
    order = np.argsort(cam.ravel())[::-1][:k]
    top_in = float(mask.ravel()[order].mean())
    peak = np.unravel_index(int(cam.argmax()), cam.shape)
    return {
        "lesion_frac": lesion_frac,
        "cam_mass_in": mass_in,
        "top_in": top_in,
        "enrich_mass": mass_in / lesion_frac if lesion_frac > 0 else float("nan"),
        "enrich_top": top_in / lesion_frac if lesion_frac > 0 else float("nan"),
        "point_hit": float(mask[peak]),
    }


def boot_ci(values, rng, n=4000):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return [float("nan")] * 3
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return [round(float(v.mean()), 3), round(float(np.percentile(means, 2.5)), 3),
            round(float(np.percentile(means, 97.5)), 3)]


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
    h_in, w_in = (lambda s: s if isinstance(s, tuple) else (s, s))(resolve_image_size(cfg["data"]))
    tf = build_transforms((h_in, w_in), train=False)

    ann = Path(args.annotation_dir)
    if not ann.is_absolute():
        ann = ROOT / ann
    key = pd.read_csv(ann / "key.csv")

    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(device)
    load_checkpoint(ROOT / args.checkpoint, model, device=device)
    model.eval()
    cam = GradCAM(model, model.features[-1])

    out_dir = ROOT / args.output_dir
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for _, r in key.iterrows():
        stem = r["file"] if "file" in key.columns else r["id"]
        jpath = ann / "images" / f"{stem}.json"
        if not jpath.is_file():
            skipped.append((r["id"], "no json (not annotated)"))
            continue
        data = json.loads(jpath.read_text(encoding="utf-8"))
        mask = labelme_mask(data)
        if not mask.any():
            skipped.append((r["id"], "no lesion drawn"))
            continue
        image = Image.open(ann / "images" / f"{stem}.jpg").convert("RGB")
        if image.size != (mask.shape[1], mask.shape[0]):
            raise SystemExit(f"{r['id']}: mask {mask.shape} does not match image {image.size}")
        heat, _, _ = cam(tf(image).to(device))
        mask_in = cv2.resize(mask.astype(np.uint8), (w_in, h_in),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        rec = {"id": r["id"], "label": r["label"], "pred": r["pred"],
               "correct": bool(r["correct"])}
        rec.update(metrics(heat, mask_in, args.top_fraction))
        rows.append(rec)

        vis = np.asarray(overlay(image.resize((w_in, h_in)), heat))
        contours, _ = cv2.findContours(mask_in.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        vis = cv2.drawContours(np.array(vis), contours, -1, (255, 255, 255), 2)
        tag = "ok" if rec["correct"] else "wrong"
        Image.fromarray(vis).save(out_dir / "overlays" / f"{r['id']}_{r['label']}_{tag}.jpg")
    cam.close()

    df = pd.DataFrame(rows)
    tag = args.tag or args.split
    df.to_csv(out_dir / f"{tag}_per_image.csv", index=False)
    summary = {"split": args.split, "checkpoint": args.checkpoint,
               "top_fraction": args.top_fraction, "annotated": len(df),
               "skipped": skipped, "groups": {}}
    if len(df):
        groups = {"all": df, "correct": df[df["correct"]], "wrong": df[~df["correct"]]}
        for name, g in groups.items():
            summary["groups"][name] = {
                "n": len(g),
                "lesion_frac_mean": round(float(g["lesion_frac"].mean()), 3) if len(g) else None,
                "enrich_mass_mean_ci": boot_ci(g["enrich_mass"], rng),
                "enrich_top_mean_ci": boot_ci(g["enrich_top"], rng),
                "point_hit_rate": round(float(g["point_hit"].mean()), 3) if len(g) else None,
            }
        by_class = df.groupby("label").agg(
            n=("id", "count"), enrich_top=("enrich_top", "mean"),
            point_hit=("point_hit", "mean"), correct=("correct", "mean")).round(3)
        summary["by_class"] = by_class.reset_index().to_dict("records")
    (out_dir / f"{tag}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
