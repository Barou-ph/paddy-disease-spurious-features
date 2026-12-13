"""Pick OOD images for lesion annotation.

Goal: measure directly whether the model looks at the disease. A small set of
`test_ood` images gets lesion regions drawn by people (LabelMe), then
`scripts/lesion_overlap.py` compares them with the model's Grad-CAM.

Selection (so that "attends to lesion" can be compared between right and wrong
predictions on the unseen domain):
  * only classes whose symptoms are localised leaf lesions (default: blast,
    brown_spot, bacterial_leaf_blight, bacterial_leaf_streak, hispa); `normal`
    has no lesion and dead_heart / tungro / panicle blight are not localised;
  * per class, half the images are predicted correctly and half wrongly by the
    checkpoint, drawn at random;
  * images are shuffled and named <disease>_a001.jpg, <disease>_a002.jpg, ...

Blind annotation: the annotators get `annotator_sheet.csv` (file, true disease)
and the images only. The model's prediction and correctness are written to
`key.csv`, which must NOT be shared with them before they finish.

Example:
    python scripts/make_annotation_set.py --split variety \
        --checkpoint C:/.../baseline_variety/best.pt \
        --image-root D:/Assignment/paddy-disease-classification/train_images \
        --device cpu --per-class 12 --output-dir annotation_set
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.device import get_device
from src.core.seed import set_seed
from src.data.dataloader import build_dataloader
from src.data.paddy import LABEL_TO_INDEX, build_split_datasets
from src.data.transforms import build_transforms, resolve_image_size
from src.models.factory import build_model

DEFAULT_CLASSES = ["blast", "brown_spot", "bacterial_leaf_blight",
                   "bacterial_leaf_streak", "hispa"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True, choices=["variety", "age_old", "age_young"])
    p.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    p.add_argument("--per-class", type=int, default=12,
                   help="Images per class (half correct, half wrong when available).")
    p.add_argument("--candidates-per-class", type=int, default=150,
                   help="Random test_ood images per class that are classified to pick from.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default="annotation_set")
    return p.parse_args()


@torch.no_grad()
def predict(model, ds, args, device):
    loader = build_dataloader(ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    preds, confs = [], []
    for batch in loader:
        probs = model(batch["image"].to(device)).softmax(1)
        c, p = probs.max(1)
        preds.append(p.cpu())
        confs.append(c.cpu())
    return torch.cat(preds).numpy(), torch.cat(confs).numpy()


def main():
    args = parse_args()
    unknown = [c for c in args.classes if c not in LABEL_TO_INDEX]
    if unknown:
        raise SystemExit(f"unknown classes {unknown}; choose from {list(LABEL_TO_INDEX)}")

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
    ds = datasets["test_ood"]

    # candidate pool: a random subset of each wanted class
    parts = []
    for cls in args.classes:
        rows = ds.df[ds.df["label"] == cls]
        parts.append(rows.sample(n=min(args.candidates_per_class, len(rows)),
                                 random_state=seed))
    pool = pd.concat(parts).reset_index(drop=True)
    ds.df = pool

    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(device)
    load_checkpoint(ROOT / args.checkpoint, model, device=device)
    model.eval()
    print(f"classifying {len(pool)} candidate images ...", flush=True)
    preds, confs = predict(model, ds, args, device)
    index_to_label = {v: k for k, v in LABEL_TO_INDEX.items()}
    pool["pred"] = [index_to_label[int(p)] for p in preds]
    pool["conf"] = confs
    pool["correct"] = pool["pred"] == pool["label"]

    rng = np.random.default_rng(seed)
    chosen = []
    for cls in args.classes:
        rows = pool[pool["label"] == cls]
        ok, bad = rows[rows["correct"]], rows[~rows["correct"]]
        n_ok = min(args.per_class // 2, len(ok))
        n_bad = min(args.per_class - n_ok, len(bad))
        n_ok = min(args.per_class - n_bad, len(ok))  # fill up if few wrong ones
        print(f"  {cls:24s} candidates correct={len(ok):3d} wrong={len(bad):3d} "
              f"-> take correct={n_ok} wrong={n_bad}")
        chosen.append(ok.sample(n=n_ok, random_state=seed))
        chosen.append(bad.sample(n=n_bad, random_state=seed))
    sel = pd.concat(chosen).reset_index(drop=True)
    sel = sel.iloc[rng.permutation(len(sel))].reset_index(drop=True)
    sel.insert(0, "id", [f"a{i + 1:03d}" for i in range(len(sel))])
    # file name carries the true disease so annotators can look up its symptoms
    sel.insert(1, "file", [f"{lab}_{i}" for lab, i in zip(sel["label"], sel["id"])])

    out = ROOT / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for _, r in sel.iterrows():
        shutil.copyfile(ds._image_path(str(r["image_path"])), out / "images" / f"{r['file']}.jpg")

    sel[["file", "label"]].rename(columns={"label": "disease"}).to_csv(
        out / "annotator_sheet.csv", index=False)
    keep = [c for c in ["id", "file", "image_path", "label", "variety", "age", "pred", "conf", "correct"]
            if c in sel.columns]
    sel[keep].to_csv(out / "key.csv", index=False)

    print(f"\n{len(sel)} images -> {out}")
    print(f"correct {int(sel['correct'].sum())} / wrong {int((~sel['correct']).sum())}")
    print("Share with annotators: images/ and annotator_sheet.csv only (NOT key.csv).")


if __name__ == "__main__":
    main()
