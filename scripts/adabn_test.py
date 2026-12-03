"""AdaBN diagnostic: is the OOD gap a shift in low-level feature statistics?

BatchNorm layers keep running mean/variance estimated on the training domain.
AdaBN (Li et al. 2018) re-estimates them on unlabeled images of the new domain
and changes nothing else (no labels, no gradient step, weights untouched).

    original            checkpoint as trained
    adabn               BN statistics re-estimated on test_ood images

To avoid evaluating on the images used to estimate the statistics, the
test_ood images are split in two random halves A and B: statistics from A,
evaluated on B ("adabn_heldout"), compared with the original model on the same
half B. The transductive variant (statistics and evaluation on all OOD images)
is also reported. Controls on the seen domain: statistics re-estimated on
`test` images, evaluated on `test`.

How to read it:
  * adabn_heldout OOD macro-F1 clearly above original (more than the +-0.02-0.03
    seed spread): a large part of the gap is a shift of low-level statistics
    (colour, lighting, texture) between varieties/ages, not wrong disease
    features. Normalising per domain would then be a candidate remedy.
  * no gain: a statistics shift alone does not explain the gap.
  * It needs unlabeled target images, so it is a diagnostic here, not a
    deployable method.

Example:
    python scripts/adabn_test.py --split variety \
        --checkpoint experiments/runs/baseline_variety/best.pt \
        --image-root D:/Assignment/paddy-disease-classification/train_images --device cpu
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn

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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True, choices=["variety", "age_old", "age_young"])
    p.add_argument("--max-samples", type=int, default=0,
                   help="Random subsample of test_ood (0 = all). Test is subsampled alike.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default="reports/adabn")
    p.add_argument("--tag", help="Name used in the output file (default: split).")
    return p.parse_args()


def subset(ds, df):
    out = copy.copy(ds)
    out.df = df.reset_index(drop=True)
    return out


@torch.no_grad()
def adapt_bn(model, loader, device):
    """Re-estimate BN running statistics (cumulative average over the loader)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
    model.eval()
    for m in bns:
        m.train()
    for batch in loader:
        model(batch["image"].to(device))
    model.eval()


@torch.no_grad()
def predict(model, loader, device):
    ys, ps = [], []
    for batch in loader:
        ps.append(model(batch["image"].to(device)).argmax(1).cpu())
        ys.append(batch["label"])
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def score(model, loader, device):
    y, p = predict(model, loader, device)
    m = compute_metrics(y, p)
    return {"n": int(len(y)), "f1_macro": round(m["f1_macro"], 4),
            "accuracy": round(m["accuracy"], 4)}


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
    if "test_ood" not in datasets:
        raise SystemExit(f"split {args.split} has no test_ood subset")

    def loader(ds):
        return build_dataloader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers)

    test_df, ood_df = datasets["test"].df, datasets["test_ood"].df
    if args.max_samples:
        test_df = test_df.sample(n=min(args.max_samples, len(test_df)), random_state=seed)
        ood_df = ood_df.sample(n=min(args.max_samples, len(ood_df)), random_state=seed)
    ds_test = subset(datasets["test"], test_df)
    ds_ood = subset(datasets["test_ood"], ood_df)
    half = ood_df.sample(frac=0.5, random_state=seed)
    ds_a = subset(datasets["test_ood"], half)                  # estimate statistics
    ds_b = subset(datasets["test_ood"], ood_df.drop(half.index))  # evaluate

    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(device)
    ckpt = ROOT / args.checkpoint

    def fresh():
        load_checkpoint(ckpt, model, device=device)
        model.eval()
        return model

    res = {}
    fresh()
    res["original"] = {"test": score(model, loader(ds_test), device),
                       "test_ood": score(model, loader(ds_ood), device),
                       "test_ood_half_B": score(model, loader(ds_b), device)}
    print("original", json.dumps(res["original"]), flush=True)

    fresh()
    adapt_bn(model, loader(ds_a), device)
    res["adabn_heldout"] = {"test_ood_half_B": score(model, loader(ds_b), device)}
    print("adabn_heldout", json.dumps(res["adabn_heldout"]), flush=True)

    fresh()
    adapt_bn(model, loader(ds_ood), device)
    res["adabn_transductive"] = {"test_ood": score(model, loader(ds_ood), device)}
    print("adabn_transductive", json.dumps(res["adabn_transductive"]), flush=True)

    fresh()
    adapt_bn(model, loader(ds_test), device)
    res["adabn_control_seen_domain"] = {"test": score(model, loader(ds_test), device)}
    print("adabn_control_seen_domain", json.dumps(res["adabn_control_seen_domain"]), flush=True)

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.split
    meta = {"split": args.split, "checkpoint": args.checkpoint, "seed": seed,
            "max_samples": args.max_samples, "results": res}
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
