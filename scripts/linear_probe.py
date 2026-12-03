"""Linear probe: does the trained model's feature vector encode variety / age?

For every trained baseline, images the model never trained on (val + test +
test_ood of its split) are turned into 1280-d feature vectors (EfficientNet-B0
after global pooling). A logistic regression, cross-validated by near-duplicate
group, then tries to predict three targets from the vectors:

    label    disease (what the model was trained on; sanity check)
    variety  rice variety  (NOT a training target)
    age_bin  crop age bin  (NOT a training target)

Each result is compared with references so the number can be read:
    majority     always predict the most common class
    label_only   best guess of the target from the TRUE disease label alone
                 (how much of variety/age is explained by disease through the
                 dataset's own correlation)
    imagenet     the same probe on an ImageNet-pretrained, NOT fine-tuned model

If the fine-tuned features predict variety/age clearly above `label_only`, they
carry variety/age information beyond what disease explains. Whether the model
USES that information is a different question: a probe only shows it is there.

Example:
    python scripts/linear_probe.py --image-root D:/.../train_images --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.device import get_device
from src.core.seed import set_seed
from src.data.dataloader import build_dataloader
from src.data.dataset import PaddyImageDataset
from src.data.paddy import LABEL_TO_INDEX, _resolve, build_split_datasets, load_split
from src.data.transforms import build_transforms, resolve_image_size
from src.models.factory import build_model

CKPT = {
    "random": "baseline_clean_random",
    "variety": "baseline_variety",
    "age_old": "baseline_age_old",
    "age_young": "baseline_age_young",
}
SUBSETS = ("val", "test", "test_ood")  # images the model did not train on
TARGETS = ("label", "variety", "age_bin")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--splits", nargs="+", default=list(CKPT))
    p.add_argument("--runs-dir", default="experiments/runs")
    p.add_argument("--ckpt-prefix", default=None,
                   help="Override checkpoint folder pattern, e.g. keepaspect_{split}.")
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-images", type=int, default=0, help="Debug: cap images per split.")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=0.1, help="Inverse L2 strength.")
    p.add_argument("--output-dir", default="reports/linear_probe")
    return p.parse_args()


@torch.no_grad()
def embed(model, df: pd.DataFrame, image_root, tf, device, workers: int) -> np.ndarray:
    ds = PaddyImageDataset(df, image_root=image_root, transform=tf, label_to_index=LABEL_TO_INDEX)
    loader = build_dataloader(ds, batch_size=32, shuffle=False, num_workers=workers)
    out = []
    for step, batch in enumerate(loader):
        feats = model.avgpool(model.features(batch["image"].to(device))).flatten(1)
        out.append(feats.cpu().numpy())
        if (step + 1) % 25 == 0:
            print(f"    {(step + 1) * 32} / {len(ds)}", flush=True)
    return np.concatenate(out)


def cached_embed(cache: Path, model, df, image_root, tf, device, workers):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["ids"]) == list(df["image_id"]):
            return z["x"]
    x = embed(model, df, image_root, tf, device, workers)
    np.savez_compressed(cache, x=x, ids=np.array(df["image_id"]))
    return x


def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_bin"] = pd.cut(df["age"], bins=[0, 50, 60, 70, 90],
                           labels=["<=50", "51-60", "61-70", ">=71"]).astype(str)
    return df


def label_only_pred(train_idx, test_idx, y, labels) -> np.ndarray:
    """Predict the target as the commonest target value of each true disease label."""
    table = pd.DataFrame({"l": labels[train_idx], "y": y[train_idx]}).groupby("l")["y"] \
        .agg(lambda s: s.value_counts().idxmax())
    fallback = pd.Series(y[train_idx]).value_counts().idxmax()
    return np.array([table.get(l, fallback) for l in labels[test_idx]])


def probe(x, df, target: str, folds: int, C: float, seed: int = 42) -> dict:
    y = df[target].astype(str).to_numpy()
    groups = df["group_id"].to_numpy()
    labels = df["label"].to_numpy()
    if len(np.unique(y)) < 2:
        return {"note": "only one class in this target"}
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    pred = np.empty(len(y), dtype=object)
    base = np.empty(len(y), dtype=object)
    for train_idx, test_idx in cv.split(x, y, groups):
        scaler = StandardScaler().fit(x[train_idx])
        clf = LogisticRegression(C=C, max_iter=300)
        clf.fit(scaler.transform(x[train_idx]), y[train_idx])
        pred[test_idx] = clf.predict(scaler.transform(x[test_idx]))
        base[test_idx] = label_only_pred(train_idx, test_idx, y, labels)
    majority = pd.Series(y).value_counts().idxmax()
    return {
        "n_classes": int(len(np.unique(y))),
        "probe_acc": round(float(accuracy_score(y, pred)), 4),
        "probe_balanced_acc": round(float(balanced_accuracy_score(y, pred)), 4),
        "label_only_acc": round(float(accuracy_score(y, base)), 4),
        "label_only_balanced_acc": round(float(balanced_accuracy_score(y, base)), 4),
        "majority_acc": round(float((y == majority).mean()), 4),
    }


def load_pool(cfg, split: str) -> pd.DataFrame:
    frames = load_split(split, cfg["data"].get("split_dir", "data/splits"))
    pool = pd.concat([frames[s].assign(subset=s) for s in SUBSETS if s in frames],
                     ignore_index=True)
    return make_targets(pool)


def main():
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    if args.image_root:
        cfg["data"]["image_root"] = args.image_root
    if args.device:
        cfg["device"] = args.device
    set_seed(int(cfg["seed"]), deterministic=bool(cfg.get("deterministic", True)))
    device = get_device(cfg)
    tf = build_transforms(resolve_image_size(cfg["data"]), train=False)
    image_root = _resolve(cfg["data"]["image_root"])
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pools = {s: load_pool(cfg, s) for s in args.splits}
    if args.max_images:
        pools = {s: p.sample(n=min(len(p), args.max_images), random_state=0).reset_index(drop=True)
                 for s, p in pools.items()}

    # ImageNet-pretrained reference, computed once over the union of images.
    union = pd.concat(pools.values()).drop_duplicates("image_id").reset_index(drop=True)
    pre_cfg = json.loads(json.dumps(cfg))
    pre_cfg["model"]["pretrained"] = True
    pre = build_model(pre_cfg).to(device).eval()
    print(f"[imagenet reference] {len(union)} images", flush=True)
    pre_x = cached_embed(out_dir / "emb_imagenet.npz", pre, union, image_root, tf, device,
                         args.num_workers)
    pre_index = {iid: i for i, iid in enumerate(union["image_id"])}
    del pre

    cfg["model"]["pretrained"] = False
    results = {}
    for split in args.splits:
        df = pools[split]
        folder = (args.ckpt_prefix or "{name}").format(split=split, name=CKPT[split])
        model = build_model(cfg).to(device)
        load_checkpoint(ROOT / args.runs_dir / folder / "best.pt", model, device=device)
        model.eval()
        print(f"[{split}] fine-tuned features, {len(df)} images", flush=True)
        x = cached_embed(out_dir / f"emb_{split}.npz", model, df, image_root, tf, device,
                         args.num_workers)
        xp = pre_x[[pre_index[i] for i in df["image_id"]]]
        results[split] = {"n_images": len(df)}
        for target in TARGETS:
            results[split][target] = {
                "finetuned": probe(x, df, target, args.folds, args.C),
                "imagenet": probe(xp, df, target, args.folds, args.C),
            }
            r = results[split][target]
            print(f"  {target:8s} fine-tuned {r['finetuned'].get('probe_acc')} | "
                  f"imagenet {r['imagenet'].get('probe_acc')} | "
                  f"label-only {r['finetuned'].get('label_only_acc')} | "
                  f"majority {r['finetuned'].get('majority_acc')}", flush=True)

    meta = {"C": args.C, "folds": args.folds, "subsets": SUBSETS, "results": results}
    (out_dir / "probe_results.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("saved", out_dir / "probe_results.json")


if __name__ == "__main__":
    main()
