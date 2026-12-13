"""Does the baseline use the variety/age shortcut instead of disease features?

Predicts every image of the chosen subsets once (cached), then reports:

 A. meta_aligned test: macro-F1/accuracy on rows where the (variety, age) lookup
    agrees with the label (True) vs disagrees (False), with a bootstrap 95% CI
    of the difference. Large True >> False means the model leans on the cue.
 B. shortcut-follow rate: among rows where the cue disagrees with the label and
    the model errs, how often does the model output exactly the cue's class?
    Compared with a permutation baseline (cue shuffled among those rows).
 C. group dependence: accuracy per variety / age bin, and the normalised mutual
    information of (prediction, group) vs (true label, group). If predictions
    depend on the group more than the true labels do, the group leaks into the
    prediction.

meta_aligned is only meaningful where the lookup was fitted on seen
(variety, age) pairs, i.e. in-domain `test`. On the age splits' test_ood the
lookup falls back to one constant class; the script flags this.

Example:
    python scripts/analyze_shortcut.py --image-root D:/.../train_images --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mutual_info_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.device import get_device
from src.core.seed import set_seed
from src.data.dataloader import build_dataloader
from src.data.paddy import CLASSES, build_split_datasets
from src.data.transforms import build_transforms, resolve_image_size
from src.evaluation.evaluator import predict
from src.evaluation.metrics import compute_metrics
from src.models.factory import build_model

CKPT = {
    "random": "baseline_clean_random",
    "variety": "baseline_variety",
    "age_old": "baseline_age_old",
    "age_young": "baseline_age_young",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--splits", nargs="+", default=list(CKPT))
    p.add_argument("--subsets", nargs="+", default=["test", "test_ood"])
    p.add_argument("--runs-dir", default="experiments/runs")
    p.add_argument("--image-root")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--output-dir", default="reports/shortcut")
    return p.parse_args()


def get_predictions(model, ds, device, args, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache)
    loader = build_dataloader(ds, batch_size=32, shuffle=False, num_workers=args.num_workers)
    y_true, y_pred = predict(model, loader, device)
    df = ds.df.copy().reset_index(drop=True)
    df["label_idx"] = y_true
    df["pred_idx"] = y_pred
    df["pred"] = [CLASSES[i] for i in y_pred]
    df["correct"] = df["label_idx"] == df["pred_idx"]
    df.to_csv(cache, index=False)
    return df


def f1(df: pd.DataFrame) -> float:
    return compute_metrics(df["label_idx"], df["pred_idx"])["f1_macro"]


def boot_diff(a: pd.DataFrame, b: pd.DataFrame, n: int, seed: int = 42):
    """Bootstrap CI of metric(a) - metric(b) for accuracy and macro-F1."""
    rng = np.random.default_rng(seed)
    acc, mf = [], []
    for _ in range(n):
        ra = a.iloc[rng.integers(0, len(a), len(a))]
        rb = b.iloc[rng.integers(0, len(b), len(b))]
        acc.append(ra["correct"].mean() - rb["correct"].mean())
        mf.append(f1(ra) - f1(rb))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return ci(acc), ci(mf)


def analyse_meta(df: pd.DataFrame, n_boot: int) -> dict:
    out = {"n": len(df), "lookup_distinct_classes": int(df["meta_pred"].nunique())}
    aligned = df[df["meta_aligned"].astype(bool)]
    conflict = df[~df["meta_aligned"].astype(bool)]
    out["n_aligned"], out["n_conflict"] = len(aligned), len(conflict)
    if len(aligned) < 30 or len(conflict) < 30:
        out["note"] = "too few rows in one group to compare"
    else:
        out["acc_aligned"] = round(float(aligned["correct"].mean()), 4)
        out["acc_conflict"] = round(float(conflict["correct"].mean()), 4)
        out["f1_aligned"] = round(f1(aligned), 4)
        out["f1_conflict"] = round(f1(conflict), 4)
        acc_ci, f1_ci = boot_diff(aligned, conflict, n_boot)
        out["acc_diff_ci95"], out["f1_diff_ci95"] = acc_ci, f1_ci
    if out["lookup_distinct_classes"] == 1:
        out["warning"] = "lookup is a constant class here: meta_aligned is not a real shortcut test"

    # B. follow rate among conflicting rows the model gets wrong
    wrong = conflict[~conflict["correct"]]
    if len(wrong) >= 30:
        follow = float((wrong["pred"] == wrong["meta_pred"]).mean())
        rng = np.random.default_rng(42)
        shuffled = [
            float((wrong["pred"].to_numpy() == rng.permutation(wrong["meta_pred"].to_numpy())).mean())
            for _ in range(500)
        ]
        out["follow_rate"] = round(follow, 4)
        out["follow_rate_permutation_mean"] = round(float(np.mean(shuffled)), 4)
        out["follow_rate_permutation_p95"] = round(float(np.percentile(shuffled, 95)), 4)
        out["n_conflict_errors"] = len(wrong)
    return out


def analyse_groups(df: pd.DataFrame) -> dict:
    out = {}
    age_bin = pd.cut(df["age"], bins=[0, 50, 60, 70, 90], labels=["<=50", "51-60", "61-70", ">=71"])
    for name, g in (("variety", df["variety"].astype(str)), ("age_bin", age_bin.astype(str))):
        table = df.assign(g=g).groupby("g").agg(n=("correct", "size"), acc=("correct", "mean")).round(4)
        out[name] = {
            "per_group": table.to_dict("index"),
            "nmi_label_group": round(float(normalized_mutual_info_score(df["label_idx"], g)), 4),
            "nmi_pred_group": round(float(normalized_mutual_info_score(df["pred_idx"], g)), 4),
            "mi_label_group": round(float(mutual_info_score(df["label_idx"], g)), 4),
            "mi_pred_group": round(float(mutual_info_score(df["pred_idx"], g)), 4),
        }
    return out


def main():
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    if args.image_root:
        cfg["data"]["image_root"] = args.image_root
    if args.device:
        cfg["device"] = args.device
    set_seed(int(cfg["seed"]), deterministic=bool(cfg.get("deterministic", True)))
    device = get_device(cfg)
    size = resolve_image_size(cfg["data"])
    cfg["model"]["pretrained"] = False

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in args.splits:
        cfg["data"]["split"] = split
        datasets = build_split_datasets(cfg, eval_transform=build_transforms(size, train=False))
        model = build_model(cfg).to(device)
        load_checkpoint(ROOT / args.runs_dir / CKPT[split] / "best.pt", model, device=device)
        model.eval()
        for subset in args.subsets:
            if subset not in datasets:
                continue
            print(f"[{split}/{subset}]", flush=True)
            df = get_predictions(model, datasets[subset], device, args,
                                 out_dir / f"{split}_{subset}_predictions.csv")
            results[f"{split}/{subset}"] = {
                "meta": analyse_meta(df, args.bootstrap),
                "groups": analyse_groups(df),
            }
    (out_dir / "shortcut_analysis.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", out_dir / "shortcut_analysis.json")


if __name__ == "__main__":
    main()
