"""Domain-adversarial training against variety / crop-age information.

Motivation (see the analysis report): the feature vector of the baseline
encodes the rice variety and crop age (linear probe), and in-distribution the
model is slightly better when the (variety, age) cue agrees with the label. The
analysis could not show that the OOD errors come from this cue, so this is the
direct causal test: remove variety/age information from the feature vector and
see whether out-of-distribution macro-F1 improves.

How it works (DANN, Ganin et al. 2016):
  * an auxiliary head reads the 1280-d pooled feature vector of the backbone
    and is trained to predict the metadata target (variety and/or age bin);
  * a gradient-reversal layer sits between the backbone and that head, so the
    BACKBONE receives the opposite gradient and is pushed to make the metadata
    unpredictable, while the head itself learns to predict it as well as it can;
  * total loss = disease cross-entropy + lambda(p) * adversary cross-entropy,
    lambda ramping up from 0 to `weight` over training (p = progress).

Metadata is used ONLY as a training target. Inference needs just the image;
validation, test and OOD evaluation are untouched and the disease loss that is
logged stays the plain cross-entropy so runs remain comparable.

Targets that have fewer than two values in the training set are skipped
(e.g. `variety` in the `variety` split, whose training set has one variety).
"""
from __future__ import annotations

import math

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

AGE_BINS = [0, 50, 60, 70, 90]
AGE_LABELS = ["<=50", "51-60", "61-70", ">=71"]  # same bins as scripts/linear_probe.py


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def target_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name == "variety":
        return df["variety"].astype(str)
    if name == "age_bin":
        return pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    raise ValueError(f"unknown adversarial target {name!r}; use 'variety' or 'age_bin'")


class DomainAdversary(nn.Module):
    def __init__(self, model, train_df: pd.DataFrame, targets=("variety", "age_bin"),
                 weight: float = 0.3, hidden: int = 256, feature_layer=None, logger=None):
        super().__init__()
        self.weight = float(weight)
        self.progress = 0.0
        self.targets: list[str] = []
        self.index: dict[str, dict[str, int]] = {}
        heads = {}
        feat_dim = 1280
        for name in targets:
            values = sorted(target_series(train_df, name).unique())
            if len(values) < 2:
                if logger:
                    logger.warning("adversary target %s skipped: only %d value(s) in train",
                                   name, len(values))
                continue
            self.targets.append(name)
            self.index[name] = {v: i for i, v in enumerate(values)}
            heads[name] = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(),
                                        nn.Linear(hidden, len(values)))
            if logger:
                logger.info("adversary target %s: %d values %s", name, len(values), values)
        if not self.targets:
            raise ValueError("no adversarial target has at least two values in the training set")
        self.heads = nn.ModuleDict(heads)

        # Capture the pooled feature vector with a forward hook (model code is unchanged).
        self._feat = None
        layer = feature_layer if feature_layer is not None else model.avgpool
        layer.register_forward_hook(lambda _m, _i, out: setattr(self, "_feat", out))

    # lambda(p): 0 -> weight following the standard DANN schedule
    def lam(self) -> float:
        p = min(max(self.progress, 0.0), 1.0)
        return self.weight * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)

    def loss(self, df: pd.DataFrame, indices) -> tuple[torch.Tensor, dict[str, float]]:
        """Adversarial loss for the batch rows `indices` of `df` (the train dataset's frame).
        Call after the model forward so that the hook has stored the features."""
        feats = self._feat.flatten(1)
        rows = df.iloc[[int(i) for i in indices]]
        reversed_feats = _GradReverse.apply(feats, self.lam())
        total = feats.new_zeros(())
        acc = {}
        for name in self.targets:
            y = torch.tensor([self.index[name][v] for v in target_series(rows, name)],
                             device=feats.device)
            logits = self.heads[name](reversed_feats)
            total = total + F.cross_entropy(logits, y)
            acc[name] = float((logits.argmax(1) == y).float().mean())
        return total, acc


def build_adversary(model, train_df: pd.DataFrame, cfg: dict, logger=None):
    """DomainAdversary from cfg['adversarial'], or None when disabled."""
    adv = cfg.get("adversarial") or {}
    if not bool(adv.get("enabled", False)):
        return None
    return DomainAdversary(
        model, train_df,
        targets=tuple(adv.get("targets", ["variety", "age_bin"])),
        weight=float(adv.get("weight", 0.3)),
        hidden=int(adv.get("hidden", 256)),
        logger=logger,
    )
