# Proposed Method: Grad-CAM-guided evidence erasing

## 1. Research question and hypothesis

> Does a deep learning model actually learn disease-specific visual features,
> or does it rely on spurious characteristics such as background, leaf
> appearance, variety, and crop age?

Findings on the baseline (EfficientNet-B0, see the analysis report) that this
method is built on:

1. The baseline collapses out of distribution: macro-F1 0.96 -> 0.32-0.39 on
   unseen varieties / ages, while staying confident when wrong.
2. It relies on a **narrow image region**: erasing the Grad-CAM hot spot (5% of
   the image) keeps only 34-86% of the F1, erasing an equal random area keeps
   57-91%, erasing the coldest region keeps 90-99%.
3. It is **very fragile to local occlusion**: blurring a random 5% square takes
   `variety/test` macro-F1 from 0.955 to 0.62.
4. The variety/age metadata shortcut exists but is mild and does not explain the
   out-of-distribution errors; variety/age information is already present in
   ImageNet features.

**Hypothesis (H2).** If training repeatedly removes the evidence the model
currently relies on, the model must find disease evidence in more than one
place, which makes its prediction depend less on one narrow cue and should
transfer better to unseen varieties/ages.

## 2. Method

During training, for a random subset (`p = 0.5`) of every batch:

1. Compute the Grad-CAM of the **true class** on the last convolutional block.
2. Erase the hottest `a` fraction of the image (`a ~ U(0.03, 0.12)` per image) by
   setting those pixels to the ImageNet mean colour.
3. Train on the erased image with the unchanged cross-entropy loss.

Implementation: `src/training/erasing.py` (`BatchEraser`), hooked into the shared
`Trainer` through an optional `batch_transform` that is applied to training
batches only. Validation, test and out-of-distribution evaluation are never
modified.

| Component | Changed? |
|---|---|
| Backbone | No (same pretrained EfficientNet-B0) |
| Loss | No (cross-entropy) |
| Optimizer / schedule / epochs / seed | No |
| Training data | **Yes**: erasing of the model's own most-used region |
| Metadata (variety, age) | Not used |

## 3. Why it can push the model toward disease evidence

- Image and label only: the method needs no annotation of what is spurious.
- A cue the model over-relies on is, by definition, where its Grad-CAM
  concentrates. Removing it during training removes the reward for that cue and
  forces the classifier to use the remaining evidence (other lesions, other
  leaves, texture), the same idea as adversarial erasing / Hide-and-Seek.
- Because the CAM is computed for the *true* class, what is erased is evidence
  for the right answer, not an arbitrary patch.

**What is not guaranteed.** Erasing spreads attention, but it does not by itself
make the new evidence disease-specific: the model could move to another
non-disease cue (soil, leaf colour). Whether it does is exactly what the
evaluation below measures; the method should not be reported as "learns disease
features" unless the evaluation supports it.

## 4. Why it fits this project

- It targets what was actually measured on the baseline (narrow-region
  reliance, occlusion fragility), not an assumed shortcut.
- It stays within the shared pipeline: same backbone, data, loss and metrics, so
  the comparison is a controlled one-factor change.
- It needs only images and labels, so it also applies to the held-out domains
  where metadata-based methods are unavailable.

Note on scope: the method does **not** target the variety/age metadata
shortcut directly. That shortcut was found to be mild, so a metadata-adversarial
method (domain-adversarial training) is the natural second experiment if a
direct test is needed.

## 5. Fair comparison

Same as the baseline: EfficientNet-B0 (pretrained), 224x224, batch 16, AdamW,
lr 1e-4, weight decay 1e-4, cosine schedule, 30 epochs with early stopping
(patience 7), seed 42, same splits, same checkpoint selection on validation
macro-F1. The only difference is `augmentation` in
`configs/proposed_method.yaml`.

Three runs per split make the comparison interpretable:

| Run | `--erase-mode` | Purpose |
|---|---|---|
| Baseline | (none; `baseline.yaml`) | Reference |
| Random erase | `random` | Control: erase a random square of the same area |
| Proposed | `cam` | Erase the hottest region |

The proposed method is only supported if it beats **random erase**, not just the
baseline: otherwise any occlusion augmentation would explain the gain.

## 6. How to run

```bash
python scripts/train_baseline.py --config configs/proposed_method.yaml \
    --split variety --erase-mode cam    --output-dir experiments/runs/camerase_variety
python scripts/train_baseline.py --config configs/proposed_method.yaml \
    --split variety --erase-mode random --output-dir experiments/runs/randomerase_variety
```

(Add `--image-root <train_images folder>` if the images are not at the config's
default path. On the cluster: `sbatch job_proposed.sh <split> <cam|random>`.)

Each run writes to its output directory: `best.pt`, `last.pt`, `config.json`
(includes the `augmentation` block), `history.csv`, `test_metrics.json`,
`test_ood_metrics.json` (splits with a held-out domain), `confusion_matrix.csv`,
`summary.json`, `train.log`.

## 7. Evaluation protocol

Report for baseline, random erase and proposed, on the same split:

1. Macro-F1 on `test` (in distribution) and on `test_ood`
   (`test_metrics.json`, `test_ood_metrics.json`); the gap between the two.
2. Occlusion robustness: share of macro-F1 kept when the hottest 2% / 5% region is
   removed (`scripts/occlusion_gradcam.py`). Training erases with mean colour
   and this test blurs, so the measure is not the training operation itself.
3. Shortcut check: the `meta_aligned` gap and shortcut-follow rate
   (`scripts/analyze_shortcut.py`).

Success criterion (to be agreed with the team): `test_ood` macro-F1 higher than
both baseline and random erase by more than the seed-to-seed spread, without
losing more than 0.01 in-distribution macro-F1.

## 8. Limitations

- One seed so far; small differences cannot be called significant without at
  least three seeds.
- The mean-colour erase can itself look like a lesion-free patch to the model;
  `random` erase controls for that.
- Cost: the CAM adds one extra forward/backward pass for the erased half of each
  batch, so training is slower than the baseline.
- Whether the redistributed attention is on disease or on another cue needs a
  direct test (e.g. lesion annotations or background replacement), which is not
  part of this method.
