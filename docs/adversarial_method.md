# Method 2: domain-adversarial training against variety / crop age

## 1. Why
The first method (Grad-CAM erasing, `docs/proposed_method.md`) did not improve
out-of-distribution macro-F1 on `variety` (0.308 vs 0.331 baseline). The analysis
report leaves one cause open: the 1280-d feature vector encodes variety and age
(linear probe), but it is not shown that the model uses it. This method is the
direct causal test: remove that information from the features and see whether
`test_ood` macro-F1 improves.

Hypothesis (H3): if the backbone is trained so that variety/age cannot be read
from its features, the disease decision depends less on variety/age cues and
transfers better to unseen varieties/ages.

## 2. Method (DANN)
- Auxiliary heads (2-layer MLP, 256 hidden) read the pooled 1280-d vector and
  predict `variety` and/or `age_bin` (bins <=50, 51-60, 61-70, >=71).
- A gradient-reversal layer sits between backbone and heads: heads learn to
  predict the metadata, the backbone receives the opposite gradient.
- Loss = disease cross-entropy + lambda(p) * adversary cross-entropy, with
  lambda ramping 0 -> `weight` (0.3) over training (standard DANN schedule).
- Metadata is a training target only. Inference, validation, test and OOD
  evaluation use the image only. The logged `train_loss` is the plain disease
  cross-entropy, so runs stay comparable with the baseline.

Code: `src/training/adversary.py`, optional `adversary` in
`src/training/trainer.py`, flags in `scripts/train_baseline.py`,
config `configs/adversarial.yaml`. Everything else equals the baseline.

## 3. Where it can run
| Split | Train varieties | Usable targets |
|---|---|---|
| `age_old` (OOD ages 72-82) | 10 | variety, age_bin (ages 45-70: 3 bins) |
| `age_young` (OOD ages 45-50) | 9 | variety, age_bin (ages 55-82: 3 bins) |
| `variety` (OOD: 9 other varieties) | **1** | age_bin only (variety has one value, skipped) |

Note the limit: on `variety` the model never sees a second variety, so there is
nothing to be invariant to; adversarial training can only remove age there.

## 4. Run
```bash
sbatch job_adversarial.sh age_old                # variety + age_bin
sbatch job_adversarial.sh age_old variety        # variety only
sbatch job_adversarial.sh age_old age_bin        # age only
```
Output: `experiments/runs/adv[_<targets>]_<split>/` with the usual files plus
`adv_lambda` and `adv_acc_*` columns in `history.csv`.

## 5. How to read it
1. `test_ood` macro-F1 against the baseline of the same split (age_old 0.321,
   age_young 0.393, variety 0.331). Success: higher by more than the
   seed-to-seed spread, with `test` macro-F1 down by no more than 0.01.
2. `adv_acc_*` in the log: if the adversary stays far above chance late in
   training, the information was not removed and a null result means little.
3. Optional check: re-run `scripts/linear_probe.py` on the new checkpoint; the
   variety/age probe accuracy should drop towards the label-only reference.

## 6. Limits
One seed; `weight` 0.3 and the 256-unit head were set a priori, not tuned.
Variety and age are only the metadata we have: other shortcuts (background,
colour) are untouched. A null result would say the variety/age information is
not what limits OOD transfer; it would not say the model learns disease features.
