# Lesion annotation: does the model look at the disease?

Direct test of the research question on the unseen domain. People mark the
lesion on `test_ood` images; `scripts/lesion_overlap.py` measures how much of
the model's Grad-CAM falls on that region, for correct vs wrong predictions.

## 1. Make the set (done once, by the analyst)
```
python scripts/make_annotation_set.py --split variety --checkpoint <best.pt> \
    --image-root <train_images> --device cpu --per-class 12 --output-dir annotation_set
```
60 images: blast, brown_spot, bacterial_leaf_blight, bacterial_leaf_streak, hispa;
about half predicted right, half wrong, shuffled and named <disease>_a001.jpg ... Classes with
diffuse symptoms (normal, dead_heart, tungro, panicle blight) are left out.

Give the annotators `images/` and `annotator_sheet.csv` only. `key.csv` holds
the model's predictions: keep it away from them until they are done (blind).

## 2. Annotate (LabelMe)
```
pip install labelme   # tested with labelme 7.11 (autosave is on by default)
python -m labelme annotation_set/images --labels blast,brown_spot,bacterial_leaf_blight,bacterial_leaf_streak,hispa
```
- Draw a polygon (or rectangle) around every visible lesion area of the disease
  named in the file name (e.g. `blast_a003.jpg`). Label: that disease name
  (`blast`). Every shape drawn counts as lesion, so do not use other labels.
- Cover the diseased tissue, not the whole leaf. If the lesion is a large area
  (blast streaks, leaf blight) outline the affected part, not each spot.
- If no lesion can be seen, save nothing for that image (the image is then
  excluded and counted as "no lesion drawn").
- Do not look at `key.csv` and do not discuss the model.
- Rough outlines are fine; precision is limited by the 7x7 Grad-CAM anyway.

Agreement check (recommended): two people annotate the same 15 images; compute
the IoU of their masks. Low agreement means the lesions are not well defined for
these images and the overlap result is weak evidence.

## 3. Measure
```
python scripts/lesion_overlap.py --split variety --checkpoint <best.pt> \
    --annotation-dir annotation_set --device cpu
```
Output in `reports/lesion/`: per-image CSV, `variety_summary.json`, and overlays
(CAM with the lesion outline in white).

## 4. How to read it
- `enrich_top` = share of the 10% hottest pixels inside the lesion divided by the
  lesion's area share. 1.0 = attention ignores the lesion; above 1 = it
  concentrates there.
- Expected if the model reads the disease: correct predictions clearly above 1,
  wrong ones near 1. If both groups are near 1 the model does not look at the
  lesion even when right (context/shortcut). If both are well above 1, attention
  is on the lesion but the lesion features do not transfer to the new varieties.
- 60 images, one checkpoint, annotators who are not plant pathologists: treat
  as an indication with the bootstrap interval, not a proof.
