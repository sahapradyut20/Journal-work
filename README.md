# Scaled pipeline results — huggingface_thin_section workflow on both datasets

Each dataset run separately with its own train/validation/test. Scaled version approved by Pradyut: all stages, fewer repeat runs. See Deviations at the end.

## Thin-section (VyasAI Thin_Section_Dataset) (`thin`)

- Train 1675 / monitor (validation) 300 / test 985; 19 classes: Andalusite, Argillaceous_siltstone, Bioturbated_siltstone, Massive_calcareous_siltstone, Massive_calcite-cemented_siltstone, Porous_calcareous_siltstone, actinolite, biotite, carbonate, coal, debris_rock, granite, hornblende, olivine, oolites, plagioclase, pyroxene, sandstone, staurolite
- Best K = **20**, best mechanism = **FCM**, best HP = `{"lr": 0.0003, "dropout": 0.4, "patch": 64, "crops_per_img": 3, "batch": 32, "base_filters": 16, "weight_decay": 0.001, "max_epochs": 30, "patience": 10}`

### Stage 1 — K comparison (FCM, 1 run each, test)

| K | Accuracy | Balanced acc | Macro-F1 | Best epoch | Minutes |
|---|---|---|---|---|---|
| 10 | 0.8853 | 0.9077 | 0.8679 | 25 | 12.9 |
| 20 | 0.9107 | 0.9409 | 0.9106 | 28 | 14.0 |
| 30 | 0.8985 | 0.9387 | 0.9069 | 28 | 15.5 |

### Stage 2 — Mechanism comparison (K=20, 1 run each, test)

| Method | Accuracy | Balanced acc | Macro-F1 | Best epoch | Fit (s) | Minutes |
|---|---|---|---|---|---|---|
| FCM | 0.8964 | 0.9276 | 0.9056 | 26 | 5 | 14.8 |
| KFCM | 0.8985 | 0.9280 | 0.9012 | 29 | 7 | 15.2 |
| PFCM | 0.8802 | 0.9130 | 0.8939 | 29 | 10 | 14.9 |
| FLICM | 0.8619 | 0.8980 | 0.8720 | 25 | 7 | 11.3 |
| GK-FCM | 0.8650 | 0.9181 | 0.8869 | 29 | 31 | 7.8 |

Validity / map-quality indices (50 train images; XB↓, FuzzyDB↓, PC↑, PE↓, AME↓, SCI↑, BPI↑, MCU↑, PS↓):

| Method | XB | Fuzzy DB | PC | PE | AME | SCI | BPI | MCU | PS |
|---|---|---|---|---|---|---|---|---|---|
| FCM | 0.2976 | 1.2510 | 0.4859 | 1.2844 | 4.57 | 0.6430 | 0.6060 | 0.8662 | 0.1725 |
| KFCM | 0.5632 | 1.6159 | 0.4281 | 1.5348 | 7.03 | 0.6599 | 0.5480 | 0.8866 | 0.1798 |
| PFCM | 508.9650 | 12.7007 | 0.3482 | 1.6184 | 6.97 | 0.6664 | 0.5876 | 0.9715 | 0.2339 |
| FLICM | 2.2855 | 3.9871 | 0.3445 | 1.7444 | 8.23 | 0.8497 | 0.1248 | 0.9205 | 0.1277 |
| GK-FCM | 0.6399 | 1.8094 | 0.4205 | 1.5461 | 6.13 | 0.7190 | 0.5778 | 0.8524 | 0.1333 |

### Stage 3 — Hyperparameter search (4 random trials, 20% train holdout)

| Trial | lr | dropout | patch | wd | base | crops | batch | Holdout error | Holdout loss | Best epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.002 | 0.3 | 96 | 0.0001 | 16 | 3 | 32 | 0.0806 | 0.2226 | 16 |
| 2 | 0.002 | 0.2 | 64 | 0.001 | 16 | 3 | 16 | 0.0985 | 0.2577 | 15 |
| 3 | 0.002 | 0.5 | 96 | 0.0001 | 16 | 2 | 64 | 0.0716 | 0.2223 | 20 |
| 4 | 0.0003 | 0.4 | 64 | 0.001 | 16 | 3 | 32 | 0.0597 | 0.2362 | 16 |

### Stage 4 — Final (FCM, K=20, best HP, 3 runs, test)

| Run | Accuracy | Balanced acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Minutes |
|---|---|---|---|---|---|---|---|
| 1 | 0.9259 | 0.9521 | 0.9121 | 0.9521 | 0.9228 | 27 | 23.9 |
| 2 | 0.8914 | 0.9292 | 0.8940 | 0.9292 | 0.8965 | 27 | 24.7 |
| 3 | 0.9015 | 0.9285 | 0.9020 | 0.9285 | 0.9047 | 30 | 24.8 |

**Mean ± SD over 3 runs:** accuracy 0.9063 ± 0.0177, balanced acc 0.9366 ± 0.0134, macro-F1 0.9080 ± 0.0135 (macro-P 0.9027 ± 0.0090, macro-R 0.9366 ± 0.0134).
3-run ensemble: accuracy 0.9198, macro-F1 0.9251. Across-run one-sample t-test vs chance (0.0526): t=83.34, p=7.2e-05.

Per-class (3-run ensemble):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Andalusite | 1.0000 | 1.0000 | 1.0000 | 14 |
| Argillaceous_siltstone | 0.9140 | 0.9444 | 0.9290 | 90 |
| Bioturbated_siltstone | 0.9388 | 0.9200 | 0.9293 | 100 |
| Massive_calcareous_siltstone | 0.8021 | 0.9625 | 0.8750 | 80 |
| Massive_calcite-cemented_siltstone | 0.7627 | 0.9000 | 0.8257 | 100 |
| Porous_calcareous_siltstone | 0.8824 | 0.5294 | 0.6618 | 85 |
| actinolite | 0.6667 | 1.0000 | 0.8000 | 4 |
| biotite | 1.0000 | 1.0000 | 1.0000 | 25 |
| carbonate | 0.9901 | 1.0000 | 0.9950 | 100 |
| coal | 1.0000 | 1.0000 | 1.0000 | 100 |
| debris_rock | 1.0000 | 0.8605 | 0.9250 | 86 |
| granite | 1.0000 | 1.0000 | 1.0000 | 16 |
| hornblende | 1.0000 | 1.0000 | 1.0000 | 17 |
| olivine | 1.0000 | 1.0000 | 1.0000 | 16 |
| oolites | 0.5556 | 1.0000 | 0.7143 | 10 |
| plagioclase | 0.9000 | 1.0000 | 0.9474 | 9 |
| pyroxene | 1.0000 | 0.9500 | 0.9744 | 20 |
| sandstone | 1.0000 | 1.0000 | 1.0000 | 100 |
| staurolite | 1.0000 | 1.0000 | 1.0000 | 13 |

### Stage 5 — Cluster-level Kernel SHAP (notebook cell 13)

3 test images/class × 19 classes = 57 images (correct predictions preferred), NS=600, masking = train-mean membership + renormalise, output P(predicted class). Model: `final_run2.pt` (test acc 0.8914). Additivity check mean |(f(x)−f(background)) − ΣSHAP| = 0.0000.
SHAP-vector correlation: same predicted class 0.608 vs different class 0.107 (Mann-Whitney p=3.04e-23).

Top-3 clusters per class (mean SHAP):

| Class | #1 | #2 | #3 |
|---|---|---|---|
| Andalusite | C11 (+0.168) | C13 (+0.132) | C19 (+0.105) |
| Argillaceous_siltstone | C11 (+0.135) | C8 (+0.126) | C3 (+0.074) |
| Bioturbated_siltstone | C8 (+0.150) | C6 (+0.110) | C4 (+0.105) |
| Massive_calcareous_siltstone | C0 (+0.053) | C15 (+0.051) | C2 (+0.051) |
| Massive_calcite-cemented_siltstone | C19 (+0.198) | C4 (+0.163) | C18 (+0.075) |
| Porous_calcareous_siltstone | C15 (+0.135) | C0 (+0.122) | C13 (+0.105) |
| actinolite | C15 (+0.291) | C12 (+0.118) | C10 (+0.100) |
| biotite | C4 (+0.168) | C19 (+0.161) | C9 (+0.142) |
| carbonate | C2 (+0.127) | C18 (+0.121) | C3 (+0.089) |
| coal | C18 (+0.381) | C7 (+0.138) | C13 (+0.065) |
| debris_rock | C19 (+0.078) | C7 (+0.074) | C2 (+0.073) |
| granite | C14 (+0.209) | C1 (+0.160) | C18 (+0.138) |
| hornblende | C13 (+0.125) | C19 (+0.087) | C2 (+0.081) |
| olivine | C19 (+0.083) | C4 (+0.076) | C12 (+0.032) |
| oolites | C13 (+0.189) | C19 (+0.176) | C5 (+0.170) |
| plagioclase | C13 (+0.127) | C19 (+0.123) | C11 (+0.087) |
| pyroxene | C11 (+0.086) | C2 (+0.061) | C10 (+0.057) |
| sandstone | C2 (+0.168) | C18 (+0.143) | C0 (+0.090) |
| staurolite | C19 (+0.106) | C18 (+0.077) | C17 (+0.068) |

Figures: `thin/shap/shap_by_class_side_by_side.png`, `thin/shap/shap_class_by_cluster.png`; data: `thin/shap/shap_values.csv`, `thin/shap/shap_top_clusters.csv`, `thin/shap/shap_within_vs_between.csv`.

Figures: `thin/confusion_matrix.png`, `thin/prototype_swatches.png`, `thin/stage_comparison.png`.

## SciDB mineral images (scidb_data) (`scidb`)

- Train 536 / monitor (validation) 81 / test 135; 8 classes: Amphibole, Common Pyroxene, Crossstone, Garnet, Peridot, Plagioclase, Sago, Tourmaline
- Best K = **30**, best mechanism = **GK-FCM**, best HP = `{"lr": 0.002, "dropout": 0.3, "patch": 96, "crops_per_img": 3, "batch": 32, "base_filters": 16, "weight_decay": 0.0001, "max_epochs": 40, "patience": 10}`

### Stage 1 — K comparison (FCM, 1 run each, test)

| K | Accuracy | Balanced acc | Macro-F1 | Best epoch | Minutes |
|---|---|---|---|---|---|
| 10 | 0.9333 | 0.9574 | 0.9534 | 20 | 5.4 |
| 20 | 0.9778 | 0.9715 | 0.9662 | 31 | 7.7 |
| 30 | 0.9778 | 0.9778 | 0.9784 | 22 | 6.8 |

### Stage 2 — Mechanism comparison (K=30, 1 run each, test)

| Method | Accuracy | Balanced acc | Macro-F1 | Best epoch | Fit (s) | Minutes |
|---|---|---|---|---|---|---|
| FCM | 0.9481 | 0.9549 | 0.9512 | 21 | 7 | 5.9 |
| KFCM | 0.9704 | 0.9622 | 0.9602 | 40 | 8 | 7.8 |
| PFCM | 0.8963 | 0.9191 | 0.9211 | 40 | 13 | 7.7 |
| FLICM | 0.2000 | 0.1250 | 0.0417 | 1 | 20 | 1.8 |
| GK-FCM | 0.9778 | 0.9765 | 0.9759 | 23 | 108 | 12.0 |

Validity / map-quality indices (50 train images; XB↓, FuzzyDB↓, PC↑, PE↓, AME↓, SCI↑, BPI↑, MCU↑, PS↓):

| Method | XB | Fuzzy DB | PC | PE | AME | SCI | BPI | MCU | PS |
|---|---|---|---|---|---|---|---|---|---|
| FCM | 1.6074 | 1.7696 | 0.4227 | 1.5628 | 4.05 | 0.6669 | 0.4694 | 0.6272 | 0.2133 |
| KFCM | 10.4741 | 4.6870 | 0.3281 | 2.0056 | 7.64 | 0.6924 | 0.2756 | 0.7502 | 0.2393 |
| PFCM | 2950013.1657 | 2641.1230 | 0.1182 | 2.9720 | 16.29 | 0.9062 | 0.0965 | 0.9265 | 0.0960 |
| FLICM | 5.4159 | 6.2117 | 0.3069 | 2.0037 | 7.03 | 0.8688 | 0.0264 | 0.6514 | 0.1234 |
| GK-FCM | 1.6789 | 2.0136 | 0.3726 | 1.7779 | 4.77 | 0.7156 | 0.4226 | 0.6317 | 0.1592 |

### Stage 3 — Hyperparameter search (4 random trials, 20% train holdout)

| Trial | lr | dropout | patch | wd | base | crops | batch | Holdout error | Holdout loss | Best epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.002 | 0.3 | 96 | 0.0001 | 16 | 3 | 32 | 0.0185 | 0.0606 | 20 |
| 2 | 0.002 | 0.2 | 64 | 0.001 | 16 | 3 | 16 | 0.0278 | 0.0875 | 20 |
| 3 | 0.002 | 0.5 | 96 | 0.0001 | 16 | 2 | 64 | 0.7778 | 2.0292 | 1 |
| 4 | 0.0003 | 0.4 | 64 | 0.001 | 16 | 3 | 32 | 0.0185 | 0.1136 | 19 |

### Stage 4 — Final (GK-FCM, K=30, best HP, 3 runs, test)

| Run | Accuracy | Balanced acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Minutes |
|---|---|---|---|---|---|---|---|
| 1 | 0.9926 | 0.9861 | 0.9955 | 0.9861 | 0.9904 | 39 | 16.2 |
| 2 | 0.9926 | 0.9861 | 0.9861 | 0.9861 | 0.9853 | 40 | 16.1 |
| 3 | 0.9926 | 0.9861 | 0.9955 | 0.9861 | 0.9904 | 24 | 10.1 |

**Mean ± SD over 3 runs:** accuracy 0.9926 ± 0.0000, balanced acc 0.9861 ± 0.0000, macro-F1 0.9887 ± 0.0029 (macro-P 0.9924 ± 0.0054, macro-R 0.9861 ± 0.0000).
3-run ensemble: accuracy 0.9926, macro-F1 0.9904. Across-run one-sample t-test vs chance (0.1250): t=inf, p=0.

Per-class (3-run ensemble):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Amphibole | 1.0000 | 1.0000 | 1.0000 | 21 |
| Common Pyroxene | 1.0000 | 1.0000 | 1.0000 | 30 |
| Crossstone | 1.0000 | 1.0000 | 1.0000 | 12 |
| Garnet | 1.0000 | 1.0000 | 1.0000 | 5 |
| Peridot | 0.9643 | 1.0000 | 0.9818 | 27 |
| Plagioclase | 1.0000 | 1.0000 | 1.0000 | 23 |
| Sago | 1.0000 | 0.8889 | 0.9412 | 9 |
| Tourmaline | 1.0000 | 1.0000 | 1.0000 | 8 |

### Stage 5 — Cluster-level Kernel SHAP (notebook cell 13)

3 test images/class × 8 classes = 24 images (correct predictions preferred), NS=600, masking = train-mean membership + renormalise, output P(predicted class). Model: `final_run2.pt` (test acc 0.9926). Additivity check mean |(f(x)−f(background)) − ΣSHAP| = 0.0000.
SHAP-vector correlation: same predicted class 0.872 vs different class 0.258 (Mann-Whitney p=1.11e-15).

Top-3 clusters per class (mean SHAP):

| Class | #1 | #2 | #3 |
|---|---|---|---|
| Amphibole | C19 (+0.203) | C22 (+0.129) | C1 (+0.104) |
| Common Pyroxene | C19 (+0.222) | C23 (+0.208) | C26 (+0.087) |
| Crossstone | C19 (+0.339) | C4 (+0.320) | C26 (+0.168) |
| Garnet | C1 (+0.526) | C20 (+0.224) | C7 (+0.141) |
| Peridot | C19 (+0.004) | C11 (+0.004) | C28 (+0.002) |
| Plagioclase | C28 (+0.218) | C19 (+0.168) | C26 (+0.102) |
| Sago | C20 (+0.431) | C19 (+0.227) | C4 (+0.079) |
| Tourmaline | C19 (+0.514) | C26 (+0.200) | C4 (+0.073) |

Figures: `scidb/shap/shap_by_class_side_by_side.png`, `scidb/shap/shap_class_by_cluster.png`; data: `scidb/shap/shap_values.csv`, `scidb/shap/shap_top_clusters.csv`, `scidb/shap/shap_within_vs_between.csv`.

Figures: `scidb/confusion_matrix.png`, `scidb/prototype_swatches.png`, `scidb/stage_comparison.png`.

## Deviations from the notebook (scaled CPU version)

- **Framework**: Keras/TensorFlow CNN reimplemented in PyTorch (CPU): same architecture
  (conv blocks base/2·base/4·base/4·base, 3×3 conv no bias + BatchNorm eps=1e-3 + ReLU ×2,
  max-pool, global average pooling, dropout, dense softmax; Glorot init), AdamW,
  balanced class weights, early stopping on monitor val-loss (restore best),
  ReduceLROnPlateau (factor 0.5, patience 4, min_lr 1e-5). BatchNorm momentum matched
  to Keras (PyTorch momentum=0.01 ≙ Keras 0.99).
- **Missing setup cell reconstructed**: SEED=42; `scan(split)` = sorted image paths +
  folder-name labels; LabelEncoder classes = sorted train labels; OUT = results/<dataset>/.
- **Data source**: HF repo VyasAI/Thin_Section_Dataset is gated (401 without token), so
  thin-section images were downloaded from the user's own Google Drive copy
  (Thin_Section_Dataset, same train/validation/test folders). SciDB used the existing
  Drive split CSVs (train_80.csv / test_20_HOLDOUT.csv), paths mapped by class/filename.
  Nothing was uploaded to or modified in Drive.
- **Preprocessing identical**: resize 224×224 (INTER_AREA), RGB→LAB (OpenCV), uint8.
- **FCM pixel sample**: 500 pixels/train image (notebook 2000); K ∈ {10,20,30}, m=2.0,
  max_iter 100 (notebook 150). Mechanism fits on shared pixel subset capped at 150,000
  (as notebook), FLICM fit as notebook (80 train images at 112×112, 30 iters).
- **Cluster initialisation**: initial centres are observed pixels with *distinct* LAB values. With the scaled 500-pixel sample, plain random-pixel init picked identical background pixels repeatedly (4 of 10 centres identical on scidb, partition coefficient 0.30 vs 0.59 with distinct init), and identical FCM centres can never split. Distinct-value init restores notebook behaviour.
- **Membership maps on the fly** per patch/image from LAB + fitted parameters
  (mathematically identical for FCM/KFCM/PFCM/GK-FCM; no multi-GB memmaps).
  FLICM spatial term computed on the training patch / full eval image with reflect
  border (notebook: full image then crop; border pixels of a patch therefore differ slightly).
  Augmentation (random crop, h/v flip, rot90) applied to the LAB patch before membership
  (notebook: on the membership map; equivalent for pointwise mechanisms).
- **CNN training scaled**: patch 64 (notebook 96), crops/image 2 (notebook 6), batch 32,
  max_epochs 40 scidb / 30 thin-section (notebook 60; thin has ~3x steps/epoch), early-stopping patience 10 (as notebook; patience 6 was benchmarked to stop before the BatchNorm warm-up breakthrough on scidb — best epoch 1, val-loss first improves at epoch 11 — so notebook patience was restored), lr 1e-3,
  dropout 0.5, base_filters 16 — unless varied by the HP stage.
- **Repeat counts**: K comparison 1 run/K; mechanism comparison 1 run/method
  (notebook Table 6: 3 runs/method on validation — here mechanism selection is on test,
  mirroring notebook cells 7–8, and validity indices use 50 train images vs notebook 100);
  HP search 4 random trials (notebook 12), max_epochs 20, search space bounded for CPU
  (patch ∈ {64,96} vs {64,96,128}; base_filters ∈ {8,16} vs {8,16,24};
  crops ∈ {2,3} vs {4,6,8}; other ranges as notebook);
  final 3 runs (notebook 25). The notebook's separate 5-fold CV cell (cell 11) is not
  repeated as its own stage in the scaled design; final early stopping monitors a stratified 300-image subset of the
  validation split (thin-section; full 903-image monitor eval each epoch would dominate CPU time) / a stratified 15% carve-out of train_80 (scidb,
  which has no validation split; its test holdout stays untouched in the final stage).
- **Kernel SHAP as notebook cell 13** (not occlusion): 3 test images/class for ALL
  classes (thin 19×3=57, scidb 8×3=24), correct predictions preferred, player = one
  colour cluster, masking by train-mean membership + renormalise, output
  P(predicted class), NS = max(600, 20·K). Inference batch 16 instead of 64:
  benchmarked on this CPU, batch 64 full-image inference thrashes (155 ms/img)
  vs 28–34 ms/img at batch 8–16. Side-by-side figure saved at dpi 120 (notebook 150).
- **Selection leakage note (inherited from notebook)**: BEST_K and BEST_METHOD are
  selected by test macro-F1 (cells 7–8 of the notebook do the same); final-stage
  early stopping does not use test. Treat stage-1/2 test numbers as selection metrics,
  final 3-run numbers as the headline result.
- Thin-section CNN training/inference uses bf16 autocast mixed precision (CPU speed, ~1.6-2x); scidb ran fp32. BatchNorm/loss remain fp32 under autocast.
- Membership float16 memmap cache used only for scidb final run 3; all other trainings on-the-fly per patch (thin memcache abandoned: page-cache thrash).

- **Wall time**: 15 trainings/dataset; summed training time thin 247 min, scidb 116 min; Kernel SHAP thin 19.0 min (57 images), scidb 9.7 min (24 images); plus dataset download (~4,200 images from Drive), LAB preprocessing and clustering fits. Several trainings were restarted after runtime restarts (resumable store skipped completed entries; no completed result was recomputed or altered).
- **Caveats visible in the numbers**: (i) scidb FLICM mechanism run collapsed (test acc 0.20, best epoch 1; membership maps themselves are sane, so this is a single-seed training/BatchNorm instability, and mechanism selection is 1 run/method); (ii) PFCM validity XB is astronomically large on scidb (2.95e6) and large on thin (509) because two PFCM centres nearly coincide (XB denominator ~0); (iii) scidb Peridot mean SHAP values are ~0 for every cluster (background train-mean image already classified Peridot-like, attributions vanish); (iv) thin final-run variance is substantial (acc 0.891-0.926 over 3 seeds) and the SHAP model is the lowest-monitor-loss run (run 2, test acc 0.891), not the best-test run.
- **GitHub snapshot note**: the connector snapshot push accepts UTF-8 files only, so PNG figures (confusion matrices, stage comparisons, swatches, SHAP side-by-side/heatmap) are kept locally under `results/<dataset>/` and vector SVG versions of the confusion/stage/swatch/SHAP-heatmap figures are pushed instead. The SHAP side-by-side figure (original | top-cluster membership | SHAP bars) exists only as PNG locally because its SVG embeds raster images (6-16 MB).

## Reviewer-fix final code/results (2026-12-31)

`review_fixes/` contains validation-selected rerun, baselines (Dataset 1 n=3), audit/robustness/SHAP validation, headline SHAP and convergence reports. Binary checkpoints, caches, dataset images and PNG figures are excluded (UTF-8 snapshot limit); text/CSV/JSON/SVG results are included.
