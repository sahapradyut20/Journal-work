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
