# Dataset 1 convergence — headline SHAP, extra baselines, paired stats

Date: 2026-12-31. Framing (Pradyut): both datasets are thin-section mineral
image datasets. **Dataset 1** = thin-section main dataset (full training-to-
testing, main focus). **Dataset 2** = SciDB (test-set results only in the
paper). No new Dataset 2 training/selection was run in this round; the
already-running Dataset 2 baseline seed (RGB-FCM seed1002) was allowed to
finish so its result table is complete (see RESULTS_REVIEW.md).
No GitHub push in this round.

## 1. Headline-checkpoint Kernel SHAP (Dataset 1, GK-FCM K=30)

- Checkpoint: `final_thin_seed1003.pt` (seed 1003, lowest best_val_loss among final seeds; test accuracy 0.9340).
- Images explained: 70 = 57 correct (3/true class) + 13 incorrect (up to 2/true class). Kernel SHAP nsamples=600, train-mean membership background (100 train images), masking renormalised as before.
- Additivity gap (mean): 0.0000; recomputed full-mask P(pred) vs saved probs max |diff|: 0.0078.
- Deletion AUC (mean P(pred), k=1..30; lower = faster): correct descending 0.0518 vs random 0.3559 vs ascending 0.7186; incorrect descending 0.0222 vs random 0.2224 vs ascending 0.6096.
- Insertion AUC (higher = faster recovery): correct descending 0.7476 vs random 0.3689; incorrect descending 0.6314 vs random 0.2650.
- P(pred) after masking top-1/top-3/top-5 clusters: correct 0.924 -> 0.554/0.111/0.069; incorrect 0.664 -> 0.204/0.066/0.026.
- Background sensitivity (uniform vs train-mean, 1 correct/class, n=19): mean r = 0.813, top-1 agreement 16/19.
- Seed stability (seed42 vs seed123, same subset): mean r = 0.924, top-1 agreement 18/19.
- Caveat unchanged: deletion/insertion use the same masking/background as SHAP, so this validates internal consistency of the attribution, not geological correctness; SHAP values are relative to the stated background.
- Files: `shap_summary.json`, `shap_values_headline.csv/.npy`, `shap_selection.json`,
  `shap_deletion.json`, `fig_shap_deletion_headline.png`,
  `fig_shap_class_by_cluster_headline.png`.

## 2. Pretrained-CNN baseline (Dataset 1)

- frozen ImageNet-1K V1 ResNet-18, 224x224 RGB cache, ImageNet normalisation, 512-d avgpool features; head fit on train (1675), selected by validation macro-F1 (903), test (985) reported once; NO fine-tuning (CPU-scaled, disclosed).
- Validation-selected head: resnet18_imagenet_frozen+logreg_C1.0; test accuracy 0.9584, balanced acc 0.9751, macro-F1 0.9708 (validation macro-F1 0.9551).
- All heads in `pretrained_baseline.csv`.

## 3. Colour-histogram / simple-model baselines (Dataset 1)

- Protocol: fit train (1675), select model/C by validation macro-F1 (903), test (985) reported once; mean-membership pixels subsampled stride 4.

| Features | Val-selected model | Val macro-F1 | Test acc | Test macro-F1 |
|---|---|---|---|---|
| rgb_hist6 | rf300_seed1001 | 0.9670 | 0.9655 | 0.9722 |
| lab_hist6 | rf300_seed1001 | 0.9473 | 0.9442 | 0.9476 |
| rgb_hist6+lab_moments | rf300_seed1001 | 0.9699 | 0.9706 | 0.9765 |
| mean_membership_K30 | svm_rbf_C10.0 | 0.9199 | 0.9086 | 0.8982 |
| rgb_hist6+mean_membership | rf300_seed1001 | 0.9636 | 0.9624 | 0.9695 |

- All feature/model combinations in `hist_baselines.csv`.

## 4. Matched-seed paired statistics (final fuzzy vs baselines)

Paired bootstrap over test images (B=10,000, seed 42), McNemar exact test.
Delta = final fuzzy - baseline, same seed. Dataset 2 rows are computed from
existing saved probs only (no new Dataset 2 work).

| Dataset | Seed | Comparison | dAcc | 95% CI | dMacro-F1 | 95% CI | Discordant | McNemar p |
|---|---|---|---|---|---|---|---|---|
| Dataset 1 | 1001 | final_fuzzy - rgb | -0.0274 | [-0.0426, -0.0132] | -0.0323 | [-0.0556, -0.0104] | 13 vs 40 | 0.000269 |
| Dataset 1 | 1001 | final_fuzzy - lab3 | +0.0051 | [-0.0091, +0.0193] | -0.0017 | [-0.0250, +0.0211] | 30 vs 25 | 0.59 |
| Dataset 1 | 1001 | final_fuzzy - hard | +0.0193 | [+0.0051, +0.0335] | -0.0008 | [-0.0307, +0.0347] | 36 vs 17 | 0.0127 |
| Dataset 1 | 1001 | final_fuzzy - rgb_fcm | -0.0112 | [-0.0254, +0.0020] | -0.0075 | [-0.0235, +0.0086] | 18 vs 29 | 0.144 |
| Dataset 1 | 1002 | final_fuzzy - rgb | -0.0579 | [-0.0751, -0.0416] | -0.0612 | [-0.0864, -0.0405] | 10 vs 67 | 1.7e-11 |
| Dataset 1 | 1002 | final_fuzzy - lab3 | -0.0234 | [-0.0396, -0.0071] | -0.0154 | [-0.0357, +0.0039] | 25 vs 48 | 0.00954 |
| Dataset 1 | 1002 | final_fuzzy - hard | -0.0183 | [-0.0325, -0.0041] | -0.0237 | [-0.0456, -0.0046] | 16 vs 34 | 0.0153 |
| Dataset 1 | 1002 | final_fuzzy - rgb_fcm | -0.0132 | [-0.0284, +0.0010] | -0.0094 | [-0.0334, +0.0138] | 21 vs 34 | 0.105 |
| Dataset 1 | 1003 | final_fuzzy - rgb | -0.0112 | [-0.0254, +0.0020] | -0.0152 | [-0.0350, +0.0032] | 18 vs 29 | 0.144 |
| Dataset 1 | 1003 | final_fuzzy - lab3 | +0.0081 | [-0.0061, +0.0223] | +0.0242 | [-0.0038, +0.0544] | 29 vs 21 | 0.322 |
| Dataset 1 | 1003 | final_fuzzy - hard | -0.0010 | [-0.0122, +0.0102] | -0.0098 | [-0.0280, +0.0067] | 16 vs 17 | 1 |
| Dataset 1 | 1003 | final_fuzzy - rgb_fcm | +0.0020 | [-0.0071, +0.0112] | +0.0186 | [-0.0016, +0.0413] | 13 vs 11 | 0.839 |
| Dataset 2 | 1001 | final_fuzzy - rgb | -0.0963 | [-0.1481, -0.0519] | -0.0793 | [-0.1349, -0.0375] | 0 vs 13 | 0.000244 |
| Dataset 2 | 1001 | final_fuzzy - lab3 | +0.6889 | [+0.5926, +0.7778] | +0.8727 | [+0.8103, +0.9173] | 99 vs 6 | 8.44e-23 |
| Dataset 2 | 1001 | final_fuzzy - hard | -0.0593 | [-0.1111, -0.0148] | -0.0554 | [-0.1106, -0.0133] | 2 vs 10 | 0.0386 |
| Dataset 2 | 1001 | final_fuzzy - rgb_fcm | -0.0889 | [-0.1407, -0.0444] | -0.0646 | [-0.1076, -0.0309] | 0 vs 12 | 0.000488 |
| Dataset 2 | 1002 | final_fuzzy - rgb | -0.0444 | [-0.0889, -0.0074] | -0.0185 | [-0.0535, +0.0260] | 1 vs 7 | 0.0703 |
| Dataset 2 | 1002 | final_fuzzy - lab3 | -0.0519 | [-0.0889, -0.0148] | -0.0332 | [-0.0608, -0.0111] | 0 vs 7 | 0.0156 |
| Dataset 2 | 1002 | final_fuzzy - hard | +0.0074 | [-0.0296, +0.0444] | +0.0046 | [-0.0201, +0.0289] | 4 vs 3 | 1 |
| Dataset 2 | 1002 | final_fuzzy - rgb_fcm | -0.0444 | [-0.0889, -0.0074] | -0.0185 | [-0.0534, +0.0253] | 1 vs 7 | 0.0703 |

