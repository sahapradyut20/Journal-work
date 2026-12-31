# Review fixes — validation-selected config, multi-seed final, baselines

Selection uses NO test data. Test is touched once per final/baseline seed, for reporting only.
Thin selection set: full validation split (n=903), untouched by stage-1/2 training (those fit 90% of train, early-stopped on the other 10% of train).
SciDB has no validation split: selection set is the 10% stratified train monitor carve-out (n=54) that stage-1/2 checkpoints early-stopped on — NOT an untouched set; selection metrics there are optimistic and noisy. Disclosed, not hidden.
HP = existing best HP per dataset (selected on a 20% train holdout, not test, but conditional on the original test-selected K/mechanism; HP search not re-run).
Final/baseline protocol = original final stage: fit all train, early-stop monitor (thin: stratified 300 of validation; scidb: stratified 15% of train, which is also in fit set, as original), seeds [1001, 1002, 1003] (fresh; original final seeds 143-145). Baselines use the same HP/splits/seeds; RGB and LAB inputs scaled /255 (membership inputs are already 0-1).
Hard-assignment = argmax one-hot of the validation-chosen mechanism/K membership. RGB-FCM = FCM fitted in RGB space at chosen K (500 px/train image, seed 42, as LAB FCM).
Thin trainings use bf16 autocast, scidb fp32 (as original pipeline). Sequential CPU, batch = HP batch.

## thin

Validation-selected: **GK-FCM K=30** on validation_full_903 (n=903). Original test-selected: FCM K=20.

### K selection (FCM checkpoints, selection set)

| K | Accuracy | Balanced acc | Macro-F1 | Source | Minutes |
|---|---|---|---|---|---|
| 10 | 0.8815 | 0.8751 | 0.8574 | existing_checkpoint | 0.6 |
| 20 | 0.8904 | 0.8952 | 0.8768 | existing_checkpoint | 0.6 |
| 30 | 0.9258 | 0.9290 | 0.9159 | existing_checkpoint | 0.9 |

### Mechanism selection at K=30 (selection set)

| Method | Accuracy | Balanced acc | Macro-F1 | Source | Minutes |
|---|---|---|---|---|---|
| FCM | 0.9103 | 0.9070 | 0.9013 | retrained_review_fixes | 29.0 |
| KFCM | 0.8948 | 0.9149 | 0.8953 | retrained_review_fixes | 22.8 |
| PFCM | 0.8859 | 0.8950 | 0.8688 | retrained_review_fixes | 15.6 |
| FLICM | 0.8882 | 0.9134 | 0.8912 | retrained_review_fixes | 13.8 |
| GK-FCM | 0.8870 | 0.9251 | 0.9014 | retrained_review_fixes | 10.1 |

### Final rerun (GK-FCM K=30, test, once per seed)

| Seed | Accuracy | Balanced acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Epochs | Minutes |
|---|---|---|---|---|---|---|---|---|
| 1001 | 0.9178 | 0.9463 | 0.9095 | 0.9463 | 0.9180 | 27 | 30 | 16.3 |
| 1002 | 0.9046 | 0.9303 | 0.8981 | 0.9303 | 0.8985 | 21 | 30 | 16.2 |
| 1003 | 0.9340 | 0.9597 | 0.9197 | 0.9597 | 0.9337 | 22 | 30 | 16.2 |

**Mean ± SD (3 seeds):** accuracy 0.9188 ± 0.0147, balanced acc 0.9454 ± 0.0147, macro-F1 0.9168 ± 0.0176.

### Baselines (test, once per seed)

| Baseline | Seed | Accuracy | Balanced acc | Macro-F1 | Best epoch | Epochs | Minutes |
|---|---|---|---|---|---|---|---|
| rgb | 1001 | 0.9452 | 0.9640 | 0.9503 | 22 | 30 | 6.5 |
| rgb | 1002 | 0.9624 | 0.9789 | 0.9597 | 29 | 30 | 6.5 |
| rgb | 1003 | 0.9452 | 0.9632 | 0.9489 | 27 | 30 | 7.3 |
| **rgb mean±SD (3)** | | **0.9509 ± 0.0100** | **0.9687 ± 0.0089** | **0.9530 ± 0.0059** | | | |
| lab3 | 1001 | 0.9127 | 0.9481 | 0.9198 | 29 | 30 | 6.3 |
| lab3 | 1002 | 0.9279 | 0.9434 | 0.9139 | 30 | 30 | 6.6 |
| lab3 | 1003 | 0.9259 | 0.9315 | 0.9095 | 13 | 23 | 5.4 |
| **lab3 mean±SD (3)** | | **0.9222 ± 0.0083** | **0.9410 ± 0.0086** | **0.9144 ± 0.0051** | | | |
| hard | 1001 | 0.8985 | 0.9116 | 0.9188 | 14 | 24 | 12.7 |
| hard | 1002 | 0.9228 | 0.9522 | 0.9222 | 29 | 30 | 17.0 |
| hard | 1003 | 0.9350 | 0.9601 | 0.9435 | 26 | 30 | 17.6 |
| **hard mean±SD (3)** | | **0.9188 ± 0.0186** | **0.9413 ± 0.0260** | **0.9282 ± 0.0134** | | | |
| rgb_fcm | 1001 | 0.9289 | 0.9533 | 0.9255 | 19 | 29 | 25.0 |
| rgb_fcm | 1002 | 0.9178 | 0.9441 | 0.9079 | 29 | 30 | 26.7 |
| rgb_fcm | 1003 | 0.9320 | 0.9495 | 0.9151 | 22 | 30 | 26.5 |
| **rgb_fcm mean±SD (3)** | | **0.9262 ± 0.0075** | **0.9490 ± 0.0046** | **0.9162 ± 0.0089** | | | |

## scidb

Validation-selected: **FLICM K=10** on train_monitor_carveout_10pct (n=54). Original test-selected: GK-FCM K=30.

### K selection (FCM checkpoints, selection set)

| K | Accuracy | Balanced acc | Macro-F1 | Source | Minutes |
|---|---|---|---|---|---|
| 10 | 1.0000 | 1.0000 | 1.0000 | existing_checkpoint | 0.0 |
| 20 | 1.0000 | 1.0000 | 1.0000 | existing_checkpoint | 0.0 |
| 30 | 1.0000 | 1.0000 | 1.0000 | existing_checkpoint | 0.0 |

### Mechanism selection at K=10 (selection set)

| Method | Accuracy | Balanced acc | Macro-F1 | Source | Minutes |
|---|---|---|---|---|---|
| FCM | 0.2037 | 0.1250 | 0.0423 | retrained_review_fixes | 1.9 |
| KFCM | 0.0370 | 0.1250 | 0.0089 | retrained_review_fixes | 1.8 |
| PFCM | 0.2037 | 0.1250 | 0.0423 | retrained_review_fixes | 1.8 |
| FLICM | 1.0000 | 1.0000 | 1.0000 | retrained_review_fixes | 4.5 |
| GK-FCM | 0.2037 | 0.1250 | 0.0423 | retrained_review_fixes | 0.9 |

### Final rerun (FLICM K=10, test, once per seed)

| Seed | Accuracy | Balanced acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Epochs | Minutes |
|---|---|---|---|---|---|---|---|---|
| 1001 | 0.9037 | 0.9275 | 0.9244 | 0.9275 | 0.9207 | 13 | 23 | 7.7 |
| 1002 | 0.9481 | 0.9694 | 0.9669 | 0.9694 | 0.9668 | 31 | 40 | 13.7 |
| 1003 | 0.9556 | 0.9745 | 0.9720 | 0.9745 | 0.9711 | 39 | 40 | 12.6 |

**Mean ± SD (3 seeds):** accuracy 0.9358 ± 0.0280, balanced acc 0.9572 ± 0.0258, macro-F1 0.9529 ± 0.0279.

### Baselines (test, once per seed)

| Baseline | Seed | Accuracy | Balanced acc | Macro-F1 | Best epoch | Epochs | Minutes |
|---|---|---|---|---|---|---|---|
| rgb | 1001 | 1.0000 | 1.0000 | 1.0000 | 38 | 40 | 8.3 |
| rgb | 1002 | 0.9926 | 0.9861 | 0.9853 | 37 | 40 | 8.6 |
| **rgb mean±SD (2)** | | **0.9963 ± 0.0052** | **0.9931 ± 0.0098** | **0.9926 ± 0.0104** | | | |
| lab3 | 1001 | 0.2148 | 0.1208 | 0.0480 | 1 | 11 | 2.3 |
| lab3 | 1002 | 1.0000 | 1.0000 | 1.0000 | 39 | 40 | 8.2 |
| **lab3 mean±SD (2)** | | **0.6074 ± 0.5552** | **0.5604 ± 0.6217** | **0.5240 ± 0.6732** | | | |
| hard | 1001 | 0.9630 | 0.9766 | 0.9761 | 37 | 40 | 13.2 |
| hard | 1002 | 0.9407 | 0.9654 | 0.9623 | 39 | 40 | 13.5 |
| **hard mean±SD (2)** | | **0.9519 ± 0.0157** | **0.9710 ± 0.0079** | **0.9692 ± 0.0098** | | | |
| rgb_fcm | 1001 | 0.9926 | 0.9861 | 0.9853 | 37 | 40 | 16.3 |
| rgb_fcm | 1002 | 0.9926 | 0.9861 | 0.9853 | 37 | 40 | 17.3 |
| **rgb_fcm mean±SD (2)** | | **0.9926 ± 0.0000** | **0.9861 ± 0.0000** | **0.9853 ± 0.0000** | | | |

## Caveats (read before citing)

- Tie-breaking was predeclared in code before any selection result was seen: macro-F1, then balanced acc, then accuracy, then smaller K / earlier method in [FCM, KFCM, PFCM, FLICM, GK-FCM].
- Thin mechanism choice is a near-tie on validation macro-F1: GK-FCM 0.90135 vs FCM 0.90130 at K=30 (FCM accuracy higher, 0.9103 vs 0.8870; GK-FCM balanced acc higher, 0.9251 vs 0.9070). Single seed (42) per mechanism, as in the original stage 2.
- SciDB K choice is uninformative: all three K checkpoints score a perfect 1.0000 on the n=54 monitor carve-out, so the predeclared smaller-K tie-break chose K=10. Mechanism retrains at K=10 then mostly collapsed (FCM/KFCM/PFCM/GK-FCM monitor macro-F1 0.009-0.042, best epoch 1, early-stopped at epoch 11 before the BatchNorm warm-up breakthrough; membership maps verified sane) and only FLICM survived (1.0000). SciDB validation-selected FLICM K=10 therefore reflects single-seed training instability on a tiny early-stopping set, not evidence FLICM/K=10 is best. Its 3-seed test result is correspondingly below the original test-selected GK-FCM K=30 result.
- Baseline instability likewise: scidb LAB-3ch seed1001 collapsed (test acc 0.2148, best epoch 1) while seed1002 is perfect (1.0000); the 2-seed mean for that cell is not meaningful - cite both seeds.
- RGB cache verified exact: RGB->LAB conversion of cached RGB reproduces the existing LAB cache bit-exactly on spot-checked images.
- Wall-clock minutes include CPU contention with other agents and several runtime restarts (resumable store skipped completed entries; interrupted trainings were restarted from scratch with the same seed and reproduced identical early-epoch losses). Summed recorded entry minutes = 382.1 across 38 entries (16 selection evaluations/retrains, 6 final, 16 baselines).
- No GitHub push (approval expired; staged only).

## Files

- `run_review_fixes.py` code; `results.json` full store; `selection.csv`, `final.csv`, `baselines.csv`;
- `chosen_thin.json`, `chosen_scidb.json`; `progress.log`; checkpoints in `ckpts/`, probs in `probs/`,
  fitted params in `params/`, RGB cache in `rgb_cache/` (not for GitHub).
- Not pushed to GitHub (approval expired; staged only).
