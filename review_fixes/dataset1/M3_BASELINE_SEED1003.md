# Payel M3 fix — Dataset 1 CNN baselines, third seed (1003)

Run 2026-12-31 by Trishan. Same protocol/HP/splits as seeds 1001–1002
(`run_review_fixes.py --phase baselines3 --dataset thin`, resumable store;
fit = all 1,675 train, monitor = stratified 300 of validation, test n=985
touched once per baseline for reporting). Dataset 2 not run (still n=2,
compact results-only). Paper not edited; no GitHub push.

## Seed 1003 results (test)

| Baseline | Accuracy | Balanced acc | Macro-F1 | Best epoch | Epochs | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| raw RGB | 0.9452 | 0.9632 | 0.9489 | 27 | 30 | 7.3 |
| LAB-3ch | 0.9259 | 0.9315 | 0.9095 | 13 | 23 | 5.4 |
| hard assignment (GK-FCM K=30 argmax) | 0.9350 | 0.9601 | 0.9435 | 26 | 30 | 17.6 |
| RGB-FCM (K=30) | 0.9320 | 0.9495 | 0.9151 | 22 | 30 | 26.5 |

Total wall time 58.8 min sequential CPU (incl. load/report).

## Dataset 1 mean ± SD, now n=3 (sample SD; seeds 1001, 1002, 1003)

| Model | Accuracy % | Balanced acc | Macro-F1 |
|---|---:|---:|---:|
| fuzzy GK-FCM K=30 (final, unchanged) | 91.88 ± 1.47 | 0.9454 ± 0.0147 | 0.9168 ± 0.0176 |
| raw RGB | **95.09 ± 1.00** (was 95.38 ± 1.22, n=2) | 0.9687 ± 0.0089 | 0.9530 ± 0.0059 |
| LAB-3ch | 92.22 ± 0.83 (was 92.03 ± 1.08) | 0.9410 ± 0.0086 | 0.9144 ± 0.0051 |
| hard assignment | 91.88 ± 1.86 (was 91.07 ± 1.72) | 0.9413 ± 0.0260 | **0.9282 ± 0.0134** |
| RGB-FCM | 92.62 ± 0.75 (was 92.34 ± 0.79) | 0.9490 ± 0.0046 | 0.9162 ± 0.0089 |

Honest reading: raw RGB still beats fuzzy on every seed (mean gap
−3.21 pp). Hard assignment now exactly ties fuzzy mean accuracy
(0.91878 both) and has higher mean macro-F1 (0.9282 vs 0.9168) — soft
membership still does not beat hard assignment. LAB-3ch and RGB-FCM mean
accuracy sit above fuzzy, macro-F1 essentially equal/slightly below.
Seed 1003 is also the best final seed (93.40%), so seed-1003 paired gaps
are the smallest; do not cherry-pick that seed alone.

## Paired stats, seed 1003 (final fuzzy − baseline, n=985, B=10,000, boot seed 42)

| Comparison | Δacc | 95% CI | Δmacro-F1 | 95% CI | Discordant | McNemar p |
|---|---:|---|---:|---|---:|---:|
| − raw RGB | −0.0112 | [−0.0254, +0.0020] | −0.0152 | [−0.0350, +0.0032] | 18 vs 29 | 0.144 |
| − LAB-3ch | +0.0081 | [−0.0061, +0.0223] | +0.0242 | [−0.0038, +0.0544] | 29 vs 21 | 0.322 |
| − hard | −0.0010 | [−0.0122, +0.0102] | −0.0098 | [−0.0280, +0.0067] | 16 vs 17 | 1.000 |
| − RGB-FCM | +0.0020 | [−0.0071, +0.0112] | +0.0186 | [−0.0016, +0.0413] | 13 vs 11 | 0.839 |

Mean Δacc across the 3 matched seeds: RGB −0.0321, LAB-3ch −0.0034,
hard 0.0000, RGB-FCM −0.0074. Mean Δmacro-F1: RGB −0.0362, LAB-3ch
+0.0024, hard −0.0114, RGB-FCM +0.0006. Full 12 Dataset 1 rows in
`paired_stats.csv/.json` (Dataset 2 rows unchanged, recomputed from
existing probs only). Multiplicity control still outstanding (M3 rest).

## Files changed

- `review_fixes/run_review_fixes.py` — added `baselines3` phase (excluded
  from `all`, so no silent Dataset 2 run).
- `review_fixes/dataset1_convergence.py` — paired seeds (1001, 1002, 1003);
  missing probs skipped.
- `review_fixes/results.json`, `baselines.csv`, `summary.json`,
  `RESULTS_REVIEW.md`, `progress.log` — seed-1003 rows / n=3 aggregates.
- `review_fixes/ckpts/baseline_thin_{rgb,lab3,hard,rgb_fcm}_seed1003.pt`
- `review_fixes/probs/baseline_thin_{rgb,lab3,hard,rgb_fcm}_seed1003_test_probs.npy`
  (each 985×19, rows sum to 1)
- `review_fixes/dataset1/paired_stats.csv/.json`,
  `dataset1/DATASET1_CONVERGENCE.md`, `dataset1/progress.log`
- `review_fixes/baselines3_thin_stdout.log`
- Backups: `baselines_n2_backup_20261231.csv`,
  `results_backup_before_seed1003_20261231.json`,
  `dataset1/paired_stats_n2_backup_20261231.{csv,json}`
