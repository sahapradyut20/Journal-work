# Audit / statistics review — thin-section + SciDB pipelines

Date: 2026-12-31. Scope: CPU-light audit only; no CNN training, no GitHub push.
Inputs read: `results/RESULTS.md`, `pipeline.py`, `shap_stage.py`, `prepare_data.py`,
notebooks `huggingface_thin_section.py` / `Journal_work.py`, LAB caches + meta JSON
under `data/lab/`, saved `*_test_probs.npy`, `final_run2.pt` models, saved
`shap/shap_values.csv`. Scripts and machine-readable outputs are in this folder:
`dataset_audit.py`, `dataset_audit_extra.py`, `bootstrap_stats.py`,
`robustness_shap.py`; `dataset_audit.json`, `dataset_audit_extra.json`,
`bootstrap_stats.json`, `robustness.json`, `shap_validation.json`,
`inventory_{thin,scidb}.json`, `nearest_cross_split_pairs.csv`,
`shap_incorrect_{thin,scidb}.csv`, `deletion_curves_*.npz`.

Headline verdicts:

1. **No exact train–test duplicate leakage** in either dataset (SHA-256 of file
   bytes and of the 224×224 LAB model input). But thin-section has real
   **specimen-level non-independence**: 315/985 test images (32.0%) are siltstone
   crops whose specimen ID also appears in train, and the splits are
   source-blocked/sequential, not random. SciDB split is a clean stratified
   random 80/20 at image level, with no filename-group overlap.
2. **The across-3-runs t-test vs chance must be deleted** (n=3 seeds; scidb
   SD=0 gives t=inf, p=0). Bootstrap 95% CIs over test images are in §2.
   Ensemble does **not** significantly beat the best single thin run.
3. K and mechanism were **selected on the test set** (pipeline.py stage 1/2:
   `BEST_K`/`BEST_METHOD` = argmax test macro-F1), so stage-1/2 differences are
   selection metrics, not confirmatory evidence; several are within noise.
4. **Robustness is poor**: ±15% white-balance shift drops thin subset
   accuracy 0.931 → 0.48–0.58; contrast ×0.8 → 0.442 (scidb 0.993 → 0.719).
   No raw-pixel baseline exists, so this is membership-model degradation only.
5. **SHAP ordering passes deletion faithfulness** (AUC desc vs random: thin
   correct 0.081 vs 0.259, incorrect 0.031 vs 0.110; scidb correct 0.145 vs
   0.475, incorrect 0.001 vs 0.468) but SHAP values are **background-sensitive**
   (uniform-bg recomputation r=0.52 thin / 0.41 scidb) and the saved subsets
   contain **zero incorrect predictions**.

---

## 1. Dataset audit

### 1.1 Provenance (what the files actually say)

**Thin-section (`thin`)**: `data/Thin_Section_Dataset/README.md` is the
VyasAI/Thin_Section_Dataset card (CC-BY-NC-4.0): "thin section images of 19
rocks and minerals compiled from various open-source websites" (Mendeley Data,
Digital Rocks Portal, datadryad.org, Science Direct named, with no per-image
source, licence, specimen, microscope, or magnification metadata). The notebook
downloads it from Hugging Face to Drive; RESULTS.md notes the HF repo is gated,
so the run used Pradyut's Drive copy with the same train/validation/test
folders. There is **no split-generation code or seed anywhere** for thin — the
splits are inherited as-is. 9 stray annotation `.json` files sit in
`train/biotite/` (ignored by the image scan; biotite train is 91 images, not
100). 35 train images are pre-augmented rotations (`aug_rot090_*`: 15
Massive_calcareous_siltstone, 20 Porous_calcareous_siltstone) whose unrotated
originals are also in train.

**SciDB (`scidb`)**: `Journal_work.py` cells 3–8: images from Drive folder
`scidb_data/<class>/`, label = parent folder, stratified 80/20
`train_test_split(test_size=0.20, stratify=label, random_state=42)`, saved as
`train_80.csv` / `test_20_HOLDOUT.csv`, with a path-disjointness assert. No
provenance metadata at all in the folder (no README, no source, no imaging
conditions); "SciDB" is only a folder name in the notebook. All 671 images are
2560×1920 JPEGs. 8 images are `001()withscale.jpg` variants (7 train, 1 test —
Common Pyroxene), i.e. a scale-bar version of specimen 001 (see §1.3).

### 1.2 Support counts (images actually used, from LAB meta)

Thin: train 1675 / validation 903 / test 985 (total 3563), 19 classes.
SciDB: train 536 / test 135 (total 671), 8 classes; no validation split
(final early stopping monitors a 15% carve-out **of the training set that is
also trained on** — `fit_idx=idx_all`, pipeline.py final stage — so scidb
early stopping is not on held-out data; thin final monitors a stratified
300-image subset of validation, properly held out).

| thin class | train | val | test | | scidb class | train | test |
|---|---|---|---|---|---|---|---|
| carbonate | 100 | 100 | 100 | | Common Pyroxene | 118 | 30 |
| Massive_calcite-cemented_siltstone | 100 | 100 | 100 | | Peridot | 108 | 27 |
| coal | 100 | 100 | 100 | | Plagioclase | 89 | 23 |
| sandstone | 100 | 100 | 100 | | Amphibole | 85 | 21 |
| Bioturbated_siltstone | 100 | 100 | 100 | | Crossstone | 49 | 12 |
| debris_rock | 100 | 90 | 86 | | Sago | 35 | 9 |
| Massive_calcareous_siltstone | 100 | 70 | 80 | | Tourmaline | 30 | 8 |
| Argillaceous_siltstone | 100 | 55 | 90 | | Garnet | 22 | 5 |
| Porous_calcareous_siltstone | 100 | 30 | 85 | | | | |
| biotite | 91 | 24 | 25 | | | | |
| pyroxene | 100 | 18 | 20 | | | | |
| olivine | 100 | 18 | 16 | | | | |
| staurolite | 96 | 13 | 13 | | | | |
| plagioclase | 90 | 13 | 9 | | | | |
| hornblende | 72 | 17 | 17 | | | | |
| oolites | 82 | 11 | 10 | | | | |
| granite | 60 | 19 | 16 | | | | |
| Andalusite | 60 | 19 | 14 | | | | |
| actinolite | 24 | 6 | 4 | | | | |

Consequences: thin test support ranges 4 (actinolite) to 100; a per-class
recall on 4 images has granularity 0.25 and the reported actinolite F1=0.80 /
oolites F1=0.71 / plagioclase F1=0.95 are single-image statements. Macro-F1
weights actinolite (n=4) equally with carbonate (n=100). SciDB test support
5 (Garnet) to 30; the single scidb test error is 1/9 Sago images.

### 1.3 Exact and near-duplicate detection across splits

Method (`dataset_audit.py`): SHA-256 of original file bytes; SHA-256 of the
224×224 LAB array the model sees; 64-bit DCT pHash on the LAB L channel;
mean-absolute-difference (MAD) of 8×8 downsampled LAB (0–1 scale) for every
cross-split pair (thin train–test 1,649,875 pairs; scidb 72,360 pairs);
filename specimen-group overlap.

**Exact duplicates**

- Thin: 3 file-byte duplicate groups (6 images), **1 cross-split**:
  `train/Andalusite/025(-).jpg` = `validation/Andalusite/040(-).jpg`.
  LAB-input duplicates: 4 groups, 2 cross-split (the Andalusite pair plus
  `train/carbonate/0040.png` = `validation/carbonate/3259.png` after resize).
  **Zero exact duplicates touch the test split.** No cross-label duplicates.
- SciDB: 1 duplicate group, both in train (`Tourmaline/036().jpg` =
  `037().jpg`). Zero cross-split, zero cross-label.

**Near-duplicates (pHash Hamming distance, cross-split pair counts)**

| pair | pairs | Ham=0 | Ham≤4 | Ham≤10 |
|---|---|---|---|---|
| thin train–validation | 1,512,525 | 12 | 63 | 203 |
| thin train–test | 1,649,875 | 11 | 59 | 199 |
| thin validation–test | 889,455 | 9 | 56 | 180 |
| scidb train–test | 72,360 | 0 | 1 | 2 |

The thin Ham≤4 pairs are almost entirely **within** the three 500×500 PNG
classes (train–test: carbonate 24, coal 19, sandstone 11 of 59; plus 5
Massive_calcareous_siltstone same-specimen crop pairs, e.g.
`48_10X PP 1_tc` train vs `48_10X PP 2_tc` test). These PNG classes are
near-uniform synthetic-looking images (median unique colours in the 224 LAB
input ≈80–206, vs 10k–34k for the JPEG classes), so pHash/MAD near-identity
reflects low image complexity, not literal copying — closest train–test MAD is
6.1e-05 (`train/coal/0042.png` vs `test/coal/3691.png`) with no exact match.
But it does mean carbonate/coal/sandstone (300/985 = 30.5% of thin test, all
scored ≈1.00 F1) are trivially separable low-complexity images; they inflate
headline accuracy and should be reported separately. SciDB has essentially no
near-duplicates (1 pair Ham≤4: Sago–Sago; closest MAD 0.0011,
Tourmaline 023 train vs 021 test — same dark-background style, not a copy).
Nearest-neighbour (8×8 LAB MAD) of a test image in train: thin median 0.018,
5th percentile 0.0012; scidb median 0.035, 5th percentile 0.0031. Same-label
nearest neighbour: thin 686/985 (69.6%), scidb 92/135 (68.1%).

**Filename specimen groups (the real thin leakage)**

- Fine group (siltstone `<specimen>_10X PP <view>` with its 5 crops
  `_bc/_bl/_tc/_tl/_tr`; mineral `<num>` across (+)/(−)/withscale): only
  **2 cross-split groups** in thin, both validation–test polarisation pairs
  (biotite 109, staurolite 054). **0 test images share a fine group with
  train.** SciDB: 0 cross-split groups.
- Coarse group (siltstone specimen ID alone): **70 cross-split groups;
  315/985 test images (32.0%) share a specimen ID with train** —
  Argillaceous 55/90, Bioturbated 65/100, Massive_calcareous 60/80,
  Massive_calcite-cemented 75/100, Porous_calcareous 60/85 (i.e. 61–75% of
  each siltstone class's test set; siltstones are 455/985 of test). Different
  views (1/2/S) of the same thin-section specimen are split across
  train/validation/test. These are not duplicates, but they are not
  independent specimens either: test performance on siltstones estimates
  "new field of view of a seen specimen", not "new specimen". The two
  hardest classes (Porous F1 0.66, Massive_calcite-cemented 0.83) are in this
  group, so the leakage does not trivially explain away the errors, but any
  generalisation claim must be specimen-grouped or explicitly caveated.
  202 test images also share a specimen with validation (the early-stopping
  monitor), so model selection is specimen-aware too.
- SciDB `withscale`: 8 images, one per class, each a scale-bar re-render of
  that class's specimen 001. For Common Pyroxene both `001().jpg` and
  `001()withscale.jpg` are in test; for the other 7 classes the withscale
  version is in train and the plain 001 is also in train (filename-group
  check: 0 cross-split groups). So no train–test copy, but the test set
  contains one near-duplicate pair of itself and scale-bar presence is
  split-correlated (7/8 withscale in train).

**Source-blocked splits (thin).** Filename numbering shows the splits are
sequential blocks of each source collection, not random: e.g. Andalusite
train 001–029, validation 030–040, test 041–054 (test all (−) polarisation);
actinolite 001–011 / 012–014 / 015–018; granite 001–032 / 033–051 / 052–067;
carbonate/coal/sandstone train 0001–0100, validation 3201–3300, test
3601–3700; debris_rock train `12DX/13ES`, validation `16DZ/16SC`, test
`16SC/17SC`. Several classes have numbering gaps (biotite train ends 045,
validation starts 097; olivine train ends 060, validation starts 101;
pyroxene train ends 063, validation starts 110), i.e. chunks of the source
collection are missing entirely. Polarisation is split-correlated: train has
480 (+) / 276 (−) / 18 withscale, test 82 (+) / 62 (−) / 0 withscale, and
per class test is often single-polarity (Andalusite, actinolite, granite,
oolites test all (−); hornblende, olivine, plagioclase, pyroxene test all (+)).
A model can exploit polarity/source style; conversely test is a harder,
shifted distribution than a random split. Either way, "test accuracy" here is
not an i.i.d. estimate.

**Source fingerprinting.** Image dimensions identify the source collection,
hence partially the class: thin has only 5 distinct sizes — siltstones all
644×644, carbonate/coal/sandstone all 500×500 PNG, debris_rock all
4908×3264, biotite all 2592×1944, the other 9 mineral classes 2560×1920.
After resize to 224×224 the dimensions are gone, but resampling artefacts,
compression, colour palette and background style remain class-correlated.
SciDB is uniform (all 2560×1920 JPEG) — cleaner in this respect, though
classes differ strongly in mean brightness (test mean L: Tourmaline 2.0,
Sago 6.7, Crossstone 6.6 vs Garnet 116.2, sampled) so a colour/brightness
shortcut is available and is exactly what a LAB colour-cluster model will use.

### 1.4 Class taxonomy issues

**Thin** mixes three ontological levels in one flat 19-way label set:
(i) mineral species (Andalusite, actinolite, biotite, hornblende, olivine,
plagioclase, pyroxene, staurolite — note actinolite/hornblende are both
amphiboles, pyroxene/olivine/plagioclase are groups/series, not species);
(ii) rock types (granite, sandstone, debris_rock, coal, carbonate, oolites —
oolites is a texture/grain type, carbonate a composition, coal an organic
rock); (iii) five siltstone facies that are mutually exclusive only by
diagenetic description (Argillaceous / Bioturbated / Massive_calcareous /
Massive_calcite-cemented / Porous_calcareous). A granite thin section
*contains* plagioclase, biotite and hornblende; a siltstone contains quartz/
carbonate. The labels are therefore not mutually exclusive mineralogically —
the task is "which source collection did this image come from", and the
confusion matrix confirms it: essentially all ensemble errors are within the
siltstone block (Porous→Massive_calcite-cemented 26, Porous→Massive_calcareous
14) plus debris_rock→oolites 7. The paper must not call this 19-mineral
identification; it is 19-class image classification over mixed mineral/rock/
facies labels. Case inconsistency (Andalusite vs actinolite) is cosmetic but
signals merged sources.

**SciDB**: Amphibole and Common Pyroxene are mineral groups; Garnet and
Tourmaline are groups; Plagioclase is a solid-solution series; Peridot is the
gem variety of olivine; **Crossstone** is the archaic name for chiastolite, a
variety of andalusite (cross-shaped graphite inclusions) — a variety-level
label alongside group-level labels; **Sago** is not a standard IMA mineral
name (no such species; possibly a local/trade name or a transliteration —
unverified from any file in the dataset). Without provenance, Sago and
Crossstone labels cannot be defined in the paper beyond "folder name in the
source collection", and a reviewer will ask. Crossstone/Sago/Tourmaline are
also the three darkest classes (mean L 6.6/6.7/2.0), so their separability may
be background/brightness, not mineralogy.

### 1.5 Leakage verdict

- Exact-duplicate train→test leakage: **none found** in either dataset.
- Thin: **specimen-level leakage for siltstones** (32% of test), source-blocked
  sequential splits, polarity/source-style correlation, pre-augmented train
  images, 1 exact train–validation duplicate, and **test-set selection of K
  and mechanism** (pipeline stage 1/2). Headline thin accuracy is an
  optimistic, non-i.i.d. estimate; a specimen-grouped split is the fix.
- SciDB: split itself is clean stratified random at image level; remaining
  issues are test-set selection of K/mechanism, early stopping on a
  training subset in the final stage, tiny test n=135, and undefined labels.
  The 0.9926 accuracy is 134/135 — one image.

---

## 2. Bootstrap statistics (replaces the t-test vs chance)

Method (`bootstrap_stats.py`): nonparametric bootstrap over test images,
B=10,000, seed 42, percentile 95% CI, unstratified (macro-F1 over all classes,
zero-division=0). Paired comparisons use the same resamples for both models;
McNemar exact test on discordant images. The RESULTS.md one-sample t-test
across 3 seeds vs 1/C (thin t=83.34, p=7.2e-05; scidb t=inf, p=0 because
SD=0) is invalid: 3 seeds are not independent samples of test performance, the
null (uniform guessing) is not the relevant baseline, and SD=0 does not mean
zero uncertainty — scidb accuracy CI below is [0.9778, 1.0000], i.e. ±1 image.

Baselines: thin majority class (100/985) accuracy **0.1015**, macro-F1
**0.0097**; uniform chance 0.0526; prior-proportional guessing expected
accuracy 0.0840. SciDB majority (Common Pyroxene, 30/135) accuracy **0.2222**,
macro-F1 **0.0455**; uniform chance 0.1250; prior-proportional 0.1598.

### 2.1 Final runs + ensemble

| dataset / model | acc | acc 95% CI | macro-F1 | F1 95% CI |
|---|---|---|---|---|
| thin final_run1 | 0.9259 | [0.9086, 0.9421] | 0.9228 | [0.8911, 0.9447] |
| thin final_run2 | 0.8914 | [0.8711, 0.9107] | 0.8965 | [0.8611, 0.9186] |
| thin final_run3 | 0.9015 | [0.8822, 0.9198] | 0.9047 | [0.8697, 0.9271] |
| thin ensemble3 | 0.9198 | [0.9025, 0.9360] | 0.9251 | [0.8926, 0.9453] |
| scidb final_run1 | 0.9926 | [0.9778, 1.0000] | 0.9904 | [0.9625, 1.0000] |
| scidb final_run2 | 0.9926 | [0.9778, 1.0000] | 0.9853 | [0.9433, 1.0000] |
| scidb final_run3 | 0.9926 | [0.9778, 1.0000] | 0.9904 | [0.9625, 1.0000] |
| scidb ensemble3 | 0.9926 | [0.9778, 1.0000] | 0.9904 | [0.9625, 1.0000] |

Note the bootstrap CI (test-sample uncertainty, ~±0.017 thin acc) and the
seed SD (0.0177) are the same order; reporting mean ± SD over 3 seeds alone
understates total uncertainty. SciDB CIs are degenerate at the top because
there is only 1 error in 135.

### 2.2 Paired comparisons (Δ = first − second; paired bootstrap CI + McNemar)

Thin final/ensemble:
- run1 − run2: Δacc +0.0345 [0.0183, 0.0518], ΔF1 +0.0263 [0.0046, 0.0478],
  McNemar 52 vs 18 discordant, p=5.8e-05. Seed variance is real, not noise.
- run1 − run3: Δacc +0.0244 [0.0132, 0.0355], ΔF1 +0.0181 [−0.0052, 0.0410],
  McNemar p=3.9e-05.
- run2 − run3: Δacc −0.0102 [−0.0274, 0.0061], McNemar p=0.275 (n.s.).
- **ensemble − run1: Δacc −0.0061 [−0.0162, 0.0030], ΔF1 +0.0023
  [−0.0100, 0.0177], McNemar p=0.307 — the ensemble does not beat the best
  single run** (and "best" is itself test-selected). Ensemble − run2:
  Δacc +0.0284 [0.0152, 0.0416], p=4.1e-05; ensemble − run3: Δacc +0.0183
  [0.0071, 0.0294], ΔF1 +0.0204 [−0.0009, 0.0414], p=0.0029. The ensemble
  mainly insures against a bad seed.

SciDB final/ensemble: all runs make the same single error (0 discordant pairs
between any two final runs/ensemble; Δacc=0, McNemar p=1). Run2's lower
macro-F1 (0.9853 vs 0.9904) is the same error landing in a different class
pair. No seed-uncertainty claim is possible from these 3 runs.

Stage-1/2 (single run each, **selected on this same test set** — descriptive
only): thin K20−K10 Δacc +0.0254 [0.0071, 0.0437], ΔF1 +0.0427
[0.0171, 0.0711]; **K20−K30 Δacc +0.0122 [−0.0030, 0.0284], ΔF1 +0.0037
[−0.0220, 0.0273] (n.s. — K=20 vs 30 is not established)**. Thin mechanism
FCM−KFCM Δacc −0.0020 [−0.0173, 0.0132], ΔF1 +0.0044 [−0.0191, 0.0290]
(n.s. — FCM "best mechanism" is a coin flip vs KFCM); FCM−PFCM Δacc +0.0162
[0.0000, 0.0325] (borderline); FCM−GK-FCM +0.0315 [0.0142, 0.0487];
FCM−FLICM +0.0345 [0.0152, 0.0538], ΔF1 +0.0336 [−0.0012, 0.0702].
SciDB GK-FCM−KFCM Δacc +0.0074 [−0.0148, 0.0370] (n.s., 2 vs 1 discordant);
GK-FCM−FCM +0.0296 [0.0000, 0.0667], McNemar p=0.219 (n.s.);
GK-FCM−PFCM +0.0815 [0.0296, 0.1407], p=0.0074; GK-FCM−FLICM +0.7778
(the collapsed run). SciDB K30−K20 Δacc 0.0000 [−0.0222, 0.0222], ΔF1
+0.0122 [−0.0104, 0.0466] (n.s.); K30−K10 Δacc +0.0444 [0.0000, 0.0889],
McNemar p=0.109 (n.s.). **Neither dataset establishes its chosen K or
mechanism over the runner-up.** Full CIs for every stage model are in
`bootstrap_stats.json`.

---

## 3. Robustness to illumination / white-balance perturbation

Method (`robustness_shap.py --stage robustness`): saved `final_run2.pt` model
(the SHAP model), membership prototypes **fixed** (not refit — deployment
shift), perturbation applied in RGB at 224×224 before LAB conversion and
membership computation, bf16 autocast inference (identity reproduces saved
run2 probs: max |Δp| = 0.0000 thin, 0.0054 scidb, the latter because scidb
originally ran fp32). Thin subset: stratified 20/class capped by support,
n=319, identity acc 0.9310 (subset is easier than full test 0.8914 — small
classes are over-represented). SciDB: full test n=135. **No raw-pixel baseline
model exists in `results/`, so membership-vs-raw robustness cannot be
compared; this is membership-model degradation only.** Training augmentation
was crop/flip/rot90 only — no colour augmentation — so brittleness is
expected, but its size is the finding.

| condition | thin acc | thin F1 | thin flip | scidb acc | scidb F1 | scidb flip |
|---|---|---|---|---|---|---|
| identity | 0.9310 | 0.9324 | 0.000 | 0.9926 | 0.9853 | 0.000 |
| brightness ×0.8 | 0.7461 | 0.7312 | 0.273 | 0.9556 | 0.8470 | 0.037 |
| brightness ×1.2 | 0.8339 | 0.8300 | 0.132 | 0.9926 | 0.9853 | 0.000 |
| contrast ×0.8 | **0.4420** | 0.3321 | 0.549 | **0.7185** | 0.4643 | 0.282 |
| contrast ×1.2 | 0.7053 | 0.6652 | 0.292 | 0.7852 | 0.7290 | 0.207 |
| gamma 0.8 | 0.8213 | 0.8345 | 0.141 | 0.9778 | 0.9671 | 0.022 |
| gamma 1.25 | 0.7524 | 0.7489 | 0.257 | 0.9926 | 0.9949 | 0.015 |
| WB warm R×1.15 B×0.85 | **0.5768** | 0.4954 | 0.426 | 0.7852 | 0.8213 | 0.222 |
| WB cool R×0.85 B×1.15 | **0.4765** | 0.4869 | 0.517 | 0.8000 | 0.7267 | 0.193 |
| WB strong R×1.3 B×0.7 | **0.2978** | 0.2153 | 0.709 | **0.4444** | 0.4210 | 0.563 |
| per-image channel gains U[0.85,1.15] | 0.6050 | 0.5910 | 0.382 | 0.8074 | 0.8408 | 0.185 |

Mean P(true class) tracks accuracy (thin identity 0.8726 → contrast×0.8
0.4276, WB-strong 0.2737; scidb 0.9852 → 0.6702 / 0.4473; full table in
`robustness.json`).

Interpretation: the membership representation uses **absolute** LAB colour
prototypes with no colour constancy, normalisation, or colour augmentation,
so a ±15% white-balance shift — well within microscope/camera variation —
destroys thin performance (0.93 → 0.48–0.58) and a −20% contrast change
halves it (0.44). SciDB is more robust to brightness/gamma (dark-background
specimens, saturated predictions) but equally fragile to contrast and
white balance. Any deployment/generalisation claim requires colour
augmentation or per-image colour normalisation and re-evaluation; as-is the
model is calibrated to the exact imaging pipeline of each source collection,
which is also what §1.3's source fingerprinting implies it may be exploiting.

---

## 4. SHAP validation

What was done (`robustness_shap.py --stage shap`): deletion curves masking
clusters to the same train-mean background + renormalise as `shap_stage.py`,
in descending-SHAP, ascending-SHAP, and random (mean of 2 permutations)
order; correct/incorrect breakdown; background sensitivity (deletion under 4
backgrounds + Kernel SHAP recomputed with a uniform background, NS=192);
cascading parameter randomisation (fc only, then fc + last conv block;
Kernel SHAP recomputed NS=192). What was **not** done: insertion curves,
SHAP recomputation for the full saved subsets under alt backgrounds (3
images/dataset only), randomisation of all layers, and any comparison with a
second explanation method (no GradCAM/occlusion model outputs saved for these
models). Subsets are small because each 224×224 forward is ~0.1 s on this CPU.

**Saved SHAP subsets contain zero incorrect predictions** (thin 57/57
correct, scidb 24/24 correct — selection preferred correct), so the saved
explanations say nothing about errors. New Kernel SHAP (same protocol,
NS=600) was computed for 6 randomly chosen thin errors (of 107 run2 test
errors; Bioturbated→oolites, 2× Massive_calcite-cemented→oolites,
2× Porous→Massive_calcite-cemented, Porous→Massive_calcareous) and the
single scidb error (Sago→Tourmaline, P(pred)=0.539). Saved in
`shap_incorrect_{thin,scidb}.csv`.

### 4.1 Deletion curves (mean P(predicted class); AUC = mean P over k=1..K masked, lower = faster deletion)

| set | n | P(k=0) | desc top1 | desc top3 | desc top5 | desc AUC | random AUC | asc AUC |
|---|---|---|---|---|---|---|---|---|
| thin saved correct (2/class) | 38 | 0.9255 | 0.5029 | 0.1405 | 0.0409 | **0.0810** | 0.2589 | 0.4345 |
| thin new incorrect | 6 | 0.6495 | 0.1955 | 0.1090 | 0.0230 | **0.0308** | 0.1096 | 0.3880 |
| scidb saved correct (3/class) | 24 | 0.9938 | 0.5422 | 0.2209 | 0.1326 | **0.1448** | 0.4754 | 0.8142 |
| scidb new incorrect | 1 | 0.5385 | 0.0001 | 0.0002 | 0.0002 | **0.0007** | 0.4677 | 0.8780 |

SHAP ordering is strongly faithful by this test in both datasets and for
both correct and incorrect predictions: masking the single top-SHAP cluster
roughly halves P(pred) for correct images (thin 0.926→0.503, scidb
0.994→0.542) and nearly eliminates it for the scidb error (0.539→0.0001),
while random/ascending deletion is far slower. Caveat: deletion and SHAP use
the **same masking/background**, so this validates internal consistency of
the attribution with the masking operator, not that the clusters are the
geologically correct reason. Note also P(k=K) = P(background image) is
0.0526 thin / 0.1250 scidb on average only because classes are balanced in
the subset; per class it ranges to 0.993 (scidb Peridot — the train-mean
background is already classified Peridot, which is why Peridot SHAP values
are ≈0 and its "top clusters" in RESULTS.md are meaningless).

### 4.2 Background sensitivity

Deletion AUC with the original SHAP order under alternative masking
backgrounds (thin n=18, scidb n=13, correct+incorrect): thin train-mean
0.0732, uniform 1/K 0.0923, zero 0.0764, test-mean 0.0900; scidb train-mean
0.1712, uniform 0.2106, zero 0.1589, test-mean 0.1714. Deletion conclusion is
robust to background choice. **The SHAP values themselves are not**:
recomputing Kernel SHAP with a uniform background (NS=192, 3 images/dataset)
gives correlation with the original train-mean-background SHAP of only
**0.52 thin** (per image 0.50, 0.74, 0.33) and **0.41 scidb** (−0.10, 0.72,
0.61), with top-1 cluster agreement 2/3 in each dataset. Cluster rankings in
the paper are therefore background-dependent and must be reported as
"relative to the train-mean membership background", not as absolute cluster
importance. (NS=192 vs original 600 adds Monte-Carlo noise, but not enough
to explain r≈0.4–0.5.)

### 4.3 Parameter-randomisation sanity check

Randomising the classifier head (fc) and recomputing SHAP (NS=192, same 3
images/dataset): mean correlation with original SHAP **0.23 thin**
(−0.51, 0.74, 0.47) and **−0.37 scidb** (−0.79, −0.05, −0.27); top-1
agreement 0/3 both. Randomising fc + last conv block: **0.06 thin**,
**0.13 scidb**; top-1 agreement 0/3 both. Mean |SHAP| collapses
(thin 0.0594 → 0.0014 fc-only → 0.0006 fc+block; scidb 0.0439 → 0.0031 →
0.0003), as it should when the explained output becomes near-constant.
Verdict: explanations do depend on learned parameters (magnitude and top-1
destroyed), but per-image correlation does not go cleanly to zero for every
image at fc-only stage (thin actinolite r=0.74) — with cluster-presence
inputs, part of the attribution pattern is input-driven. n=3/dataset is too
small for a stronger claim either way.

### 4.4 Other SHAP caveats from the saved outputs

- Model explained is run2 (lowest monitor loss), thin test acc 0.8914 — the
  worst of the 3 final runs; explanations do not describe the ensemble or
  run1. SciDB run2 is tied on accuracy but has the different single error.
- 3 images/class with correct-preference selection: class-mean SHAP and the
  within/between correlation Mann-Whitney test treat 57/24 images as the
  sample; pairs are not independent, so p=3e-23 / 1e-15 overstate evidence.
- Kernel SHAP with K=20/30 players and NS=600: coalition sampling is sparse
  relative to 2^K; no seed-repeat stability check was saved. The alt-bg
  recomputation above suggests rankings move substantially under protocol
  changes.

---

## 5. What must change before these numbers are paper claims

1. Delete the t-test vs chance; report bootstrap CIs (§2) and majority
   baselines. Do not claim ensemble > best single run, K=20>30 (thin) /
   K=30>20 (scidb), or FCM>KFCM (thin) / GK-FCM>KFCM,FCM (scidb) — all n.s.
   in paired tests, and K/mechanism were selected on the test set.
2. Thin: specimen-grouped split (siltstone specimen ID; mineral specimen
   number) or explicit caveat that 32% of test shares specimens with train;
   report carbonate/coal/sandstone (30.5% of test, near-uniform PNGs)
   separately; state splits are inherited source-blocked, not random.
3. Rename the task honestly: mixed mineral/rock/facies image classification
   (thin), folder-label classification with undefined Sago/Crossstone
   (scidb), unless provenance/definitions are obtained.
4. Robustness: colour augmentation / colour normalisation is required
   before any field-generalisation claim; current model loses 35–63 points
   of accuracy under ±15% white-balance or −20% contrast shifts (thin).
5. SHAP: report background dependence, include incorrect-prediction
   explanations, drop Peridot top-cluster claims, and do not present
   pair-count Mann-Whitney p-values as independent-sample evidence.
6. SciDB: n=135 test, 1 error — accuracy claims need the CI [0.978, 1.000]
   and the early-stopping-on-training-subset caveat.

## 6. Reproducibility

Scripts: `dataset_audit.py`, `dataset_audit_extra.py`, `bootstrap_stats.py`,
`robustness_shap.py` (all in this folder; run with
`~/workspace/colab/hf_journal/venv/bin/python`). Outputs:
`dataset_audit.json`, `dataset_audit_extra.json`, `bootstrap_stats.json`,
`robustness.json`, `shap_validation.json`, `inventory_{thin,scidb}.json`,
`nearest_cross_split_pairs.csv`, `shap_incorrect_{thin,scidb}.csv`,
`deletion_curves_*.npz`. Seeds: bootstrap/audit 42; channel-jitter gains
seed 123; random deletion orders seed 7. No training was run and nothing was
pushed to GitHub.
