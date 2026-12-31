#!/usr/bin/env python3
"""Dataset 1 (thin-section, main focus) convergence items, 2026-12-31.

Pradyut framing: both datasets are thin-section mineral image datasets.
Dataset 1 = thin (full training-to-testing, MAIN). Dataset 2 = SciDB
(test-set results only in paper; NO new Dataset 2 training/selection here).

Stages (sequential, resumable, CPU):
  paired     matched-seed paired stats from saved probs (Dataset 1 primary;
             Dataset 2 rows included from existing probs only, no new runs)
  hist       colour-histogram / simple-model baselines, Dataset 1
  shap       headline-checkpoint Kernel SHAP, Dataset 1 final GK-FCM K=30
             (correct+incorrect, deletion/insertion, background sensitivity,
             seed-repeat stability)
  pretrained frozen ImageNet ResNet-18 features + linear/SVM head, Dataset 1
  report     DATASET1_CONVERGENCE.md + summary JSON
"""
import argparse, csv, json, os, sys, time
from datetime import datetime

import numpy as np

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
sys.path.insert(0, BASE)
import pipeline as P

OUT = os.path.join(BASE, "review_fixes")
D1 = os.path.join(OUT, "dataset1")
os.makedirs(D1, exist_ok=True)
SEED = 42

def log(msg):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(D1, "progress.log"), "a") as f:
        f.write(line + "\n")

def save_json(name, obj):
    tmp = os.path.join(D1, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, os.path.join(D1, name))

def load_json(name, default=None):
    p = os.path.join(D1, name)
    return json.load(open(p)) if os.path.exists(p) else default

def metrics_from_pred(y, pred, n_classes):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_acc=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)))

# ------------------------------------------------------------------ paired
def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean())

def paired_compare(y, pred_a, pred_b, n_classes, B=10000, seed=42):
    """Delta = A - B. Paired bootstrap over test images + McNemar exact."""
    from scipy.stats import binomtest
    n = len(y)
    rng = np.random.default_rng(seed)
    acc_a = (pred_a == y); acc_b = (pred_b == y)
    d_acc = float(acc_a.mean() - acc_b.mean())
    cm_a = np.bincount(y * n_classes + pred_a, minlength=n_classes**2).reshape(n_classes, n_classes)
    cm_b = np.bincount(y * n_classes + pred_b, minlength=n_classes**2).reshape(n_classes, n_classes)
    d_f1 = macro_f1_from_cm(cm_a) - macro_f1_from_cm(cm_b)
    boot_acc = np.empty(B); boot_f1 = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        boot_acc[b] = acc_a[idx].mean() - acc_b[idx].mean()
        yb = y[idx]
        ca = np.bincount(yb * n_classes + pred_a[idx], minlength=n_classes**2).reshape(n_classes, n_classes)
        cb = np.bincount(yb * n_classes + pred_b[idx], minlength=n_classes**2).reshape(n_classes, n_classes)
        boot_f1[b] = macro_f1_from_cm(ca) - macro_f1_from_cm(cb)
    disc_a = int((acc_a & ~acc_b).sum())   # A correct, B wrong
    disc_b = int((~acc_a & acc_b).sum())   # B correct, A wrong
    p_mc = float(binomtest(min(disc_a, disc_b), disc_a + disc_b, 0.5).pvalue) if disc_a + disc_b else 1.0
    return dict(delta_acc=d_acc,
                delta_acc_ci95=[float(np.percentile(boot_acc, 2.5)), float(np.percentile(boot_acc, 97.5))],
                delta_macro_f1=float(d_f1),
                delta_macro_f1_ci95=[float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5))],
                discordant_a_only=disc_a, discordant_b_only=disc_b,
                mcnemar_exact_p=p_mc, B=B, n=n)

def stage_paired():
    rows = []
    for ds, label in [("thin", "Dataset 1"), ("scidb", "Dataset 2")]:
        _, yte, meta = P.load_split(ds, "test")
        n_classes = len(meta["classes"])
        for seed in (1001, 1002, 1003):  # 1003: Dataset 1 baselines only; missing probs skipped (Dataset 2 unchanged)
            pf = os.path.join(OUT, "probs", f"final_{ds}_seed{seed}_test_probs.npy")
            pred_f = np.load(pf).argmax(1)
            for base in ("rgb", "lab3", "hard", "rgb_fcm"):
                pb = os.path.join(OUT, "probs", f"baseline_{ds}_{base}_seed{seed}_test_probs.npy")
                if not os.path.exists(pb):
                    log(f"paired SKIP missing {pb}"); continue
                pred_b = np.load(pb).argmax(1)
                r = paired_compare(yte, pred_f, pred_b, n_classes)
                r.update(dataset=label, ds_code=ds, seed=seed,
                         comparison=f"final_fuzzy - {base}",
                         final_acc=float((pred_f == yte).mean()),
                         baseline_acc=float((pred_b == yte).mean()))
                rows.append(r)
                log(f"paired {label} seed{seed} final-{base}: dAcc={r['delta_acc']:+.4f} "
                    f"CI[{r['delta_acc_ci95'][0]:+.4f},{r['delta_acc_ci95'][1]:+.4f}] "
                    f"dF1={r['delta_macro_f1']:+.4f} disc={r['discordant_a_only']}v{r['discordant_b_only']} "
                    f"p={r['mcnemar_exact_p']:.3g}")
    save_json("paired_stats.json", rows)
    cols = ["dataset", "ds_code", "seed", "comparison", "n", "final_acc", "baseline_acc",
            "delta_acc", "delta_acc_ci95", "delta_macro_f1", "delta_macro_f1_ci95",
            "discordant_a_only", "discordant_b_only", "mcnemar_exact_p", "B"]
    with open(os.path.join(D1, "paired_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    log(f"paired DONE {len(rows)} rows")
    return rows

# ------------------------------------------------------------------ hist / simple
def joint_hist(imgs, bins=6):
    """imgs uint8 N x H x W x 3 (memmap ok) -> N x bins^3 normalised joint hist."""
    n = len(imgs)
    out = np.empty((n, bins**3), np.float32)
    scale = 256 // bins
    for i in range(n):
        a = np.asarray(imgs[i]).astype(np.int32) // scale
        np.clip(a, 0, bins - 1, out=a)
        idx = (a[..., 0] * bins + a[..., 1]) * bins + a[..., 2]
        out[i] = np.bincount(idx.ravel(), minlength=bins**3)
        if (i + 1) % 500 == 0:
            log(f"  hist {i+1}/{n}")
    out /= out.sum(1, keepdims=True)
    return out

def channel_moments(imgs):
    n = len(imgs); out = np.empty((n, 6), np.float32)
    for i in range(n):
        a = np.asarray(imgs[i]).astype(np.float32) / 255.0
        out[i, :3] = a.mean((0, 1)); out[i, 3:] = a.std((0, 1))
    return out

def mean_membership_features(X_lab, params, stride=4):
    """Mean GK-FCM membership vector per image, pixels subsampled stride x stride
    (documented scaling; mean over 56x56=3136 px instead of 224x224)."""
    n = len(X_lab); K = len(params["C"])
    out = np.empty((n, K), np.float32)
    for s in range(0, n, 16):
        imgs = np.stack([np.asarray(X_lab[i])[::stride, ::stride] for i in range(s, min(s + 16, n))])
        m = P.membership_batch(imgs, "GK-FCM", params)   # B,h,w,K
        out[s:s + len(imgs)] = m.mean((1, 2))
        if s % 800 == 0:
            log(f"  mean-membership {s}/{n}")
    return out

def stage_hist():
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    cache = os.path.join(D1, "hist_features.npz")
    splits = {}
    for split in ("train", "validation", "test"):
        X, y, meta = P.load_split("thin", split)
        splits[split] = (X, y)
    classes = meta["classes"]; n_classes = len(classes)
    if os.path.exists(cache):
        z = np.load(cache); feats = {k: z[k] for k in z.files}
        log("hist features loaded from cache")
    else:
        params = P.load_params(os.path.join(OUT, "params", "thin_mech_GK-FCM_K30_params.npz"))
        feats = {}
        for split, (X, y) in splits.items():
            rgb = np.memmap(os.path.join(OUT, "rgb_cache", f"thin_{split}.npy"),
                            dtype=np.uint8, mode="r", shape=(len(y), 224, 224, 3))
            log(f"hist features {split} n={len(y)}")
            feats[f"{split}_rgb_hist6"] = joint_hist(rgb, 6)
            feats[f"{split}_lab_hist6"] = joint_hist(X, 6)
            feats[f"{split}_lab_moments"] = channel_moments(X)
            feats[f"{split}_mean_membership"] = mean_membership_features(X, params)
        np.savez_compressed(cache, **feats)
    feat_sets = {
        "rgb_hist6": lambda s: feats[f"{s}_rgb_hist6"],
        "lab_hist6": lambda s: feats[f"{s}_lab_hist6"],
        "rgb_hist6+lab_moments": lambda s: np.hstack([feats[f"{s}_rgb_hist6"], feats[f"{s}_lab_moments"]]),
        "mean_membership_K30": lambda s: feats[f"{s}_mean_membership"],
        "rgb_hist6+mean_membership": lambda s: np.hstack([feats[f"{s}_rgb_hist6"], feats[f"{s}_mean_membership"]]),
    }
    ytr, yva, yte = splits["train"][1], splits["validation"][1], splits["test"][1]
    rows = []
    for fname, get in feat_sets.items():
        Xtr, Xva, Xte = get("train"), get("validation"), get("test")
        candidates = []
        for C in (0.1, 1.0, 10.0):
            candidates.append((f"logreg_C{C}", make_pipeline(
                StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))))
        for C in (1.0, 10.0):
            candidates.append((f"svm_rbf_C{C}", make_pipeline(
                StandardScaler(), SVC(C=C, gamma="scale", class_weight="balanced"))))
        candidates.append(("rf300_seed1001", RandomForestClassifier(
            n_estimators=300, n_jobs=4, class_weight="balanced_subsample", random_state=1001)))
        for mname, model in candidates:
            t0 = time.time()
            model.fit(Xtr, ytr)
            va = metrics_from_pred(yva, model.predict(Xva), n_classes)
            te = metrics_from_pred(yte, model.predict(Xte), n_classes)
            rows.append(dict(dataset="Dataset 1", features=fname, model=mname,
                             n_features=int(Xtr.shape[1]),
                             val_accuracy=va["accuracy"], val_macro_f1=va["macro_f1"],
                             test_accuracy=te["accuracy"], test_balanced_acc=te["balanced_acc"],
                             test_macro_f1=te["macro_f1"], minutes=(time.time() - t0) / 60))
            log(f"hist {fname} {mname}: valF1={va['macro_f1']:.4f} testAcc={te['accuracy']:.4f} "
                f"testF1={te['macro_f1']:.4f} {rows[-1]['minutes']:.1f}min")
    # selection rule: best validation macro-F1 per feature set (test reported, not selected on)
    best = {}
    for r in rows:
        if r["features"] not in best or r["val_macro_f1"] > best[r["features"]]["val_macro_f1"]:
            best[r["features"]] = r
    save_json("hist_baselines.json", dict(all=rows, val_selected=list(best.values()),
                                          protocol="fit train (1675), select model/C by validation macro-F1 (903), test (985) reported once; mean-membership pixels subsampled stride 4"))
    with open(os.path.join(D1, "hist_baselines.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    log("hist DONE")
    return rows

# ------------------------------------------------------------------ headline SHAP
def stage_shap():
    import torch, shap
    torch.set_num_threads(4)
    P.USE_BF16 = True   # as Dataset 1 training/eval in run_review_fixes.py

    # headline checkpoint = lowest best_val_loss among final seeds (documented rule,
    # same rule as original shap_stage.py; NOT chosen on test accuracy)
    final_rows = list(csv.DictReader(open(os.path.join(OUT, "final.csv"))))
    thin_final = [r for r in final_rows if r["dataset"] == "thin"]
    head = min(thin_final, key=lambda r: float(r["best_val_loss"]))
    seed = int(head["seed"]); K = int(head["K"]); method = head["method"]
    log(f"shap headline checkpoint seed={seed} {method} K={K} best_val_loss={head['best_val_loss']} "
        f"test_acc={head['accuracy']} (rule: min best_val_loss among final seeds)")
    ck = torch.load(head["weights"], map_location="cpu", weights_only=False)
    hp = ck["hp"]
    _, yte, meta_te = P.load_split("thin", "test")
    Xte, _, _ = P.load_split("thin", "test")
    Xtr, ytr, meta_tr = P.load_split("thin", "train")
    classes = meta_tr["classes"]; n_classes = len(classes)
    model = P.build_cnn(K, n_classes, dropout=float(hp["dropout"]), base=int(hp["base_filters"]))
    model.load_state_dict(ck["state_dict"]); model.eval()
    params = P.load_params(os.path.join(OUT, "params", "thin_mech_GK-FCM_K30_params.npz"))
    saved_probs = np.load(os.path.join(OUT, "probs", f"final_thin_seed{seed}_test_probs.npy"))
    pred_all = saved_probs.argmax(1)
    log(f"shap saved-probs test acc={float((pred_all == yte).mean()):.4f} errors={int((pred_all != yte).sum())}")

    # backgrounds
    rng = np.random.default_rng(SEED)
    bg_ids = np.sort(rng.choice(len(Xtr), 100, replace=False))
    bg_trainmean = np.mean([P.membership_batch(np.asarray(Xtr[i])[None], method, params)[0].mean((0, 1))
                            for i in bg_ids], axis=0).astype(np.float32)
    backgrounds = {"trainmean": bg_trainmean,
                   "uniform": np.full(K, 1.0 / K, np.float32)}
    np.savez(os.path.join(D1, "shap_backgrounds.npz"), bg_ids=bg_ids, **backgrounds)
    log(f"shap background train-mean from 100 train images; bg range "
        f"[{bg_trainmean.min():.4f},{bg_trainmean.max():.4f}] argmax cluster {int(bg_trainmean.argmax())}")

    # selection: 3 correct / true class + up to 2 incorrect / true class (rng seed 42)
    selected = []
    for c in range(n_classes):
        ok = np.where((yte == c) & (pred_all == c))[0]
        bad = np.where((yte == c) & (pred_all != c))[0]
        pick_ok = list(rng.choice(ok, min(3, len(ok)), replace=False)) if len(ok) else []
        pick_bad = list(rng.choice(bad, min(2, len(bad)), replace=False)) if len(bad) else []
        for i in pick_ok:
            selected.append(dict(idx=int(i), true=int(c), pred=int(pred_all[i]), correct=True))
        for i in pick_bad:
            selected.append(dict(idx=int(i), true=int(c), pred=int(pred_all[i]), correct=False))
    n_ok = sum(s["correct"] for s in selected); n_bad = len(selected) - n_ok
    log(f"shap selected {len(selected)} images: {n_ok} correct (<=3/class) + {n_bad} incorrect (<=2/class)")
    save_json("shap_selection.json", dict(checkpoint=head["weights"], seed=seed, method=method, K=K,
                                         best_val_loss=float(head["best_val_loss"]),
                                         test_accuracy_saved_probs=float((pred_all == yte).mean()),
                                         selected=selected))

    NS = max(600, 20 * K)
    BATCH = 16
    partial = load_json("shap_partial.json", {})

    def make_f(x_mem, bg, k):
        x_t = torch.from_numpy(np.ascontiguousarray(x_mem.transpose(2, 0, 1)[None]))  # 1,K,H,W
        bg_t = torch.from_numpy(bg.reshape(1, K, 1, 1))
        def f(z):
            z = np.asarray(z, np.float32); out = []
            with torch.inference_mode():
                for s in range(0, len(z), BATCH):
                    zb = torch.from_numpy(z[s:s + BATCH].reshape(-1, K, 1, 1))
                    xb = x_t * zb + bg_t * (1 - zb)
                    xb = xb / (xb.sum(1, keepdim=True) + 1e-8)
                    out.append(torch.softmax(P._fwd(model, xb), 1).numpy()[:, k])
            return np.concatenate(out)
        return f

    def shap_one(idx, bg_name, shap_seed):
        key = f"{idx}|{bg_name}|seed{shap_seed}"
        if key in partial:
            return partial[key]
        sel = next(s for s in selected if s["idx"] == idx)
        x_mem = P.membership_batch(np.asarray(Xte[idx])[None], method, params)[0]
        f = make_f(x_mem, backgrounds[bg_name], sel["pred"])
        np.random.seed(shap_seed)
        ex = shap.KernelExplainer(f, np.zeros((1, K)))
        sv = np.asarray(ex.shap_values(np.ones((1, K)), nsamples=NS, l1_reg=0, silent=True)).reshape(-1)[:K]
        rec = dict(idx=idx, true=sel["true"], pred=sel["pred"], correct=sel["correct"],
                   bg=bg_name, shap_seed=shap_seed, nsamples=NS, sv=sv.tolist(),
                   base=float(f(np.zeros((1, K)))[0]), full=float(f(np.ones((1, K)))[0]),
                   saved_prob_pred=float(saved_probs[idx, sel["pred"]]))
        partial[key] = rec
        save_json("shap_partial.json", partial)
        return rec

    # main: train-mean background, all selected
    t0 = time.time(); done0 = len([k for k in partial if k.endswith("|trainmean|seed42")])
    for j, s in enumerate(selected):
        t1 = time.time()
        rec = shap_one(s["idx"], "trainmean", 42)
        if j == 0 or (j + 1) % 10 == 0:
            log(f"shap main {j+1}/{len(selected)} idx={s['idx']} correct={s['correct']} "
                f"{time.time()-t1:.1f}s elapsed={(time.time()-t0)/60:.1f}min")
    log(f"shap main DONE ({done0} were cached) {(time.time()-t0)/60:.1f}min")

    # background sensitivity + seed stability on 1 correct / class subset
    subset = []
    for c in range(n_classes):
        cand = [s for s in selected if s["true"] == c and s["correct"]]
        if cand:
            subset.append(cand[0]["idx"])
    log(f"shap sensitivity subset {len(subset)} images (1 correct/class)")
    for idx in subset:
        shap_one(idx, "uniform", 42)
        log(f"shap uniform-bg idx={idx} done")
    for idx in subset:
        shap_one(idx, "trainmean", 123)
        log(f"shap seed-repeat idx={idx} done")

    # deletion / insertion curves (train-mean bg) for all selected, using main SV order
    curves = load_json("shap_deletion.json", {})
    rng_del = np.random.default_rng(7)
    for s in selected:
        idx = s["idx"]
        if str(idx) in curves:
            continue
        rec = partial[f"{idx}|trainmean|seed42"]
        sv = np.array(rec["sv"])
        x_mem = P.membership_batch(np.asarray(Xte[idx])[None], method, params)[0]
        f = make_f(x_mem, backgrounds["trainmean"], s["pred"])
        orders = {"desc": np.argsort(-sv), "asc": np.argsort(sv),
                  "rand1": rng_del.permutation(K), "rand2": rng_del.permutation(K)}
        entry = dict(true=s["true"], pred=s["pred"], correct=s["correct"])
        for name, order in orders.items():
            # deletion: mask first k in order; insertion: keep only first k
            z_del = np.ones((K + 1, K), np.float32); z_ins = np.zeros((K + 1, K), np.float32)
            for k in range(1, K + 1):
                z_del[k, order[:k]] = 0.0
                z_ins[k, order[:k]] = 1.0
            entry[f"del_{name}"] = f(z_del).tolist()
            if name in ("desc", "rand1"):
                entry[f"ins_{name}"] = f(z_ins).tolist()
        curves[str(idx)] = entry
        save_json("shap_deletion.json", curves)
    log("shap deletion/insertion DONE")

    # ---- summarise
    def auc(curve):   # mean P over k=1..K (as audit_stats protocol)
        return float(np.mean(curve[1:]))
    summary = dict(checkpoint=head["weights"], seed=seed, method=method, K=K, nsamples=NS,
                   n_selected=len(selected), n_correct=n_ok, n_incorrect=n_bad,
                   test_accuracy=float((pred_all == yte).mean()))
    recs = [partial[f"{s['idx']}|trainmean|seed42"] for s in selected]
    summary["additivity_gap_mean"] = float(np.mean([abs((r["full"] - r["base"]) - np.sum(r["sv"])) for r in recs]))
    summary["full_vs_saved_prob_max_abs_diff"] = float(np.max([abs(r["full"] - r["saved_prob_pred"]) for r in recs]))
    for grp, sel in [("correct", [s for s in selected if s["correct"]]),
                     ("incorrect", [s for s in selected if not s["correct"]]),
                     ("all", selected)]:
        if not sel:
            continue
        g = {}
        for name in ("del_desc", "del_asc", "del_rand1", "del_rand2", "ins_desc", "ins_rand1"):
            g[name + "_auc"] = float(np.mean([auc(curves[str(s["idx"])][name]) for s in sel]))
        g["del_random_auc"] = 0.5 * (g["del_rand1_auc"] + g["del_rand2_auc"])
        g["p_pred_k0"] = float(np.mean([curves[str(s["idx"])]["del_desc"][0] for s in sel]))
        for k in (1, 3, 5, 10):
            g[f"del_desc_p_after_top{k}"] = float(np.mean([curves[str(s["idx"])]["del_desc"][k] for s in sel]))
        g["n"] = len(sel)
        summary[grp] = g
    # background sensitivity + seed stability correlations
    def corr_stats(pairs):
        rs, top1 = [], 0
        for a, b in pairs:
            a, b = np.array(a), np.array(b)
            rs.append(float(np.corrcoef(a, b)[0, 1]))
            top1 += int(np.argmax(a) == np.argmax(b))
        return dict(n=len(pairs), r_mean=float(np.mean(rs)), r_min=float(np.min(rs)),
                    r_max=float(np.max(rs)), r_per_image=rs, top1_agree=f"{top1}/{len(pairs)}")
    summary["background_sensitivity_uniform_vs_trainmean"] = corr_stats(
        [(partial[f"{i}|trainmean|seed42"]["sv"], partial[f"{i}|uniform|seed42"]["sv"]) for i in subset])
    summary["seed_stability_seed42_vs_seed123"] = corr_stats(
        [(partial[f"{i}|trainmean|seed42"]["sv"], partial[f"{i}|trainmean|seed123"]["sv"]) for i in subset])
    # class-mean SHAP (correct only) + top clusters; within/between correlation
    SV = np.stack([partial[f"{s['idx']}|trainmean|seed42"]["sv"] for s in selected])
    np.save(os.path.join(D1, "shap_values_headline.npy"), SV)
    with open(os.path.join(D1, "shap_values_headline.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx", "true_class", "pred_class", "correct"] + [f"cluster_{k}" for k in range(K)])
        for s, sv in zip(selected, SV):
            w.writerow([s["idx"], classes[s["true"]], classes[s["pred"]], s["correct"]] + list(sv))
    top_rows = []
    for c in range(n_classes):
        sel_c = [j for j, s in enumerate(selected) if s["true"] == c and s["correct"]]
        if not sel_c:
            continue
        mean_sv = SV[sel_c].mean(0)
        order = np.argsort(-mean_sv)
        top_rows.append(dict(true_class=classes[c], n_correct=len(sel_c),
                             top_clusters=[int(x) for x in order[:5]],
                             top_mean_shap=[float(mean_sv[x]) for x in order[:5]]))
    summary["class_top_clusters_correct_only"] = top_rows
    # prototype colours for naming clusters
    import cv2
    proto_rgb = cv2.cvtColor(np.clip(params["C"], 0, 255).astype(np.uint8).reshape(1, -1, 3),
                             cv2.COLOR_LAB2RGB)[0]
    summary["prototype_rgb"] = proto_rgb.tolist()
    summary["background_argmax_cluster"] = int(bg_trainmean.argmax())
    summary["background_vector"] = bg_trainmean.tolist()
    save_json("shap_summary.json", summary)
    log(f"shap DONE additivity_gap={summary['additivity_gap_mean']:.4f} "
        f"full_vs_saved_maxdiff={summary['full_vs_saved_prob_max_abs_diff']:.4f} "
        f"delAUC correct desc={summary['correct']['del_desc_auc']:.4f} rand={summary['correct']['del_random_auc']:.4f} "
        f"incorrect desc={summary.get('incorrect', {}).get('del_desc_auc', float('nan')):.4f} "
        f"bg_r={summary['background_sensitivity_uniform_vs_trainmean']['r_mean']:.3f} "
        f"seed_r={summary['seed_stability_seed42_vs_seed123']['r_mean']:.3f}")
    make_shap_figures(summary, selected, curves, SV, classes)
    return summary

def make_shap_figures(summary, selected, curves, SV, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = summary["K"]
    # deletion curves
    fig, ax = plt.subplots(figsize=(6, 4))
    for grp, style in [("correct", "-"), ("incorrect", "--")]:
        sel = [s for s in selected if s["correct"] == (grp == "correct")]
        if not sel:
            continue
        for name, lab in [("del_desc", "descending SHAP"), ("del_asc", "ascending SHAP")]:
            m = np.mean([curves[str(s["idx"])][name] for s in sel], axis=0)
            ax.plot(range(K + 1), m, style, label=f"{grp}: {lab}")
        m = np.mean([0.5 * (np.array(curves[str(s["idx"])]["del_rand1"]) +
                            np.array(curves[str(s["idx"])]["del_rand2"])) for s in sel], axis=0)
        ax.plot(range(K + 1), m, style, label=f"{grp}: random")
    ax.set_xlabel("clusters masked to background (of 30)")
    ax.set_ylabel("mean P(predicted class)")
    ax.set_title("Dataset 1 headline model (GK-FCM K=30) deletion curves")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(D1, "fig_shap_deletion_headline.png"), dpi=200)
    plt.close(fig)
    # class x cluster mean SHAP heatmap (correct only)
    rows, labels = [], []
    for c, cname in enumerate(classes):
        sel_c = [j for j, s in enumerate(selected) if s["true"] == c and s["correct"]]
        if sel_c:
            rows.append(SV[sel_c].mean(0)); labels.append(cname)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(np.array(rows), aspect="auto", cmap="RdBu_r",
                   vmin=-np.abs(rows).max(), vmax=np.abs(rows).max())
    ax.set_xticks(range(K)); ax.set_xlabel("cluster")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Mean Kernel SHAP by true class (correct predictions, headline GK-FCM K=30)")
    fig.colorbar(im, ax=ax, shrink=0.8); fig.tight_layout()
    fig.savefig(os.path.join(D1, "fig_shap_class_by_cluster_headline.png"), dpi=200)
    plt.close(fig)
    log("shap figures written")

# ------------------------------------------------------------------ pretrained
def build_resnet18():
    """Standard ResNet-18 (torchvision architecture) reimplemented because
    torchvision is not installed in the venv; ImageNet-1K V1 weights are loaded
    with strict=True, which verifies the architecture matches exactly."""
    import torch, torch.nn as nn
    class BasicBlock(nn.Module):
        expansion = 1
        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample = downsample
            self.stride = stride
        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return self.relu(out + identity)
    class ResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = self._layer(64, 2)
            self.layer2 = self._layer(128, 2, stride=2)
            self.layer3 = self._layer(256, 2, stride=2)
            self.layer4 = self._layer(512, 2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512, 1000)
        def _layer(self, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                    nn.BatchNorm2d(planes))
            layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes
            for _ in range(1, blocks):
                layers.append(BasicBlock(self.inplanes, planes))
            return nn.Sequential(*layers)
        def forward_features(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
            return torch.flatten(self.avgpool(x), 1)
        def forward(self, x):
            return self.fc(self.forward_features(x))
    return ResNet()

def stage_pretrained():
    import torch, urllib.request, hashlib
    torch.set_num_threads(4)
    url = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
    wpath = os.path.join(D1, "resnet18_imagenet1k_v1.pth")
    if not os.path.exists(wpath):
        log(f"pretrained downloading {url}")
        urllib.request.urlretrieve(url, wpath)
    sha = hashlib.sha256(open(wpath, "rb").read()).hexdigest()
    log(f"pretrained weights {os.path.getsize(wpath)/1e6:.1f}MB sha256={sha[:16]}...")
    model = build_resnet18()
    sd = torch.load(wpath, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)   # exact architecture/weight match
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    cache = os.path.join(D1, "resnet18_features.npz")
    feats = {}
    if os.path.exists(cache):
        z = np.load(cache); feats = {k: z[k] for k in z.files}
    for split in ("train", "validation", "test"):
        if split in feats:
            log(f"pretrained features {split} cached {feats[split].shape}"); continue
        _, y, _ = P.load_split("thin", split)
        rgb = np.memmap(os.path.join(OUT, "rgb_cache", f"thin_{split}.npy"),
                        dtype=np.uint8, mode="r", shape=(len(y), 224, 224, 3))
        out = np.empty((len(y), 512), np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(y), 32):
                imgs = np.asarray(rgb[s:s + 32]).astype(np.float32) / 255.0
                imgs = (imgs - mean) / std
                x = torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 3, 1, 2)))
                out[s:s + len(imgs)] = model.forward_features(x).numpy()
                if s == 0:
                    log(f"pretrained {split} first batch {time.time()-t0:.1f}s -> "
                        f"projected {((time.time()-t0)/32*len(y))/60:.1f}min")
        feats[split] = out
        np.savez_compressed(cache, **feats)
        log(f"pretrained features {split} DONE {out.shape} {(time.time()-t0)/60:.1f}min")
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    ys = {s: P.load_split("thin", s)[1] for s in ("train", "validation", "test")}
    n_classes = 19
    rows = []
    candidates = []
    for C in (0.01, 0.1, 1.0, 10.0):
        candidates.append((f"logreg_C{C}", make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))))
    for C in (1.0, 10.0):
        candidates.append((f"svm_rbf_C{C}", make_pipeline(
            StandardScaler(), SVC(C=C, gamma="scale", class_weight="balanced"))))
    for mname, head in candidates:
        t0 = time.time()
        head.fit(feats["train"], ys["train"])
        va = metrics_from_pred(ys["validation"], head.predict(feats["validation"]), n_classes)
        te_pred = head.predict(feats["test"])
        te = metrics_from_pred(ys["test"], te_pred, n_classes)
        rows.append(dict(dataset="Dataset 1", model=f"resnet18_imagenet_frozen+{mname}",
                         val_accuracy=va["accuracy"], val_macro_f1=va["macro_f1"],
                         test_accuracy=te["accuracy"], test_balanced_acc=te["balanced_acc"],
                         test_macro_f1=te["macro_f1"], minutes=(time.time() - t0) / 60))
        log(f"pretrained {mname}: valF1={va['macro_f1']:.4f} testAcc={te['accuracy']:.4f} testF1={te['macro_f1']:.4f}")
    best = max(rows, key=lambda r: r["val_macro_f1"])
    result = dict(all=rows, val_selected=best, weights_url=url, weights_sha256=sha,
                  protocol="frozen ImageNet-1K V1 ResNet-18, 224x224 RGB cache, ImageNet normalisation, "
                           "512-d avgpool features; head fit on train (1675), selected by validation macro-F1 (903), "
                           "test (985) reported once; NO fine-tuning (CPU-scaled, disclosed)")
    save_json("pretrained_baseline.json", result)
    with open(os.path.join(D1, "pretrained_baseline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    log(f"pretrained DONE val-selected {best['model']} testAcc={best['test_accuracy']:.4f}")
    return result

# ------------------------------------------------------------------ report
def stage_report():
    paired = load_json("paired_stats.json", [])
    hist = load_json("hist_baselines.json", {})
    shap_s = load_json("shap_summary.json", {})
    pre = load_json("pretrained_baseline.json", {})
    L = ["# Dataset 1 convergence — headline SHAP, extra baselines, paired stats",
         "",
         "Date: 2026-12-31. Framing (Pradyut): both datasets are thin-section mineral",
         "image datasets. **Dataset 1** = thin-section main dataset (full training-to-",
         "testing, main focus). **Dataset 2** = SciDB (test-set results only in the",
         "paper). No new Dataset 2 training/selection was run in this round; the",
         "already-running Dataset 2 baseline seed (RGB-FCM seed1002) was allowed to",
         "finish so its result table is complete (see RESULTS_REVIEW.md).",
         "No GitHub push in this round.", ""]
    if shap_s:
        c, ic = shap_s.get("correct", {}), shap_s.get("incorrect", {})
        L += ["## 1. Headline-checkpoint Kernel SHAP (Dataset 1, GK-FCM K=30)",
              "",
              f"- Checkpoint: `{os.path.basename(shap_s['checkpoint'])}` (seed {shap_s['seed']}, "
              f"lowest best_val_loss among final seeds; test accuracy {shap_s['test_accuracy']:.4f}).",
              f"- Images explained: {shap_s['n_selected']} = {shap_s['n_correct']} correct "
              f"(3/true class) + {shap_s['n_incorrect']} incorrect (up to 2/true class). "
              f"Kernel SHAP nsamples={shap_s['nsamples']}, train-mean membership background (100 train images), "
              "masking renormalised as before.",
              f"- Additivity gap (mean): {shap_s['additivity_gap_mean']:.4f}; recomputed full-mask "
              f"P(pred) vs saved probs max |diff|: {shap_s['full_vs_saved_prob_max_abs_diff']:.4f}.",
              f"- Deletion AUC (mean P(pred), k=1..30; lower = faster): correct descending "
              f"{c.get('del_desc_auc', float('nan')):.4f} vs random {c.get('del_random_auc', float('nan')):.4f} "
              f"vs ascending {c.get('del_asc_auc', float('nan')):.4f}; incorrect descending "
              f"{ic.get('del_desc_auc', float('nan')):.4f} vs random {ic.get('del_random_auc', float('nan')):.4f} "
              f"vs ascending {ic.get('del_asc_auc', float('nan')):.4f}.",
              f"- Insertion AUC (higher = faster recovery): correct descending "
              f"{c.get('ins_desc_auc', float('nan')):.4f} vs random {c.get('ins_rand1_auc', float('nan')):.4f}; "
              f"incorrect descending {ic.get('ins_desc_auc', float('nan')):.4f} vs random "
              f"{ic.get('ins_rand1_auc', float('nan')):.4f}.",
              f"- P(pred) after masking top-1/top-3/top-5 clusters: correct "
              f"{c.get('p_pred_k0', float('nan')):.3f} -> {c.get('del_desc_p_after_top1', float('nan')):.3f}/"
              f"{c.get('del_desc_p_after_top3', float('nan')):.3f}/{c.get('del_desc_p_after_top5', float('nan')):.3f}; "
              f"incorrect {ic.get('p_pred_k0', float('nan')):.3f} -> {ic.get('del_desc_p_after_top1', float('nan')):.3f}/"
              f"{ic.get('del_desc_p_after_top3', float('nan')):.3f}/{ic.get('del_desc_p_after_top5', float('nan')):.3f}.",
              f"- Background sensitivity (uniform vs train-mean, 1 correct/class, n="
              f"{shap_s['background_sensitivity_uniform_vs_trainmean']['n']}): mean r = "
              f"{shap_s['background_sensitivity_uniform_vs_trainmean']['r_mean']:.3f}, top-1 agreement "
              f"{shap_s['background_sensitivity_uniform_vs_trainmean']['top1_agree']}.",
              f"- Seed stability (seed42 vs seed123, same subset): mean r = "
              f"{shap_s['seed_stability_seed42_vs_seed123']['r_mean']:.3f}, top-1 agreement "
              f"{shap_s['seed_stability_seed42_vs_seed123']['top1_agree']}.",
              "- Caveat unchanged: deletion/insertion use the same masking/background as SHAP, so this "
              "validates internal consistency of the attribution, not geological correctness; SHAP values "
              "are relative to the stated background.",
              "- Files: `shap_summary.json`, `shap_values_headline.csv/.npy`, `shap_selection.json`,",
              "  `shap_deletion.json`, `fig_shap_deletion_headline.png`,",
              "  `fig_shap_class_by_cluster_headline.png`.", ""]
    if pre:
        b = pre["val_selected"]
        L += ["## 2. Pretrained-CNN baseline (Dataset 1)", "",
              f"- {pre['protocol']}.",
              f"- Validation-selected head: {b['model']}; test accuracy {b['test_accuracy']:.4f}, "
              f"balanced acc {b['test_balanced_acc']:.4f}, macro-F1 {b['test_macro_f1']:.4f} "
              f"(validation macro-F1 {b['val_macro_f1']:.4f}).",
              "- All heads in `pretrained_baseline.csv`.", ""]
    if hist:
        L += ["## 3. Colour-histogram / simple-model baselines (Dataset 1)", "",
              f"- Protocol: {hist['protocol']}.", "",
              "| Features | Val-selected model | Val macro-F1 | Test acc | Test macro-F1 |",
              "|---|---|---|---|---|"]
        for r in hist["val_selected"]:
            L.append(f"| {r['features']} | {r['model']} | {r['val_macro_f1']:.4f} | "
                     f"{r['test_accuracy']:.4f} | {r['test_macro_f1']:.4f} |")
        L += ["", "- All feature/model combinations in `hist_baselines.csv`.", ""]
    if paired:
        L += ["## 4. Matched-seed paired statistics (final fuzzy vs baselines)", "",
              "Paired bootstrap over test images (B=10,000, seed 42), McNemar exact test.",
              "Delta = final fuzzy - baseline, same seed. Dataset 2 rows are computed from",
              "existing saved probs only (no new Dataset 2 work).", "",
              "| Dataset | Seed | Comparison | dAcc | 95% CI | dMacro-F1 | 95% CI | Discordant | McNemar p |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in paired:
            L.append(f"| {r['dataset']} | {r['seed']} | {r['comparison']} | {r['delta_acc']:+.4f} | "
                     f"[{r['delta_acc_ci95'][0]:+.4f}, {r['delta_acc_ci95'][1]:+.4f}] | "
                     f"{r['delta_macro_f1']:+.4f} | [{r['delta_macro_f1_ci95'][0]:+.4f}, {r['delta_macro_f1_ci95'][1]:+.4f}] | "
                     f"{r['discordant_a_only']} vs {r['discordant_b_only']} | {r['mcnemar_exact_p']:.3g} |")
        L.append("")
    with open(os.path.join(D1, "DATASET1_CONVERGENCE.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    log("report written DATASET1_CONVERGENCE.md")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["paired", "hist", "shap", "pretrained", "report", "all"],
                    default="all")
    args = ap.parse_args()
    t0 = time.time()
    if args.stage in ("paired", "all"):
        stage_paired()
    if args.stage in ("hist", "all"):
        stage_hist()
    if args.stage in ("shap", "all"):
        stage_shap()
    if args.stage in ("pretrained", "all"):
        stage_pretrained()
    stage_report()
    log(f"STAGE {args.stage} DONE in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
