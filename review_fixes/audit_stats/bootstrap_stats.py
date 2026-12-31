#!/usr/bin/env python3
"""Bootstrap CIs + paired comparisons from saved test probabilities.
Nonparametric bootstrap over test images (unstratified), B=10000, seed 42,
percentile 95% CI. Paired: same resamples for both models; exact McNemar.
Replaces the across-3-runs one-sample t-test vs chance in RESULTS.md."""
import json, os, itertools
import numpy as np
from scipy.stats import binomtest

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
OUT = os.path.dirname(os.path.abspath(__file__))
B = 10000
rng = np.random.default_rng(42)

def macro_f1(y, pred, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1s))

def metrics(y, pred, C):
    return float((pred == y).mean()), macro_f1(y, pred, C)

def boot(y, preds, C):
    """preds: dict name->pred array. Returns per-model CI + paired diffs for all pairs."""
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    acc = {k: np.empty(B) for k in preds}; f1 = {k: np.empty(B) for k in preds}
    for b in range(B):
        ii = idx[b]; yb = y[ii]
        for k, p in preds.items():
            acc[k][b], f1[k][b] = metrics(yb, p[ii], C)
    return acc, f1

def ci(arr):
    return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]

def mcnemar(y, pa, pb):
    b = int(((pa == y) & (pb != y)).sum()); c = int(((pa != y) & (pb == y)).sum())
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return dict(a_only_correct=b, b_only_correct=c, exact_p=p)

out = {}
for ds in ["thin", "scidb"]:
    meta = json.load(open(os.path.join(BASE, f"data/lab/{ds}_test_meta.json")))
    y = np.array(meta["y"]); classes = meta["classes"]; C = len(classes); n = len(y)
    rdir = os.path.join(BASE, "results", ds)
    final = json.load(open(os.path.join(rdir, "final_summary.json")))
    probs = {}
    for r in range(1, 4):
        probs[f"final_run{r}"] = np.load(os.path.join(rdir, f"final_run{r}_test_probs.npy"))
    probs["ensemble3"] = np.mean([probs[f"final_run{r}"] for r in range(1, 4)], axis=0)
    # mechanism + K stage probs (selection was on test: paired diffs are descriptive)
    for fn in sorted(os.listdir(rdir)):
        if fn.endswith("_test_probs.npy") and not fn.startswith("final"):
            probs[fn[:-len("_test_probs.npy")]] = np.load(os.path.join(rdir, fn))
    preds = {k: v.argmax(1) for k, v in probs.items()}
    acc_b, f1_b = boot(y, preds, C)
    models = {}
    for k in preds:
        a, f = metrics(y, preds[k], C)
        models[k] = dict(accuracy=a, acc_ci95=ci(acc_b[k]), acc_boot_sd=float(acc_b[k].std()),
                         macro_f1=f, f1_ci95=ci(f1_b[k]), f1_boot_sd=float(f1_b[k].std()),
                         n_correct=int((preds[k] == y).sum()), n=n)
    pairs = {}
    interesting = ([(f"final_run{i}", f"final_run{j}") for i, j in itertools.combinations([1, 2, 3], 2)]
                   + [("ensemble3", f"final_run{r}") for r in range(1, 4)])
    mech = [k for k in preds if k.startswith("mech_")]
    best_mech = "mech_" + final["best_method"] + "_run1"
    interesting += [(best_mech, k) for k in mech if k != best_mech]
    kcomp = [k for k in preds if k.startswith("kcomp_")]
    best_k = f"kcomp_K{final['best_K']}_run1"
    interesting += [(best_k, k) for k in kcomp if k != best_k]
    for a, b in interesting:
        if a not in preds or b not in preds:
            continue
        da, df = acc_b[a] - acc_b[b], f1_b[a] - f1_b[b]
        pairs[f"{a} - {b}"] = dict(
            acc_diff=models[a]["accuracy"] - models[b]["accuracy"], acc_diff_ci95=ci(da),
            acc_diff_boot_p_two_sided=float(2 * min((da <= 0).mean(), (da >= 0).mean())),
            f1_diff=models[a]["macro_f1"] - models[b]["macro_f1"], f1_diff_ci95=ci(df),
            f1_diff_boot_p_two_sided=float(2 * min((df <= 0).mean(), (df >= 0).mean())),
            mcnemar=mcnemar(y, preds[a], preds[b]))
    # baselines
    counts = np.bincount(y, minlength=C)
    maj = int(counts.argmax())
    maj_pred = np.full(n, maj)
    ma, mf = metrics(y, maj_pred, C)
    # stratified-random (predict with test class priors): expected acc = sum p^2
    p = counts / n
    out[ds] = dict(n_test=n, n_classes=C, classes=classes, test_support=dict(zip(classes, counts.tolist())),
                   B=B, models=models, paired=pairs,
                   baselines=dict(
                       uniform_chance_acc=1.0 / C,
                       majority_class=classes[maj], majority_support=int(counts[maj]),
                       majority_acc=ma, majority_macro_f1=mf,
                       prior_proportional_expected_acc=float((p ** 2).sum()),
                       note="t-test across 3 seeds vs 1/C is invalid: n=3, seeds are not "
                            "independent samples of test performance, and for scidb SD=0 "
                            "gives t=inf. Use bootstrap CI over test images + majority baseline."),
                   final_summary_reported=dict(
                       mean_acc=final["summary"]["accuracy"]["mean"],
                       sd_acc=final["summary"]["accuracy"]["std"],
                       t_vs_chance=final.get("t_stat_vs_chance"), p_vs_chance=final.get("p_vs_chance")))
    print(ds, {k: (round(v["accuracy"], 4), [round(x, 4) for x in v["acc_ci95"]],
                   round(v["macro_f1"], 4), [round(x, 4) for x in v["f1_ci95"]])
               for k, v in models.items() if k.startswith("final") or k == "ensemble3"})
    print(ds, "majority", classes[maj], ma, mf, "chance", 1 / C, "prior-prop", float((p ** 2).sum()))
    for k, v in pairs.items():
        print(" ", k, "dacc", round(v["acc_diff"], 4), [round(x, 4) for x in v["acc_diff_ci95"]],
              "df1", round(v["f1_diff"], 4), [round(x, 4) for x in v["f1_diff_ci95"]],
              "mcnemar", v["mcnemar"])
json.dump(out, open(os.path.join(OUT, "bootstrap_stats.json"), "w"), indent=1)
print("done")
