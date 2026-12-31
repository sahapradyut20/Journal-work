#!/usr/bin/env python3
"""Figures + RESULTS.md from stage JSONs."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
RESULTS = os.path.join(BASE, "results")

def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"

def dataset_section(ds, title):
    rdir = os.path.join(RESULTS, ds)
    final = json.load(open(os.path.join(rdir, "final_summary.json")))
    bestk = json.load(open(os.path.join(rdir, "best_K.json")))
    mech = json.load(open(os.path.join(rdir, "best_mechanism.json")))
    hp = json.load(open(os.path.join(rdir, "best_hyperparameters.json")))
    classes = final["classes"]
    lines = [f"## {title} (`{ds}`)", "",
             f"- Train {final['n_train']} / monitor (validation) {final['n_validation_monitor']} / test {final['n_test']}; "
             f"{len(classes)} classes: {', '.join(classes)}",
             f"- Best K = **{final['best_K']}**, best mechanism = **{final['best_method']}**, best HP = `{json.dumps(final['best_hp'])}`",
             ""]
    # K table
    lines += ["### Stage 1 — K comparison (FCM, 1 run each, test)", "",
              "| K | Accuracy | Balanced acc | Macro-F1 | Best epoch | Minutes |", "|---|---|---|---|---|---|"]
    for K in ["10", "20", "30"]:
        r = bestk["rows"][K]
        lines.append(f"| {K} | {fmt(r['accuracy'])} | {fmt(r['balanced_acc'])} | {fmt(r['macro_f1'])} | {r['best_epoch']} | {r['minutes']:.1f} |")
    # mechanism table
    lines += ["", f"### Stage 2 — Mechanism comparison (K={final['best_K']}, 1 run each, test)", "",
              "| Method | Accuracy | Balanced acc | Macro-F1 | Best epoch | Fit (s) | Minutes |", "|---|---|---|---|---|---|---|"]
    for name, r in mech["rows"].items():
        lines.append(f"| {name} | {fmt(r['accuracy'])} | {fmt(r['balanced_acc'])} | {fmt(r['macro_f1'])} | {r['best_epoch']} | "
                     f"{mech['validity'][name].get('fit_sec', float('nan')):.0f} | {r['minutes']:.1f} |")
    lines += ["", "Validity / map-quality indices (50 train images; XB↓, FuzzyDB↓, PC↑, PE↓, AME↓, SCI↑, BPI↑, MCU↑, PS↓):", "",
              "| Method | XB | Fuzzy DB | PC | PE | AME | SCI | BPI | MCU | PS |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in mech["validity"].items():
        lines.append(f"| {name} | {fmt(v['XB'])} | {fmt(v['FuzzyDB'])} | {fmt(v['PC'])} | {fmt(v['PE'])} | {fmt(v['AME'],2)} | "
                     f"{fmt(v['SCI'])} | {fmt(v['BPI'])} | {fmt(v['MCU'])} | {fmt(v['PS'])} |")
    # HP table
    lines += ["", "### Stage 3 — Hyperparameter search (4 random trials, 20% train holdout)", "",
              "| Trial | lr | dropout | patch | wd | base | crops | batch | Holdout error | Holdout loss | Best epoch |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(hp["trials"], 1):
        h = r["hp"]
        lines.append(f"| {i} | {h['lr']} | {h['dropout']} | {h['patch']} | {h['weight_decay']} | {h['base_filters']} | "
                     f"{h['crops_per_img']} | {h['batch']} | {fmt(r['holdout_error'])} | {fmt(r['holdout_loss'])} | {r['best_epoch']} |")
    # final
    s = final["summary"]
    lines += ["", f"### Stage 4 — Final ({final['best_method']}, K={final['best_K']}, best HP, 3 runs, test)", "",
              "| Run | Accuracy | Balanced acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Minutes |",
              "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(final["runs"], 1):
        lines.append(f"| {i} | {fmt(r['accuracy'])} | {fmt(r['balanced_acc'])} | {fmt(r['macro_precision'])} | "
                     f"{fmt(r['macro_recall'])} | {fmt(r['macro_f1'])} | {r['best_epoch']} | {r['minutes']:.1f} |")
    lines += ["",
              f"**Mean ± SD over 3 runs:** accuracy {s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}, "
              f"balanced acc {s['balanced_acc']['mean']:.4f} ± {s['balanced_acc']['std']:.4f}, "
              f"macro-F1 {s['macro_f1']['mean']:.4f} ± {s['macro_f1']['std']:.4f} "
              f"(macro-P {s['macro_precision']['mean']:.4f} ± {s['macro_precision']['std']:.4f}, "
              f"macro-R {s['macro_recall']['mean']:.4f} ± {s['macro_recall']['std']:.4f}).",
              f"3-run ensemble: accuracy {final['ensemble_metrics']['accuracy']:.4f}, macro-F1 {final['ensemble_metrics']['macro_f1']:.4f}. "
              f"Across-run one-sample t-test vs chance ({final['chance']:.4f}): t={final['t_stat_vs_chance']:.2f}, p={final['p_vs_chance']:.3g}.",
              "", "Per-class (3-run ensemble):", "",
              "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for c in classes:
        r = final["ensemble_per_class"][c]
        lines.append(f"| {c} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1-score'])} | {int(r['support'])} |")
    # SHAP
    sp = os.path.join(rdir, "shap", "shap_summary.json")
    if os.path.exists(sp):
        sh = json.load(open(sp))
        lines += ["", "### Stage 5 — Cluster-level Kernel SHAP (notebook cell 13)", "",
                  f"{sh['n_per_class']} test images/class × {len(classes)} classes = {sh['n_images']} images "
                  f"(correct predictions preferred), NS={sh['NS']}, masking = train-mean membership + renormalise, "
                  f"output P(predicted class). Model: `{sh['model_weights']}` (test acc {sh['model_test_accuracy']:.4f}). "
                  f"Additivity check mean |(f(x)−f(background)) − ΣSHAP| = {sh['additivity_gap']:.4f}.",
                  f"SHAP-vector correlation: same predicted class {sh['within_mean_corr']:.3f} vs different class "
                  f"{sh['between_mean_corr']:.3f} (Mann-Whitney p={sh['mannwhitney_p']:.3g}).",
                  "", "Top-3 clusters per class (mean SHAP):", "",
                  "| Class | #1 | #2 | #3 |", "|---|---|---|---|"]
        by_class = {}
        for r in sh["top_clusters"]:
            by_class.setdefault(r["Class"], []).append(r)
        for c in classes:
            cells = [f"{r['Cluster']} ({r['Mean SHAP']:+.3f})" for r in by_class.get(c, [])]
            lines.append(f"| {c} | " + " | ".join(cells + ["—"] * (3 - len(cells))) + " |")
        lines += ["", f"Figures: `{ds}/shap/shap_by_class_side_by_side.png`, `{ds}/shap/shap_class_by_cluster.png`; "
                      f"data: `{ds}/shap/shap_values.csv`, `{ds}/shap/shap_top_clusters.csv`, `{ds}/shap/shap_within_vs_between.csv`."]
    lines += ["", f"Figures: `{ds}/confusion_matrix.png`, `{ds}/prototype_swatches.png`, `{ds}/stage_comparison.png`."]
    return lines, final, mech

def figures(ds):
    rdir = os.path.join(RESULTS, ds)
    final = json.load(open(os.path.join(rdir, "final_summary.json")))
    mech = json.load(open(os.path.join(rdir, "best_mechanism.json")))
    bestk = json.load(open(os.path.join(rdir, "best_K.json")))
    classes = final["classes"]; cm = np.array(final["confusion_matrix"])
    # confusion matrix (counts + row-normalised)
    fig, ax = plt.subplots(1, 2, figsize=(max(12, len(classes)*0.9), max(6, len(classes)*0.55)))
    for a, M, ttl, fmt_ in [(ax[0], cm, "3-run ensemble (counts)", "d"),
                            (ax[1], cm / np.maximum(cm.sum(1, keepdims=True), 1), "Row-normalised", ".2f")]:
        im = a.imshow(M, cmap="Blues")
        a.set_xticks(range(len(classes))); a.set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
        a.set_yticks(range(len(classes))); a.set_yticklabels(classes, fontsize=7)
        a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(ttl)
        if len(classes) <= 10:
            for i in range(len(classes)):
                for j in range(len(classes)):
                    a.text(j, i, format(M[i, j], fmt_), ha="center", va="center", fontsize=7,
                           color="white" if M[i, j] > M.max()*0.6 else "black")
        fig.colorbar(im, ax=a, shrink=0.8)
    plt.tight_layout(); fig.savefig(os.path.join(rdir, "confusion_matrix.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    plt.tight_layout(); fig.savefig(os.path.join(rdir, "confusion_matrix.svg"), bbox_inches="tight"); plt.close(fig)
    # stage comparison bars
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    Ks = [10, 20, 30]
    ax[0].bar([str(k) for k in Ks], [bestk["rows"][str(k)]["accuracy"] for k in Ks], alpha=.8, label="Accuracy")
    ax[0].plot([str(k) for k in Ks], [bestk["rows"][str(k)]["macro_f1"] for k in Ks], "ko--", label="Macro-F1")
    ax[0].set_xlabel("K"); ax[0].set_title(f"{ds}: test performance vs K"); ax[0].legend(); ax[0].set_ylim(0, 1.05)
    names = list(mech["rows"].keys())
    ax[1].bar(names, [mech["rows"][n]["accuracy"] for n in names], alpha=.8, label="Accuracy")
    ax[1].plot(names, [mech["rows"][n]["macro_f1"] for n in names], "ko--", label="Macro-F1")
    ax[1].set_title(f"{ds}: test performance by mechanism (K={final['best_K']})"); ax[1].legend(); ax[1].set_ylim(0, 1.05)
    plt.setp(ax[1].get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout(); fig.savefig(os.path.join(rdir, "stage_comparison.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    plt.tight_layout(); fig.savefig(os.path.join(rdir, "stage_comparison.svg"), bbox_inches="tight"); plt.close(fig)
    # prototype swatches per mechanism
    rows = []
    for name in names:
        z = np.load(os.path.join(rdir, f"mech_{name}_K{final['best_K']}_params.npz"))
        C = z["C"]
        rgb = cv2.cvtColor(np.clip(C, 0, 255).astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_LAB2RGB)
        rows.append(rgb.repeat(12, 0))
    sw = np.concatenate(rows)
    fig, ax = plt.subplots(figsize=(max(8, final["best_K"]*0.5), 4))
    ax.imshow(sw, aspect="auto")
    ax.set_yticks([6 + 12*i for i in range(len(names))]); ax.set_yticklabels(names)
    ax.set_xlabel("Prototype index"); ax.set_title(f"{ds}: learned colour prototypes (K={final['best_K']})")
    plt.tight_layout(); fig.savefig(os.path.join(rdir, "prototype_swatches.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    plt.tight_layout(); fig.savefig(os.path.join(rdir, "prototype_swatches.svg"), bbox_inches="tight"); plt.close(fig)

def main():
    for ds in ["scidb", "thin"]:
        if os.path.exists(os.path.join(RESULTS, ds, "final_summary.json")):
            figures(ds)
    lines = ["# Scaled pipeline results — huggingface_thin_section workflow on both datasets", "",
             "Each dataset run separately with its own train/validation/test. "
             "Scaled version approved by Pradyut: all stages, fewer repeat runs. "
             "See Deviations at the end.", ""]
    for ds, title in [("thin", "Thin-section (VyasAI Thin_Section_Dataset)"),
                      ("scidb", "SciDB mineral images (scidb_data)")]:
        if os.path.exists(os.path.join(RESULTS, ds, "final_summary.json")):
            sec, _, _ = dataset_section(ds, title)
            lines += sec + [""]
    dev_path = os.path.join(RESULTS, "deviations.md")
    if os.path.exists(dev_path):
        lines += ["## Deviations from the notebook (scaled CPU version)", "", open(dev_path).read()]
    open(os.path.join(RESULTS, "RESULTS.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(RESULTS, "RESULTS.md"))

if __name__ == "__main__":
    main()
