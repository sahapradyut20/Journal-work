#!/usr/bin/env python3
"""Kernel SHAP stage (notebook cell 13), 3 test images/class, all classes. Resumable."""
import argparse, json, os, time
import numpy as np

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
RESULTS = os.path.join(BASE, "results")
SEED = 42

def run(ds):
    import torch, cv2, shap
    torch.set_num_threads(2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from scipy.stats import mannwhitneyu
    from pipeline import (load_split, load_params, build_cnn, predict_probs,
                          membership_batch, metrics, log, H, W)

    rdir = os.path.join(RESULTS, ds)
    sdir = os.path.join(rdir, "shap"); os.makedirs(sdir, exist_ok=True)
    final = json.load(open(os.path.join(rdir, "final_summary.json")))
    KB, method, hp, classes = final["best_K"], final["best_method"], final["best_hp"], final["classes"]
    n_classes = len(classes)
    params = load_params(os.path.join(rdir, f"mech_{method}_K{KB}_params.npz"))
    # best final model = lowest validation (monitor) loss, as notebook cell 12
    best_row = min(final["runs"], key=lambda r: r["best_val_loss"])
    ckpt = torch.load(os.path.join(rdir, best_row["weights"]), map_location="cpu", weights_only=False)
    model = build_cnn(KB, n_classes, dropout=float(hp["dropout"]), base=int(hp["base_filters"]))
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    Xtr, ytr, _ = load_split(ds, "train")
    Xte, yte, meta_te = load_split(ds, "test")
    probs = predict_probs(model, Xte, np.arange(len(yte)), method, params)
    pred_all = probs.argmax(1)
    acc = float((pred_all == yte).mean())
    log(f"{ds} SHAP model={best_row['weights']} test_acc={acc:.4f} method={method} K={KB}")

    proto_rgb = cv2.cvtColor(np.clip(params["C"], 0, 255).astype(np.uint8).reshape(1, -1, 3),
                             cv2.COLOR_LAB2RGB)[0] / 255.0
    rng = np.random.default_rng(SEED)
    bg_ids = rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)
    bg = np.mean([membership_batch(np.asarray(Xtr[i])[None], method, params)[0].mean((0, 1))
                  for i in np.sort(bg_ids)], axis=0).astype(np.float32)   # (K,)

    N_PER_CLASS = 3
    NS = max(600, 20 * KB)
    selected = {}
    for c in range(n_classes):
        ok = np.where((yte == c) & (pred_all == c))[0]
        bad = np.where((yte == c) & (pred_all != c))[0]
        pick = list(rng.choice(ok, min(N_PER_CLASS, len(ok)), replace=False)) if len(ok) else []
        pick += list(bad[:N_PER_CLASS - len(pick)])
        selected[c] = [int(i) for i in pick]
        if len(selected[c]) < N_PER_CLASS:
            log(f"{ds} SHAP WARNING class {classes[c]} only {len(selected[c])} test images")
    ids_all = [i for c in range(n_classes) for i in selected[c]]
    log(f"{ds} SHAP {len(ids_all)} images ({N_PER_CLASS}/class x {n_classes}), NS={NS}")

    partial_path = os.path.join(sdir, "shap_partial.json")
    partial = json.load(open(partial_path)) if os.path.exists(partial_path) else {}
    BATCH = 16   # benchmarked: batch 64 thrashes (155ms/img) vs 8-16 (28-34ms/img) on this CPU
    t_start = time.time(); first_dt = None
    for i in ids_all:
        if str(i) in partial:
            continue
        t0 = time.time()
        x_mem = membership_batch(np.asarray(Xte[i])[None], method, params)[0]  # H,W,K
        x_t = torch.from_numpy(np.ascontiguousarray(x_mem.transpose(2, 0, 1)[None]))  # 1,K,H,W
        bg_t = torch.from_numpy(bg.reshape(1, KB, 1, 1))
        k = int(pred_all[i])
        def f(z):
            z = np.asarray(z, np.float32); out = []
            with torch.inference_mode():
                for s in range(0, len(z), BATCH):
                    zb = torch.from_numpy(z[s:s+BATCH].reshape(-1, KB, 1, 1))
                    xb = x_t * zb + bg_t * (1 - zb)
                    xb = xb / (xb.sum(1, keepdim=True) + 1e-8)
                    out.append(torch.softmax(model(xb), 1).numpy()[:, k])
            return np.concatenate(out)
        ex = shap.KernelExplainer(f, np.zeros((1, KB)))
        sv = np.asarray(ex.shap_values(np.ones((1, KB)), nsamples=NS, l1_reg=0, silent=True)).reshape(-1)[:KB]
        base_v, full_v = float(f(np.zeros((1, KB)))[0]), float(f(np.ones((1, KB)))[0])
        partial[str(i)] = {"sv": sv.tolist(), "base": base_v, "full": full_v,
                           "true": int(yte[i]), "pred": k}
        json.dump(partial, open(partial_path, "w"))
        dt = time.time() - t0
        if first_dt is None:
            first_dt = dt
            log(f"{ds} SHAP first image {dt:.1f}s -> projected total {dt*len(ids_all)/60:.1f} min")
        log(f"{ds} SHAP image {i} ({len(partial)}/{len(ids_all)}) {dt:.1f}s")

    SV = np.stack([partial[str(i)]["sv"] for i in ids_all])
    lab_pred = np.array([pred_all[i] for i in ids_all])
    gap = float(np.mean([abs((partial[str(i)]["full"] - partial[str(i)]["base"]) - np.sum(partial[str(i)]["sv"]))
                         for i in ids_all]))
    log(f"{ds} SHAP additivity gap={gap:.4f} total {(time.time()-t_start)/60:.1f} min (this run)")

    # CSVs
    import pandas as pd
    pd.DataFrame(SV, columns=[f"C{k}" for k in range(KB)]).assign(
        test_index=ids_all, true=[classes[yte[i]] for i in ids_all],
        pred=[classes[pred_all[i]] for i in ids_all]).to_csv(os.path.join(sdir, "shap_values.csv"), index=False)
    mean_sv = np.stack([SV[lab_pred == c].mean(0) if (lab_pred == c).any() else np.zeros(KB)
                        for c in range(n_classes)])
    R = np.corrcoef(SV); same, diff = [], []
    for a in range(len(ids_all)):
        for b in range(a + 1, len(ids_all)):
            (same if lab_pred[a] == lab_pred[b] else diff).append(R[a, b])
    p_mw = float(mannwhitneyu(same, diff, alternative="greater").pvalue)
    summary = pd.DataFrame({"Pairs": ["Same predicted class", "Different predicted class"],
                            "n pairs": [len(same), len(diff)],
                            "Mean SHAP-vector correlation": [np.mean(same), np.mean(diff)],
                            "Mann-Whitney p (same > different)": [p_mw, np.nan]})
    summary.to_csv(os.path.join(sdir, "shap_within_vs_between.csv"), index=False)
    rows = []
    for c in range(n_classes):
        if (lab_pred == c).any():
            for rank, k in enumerate(np.argsort(-mean_sv[c])[:3], 1):
                rows.append({"Class": classes[c], "Rank": rank, "Cluster": f"C{k}",
                             "Mean SHAP": float(mean_sv[c, k]),
                             "Prototype LAB": np.round(params["C"][k], 1).tolist()})
    pd.DataFrame(rows).to_csv(os.path.join(sdir, "shap_top_clusters.csv"), index=False)

    # side-by-side figure
    TOPN = 6
    fig, ax = plt.subplots(n_classes, 3 * N_PER_CLASS,
                           figsize=(3.0 * 3 * N_PER_CLASS, 3.0 * n_classes), squeeze=False,
                           gridspec_kw={"width_ratios": [1, 1, 1.5] * N_PER_CLASS})
    for r in range(n_classes):
        for j, i in enumerate(selected[r]):
            sv = np.array(partial[str(i)]["sv"]); full_v = partial[str(i)]["full"]
            k = int(pred_all[i]); top_pos = int(np.argmax(sv))
            img = np.array(Image.open(meta_te["paths"][i]).convert("RGB").resize((W, H)))
            x_mem = membership_batch(np.asarray(Xte[i])[None], method, params)[0]
            flag = "" if k == yte[i] else " (MISCLASSIFIED)"
            a0, a1, a2 = ax[r, 3*j], ax[r, 3*j+1], ax[r, 3*j+2]
            a0.imshow(img); a0.set_title(f"True: {classes[yte[i]]}{flag}", fontsize=8, fontweight="bold"); a0.axis("off")
            a1.imshow(x_mem[..., top_pos].astype(np.float32), cmap="magma", vmin=0, vmax=1)
            a1.set_title(f"Membership of C{top_pos}", fontsize=8); a1.axis("off")
            order = np.argsort(-np.abs(sv))[:TOPN][::-1]
            a2.barh([f"C{o}" for o in order], sv[order], color=[proto_rgb[o] for o in order], edgecolor="black")
            a2.axvline(0, color="k", lw=0.8)
            a2.set_title(f"Pred: {classes[k]} (p={full_v:.2f})", fontsize=8)
            a2.tick_params(labelsize=7)
            if r == n_classes - 1: a2.set_xlabel("SHAP (change in P(pred class))", fontsize=7)
    fig.suptitle(f"Cluster-level Kernel SHAP on test images ({method}, K={KB}); "
                 "bar colour = prototype colour", fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(sdir, "shap_by_class_side_by_side.png"), dpi=120, bbox_inches="tight")
    fig.savefig(os.path.join(sdir, "shap_by_class_side_by_side.svg"), bbox_inches="tight")
    plt.close(fig)

    # class x cluster heatmap with swatches
    fig, ax = plt.subplots(2, 1, figsize=(max(10, 0.55 * KB), 0.6 * n_classes + 3),
                           gridspec_kw={"height_ratios": [0.6, 6]})
    ax[0].imshow(proto_rgb[None], aspect="auto")
    ax[0].set_xticks(range(KB)); ax[0].set_xticklabels([f"C{k}" for k in range(KB)], fontsize=7)
    ax[0].xaxis.tick_top(); ax[0].set_yticks([]); ax[0].set_title("Cluster prototype colours", fontsize=9)
    lim = np.abs(mean_sv).max() + 1e-9
    im = ax[1].imshow(mean_sv, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax[1].set_yticks(range(n_classes)); ax[1].set_yticklabels(classes, fontsize=8)
    ax[1].set_xticks([])
    ax[1].set_ylabel("Predicted class"); ax[1].set_xlabel("Colour cluster (same order as swatches above)")
    fig.colorbar(im, ax=ax[1], label="mean SHAP")
    plt.tight_layout()
    fig.savefig(os.path.join(sdir, "shap_class_by_cluster.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(sdir, "shap_class_by_cluster.svg"), bbox_inches="tight")
    plt.close(fig)

    out = {"dataset": ds, "method": method, "K": KB, "NS": NS, "batch": BATCH,
           "n_per_class": N_PER_CLASS, "n_images": len(ids_all), "classes": classes,
           "model_weights": best_row["weights"], "model_test_accuracy": acc,
           "additivity_gap": gap, "selected": {classes[c]: selected[c] for c in range(n_classes)},
           "mean_shap_by_pred_class": mean_sv.tolist(),
           "within_mean_corr": float(np.mean(same)), "between_mean_corr": float(np.mean(diff)),
           "mannwhitney_p": p_mw, "top_clusters": rows}
    json.dump(out, open(os.path.join(sdir, "shap_summary.json"), "w"), indent=1)
    log(f"{ds} SHAP DONE within={np.mean(same):.3f} between={np.mean(diff):.3f} p={p_mw:.3g}")
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["scidb", "thin", "both"], default="both")
    a = ap.parse_args()
    for ds in (["scidb", "thin"] if a.dataset == "both" else [a.dataset]):
        run(ds)
