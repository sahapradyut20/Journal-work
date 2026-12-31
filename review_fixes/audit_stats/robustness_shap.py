#!/usr/bin/env python3
"""Robustness perturbations + SHAP validation using saved final_run2 models.
No training. Membership prototypes fixed (not refit) under perturbation.
SHAP deletion masking = same train-mean background + renormalise as shap_stage.py."""
import argparse, copy, csv, json, os, sys, time
import numpy as np

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
SEED = 42

def load_model(ds):
    import torch
    from pipeline import load_params, build_cnn
    torch.set_num_threads(4)
    rdir = os.path.join(BASE, "results", ds)
    final = json.load(open(os.path.join(rdir, "final_summary.json")))
    K, method, hp, classes = final["best_K"], final["best_method"], final["best_hp"], final["classes"]
    params = load_params(os.path.join(rdir, f"mech_{method}_K{K}_params.npz"))
    ckpt = torch.load(os.path.join(rdir, "final_run2.pt"), map_location="cpu", weights_only=False)
    model = build_cnn(K, len(classes), dropout=float(hp["dropout"]), base=int(hp["base_filters"]))
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model, params, method, K, classes, final

def predict_mem(model, mems, batch=16):
    """mems: (N,H,W,K) float32 -> probs"""
    import torch
    out = []
    with torch.inference_mode():
        for s in range(0, len(mems), batch):
            x = torch.from_numpy(np.ascontiguousarray(mems[s:s+batch].transpose(0, 3, 1, 2)))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out.append(torch.softmax(model(x).float(), 1).numpy())
    return np.concatenate(out)

def macro_f1(y, pred, C):
    f = []
    for c in range(C):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))

# ---------------------------------------------------------------- robustness
def robustness(ds):
    import cv2
    from PIL import Image
    from pipeline import load_split, membership_batch
    model, params, method, K, classes, final = load_model(ds)
    Xte, yte, meta = load_split(ds, "test")
    rng = np.random.default_rng(SEED)
    if ds == "thin":
        ids = []
        for c in range(len(classes)):
            pool = np.where(yte == c)[0]
            ids += list(rng.choice(pool, min(20, len(pool)), replace=False))
        ids = np.array(sorted(ids))
    else:
        ids = np.arange(len(yte))
    # RGB 224 base images (same resize as prepare_data)
    rgb = np.stack([cv2.resize(np.array(Image.open(meta["paths"][i]).convert("RGB")),
                                (224, 224), interpolation=cv2.INTER_AREA) for i in ids]).astype(np.float32)
    y = yte[ids]
    gains_rng = np.random.default_rng(123)
    jitter_gains = gains_rng.uniform(0.85, 1.15, size=(len(ids), 1, 1, 3)).astype(np.float32)
    conds = {
        "identity": lambda x: x,
        "brightness_x0.8": lambda x: x * 0.8,
        "brightness_x1.2": lambda x: x * 1.2,
        "contrast_x0.8": lambda x: (x - 127.5) * 0.8 + 127.5,
        "contrast_x1.2": lambda x: (x - 127.5) * 1.2 + 127.5,
        "gamma_0.8": lambda x: 255.0 * (x / 255.0) ** 0.8,
        "gamma_1.25": lambda x: 255.0 * (x / 255.0) ** 1.25,
        "wb_warm_R1.15_B0.85": lambda x: x * np.array([1.15, 1.0, 0.85], np.float32),
        "wb_cool_R0.85_B1.15": lambda x: x * np.array([0.85, 1.0, 1.15], np.float32),
        "wb_strong_R1.3_B0.7": lambda x: x * np.array([1.3, 1.0, 0.7], np.float32),
        "channel_gain_jitter_U0.85-1.15": lambda x: x * jitter_gains,
    }
    saved = np.load(os.path.join(BASE, "results", ds, "final_run2_test_probs.npy"))[ids]
    rows = {}; base_pred = None
    for name, fn in conds.items():
        t0 = time.time()
        pert = np.clip(fn(rgb.copy()), 0, 255).astype(np.uint8)
        lab = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2LAB) for im in pert])
        probs = []
        for s in range(0, len(ids), 16):
            mem = membership_batch(lab[s:s+16], method, params)
            probs.append(predict_mem(model, mem))
        probs = np.concatenate(probs); pred = probs.argmax(1)
        if base_pred is None:
            base_pred = pred
        rows[name] = dict(
            accuracy=float((pred == y).mean()), macro_f1=macro_f1(y, pred, len(classes)),
            mean_p_true=float(probs[np.arange(len(y)), y].mean()),
            flip_rate_vs_identity=float((pred != base_pred).mean()),
            n=len(y), seconds=time.time() - t0)
        if name == "identity":
            rows[name]["max_abs_prob_diff_vs_saved_run2"] = float(np.abs(probs - saved).max())
            rows[name]["saved_run2_subset_accuracy"] = float((saved.argmax(1) == y).mean())
        print(ds, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[name].items()}, flush=True)
        json.dump(rows, open(os.path.join(OUT, f"robustness_partial_{ds}.json"), "w"), indent=1)
    return dict(dataset=ds, model="final_run2.pt", method=method, K=K, n_subset=len(ids),
                subset_ids=ids.tolist(), subset_support={classes[c]: int((y == c).sum())
                                                         for c in range(len(classes))},
                conditions=rows,
                note="Single saved model (run2, the SHAP model), fixed membership prototypes, "
                     "perturbation applied in RGB before LAB conversion. No raw-pixel baseline "
                     "model exists in results/, so membership-vs-raw robustness cannot be compared.")

# ---------------------------------------------------------------- SHAP helpers
def background(ds, method, params, K):
    from pipeline import load_split, membership_batch
    Xtr, ytr, _ = load_split(ds, "train")
    rng = np.random.default_rng(SEED)
    bg_ids = rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)
    bg = np.mean([membership_batch(np.asarray(Xtr[i])[None], method, params)[0].mean((0, 1))
                  for i in np.sort(bg_ids)], axis=0).astype(np.float32)
    Xte, yte, _ = load_split(ds, "test")
    rng2 = np.random.default_rng(SEED)
    te_ids = rng2.choice(len(Xte), min(100, len(Xte)), replace=False)
    bg_test = np.mean([membership_batch(np.asarray(Xte[i])[None], method, params)[0].mean((0, 1))
                       for i in np.sort(te_ids)], axis=0).astype(np.float32)
    return bg, bg_test

def masked_probs(model, x_mem, bg, orders, pred_class):
    """x_mem (H,W,K); orders: list of cluster orderings. Returns list of curves
    P(pred_class) for k=0..K clusters masked to bg (renormalised)."""
    K = x_mem.shape[-1]
    tensors = []
    for order in orders:
        z = np.ones(K, np.float32)
        for k in range(K + 1):
            if k > 0:
                z[order[k - 1]] = 0.0
            xb = x_mem * z + bg * (1 - z)
            xb = xb / (xb.sum(-1, keepdims=True) + 1e-8)
            tensors.append(xb.astype(np.float32))
    probs = predict_mem(model, np.stack(tensors))[:, pred_class]
    return [probs[i * (K + 1):(i + 1) * (K + 1)] for i in range(len(orders))]

def deletion_summary(curves):
    """curves: (n_images, K+1). AUC = mean P over k=1..K (lower = faster deletion)."""
    K = curves.shape[1] - 1
    return dict(n=int(len(curves)), p_k0=float(curves[:, 0].mean()),
                **{f"p_after_top{k}": float(curves[:, k].mean()) for k in [1, 3, 5, 10, K] if k <= K},
                deletion_auc_mean_p_k1_to_K=float(curves[:, 1:].mean()),
                mean_curve=[float(v) for v in curves.mean(0)])

def kernel_shap(model, x_mem, bg, pred_class, nsamples):
    import shap, torch
    K = x_mem.shape[-1]
    x_t = torch.from_numpy(np.ascontiguousarray(x_mem.transpose(2, 0, 1)[None]))
    bg_t = torch.from_numpy(bg.reshape(1, K, 1, 1))
    def f(z):
        z = np.asarray(z, np.float32); out = []
        with torch.inference_mode():
            for s in range(0, len(z), 16):
                zb = torch.from_numpy(z[s:s+16].reshape(-1, K, 1, 1))
                xb = x_t * zb + bg_t * (1 - zb)
                xb = xb / (xb.sum(1, keepdim=True) + 1e-8)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out.append(torch.softmax(model(xb).float(), 1).numpy()[:, pred_class])
        return np.concatenate(out)
    ex = shap.KernelExplainer(f, np.zeros((1, K)))
    sv = np.asarray(ex.shap_values(np.ones((1, K)), nsamples=nsamples, l1_reg=0, silent=True)).reshape(-1)[:K]
    return sv, float(f(np.zeros((1, K)))[0]), float(f(np.ones((1, K)))[0])

def shap_validation(ds):
    from pipeline import load_split, membership_batch
    model, params, method, K, classes, final = load_model(ds)
    Xte, yte, meta = load_split(ds, "test")
    bg, bg_test = background(ds, method, params, K)
    rdir = os.path.join(BASE, "results", ds)
    rows = list(csv.DictReader(open(os.path.join(rdir, "shap/shap_values.csv"))))
    saved = []
    for r in rows:
        saved.append(dict(test_index=int(r["test_index"]), true=r["true"], pred=r["pred"],
                          sv=np.array([float(r[f"C{k}"]) for k in range(K)]), source="saved"))
    # incorrect images: new Kernel SHAP, same protocol NS=600
    probs2 = np.load(os.path.join(rdir, "final_run2_test_probs.npy"))
    pred_all = probs2.argmax(1)
    incorrect_ids = np.where(pred_all != yte)[0]
    rng = np.random.default_rng(SEED)
    if ds == "thin":
        chosen = sorted(rng.choice(incorrect_ids, 6, replace=False).tolist())
    else:
        chosen = incorrect_ids.tolist()
    print(ds, "incorrect total", len(incorrect_ids), "chosen for SHAP", chosen, flush=True)
    incorrect = []
    for i in chosen:
        t0 = time.time()
        x_mem = membership_batch(np.asarray(Xte[i])[None], method, params)[0]
        sv, base_v, full_v = kernel_shap(model, x_mem, bg, int(pred_all[i]), 600)
        incorrect.append(dict(test_index=int(i), true=classes[yte[i]], pred=classes[pred_all[i]],
                              sv=sv, source="new_NS600", base=base_v, full=full_v))
        print(ds, "incorrect SHAP", i, classes[yte[i]], "->", classes[pred_all[i]],
              f"{time.time()-t0:.1f}s", flush=True)
    with open(os.path.join(OUT, f"shap_incorrect_{ds}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow([f"C{k}" for k in range(K)] + ["test_index", "true", "pred", "base", "full"])
        for r in incorrect:
            w.writerow(list(r["sv"]) + [r["test_index"], r["true"], r["pred"], r["base"], r["full"]])
    # deletion curves: saved correct + new incorrect
    def curves_for(items):
        desc, asc, rand = [], [], []
        rng_r = np.random.default_rng(7)
        for r in items:
            i = r["test_index"]; pc = classes.index(r["pred"])
            x_mem = membership_batch(np.asarray(Xte[i])[None], method, params)[0]
            orders = [list(np.argsort(-r["sv"])), list(np.argsort(r["sv"]))]
            orders += [list(rng_r.permutation(K)) for _ in range(2)]
            cs = masked_probs(model, x_mem, bg, orders, pc)
            desc.append(cs[0]); asc.append(cs[1]); rand.append(np.mean(cs[2:], axis=0))
        return np.array(desc), np.array(asc), np.array(rand)
    out = dict(dataset=ds, model="final_run2.pt", method=method, K=K,
               n_saved_shap=len(saved),
               n_saved_correct=sum(r["true"] == r["pred"] for r in saved),
               n_saved_incorrect=sum(r["true"] != r["pred"] for r in saved),
               n_incorrect_in_test_run2=int(len(incorrect_ids)),
               incorrect_shap_new=[{k: v for k, v in r.items() if k != "sv"} for r in incorrect],
               background_train_mean=bg.tolist())
    saved_del = saved if ds == "scidb" else [r for j, r in enumerate(saved) if j % 3 < 2]
    out["n_saved_in_deletion"] = len(saved_del)
    for name, items in [("saved_correct", saved_del), ("new_incorrect", incorrect)]:
        if not items:
            continue
        d, a, r = curves_for(items)
        out[f"deletion_{name}"] = dict(shap_desc=deletion_summary(d), shap_asc=deletion_summary(a),
                                        random_mean_of_2=deletion_summary(r),
                                        auc_desc_minus_random=float(d[:, 1:].mean() - r[:, 1:].mean()))
        np.savez(os.path.join(OUT, f"deletion_curves_{ds}_{name}.npz"), desc=d, asc=a, random=r,
                 test_index=[x["test_index"] for x in items])
        print(ds, name, "AUC desc", round(float(d[:, 1:].mean()), 4),
              "random", round(float(r[:, 1:].mean()), 4), "asc", round(float(a[:, 1:].mean()), 4), flush=True)
    # ---- background sensitivity: deletion AUC with original order, alt backgrounds
    alt_bgs = {"train_mean_original": bg, "uniform_1_over_K": np.full(K, 1.0 / K, np.float32),
               "zero": np.zeros(K, np.float32), "test_mean_100": bg_test}
    subset = saved[::max(1, len(saved) // 12)][:12] + incorrect
    sens = {}
    for bg_name, bgv in alt_bgs.items():
        curves, f_bg = [], []
        for r in subset:
            pc = classes.index(r["pred"])
            x_mem = membership_batch(np.asarray(Xte[r["test_index"]])[None], method, params)[0]
            c = masked_probs(model, x_mem, bgv, [list(np.argsort(-r["sv"]))], pc)[0]
            curves.append(c); f_bg.append(c[-1])
        curves = np.array(curves)
        sens[bg_name] = dict(n=len(subset), deletion_auc=float(curves[:, 1:].mean()),
                             mean_p_k0=float(curves[:, 0].mean()), mean_f_background=float(np.mean(f_bg)))
    out["background_sensitivity_deletion"] = sens
    print(ds, "bg sensitivity", sens, flush=True)
    # ---- alt-background SHAP recomputation (uniform), subset 6 correct
    sub6 = saved[::max(1, len(saved) // 3)][:3]
    alt_rows = []
    for r in sub6:
        pc = classes.index(r["pred"])
        x_mem = membership_batch(np.asarray(Xte[r["test_index"]])[None], method, params)[0]
        sv_alt, base_alt, full_alt = kernel_shap(model, x_mem, alt_bgs["uniform_1_over_K"], pc, 192)
        alt_rows.append(dict(test_index=r["test_index"], true=r["true"],
                             corr_with_original=float(np.corrcoef(sv_alt, r["sv"])[0, 1]),
                             top1_original=int(np.argmax(r["sv"])), top1_uniform_bg=int(np.argmax(sv_alt)),
                             mean_abs_sv_original=float(np.abs(r["sv"]).mean()),
                             mean_abs_sv_uniform_bg=float(np.abs(sv_alt).mean()),
                             base_uniform_bg=base_alt, full=full_alt))
        print(ds, "alt-bg SHAP", r["test_index"], round(alt_rows[-1]["corr_with_original"], 3), flush=True)
    out["background_sensitivity_shap_uniform_NS192"] = dict(
        rows=alt_rows, mean_corr=float(np.mean([r["corr_with_original"] for r in alt_rows])),
        top1_agreement=float(np.mean([r["top1_original"] == r["top1_uniform_bg"] for r in alt_rows])))
    # ---- parameter randomisation sanity (cascading: fc, then fc+last block)
    import torch
    rand_out = {}
    for stage in ["fc_only", "fc_plus_last_block"]:
        m2 = copy.deepcopy(model)
        g = torch.Generator().manual_seed(99)
        with torch.no_grad():
            m2.fc.weight.copy_(torch.randn(m2.fc.weight.shape, generator=g) * 0.05)
            m2.fc.bias.zero_()
            if stage == "fc_plus_last_block":
                for p in m2.blocks[-1].parameters():
                    if p.ndim >= 2:
                        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
                    elif p.ndim == 1:
                        p.copy_(torch.ones_like(p))
        m2.eval()
        rr = []
        for r in sub6:
            pc = classes.index(r["pred"])
            x_mem = membership_batch(np.asarray(Xte[r["test_index"]])[None], method, params)[0]
            sv_r, base_r, full_r = kernel_shap(m2, x_mem, bg, pc, 192)
            rr.append(dict(test_index=r["test_index"], true=r["true"],
                           corr_with_original=float(np.corrcoef(sv_r, r["sv"])[0, 1])
                           if np.std(sv_r) > 0 else 0.0,
                           top1_original=int(np.argmax(r["sv"])), top1_randomised=int(np.argmax(sv_r)),
                           mean_abs_sv_original=float(np.abs(r["sv"]).mean()),
                           mean_abs_sv_randomised=float(np.abs(sv_r).mean()),
                           base_randomised=base_r, full_randomised=full_r))
            print(ds, "randomised", stage, r["test_index"], round(rr[-1]["corr_with_original"], 3), flush=True)
        rand_out[stage] = dict(rows=rr, mean_corr=float(np.mean([x["corr_with_original"] for x in rr])),
                               top1_agreement=float(np.mean([x["top1_original"] == x["top1_randomised"] for x in rr])),
                               mean_abs_sv_randomised=float(np.mean([x["mean_abs_sv_randomised"] for x in rr])),
                               mean_abs_sv_original=float(np.mean([x["mean_abs_sv_original"] for x in rr])))
    out["parameter_randomisation_NS192"] = rand_out
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["robustness", "shap", "both"], default="both")
    ap.add_argument("--dataset", choices=["thin", "scidb", "both"], default="both")
    a = ap.parse_args()
    datasets = ["thin", "scidb"] if a.dataset == "both" else [a.dataset]
    if a.stage in ("robustness", "both"):
        res = {ds: robustness(ds) for ds in datasets}
        json.dump(res, open(os.path.join(OUT, "robustness.json"), "w"), indent=1)
    if a.stage in ("shap", "both"):
        res = {}
        if os.path.exists(os.path.join(OUT, "shap_validation.json")):
            res = json.load(open(os.path.join(OUT, "shap_validation.json")))
        for ds in datasets:
            res[ds] = shap_validation(ds)
            json.dump(res, open(os.path.join(OUT, "shap_validation.json"), "w"), indent=1)
    print("done")
