#!/usr/bin/env python3
"""Review fixes: (A) validation/monitor-selected K + mechanism (no test in selection),
multi-seed final rerun (test touched once per seed for reporting);
(B) baselines raw RGB / LAB-3ch / hard-assignment / RGB-FCM membership.
Sequential, resumable (results.json keyed store, skip-done), CPU.
Reuses pipeline.py (clustering, membership, CNN architecture, metrics).
Phases: select | final | baselines1 | baselines2 | report | all
"""
import argparse, csv, gc, json, math, os, sys, time
from datetime import datetime

import numpy as np

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
sys.path.insert(0, BASE)
import pipeline as P

OUT = os.path.join(BASE, "review_fixes")
os.makedirs(OUT, exist_ok=True)
SEED = 42
FINAL_SEEDS = [1001, 1002, 1003]          # fresh seeds (original final used 143-145)
K_LIST = [10, 20, 30]
METHODS = ["FCM", "KFCM", "PFCM", "FLICM", "GK-FCM"]
DEF = dict(lr=1e-3, dropout=0.5, patch=64, crops_per_img=2, batch=32,
           base_filters=16, weight_decay=1e-4, max_epochs=40, patience=10)  # stage1/2 defaults

def log(msg):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")

# ---------------------------------------------------------------- store
class Store:
    def __init__(self):
        self.path = os.path.join(OUT, "results.json")
        self.rows = json.load(open(self.path)) if os.path.exists(self.path) else {}
    def has(self, key):
        return key in self.rows
    def put(self, key, row):
        self.rows[key] = row
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f: json.dump(self.rows, f, indent=1)
        os.replace(tmp, self.path)
        write_csvs(self.rows)

def write_csvs(rows):
    def dump(name, keys):
        sel = [(k, rows[k]) for k in sorted(rows) if k.startswith(keys)]
        if not sel: return
        cols = sorted({c for _, r in sel for c in r if not isinstance(r[c], (dict, list))})
        with open(os.path.join(OUT, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["key"] + cols); wr.writeheader()
            for k, r in sel:
                wr.writerow({"key": k, **{c: r.get(c) for c in cols}})
    dump("selection.csv", ("select/",))
    dump("final.csv", ("final/",))
    dump("baselines.csv", ("baseline/",))

# ---------------------------------------------------------------- data helpers
def splits(ds):
    """Reproduce pipeline.py splits exactly."""
    from sklearn.model_selection import train_test_split
    Xtr, ytr, meta_tr = P.load_split(ds, "train")
    Xte, yte, meta_te = P.load_split(ds, "test")
    idx_all = np.arange(len(ytr))
    i_fit, i_es = train_test_split(idx_all, test_size=0.10, stratify=ytr, random_state=SEED)
    if ds == "thin":
        Xva, yva, meta_va = P.load_split(ds, "validation")
        _, mon_idx = train_test_split(np.arange(len(yva)), test_size=300, stratify=yva, random_state=SEED)
        mon_idx = np.sort(mon_idx); mon_X, mon_y = Xva, yva
        sel_X, sel_y, sel_idx = Xva, yva, np.arange(len(yva))   # full validation, untouched by stage1/2
        sel_name = "validation_full_903"
    else:
        Xva, yva, meta_va = None, None, None
        _, mon_idx = train_test_split(idx_all, test_size=0.15, stratify=ytr, random_state=SEED)
        mon_X, mon_y = Xtr, ytr
        sel_X, sel_y, sel_idx = Xtr, ytr, i_es                  # 10% train monitor carve-out (early-stop set)
        sel_name = "train_monitor_carveout_10pct"
    return dict(Xtr=Xtr, ytr=ytr, meta_tr=meta_tr, Xte=Xte, yte=yte, meta_te=meta_te,
                Xva=Xva, yva=yva, meta_va=meta_va, idx_all=idx_all, i_fit=i_fit, i_es=i_es,
                mon_X=mon_X, mon_y=mon_y, mon_idx=mon_idx,
                sel_X=sel_X, sel_y=sel_y, sel_idx=sel_idx, sel_name=sel_name,
                classes=meta_tr["classes"], n_classes=len(meta_tr["classes"]))

def rgb_cache(ds, split, meta):
    """Exact RGB uint8 224x224 cache from original paths (same resize as prepare_data)."""
    path = os.path.join(OUT, "rgb_cache", f"{ds}_{split}.npy")
    done = path + ".done"
    n = meta["n"]
    if os.path.exists(done):
        return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, 224, 224, 3))
    import cv2
    from PIL import Image
    log(f"{ds} building RGB cache {split} n={n}")
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, 224, 224, 3))
    for i, p in enumerate(meta["paths"]):
        img = np.array(Image.open(p).convert("RGB"))
        mm[i] = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        if (i + 1) % 500 == 0: mm.flush(); log(f"{ds} rgb {split} {i+1}/{n}")
    mm.flush(); del mm
    open(done, "w").write("ok")
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, 224, 224, 3))

# ---------------------------------------------------------------- input providers
# provider: dict(kind, n_ch, method, params, mem_train, mem_test, mem_mon)
# transform(imgs_uint8 BxHxWx3) -> float32 BxHxWxC ; for memcache kinds imgs are membership patches.
def transform(provider, imgs):
    kind = provider["kind"]
    if kind == "rgb" or kind == "lab3":
        return imgs.astype(np.float32) / 255.0
    if kind == "membership":
        return P.membership_batch(imgs, provider["method"], provider["params"])
    if kind == "hard":
        m = P.membership_batch(imgs, provider["method"], provider["params"])
        out = np.zeros_like(m)
        np.put_along_axis(out, m.argmax(-1, keepdims=True), 1.0, axis=-1)
        return out
    if kind == "memcache":
        return imgs.astype(np.float32)
    if kind == "hard_memcache":
        m = imgs.astype(np.float32)
        out = np.zeros_like(m)
        np.put_along_axis(out, m.argmax(-1, keepdims=True), 1.0, axis=-1)
        return out
    raise ValueError(kind)

def predict(model, X, idx, provider, mem=None, batch=8):
    import torch
    model.eval(); probs = []
    with torch.inference_mode():
        for s in range(0, len(idx), batch):
            ids = idx[s:s+batch]
            if mem is not None:
                m = transform(provider, np.asarray(mem[ids]))
            else:
                imgs = np.stack([np.asarray(X[i]) for i in ids])
                m = transform(provider, imgs)
            x = torch.from_numpy(np.ascontiguousarray(m.transpose(0, 3, 1, 2)))
            probs.append(torch.softmax(P._fwd(model, x), 1).numpy())
    return np.concatenate(probs)

def eval_loss_acc(model, X, y, idx, provider, mem=None, batch=8):
    import torch, torch.nn as nn
    model.eval(); tot, correct = 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for s in range(0, len(idx), batch):
            ids = idx[s:s+batch]
            if mem is not None:
                m = transform(provider, np.asarray(mem[ids]))
            else:
                imgs = np.stack([np.asarray(X[i]) for i in ids])
                m = transform(provider, imgs)
            x = torch.from_numpy(np.ascontiguousarray(m.transpose(0, 3, 1, 2)))
            logits = P._fwd(model, x)
            tot += float(crit(logits, torch.from_numpy(y[ids].astype(np.int64))))
            correct += int((logits.argmax(1).numpy() == y[ids]).sum())
    return tot / len(idx), correct / len(idx)

def train(X, y, fit_idx, mon_X, mon_y, mon_idx, provider, n_classes, hp, seed, weights_path,
          fit_mem=None, mon_mem=None):
    """Same training protocol as pipeline.train_cnn, generalised input provider."""
    import torch, torch.nn as nn
    from sklearn.utils.class_weight import compute_class_weight
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    patch, crops, batch = int(hp["patch"]), int(hp["crops_per_img"]), int(hp["batch"])
    max_epochs, patience = int(hp["max_epochs"]), int(hp["patience"])
    model = P.build_cnn(provider["n_ch"], n_classes, dropout=float(hp["dropout"]), base=int(hp["base_filters"]))
    cw = compute_class_weight("balanced", classes=np.arange(n_classes), y=y[fit_idx])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4, min_lr=1e-5)
    best_val, best_state, best_epoch, wait = math.inf, None, 0, 0
    hist = {"val_loss": [], "val_acc": [], "train_loss": []}
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = np.concatenate([rng.permutation(fit_idx) for _ in range(crops)])
        ep_loss, nb = 0.0, 0
        for s in range(0, len(order), batch):
            ids = order[s:s+batch]
            if fit_mem is not None:
                raw = np.empty((len(ids), patch, patch, fit_mem.shape[-1]),
                               np.float16 if provider["kind"] in ("memcache", "hard_memcache") else np.uint8)
                for j, i in enumerate(ids):
                    top = rng.integers(0, 224 - patch + 1); left = rng.integers(0, 224 - patch + 1)
                    p = np.asarray(fit_mem[i, top:top+patch, left:left+patch])
                    if rng.random() < 0.5: p = p[:, ::-1]
                    if rng.random() < 0.5: p = p[::-1]
                    k = int(rng.integers(0, 4))
                    if k: p = np.rot90(p, k)
                    raw[j] = p
            else:
                raw = np.empty((len(ids), patch, patch, 3), np.uint8)
                for j, i in enumerate(ids):
                    img = np.asarray(X[i])
                    top = rng.integers(0, 224 - patch + 1); left = rng.integers(0, 224 - patch + 1)
                    p = img[top:top+patch, left:left+patch]
                    if rng.random() < 0.5: p = p[:, ::-1]
                    if rng.random() < 0.5: p = p[::-1]
                    k = int(rng.integers(0, 4))
                    if k: p = np.rot90(p, k)
                    raw[j] = p
            mem = transform(provider, raw)
            x = torch.from_numpy(np.ascontiguousarray(mem.transpose(0, 3, 1, 2)))
            target = torch.from_numpy(y[ids].astype(np.int64))
            opt.zero_grad()
            loss = crit(P._fwd(model, x), target)
            loss.backward(); opt.step()
            ep_loss += float(loss.detach()) * len(ids); nb += len(ids)
        vl, va = eval_loss_acc(model, mon_X, mon_y, mon_idx, provider, mem=mon_mem)
        sched.step(vl)
        hist["val_loss"].append(vl); hist["val_acc"].append(va); hist["train_loss"].append(ep_loss / nb)
        if vl < best_val - 1e-12:
            best_val, best_epoch, wait = vl, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
        log(f"  epoch {epoch} train_loss={hist['train_loss'][-1]:.4f} mon_loss={vl:.4f} mon_acc={va:.4f} best_ep={best_epoch}")
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "hp": hp, "best_epoch": best_epoch,
                "best_val_loss": best_val}, weights_path)
    hist.update({"best_epoch": best_epoch, "best_val_loss": best_val,
                 "epochs_run": len(hist["val_loss"]), "minutes": (time.time() - t0) / 60})
    return model, hist

# ---------------------------------------------------------------- params
def mech_params(ds, method, K, d):
    """Existing mech params if present; else fit exactly as pipeline stage 2 and save here."""
    orig = os.path.join(BASE, "results", ds, f"mech_{method}_K{K}_params.npz")
    if os.path.exists(orig):
        return P.load_params(orig), f"existing:{orig}"
    path = os.path.join(OUT, "params", f"{ds}_mech_{method}_K{K}_params.npz")
    if os.path.exists(path):
        return P.load_params(path), f"review_fixes:{path}"
    sample = np.load(os.path.join(BASE, "results", ds, "pixel_sample.npy"))
    rng = np.random.default_rng(SEED)
    S = sample[rng.choice(len(sample), min(150_000, len(sample)), replace=False)].astype(np.float32)
    log(f"{ds} fitting {method} K={K} (no existing params)")
    t0 = time.time()
    if method == "FCM": p = P.fit_fcm(S, K)
    elif method == "KFCM": p = P.fit_kfcm(S, K)
    elif method == "PFCM": p = P.fit_pfcm(S, K)
    elif method == "GK-FCM": p = P.fit_gk(S, K)
    else: p = P.fit_flicm(d["Xtr"], K)
    p["fit_sec"] = time.time() - t0
    P.save_params(path, p)
    log(f"{ds} fit {method} K={K} iters={p.get('iters')} {p['fit_sec']:.0f}s")
    return p, f"review_fixes:{path} (fit_sec={p['fit_sec']:.1f})"

def fcm_centers(ds, K):
    return P.load_params(os.path.join(BASE, "results", ds, f"fcm_centers_K{K}.npz"))

def load_ckpt_model(path, n_ch, n_classes):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    hp = ck["hp"]
    model = P.build_cnn(n_ch, n_classes, dropout=float(hp["dropout"]), base=int(hp["base_filters"]))
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck

def best_hp(ds):
    return json.load(open(os.path.join(BASE, "results", ds, "best_hyperparameters.json")))["best_hp"]

def tie_key(row):
    return (row["macro_f1"], row["balanced_acc"], row["accuracy"])

# ---------------------------------------------------------------- phase: select
def phase_select(store, ds):
    import torch
    torch.set_num_threads(2)
    P.USE_BF16 = (ds == "thin")
    d = splits(ds)
    log(f"=== SELECT {ds}: selection set={d['sel_name']} n={len(d['sel_idx'])} (no test touched)")
    # --- K selection from existing kcomp checkpoints
    k_rows = {}
    for K in K_LIST:
        key = f"select/{ds}/kcomp/K{K}"
        if store.has(key):
            k_rows[K] = store.rows[key]; log(f"{ds} skip done {key} macro_f1={k_rows[K]['macro_f1']:.4f}"); continue
        t0 = time.time()
        ckpt = os.path.join(BASE, "results", ds, f"kcomp_K{K}_run1.pt")
        model, ck = load_ckpt_model(ckpt, K, d["n_classes"])
        provider = dict(kind="membership", method="FCM", params=fcm_centers(ds, K), n_ch=K)
        probs = predict(model, d["sel_X"], d["sel_idx"], provider)
        np.save(os.path.join(OUT, "probs", f"select_{ds}_kcomp_K{K}_sel_probs.npy"), probs)
        row = {"dataset": ds, "stage": "kcomp", "K": K, "method": "FCM", "source": "existing_checkpoint",
               "checkpoint": ckpt, "selection_set": d["sel_name"], "n_selection": int(len(d["sel_idx"])),
               "best_epoch": ck.get("best_epoch"), "minutes": (time.time()-t0)/60,
               **P.metrics(d["sel_y"][d["sel_idx"]], probs.argmax(1))}
        store.put(key, row); k_rows[K] = row
        log(f"{ds} DONE {key} acc={row['accuracy']:.4f} bal={row['balanced_acc']:.4f} macro_f1={row['macro_f1']:.4f} {row['minutes']:.1f}min")
        del model; gc.collect()
    chosen_K = max(K_LIST, key=lambda K: tie_key(k_rows[K]) + (-K,))
    log(f"{ds} VALIDATION-SELECTED K={chosen_K} (test-selected was {json.load(open(os.path.join(BASE,'results',ds,'best_K.json')))['best_K']})")

    # --- mechanism selection at chosen K (existing ckpts if K matches original, else retrain)
    m_rows = {}
    for method in METHODS:
        key = f"select/{ds}/mech/{method}/K{chosen_K}"
        if store.has(key):
            m_rows[method] = store.rows[key]; log(f"{ds} skip done {key} macro_f1={m_rows[method]['macro_f1']:.4f}"); continue
        params, psrc = mech_params(ds, method, chosen_K, d)
        orig_ckpt = os.path.join(BASE, "results", ds, f"mech_{method}_run1.pt")
        orig_K = json.load(open(os.path.join(BASE, "results", ds, "best_K.json")))["best_K"]
        t0 = time.time()
        if chosen_K == orig_K and os.path.exists(orig_ckpt):
            model, ck = load_ckpt_model(orig_ckpt, chosen_K, d["n_classes"])
            source, ckpt_used, best_ep, train_min = "existing_checkpoint", orig_ckpt, ck.get("best_epoch"), None
        else:
            hp = dict(DEF); hp["max_epochs"] = 30 if ds == "thin" else 40
            ckpt_used = os.path.join(OUT, "ckpts", f"{ds}_mech_{method}_K{chosen_K}_seed{SEED}.pt")
            log(f"{ds} RETRAIN mech {method} K={chosen_K} (no existing ckpt at validation-chosen K) hp={hp} fit={len(d['i_fit'])} mon={len(d['i_es'])}")
            provider_tmp = dict(kind="membership", method=method, params=params, n_ch=chosen_K)
            model, hist = train(d["Xtr"], d["ytr"], d["i_fit"], d["Xtr"], d["ytr"], d["i_es"],
                                provider_tmp, d["n_classes"], hp, SEED, ckpt_used)
            source, best_ep, train_min = "retrained_review_fixes", hist["best_epoch"], hist["minutes"]
        provider = dict(kind="membership", method=method, params=params, n_ch=chosen_K)
        probs = predict(model, d["sel_X"], d["sel_idx"], provider)
        np.save(os.path.join(OUT, "probs", f"select_{ds}_mech_{method}_K{chosen_K}_sel_probs.npy"), probs)
        row = {"dataset": ds, "stage": "mech", "K": chosen_K, "method": method, "source": source,
               "checkpoint": ckpt_used, "params_source": psrc, "selection_set": d["sel_name"],
               "n_selection": int(len(d["sel_idx"])), "best_epoch": best_ep,
               "train_minutes": train_min, "minutes": (time.time()-t0)/60,
               **P.metrics(d["sel_y"][d["sel_idx"]], probs.argmax(1))}
        store.put(key, row); m_rows[method] = row
        log(f"{ds} DONE {key} acc={row['accuracy']:.4f} bal={row['balanced_acc']:.4f} macro_f1={row['macro_f1']:.4f} src={source} {row['minutes']:.1f}min")
        del model; gc.collect()
    chosen_method = max(METHODS, key=lambda m: tie_key(m_rows[m]) + (-METHODS.index(m),))
    orig = json.load(open(os.path.join(BASE, "results", ds, "best_mechanism.json")))
    chosen = {"dataset": ds, "chosen_K": chosen_K, "chosen_method": chosen_method,
              "selection_set": d["sel_name"], "n_selection": int(len(d["sel_idx"])),
              "k_selection_macro_f1": {str(K): k_rows[K]["macro_f1"] for K in K_LIST},
              "mech_selection_macro_f1": {m: m_rows[m]["macro_f1"] for m in METHODS},
              "original_test_selected_K": orig["K"], "original_test_selected_method": orig["best_method"],
              "best_hp_existing_holdout_selected": best_hp(ds)}
    with open(os.path.join(OUT, f"chosen_{ds}.json"), "w") as f: json.dump(chosen, f, indent=1)
    log(f"{ds} VALIDATION-SELECTED method={chosen_method} K={chosen_K} "
        f"(test-selected was {orig['best_method']} K={orig['K']})")
    return chosen

def get_chosen(store, ds):
    path = os.path.join(OUT, f"chosen_{ds}.json")
    if not os.path.exists(path):
        raise SystemExit(f"chosen_{ds}.json missing - run select phase first")
    return json.load(open(path))

def memcache_if_exists(ds, split, method, K, n):
    path = os.path.join(BASE, "results", ds, f"memcache_{split}_{method}_K{K}.npy")
    if os.path.exists(path + ".done"):
        return np.memmap(path, dtype=np.float16, mode="r", shape=(n, 224, 224, K))
    return None

# ---------------------------------------------------------------- phase: final / baselines
def run_training(store, ds, key, provider, X_fit_src, d, hp, seed, extra,
                 fit_mem=None, mon_mem=None, mon_src=None, test_src=None, test_mem=None):
    if store.has(key):
        r = store.rows[key]
        log(f"{ds} skip done {key} acc={r.get('accuracy')} macro_f1={r.get('macro_f1')}")
        return r
    import torch
    torch.set_num_threads(2)
    P.USE_BF16 = (ds == "thin")
    wname = key.replace("/", "_") + ".pt"
    wpath = os.path.join(OUT, "ckpts", wname)
    log(f"{ds} START {key} n_ch={provider['n_ch']} hp={hp} seed={seed} fit={len(d['idx_all'])} mon={len(d['mon_idx'])}")
    t0 = time.time()
    model, hist = train(X_fit_src, d["ytr"], d["idx_all"],
                        mon_src if mon_src is not None else d["mon_X"], d["mon_y"], d["mon_idx"],
                        provider, d["n_classes"], hp, seed, wpath, fit_mem=fit_mem, mon_mem=mon_mem)
    # test touched once, here, for reporting
    probs = predict(model, test_src if test_src is not None else d["Xte"],
                    np.arange(len(d["yte"])), provider, mem=test_mem)
    np.save(os.path.join(OUT, "probs", key.replace("/", "_") + "_test_probs.npy"), probs)
    row = {"dataset": ds, "seed": seed, "weights": wpath, "hp": hp, **extra,
           **{k: hist[k] for k in ("best_epoch", "best_val_loss", "epochs_run", "minutes")},
           "history_val_loss": hist["val_loss"], "history_val_acc": hist["val_acc"],
           **P.metrics(d["yte"], probs.argmax(1))}
    store.put(key, row)
    log(f"{ds} DONE {key} acc={row['accuracy']:.4f} bal={row['balanced_acc']:.4f} macro_f1={row['macro_f1']:.4f} "
        f"best_ep={row['best_epoch']} epochs={row['epochs_run']} {row['minutes']:.1f}min")
    del model; gc.collect()
    return row

def phase_final(store, ds):
    d = splits(ds); ch = get_chosen(store, ds)
    K, method, hp = ch["chosen_K"], ch["chosen_method"], best_hp(ds)
    params, psrc = mech_params(ds, method, K, d)
    fit_mem = memcache_if_exists(ds, "train", method, K, len(d["ytr"]))
    test_mem = memcache_if_exists(ds, "test", method, K, len(d["yte"]))
    if fit_mem is not None:
        provider = dict(kind="memcache", n_ch=K)
        mon_mem = fit_mem if ds == "scidb" else None
        if ds == "thin": provider = dict(kind="membership", method=method, params=params, n_ch=K); fit_mem = test_mem = mon_mem = None
    else:
        provider = dict(kind="membership", method=method, params=params, n_ch=K); mon_mem = None
    log(f"=== FINAL {ds}: {method} K={K} hp={hp} memcache={fit_mem is not None} params={psrc}")
    for seed in FINAL_SEEDS:
        run_training(store, ds, f"final/{ds}/seed{seed}", provider, d["Xtr"], d, hp, seed,
                     {"stage": "final", "method": method, "K": K, "params_source": psrc,
                      "input": f"{method} membership K={K}"},
                     fit_mem=fit_mem, mon_mem=mon_mem, test_mem=test_mem)

def phase_baselines(store, ds, seed):
    d = splits(ds); ch = get_chosen(store, ds)
    K, method, hp = ch["chosen_K"], ch["chosen_method"], best_hp(ds)
    params, psrc = mech_params(ds, method, K, d)
    log(f"=== BASELINES {ds} seed={seed}: chosen {method} K={K} hp={hp}")
    # raw RGB
    Xrgb_tr = rgb_cache(ds, "train", d["meta_tr"]); Xrgb_te = rgb_cache(ds, "test", d["meta_te"])
    if ds == "thin":
        Xrgb_va = rgb_cache(ds, "validation", d["meta_va"]); mon_src = Xrgb_va
    else:
        mon_src = Xrgb_tr
    run_training(store, ds, f"baseline/{ds}/rgb/seed{seed}", dict(kind="rgb", n_ch=3),
                 Xrgb_tr, d, hp, seed, {"stage": "baseline", "baseline": "raw_rgb", "input": "RGB/255 3ch"},
                 mon_src=mon_src, test_src=Xrgb_te)
    # LAB 3-channel
    run_training(store, ds, f"baseline/{ds}/lab3/seed{seed}", dict(kind="lab3", n_ch=3),
                 d["Xtr"], d, hp, seed, {"stage": "baseline", "baseline": "lab3", "input": "LAB/255 3ch"})
    # hard assignment of chosen membership
    fit_mem = memcache_if_exists(ds, "train", method, K, len(d["ytr"]))
    test_mem = memcache_if_exists(ds, "test", method, K, len(d["yte"]))
    if fit_mem is not None and ds == "scidb":
        run_training(store, ds, f"baseline/{ds}/hard/seed{seed}", dict(kind="hard_memcache", n_ch=K),
                     d["Xtr"], d, hp, seed,
                     {"stage": "baseline", "baseline": "hard_assignment", "method": method, "K": K,
                      "input": f"argmax one-hot of {method} membership K={K} (from existing memcache)"},
                     fit_mem=fit_mem, mon_mem=fit_mem, test_mem=test_mem)
    else:
        run_training(store, ds, f"baseline/{ds}/hard/seed{seed}",
                     dict(kind="hard", method=method, params=params, n_ch=K),
                     d["Xtr"], d, hp, seed,
                     {"stage": "baseline", "baseline": "hard_assignment", "method": method, "K": K,
                      "input": f"argmax one-hot of {method} membership K={K}"})
    # RGB-FCM membership
    rgb_params_path = os.path.join(OUT, "params", f"{ds}_rgb_fcm_K{K}_params.npz")
    if os.path.exists(rgb_params_path):
        rgb_params = P.load_params(rgb_params_path); rgb_src = f"review_fixes:{rgb_params_path}"
    else:
        rng = np.random.default_rng(SEED); parts = []
        for i in range(len(d["ytr"])):
            pix = np.asarray(Xrgb_tr[i]).reshape(-1, 3)
            parts.append(pix[rng.choice(224*224, 500, replace=False)])
        sample = np.concatenate(parts).astype(np.float32)
        np.save(os.path.join(OUT, "params", f"{ds}_rgb_pixel_sample.npy"), sample)
        log(f"{ds} fitting RGB-FCM K={K} on pixel sample {sample.shape}")
        t0 = time.time(); rgb_params = P.fit_fcm(sample, K); rgb_params["fit_sec"] = time.time()-t0
        P.save_params(rgb_params_path, rgb_params)
        rgb_src = f"review_fixes:{rgb_params_path} (fit_sec={rgb_params['fit_sec']:.1f})"
        log(f"{ds} RGB-FCM fit done iters={rgb_params.get('iters')} pc={rgb_params.get('pc')} {rgb_params['fit_sec']:.0f}s")
    run_training(store, ds, f"baseline/{ds}/rgb_fcm/seed{seed}",
                 dict(kind="membership", method="FCM", params=rgb_params, n_ch=K),
                 Xrgb_tr, d, hp, seed,
                 {"stage": "baseline", "baseline": "rgb_fcm", "method": "FCM", "K": K,
                  "params_source": rgb_src, "input": f"RGB-space FCM membership K={K}"},
                 mon_src=mon_src, test_src=Xrgb_te)

# ---------------------------------------------------------------- report
def agg(rows):
    out = {}
    for mk in ["accuracy", "balanced_acc", "macro_precision", "macro_recall", "macro_f1"]:
        v = np.array([r[mk] for r in rows], dtype=float)
        out[mk] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                   "values": v.tolist()}
    return out

def phase_report(store):
    lines = ["# Review fixes — validation-selected config, multi-seed final, baselines", "",
             "Selection uses NO test data. Test is touched once per final/baseline seed, for reporting only.",
             "Thin selection set: full validation split (n=903), untouched by stage-1/2 training "
             "(those fit 90% of train, early-stopped on the other 10% of train).",
             "SciDB has no validation split: selection set is the 10% stratified train monitor carve-out "
             "(n=54) that stage-1/2 checkpoints early-stopped on — NOT an untouched set; selection "
             "metrics there are optimistic and noisy. Disclosed, not hidden.",
             "HP = existing best HP per dataset (selected on a 20% train holdout, not test, but "
             "conditional on the original test-selected K/mechanism; HP search not re-run).",
             "Final/baseline protocol = original final stage: fit all train, early-stop monitor "
             "(thin: stratified 300 of validation; scidb: stratified 15% of train, which is also in fit set, as original), "
             f"seeds {FINAL_SEEDS} (fresh; original final seeds 143-145). Baselines use the same HP/splits/seeds; "
             "RGB and LAB inputs scaled /255 (membership inputs are already 0-1).",
             "Hard-assignment = argmax one-hot of the validation-chosen mechanism/K membership. "
             "RGB-FCM = FCM fitted in RGB space at chosen K (500 px/train image, seed 42, as LAB FCM).",
             "Thin trainings use bf16 autocast, scidb fp32 (as original pipeline). Sequential CPU, batch = HP batch.", ""]
    summary = {}
    for ds in ["thin", "scidb"]:
        ch_path = os.path.join(OUT, f"chosen_{ds}.json")
        if not os.path.exists(ch_path):
            lines += [f"## {ds}: selection not done yet", ""]; continue
        ch = json.load(open(ch_path)); summary[ds] = {"chosen": ch}
        lines += [f"## {ds}", "",
                  f"Validation-selected: **{ch['chosen_method']} K={ch['chosen_K']}** on {ch['selection_set']} "
                  f"(n={ch['n_selection']}). Original test-selected: {ch['original_test_selected_method']} "
                  f"K={ch['original_test_selected_K']}.", "",
                  "### K selection (FCM checkpoints, selection set)", "",
                  "| K | Accuracy | Balanced acc | Macro-F1 | Source | Minutes |", "|---|---|---|---|---|---|"]
        for K in K_LIST:
            r = store.rows.get(f"select/{ds}/kcomp/K{K}")
            if r: lines.append(f"| {K} | {r['accuracy']:.4f} | {r['balanced_acc']:.4f} | {r['macro_f1']:.4f} | {r['source']} | {r['minutes']:.1f} |")
        lines += ["", f"### Mechanism selection at K={ch['chosen_K']} (selection set)", "",
                  "| Method | Accuracy | Balanced acc | Macro-F1 | Source | Minutes |", "|---|---|---|---|---|---|"]
        for m in METHODS:
            r = store.rows.get(f"select/{ds}/mech/{m}/K{ch['chosen_K']}")
            if r: lines.append(f"| {m} | {r['accuracy']:.4f} | {r['balanced_acc']:.4f} | {r['macro_f1']:.4f} | {r['source']} | {r['minutes']:.1f} |")
        fin = [store.rows[f"final/{ds}/seed{s}"] for s in FINAL_SEEDS if f"final/{ds}/seed{s}" in store.rows]
        lines += ["", f"### Final rerun ({ch['chosen_method']} K={ch['chosen_K']}, test, once per seed)", "",
                  "| Seed | Accuracy | Balanced acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Epochs | Minutes |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in fin:
            lines.append(f"| {r['seed']} | {r['accuracy']:.4f} | {r['balanced_acc']:.4f} | {r['macro_precision']:.4f} | "
                         f"{r['macro_recall']:.4f} | {r['macro_f1']:.4f} | {r['best_epoch']} | {r['epochs_run']} | {r['minutes']:.1f} |")
        if fin:
            a = agg(fin); summary[ds]["final"] = a
            lines.append(f"\n**Mean ± SD ({len(fin)} seeds):** accuracy {a['accuracy']['mean']:.4f} ± {a['accuracy']['std']:.4f}, "
                         f"balanced acc {a['balanced_acc']['mean']:.4f} ± {a['balanced_acc']['std']:.4f}, "
                         f"macro-F1 {a['macro_f1']['mean']:.4f} ± {a['macro_f1']['std']:.4f}.")
        lines += ["", "### Baselines (test, once per seed)", "",
                  "| Baseline | Seed | Accuracy | Balanced acc | Macro-F1 | Best epoch | Epochs | Minutes |",
                  "|---|---|---|---|---|---|---|---|"]
        summary[ds]["baselines"] = {}
        for b in ["rgb", "lab3", "hard", "rgb_fcm"]:
            rows = [store.rows[f"baseline/{ds}/{b}/seed{s}"] for s in FINAL_SEEDS
                    if f"baseline/{ds}/{b}/seed{s}" in store.rows]
            for r in rows:
                lines.append(f"| {b} | {r['seed']} | {r['accuracy']:.4f} | {r['balanced_acc']:.4f} | {r['macro_f1']:.4f} | "
                             f"{r['best_epoch']} | {r['epochs_run']} | {r['minutes']:.1f} |")
            if rows:
                a = agg(rows); summary[ds]["baselines"][b] = a
                lines.append(f"| **{b} mean±SD ({len(rows)})** | | **{a['accuracy']['mean']:.4f} ± {a['accuracy']['std']:.4f}** | "
                             f"**{a['balanced_acc']['mean']:.4f} ± {a['balanced_acc']['std']:.4f}** | "
                             f"**{a['macro_f1']['mean']:.4f} ± {a['macro_f1']['std']:.4f}** | | | |")
        lines.append("")
    lines += ["## Caveats (read before citing)", "",
              "- Tie-breaking was predeclared in code before any selection result was seen: macro-F1, then balanced acc, "
              "then accuracy, then smaller K / earlier method in [FCM, KFCM, PFCM, FLICM, GK-FCM].",
              "- Thin mechanism choice is a near-tie on validation macro-F1: GK-FCM 0.90135 vs FCM 0.90130 at K=30 "
              "(FCM accuracy higher, 0.9103 vs 0.8870; GK-FCM balanced acc higher, 0.9251 vs 0.9070). Single seed (42) "
              "per mechanism, as in the original stage 2.",
              "- SciDB K choice is uninformative: all three K checkpoints score a perfect 1.0000 on the n=54 monitor "
              "carve-out, so the predeclared smaller-K tie-break chose K=10. Mechanism retrains at K=10 then mostly "
              "collapsed (FCM/KFCM/PFCM/GK-FCM monitor macro-F1 0.009-0.042, best epoch 1, early-stopped at epoch 11 "
              "before the BatchNorm warm-up breakthrough; membership maps verified sane) and only FLICM survived "
              "(1.0000). SciDB validation-selected FLICM K=10 therefore reflects single-seed training instability on a "
              "tiny early-stopping set, not evidence FLICM/K=10 is best. Its 3-seed test result is correspondingly "
              "below the original test-selected GK-FCM K=30 result.",
              "- Baseline instability likewise: scidb LAB-3ch seed1001 collapsed (test acc 0.2148, best epoch 1) while "
              "seed1002 is perfect (1.0000); the 2-seed mean for that cell is not meaningful - cite both seeds.",
              "- RGB cache verified exact: RGB->LAB conversion of cached RGB reproduces the existing LAB cache "
              "bit-exactly on spot-checked images.",
              "- Wall-clock minutes include CPU contention with other agents and several runtime restarts "
              "(resumable store skipped completed entries; interrupted trainings were restarted from scratch with the "
              "same seed and reproduced identical early-epoch losses). Summed recorded entry minutes = 382.1 across "
              "38 entries (16 selection evaluations/retrains, 6 final, 16 baselines).",
              "- No GitHub push (approval expired; staged only).", "",
              "## Files", "",
              "- `run_review_fixes.py` code; `results.json` full store; `selection.csv`, `final.csv`, `baselines.csv`;",
              "- `chosen_thin.json`, `chosen_scidb.json`; `progress.log`; checkpoints in `ckpts/`, probs in `probs/`,",
              "  fitted params in `params/`, RGB cache in `rgb_cache/` (not for GitHub).",
              "- Not pushed to GitHub (approval expired; staged only).", ""]
    with open(os.path.join(OUT, "RESULTS_REVIEW.md"), "w") as f: f.write("\n".join(lines))
    with open(os.path.join(OUT, "summary.json"), "w") as f: json.dump(summary, f, indent=1)
    write_csvs(store.rows)
    log("report written: RESULTS_REVIEW.md, summary.json, CSVs")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["select", "final", "baselines1", "baselines2", "baselines3", "report", "all"], default="all")
    ap.add_argument("--dataset", choices=["thin", "scidb", "both"], default="both")
    args = ap.parse_args()
    store = Store()
    dss = ["thin", "scidb"] if args.dataset == "both" else [args.dataset]
    t0 = time.time()
    if args.phase in ("select", "all"):
        for ds in dss: phase_select(store, ds)
    if args.phase in ("final", "all"):
        for ds in dss: phase_final(store, ds)
    if args.phase in ("baselines1", "all"):
        for ds in dss: phase_baselines(store, ds, FINAL_SEEDS[0])
    if args.phase in ("baselines2", "all"):
        for ds in dss: phase_baselines(store, ds, FINAL_SEEDS[1])
    if args.phase == "baselines3":
        # Third baseline seed (1003) to match finals n=3; NOT in "all" so a
        # plain rerun does not silently add Dataset 2 work. Resumable.
        for ds in dss: phase_baselines(store, ds, FINAL_SEEDS[2])
    phase_report(store)
    log(f"PHASE {args.phase} DONE in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
