#!/usr/bin/env python3
"""Scaled reimplementation of huggingface_thin_section.ipynb pipeline (PyTorch, CPU).
Stages: K comparison -> mechanism comparison + validity -> HP search -> final 3 runs.
Resumable: results/<dataset>/trainings.json keyed by (stage,config,run).
"""
import argparse, copy, csv, gc, json, math, os, sys, time
from datetime import datetime

import numpy as np

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
DATA = os.path.join(BASE, "data")
RESULTS = os.path.join(BASE, "results")
SEED = 42
H = W = 224
M_FUZZ, EPS, TOL = 2.0, 1e-10, 1e-4
K_LIST = [10, 20, 30]
METHODS = ["FCM", "KFCM", "PFCM", "FLICM", "GK-FCM"]
FLICM_ITERS = 3
# scaled training defaults
DEF = dict(lr=1e-3, dropout=0.5, patch=64, crops_per_img=2, batch=32,
           base_filters=16, weight_decay=1e-4, max_epochs=40, patience=10)

def log(msg):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "progress.log"), "a") as f:
        f.write(line + "\n")

# ---------------------------------------------------------------- data
def load_split(ds, split):
    meta = json.load(open(os.path.join(DATA, "lab", f"{ds}_{split}_meta.json")))
    X = np.load(os.path.join(DATA, "lab", f"{ds}_{split}.npy"), mmap_mode="r")
    return X, np.array(meta["y"]), meta

# ---------------------------------------------------------------- clustering
def sqd(X, C):
    return np.maximum((X**2).sum(1, keepdims=True) - 2 * X @ C.T + (C**2).sum(1)[None], 0)

def u_from_d2(d2, m=M_FUZZ):
    inv = 1.0 / np.maximum(d2, EPS) if m == 2.0 else np.maximum(d2, EPS) ** (-1.0 / (m - 1.0))
    return (inv / inv.sum(1, keepdims=True)).astype(np.float32)

def compute_membership(X, C, m=M_FUZZ):
    return u_from_d2(sqd(X, C) + EPS, m)

def _chunks(X, n=50000):
    for i in range(0, len(X), n):
        yield X[i:i+n]


def choose_distinct(X, K, r):
    """Initial centres = observed pixels with distinct LAB values (avoids identical
    centres from repeated background pixels, which FCM symmetry can never split)."""
    seen, chosen = set(), []
    while len(chosen) < K:
        for i in r.choice(len(X), size=min(len(X), 20 * K), replace=False):
            key = tuple(X[i].tolist())
            if key not in seen:
                seen.add(key); chosen.append(X[i])
                if len(chosen) == K: break
    return np.array(chosen, dtype=np.float32)

def fit_fcm(X, K, seed=SEED, max_iter=100):
    r = np.random.default_rng(seed)
    C = choose_distinct(X, K, r)
    it = 0
    for it in range(1, max_iter + 1):
        num = np.zeros((K, 3), np.float64); den = np.zeros(K, np.float64)
        for Xc in _chunks(X):
            Um = compute_membership(Xc, C) ** M_FUZZ
            num += Um.T @ Xc; den += Um.sum(0)
        Cn = (num / den[:, None]).astype(np.float32)
        shift = float(np.linalg.norm(Cn - C)); C = Cn
        if shift < TOL: break
    pc_num = 0.0
    for Xc in _chunks(X):
        pc_num += float((compute_membership(Xc, C)**2).sum())
    return {"C": C, "iters": it, "pc": pc_num / len(X)}

def fit_kfcm(X, K, seed=SEED, max_iter=100):
    r = np.random.default_rng(seed)
    ab = r.choice(len(X), (20000, 2))
    sigma2 = float(np.median(((X[ab[:, 0]] - X[ab[:, 1]])**2).sum(1)))
    C = choose_distinct(X, K, r)
    it = 0
    for it in range(1, max_iter + 1):
        num = np.zeros((K, 3), np.float64); den = np.zeros(K, np.float64)
        for Xc in _chunks(X):
            Kmat = np.exp(-sqd(Xc, C) / sigma2)
            U = u_from_d2(1 - Kmat)
            w = (U ** M_FUZZ) * Kmat
            num += w.T @ Xc; den += w.sum(0)
        Cn = (num / (den[:, None] + EPS)).astype(np.float32)
        shift = float(np.linalg.norm(Cn - C)); C = Cn
        if shift < TOL: break
    return {"C": C, "sigma2": np.float32(sigma2), "iters": it}

def fit_pfcm(X, K, seed=SEED, max_iter=100, a=1.0, b=1.0, eta=2.0):
    r = np.random.default_rng(seed)
    C = choose_distinct(X, K, r)
    for _ in range(10):
        num = np.zeros((K, 3), np.float64); den = np.zeros(K, np.float64)
        for Xc in _chunks(X):
            Um = compute_membership(Xc, C) ** M_FUZZ
            num += Um.T @ Xc; den += Um.sum(0)
        C = (num / den[:, None]).astype(np.float32)
    gnum = np.zeros(K, np.float64); gden = np.zeros(K, np.float64)
    for Xc in _chunks(X):
        d2 = sqd(Xc, C) + EPS; U = u_from_d2(d2); Um = U ** M_FUZZ
        gnum += (Um * d2).sum(0); gden += Um.sum(0)
    gamma = gnum / gden
    it = 0
    for it in range(1, max_iter + 1):
        num = np.zeros((K, 3), np.float64); den = np.zeros(K, np.float64)
        for Xc in _chunks(X):
            d2 = sqd(Xc, C) + EPS
            U = u_from_d2(d2)
            T = 1.0 / (1.0 + (b * d2 / gamma[None]) ** (1.0 / (eta - 1.0)))
            w = a * U ** M_FUZZ + b * T ** eta
            num += w.T @ Xc; den += w.sum(0)
        Cn = (num / den[:, None]).astype(np.float32)
        shift = float(np.linalg.norm(Cn - C)); C = Cn
        if shift < TOL: break
    return {"C": C, "iters": it}

def gk_dist(X, C, A):
    # (x-c)^T A (x-c) expanded into BLAS matmuls (A symmetric); float32 cancellation
    # error ~1e-6 relative, membership impact negligible. ~3x faster than einsum form.
    import torch
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    Ct = torch.from_numpy(np.ascontiguousarray(C, dtype=np.float32))
    At = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))
    AX = (Xt @ At.reshape(-1, 3).T).reshape(len(X), len(C), 3)
    quad = (AX * Xt[:, None, :]).sum(-1)
    Ac = torch.einsum("kij,kj->ki", At, Ct)
    d2 = quad - 2 * (Xt @ Ac.T) + (Ac * Ct).sum(1)[None]
    return torch.clamp(d2, min=0).numpy() + EPS

def fit_gk(X, K, seed=SEED, max_iter=100, gam=0.1, rho=1.0):
    r = np.random.default_rng(seed)
    C = choose_distinct(X, K, r)
    # U computed per chunk on the fly (Euclidean first pass, then GK)
    A = np.tile(np.eye(3, dtype=np.float32), (K, 1, 1))
    it = 0
    for it in range(1, max_iter + 1):
        num = np.zeros((K, 3), np.float64); den = np.zeros(K, np.float64)
        # first pass for centres needs U with current A/C (iter1: A=I => Euclidean)
        for Xc in _chunks(X, 20000):
            U = compute_membership(Xc, C) if it == 1 else u_from_d2(gk_dist(Xc, C, A))
            Um = U ** M_FUZZ
            num += Um.T @ Xc; den += Um.sum(0)
        Cn = (num / den[:, None]).astype(np.float32)
        F = np.zeros((K, 3, 3), np.float64)
        for Xc in _chunks(X, 20000):
            U = compute_membership(Xc, C) if it == 1 else u_from_d2(gk_dist(Xc, C, A))
            Um = U ** M_FUZZ
            diff = Xc[:, None, :] - Cn[None]
            F += np.einsum("nkp,nkq->kpq", Um[:, :, None] * diff, diff)
        F = F / den[:, None, None]
        F = (1 - gam) * F + gam * np.cbrt(np.linalg.det(F) + 1e-12)[:, None, None] * np.eye(3) + 1e-6 * np.eye(3)
        A = (((rho * np.linalg.det(F)) ** (1 / 3))[:, None, None] * np.linalg.inv(F)).astype(np.float32)
        shift = float(np.linalg.norm(Cn - C)); C = Cn
        if shift < TOL: break
    return {"C": C, "A": A, "iters": it}

_s2 = np.sqrt(2.0)
FLK = np.array([[1/(_s2+1), .5, 1/(_s2+1)], [.5, 0, .5], [1/(_s2+1), .5, 1/(_s2+1)]], np.float32)

def flicm_u(img, C, u=None, n_iter=1):
    import cv2
    h, w, _ = img.shape; K = len(C)
    X = img.reshape(-1, 3).astype(np.float32)
    d2 = sqd(X, C) + EPS
    if u is None: u = u_from_d2(d2)
    for _ in range(n_iter):
        t = (((1 - u) ** M_FUZZ) * d2).reshape(h, w, K)
        G = cv2.filter2D(t, -1, FLK, borderType=cv2.BORDER_REFLECT).reshape(-1, K)
        u = u_from_d2(d2 + G)
    return u, X

def fit_flicm(X_lab_train, K, seed=SEED, n_img=80, size=112, n_iter=30):
    import cv2
    r = np.random.default_rng(seed)
    ids = r.choice(len(X_lab_train), min(n_img, len(X_lab_train)), replace=False)
    imgs = [cv2.resize(np.asarray(X_lab_train[i]), (size, size), interpolation=cv2.INTER_AREA) for i in ids]
    pool = np.concatenate([im.reshape(-1, 3) for im in imgs]).astype(np.float32)
    C = choose_distinct(pool, K, r)
    us = [None] * len(imgs); it = 0
    for it in range(1, n_iter + 1):
        num = np.zeros((K, 3), np.float64); den = np.zeros(K, np.float64)
        for j, im in enumerate(imgs):
            us[j], X = flicm_u(im, C, us[j], 1)
            wgt = us[j] ** M_FUZZ
            num += wgt.T @ X; den += wgt.sum(0)
        Cn = (num / den[:, None]).astype(np.float32)
        shift = float(np.linalg.norm(Cn - C)); C = Cn
        if shift < TOL: break
    return {"C": C, "iters": it}

# membership for a batch of LAB images/patches: imgs (B,h,w,3) uint8 -> (B,h,w,K) float32
def membership_batch(imgs, method, params):
    B, h, w, _ = imgs.shape
    C = params["C"]; K = len(C)
    if method == "FLICM":
        out = np.empty((B, h, w, K), np.float32)
        for i in range(B):
            out[i] = flicm_u(imgs[i], C, None, FLICM_ITERS)[0].reshape(h, w, K)
        return out
    X = imgs.reshape(-1, 3).astype(np.float32)
    if method in ("FCM", "PFCM"):
        U = compute_membership(X, C)
    elif method == "KFCM":
        U = u_from_d2(1 - np.exp(-sqd(X, C) / float(params["sigma2"])))
    elif method == "GK-FCM":
        U = np.empty((len(X), K), np.float32)
        for s in range(0, len(X), 50000):
            U[s:s+50000] = u_from_d2(gk_dist(X[s:s+50000], C, params["A"]))
    else:
        raise ValueError(method)
    return U.reshape(B, h, w, K)

# ---------------------------------------------------------------- CNN (PyTorch, Keras-faithful)
def build_cnn(n_ch, n_classes, dropout=0.5, base=16):
    import torch, torch.nn as nn
    class Block(nn.Module):
        def __init__(self, cin, f):
            super().__init__()
            self.c1 = nn.Conv2d(cin, f, 3, padding=1, bias=False)
            self.b1 = nn.BatchNorm2d(f, eps=1e-3, momentum=0.01)
            self.c2 = nn.Conv2d(f, f, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(f, eps=1e-3, momentum=0.01)
            self.pool = nn.MaxPool2d(2)
        def forward(self, x):
            x = torch.relu(self.b1(self.c1(x)))
            x = torch.relu(self.b2(self.c2(x)))
            return self.pool(x)
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            chans = [n_ch, base, 2*base, 4*base, 4*base]
            self.blocks = nn.ModuleList([Block(chans[i], chans[i+1]) for i in range(4)])
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(4*base, n_classes)
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.xavier_uniform_(m.weight)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        def forward(self, x):
            for b in self.blocks: x = b(x)
            x = x.mean(dim=(2, 3))          # GlobalAveragePooling2D
            return self.fc(self.drop(x))
    return CNN()

USE_BF16 = os.environ.get("BF16") == "1"   # thin-section only (documented deviation)

def _fwd(model, x):
    import torch
    if USE_BF16:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return model(x).float()
    return model(x)

def membership_memmap(ds, split, X_lab, method, params):
    """Precompute full-image membership maps (float16 memmap) once per method/K/split.
    Mathematically identical to on-the-fly; reused across HP+final trainings."""
    K = len(params["C"])
    path = f"results/{ds}/memcache_{split}_{method}_K{K}.npy"
    done = path + ".done"
    shape = (len(X_lab), H, W, K)
    if os.path.exists(done):
        return np.memmap(path, dtype=np.float16, mode="r", shape=shape)
    log(f"{ds} building membership memcache {path} {shape}")
    mm = np.memmap(path, dtype=np.float16, mode="w+", shape=shape)
    for s in range(0, len(X_lab), 8):
        imgs = np.stack([np.asarray(X_lab[i]) for i in range(s, min(s+8, len(X_lab)))])
        mm[s:s+len(imgs)] = membership_batch(imgs, method, params).astype(np.float16)
        if s % 400 == 0: mm.flush()
    mm.flush(); del mm
    open(done, "w").write("ok")
    return np.memmap(path, dtype=np.float16, mode="r", shape=shape)

def predict_probs(model, X_lab, idx, method, params, batch=8, mem=None):
    import torch
    model.eval(); probs = []
    with torch.inference_mode():
        for s in range(0, len(idx), batch):
            ids = idx[s:s+batch]
            if mem is not None:
                m = np.asarray(mem[ids], dtype=np.float32)
            else:
                imgs = np.stack([np.asarray(X_lab[i]) for i in ids])
                m = membership_batch(imgs, method, params)          # B,H,W,K
            x = torch.from_numpy(np.ascontiguousarray(m.transpose(0, 3, 1, 2)))
            probs.append(torch.softmax(_fwd(model, x), 1).numpy())
    return np.concatenate(probs)

def eval_loss_acc(model, X_lab, y, idx, method, params, batch=8, mem=None):
    import torch, torch.nn as nn
    model.eval(); tot_loss, correct = 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for s in range(0, len(idx), batch):
            ids = idx[s:s+batch]
            if mem is not None:
                m = np.asarray(mem[ids], dtype=np.float32)
            else:
                imgs = np.stack([np.asarray(X_lab[i]) for i in ids])
                m = membership_batch(imgs, method, params)
            x = torch.from_numpy(np.ascontiguousarray(m.transpose(0, 3, 1, 2)))
            logits = _fwd(model, x)
            tot_loss += float(crit(logits, torch.from_numpy(y[ids].astype(np.int64))))
            correct += int((logits.argmax(1).numpy() == y[ids]).sum())
    return tot_loss / len(idx), correct / len(idx)

def train_cnn(X_lab, y, fit_idx, mon_X, mon_y, mon_idx, method, params, n_classes,
              hp, seed, weights_path, fit_mem=None, mon_mem=None):
    """Train with early stopping on monitor set (full 224 images). Returns history dict."""
    import torch, torch.nn as nn
    from sklearn.utils.class_weight import compute_class_weight
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    K = len(params["C"]); patch = int(hp["patch"]); crops = int(hp["crops_per_img"])
    batch = int(hp["batch"]); max_epochs = int(hp["max_epochs"]); patience = int(hp["patience"])
    model = build_cnn(K, n_classes, dropout=float(hp["dropout"]), base=int(hp["base_filters"]))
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
                mem = np.empty((len(ids), patch, patch, K), np.float32)
                for j, i in enumerate(ids):
                    top = rng.integers(0, H - patch + 1); left = rng.integers(0, W - patch + 1)
                    p = np.asarray(fit_mem[i, top:top+patch, left:left+patch], dtype=np.float32)
                    if rng.random() < 0.5: p = p[:, ::-1]
                    if rng.random() < 0.5: p = p[::-1]
                    k = int(rng.integers(0, 4))
                    if k: p = np.rot90(p, k)
                    mem[j] = p
            else:
                patches = np.empty((len(ids), patch, patch, 3), np.uint8)
                for j, i in enumerate(ids):
                    img = np.asarray(X_lab[i])
                    top = rng.integers(0, H - patch + 1); left = rng.integers(0, W - patch + 1)
                    p = img[top:top+patch, left:left+patch]
                    if rng.random() < 0.5: p = p[:, ::-1]
                    if rng.random() < 0.5: p = p[::-1]
                    k = int(rng.integers(0, 4))
                    if k: p = np.rot90(p, k)
                    patches[j] = p
                mem = membership_batch(patches, method, params)
            x = torch.from_numpy(np.ascontiguousarray(mem.transpose(0, 3, 1, 2)))
            target = torch.from_numpy(y[ids].astype(np.int64))
            opt.zero_grad()
            loss = crit(_fwd(model, x), target)
            loss.backward(); opt.step()
            ep_loss += float(loss.detach()) * len(ids); nb += len(ids)
        vl, va = eval_loss_acc(model, mon_X, mon_y, mon_idx, method, params, mem=mon_mem)
        sched.step(vl)
        hist["val_loss"].append(vl); hist["val_acc"].append(va); hist["train_loss"].append(ep_loss / nb)
        if vl < best_val - 1e-12:
            best_val, best_epoch, wait = vl, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "hp": hp, "method": method, "K": K,
                "n_classes": n_classes, "best_epoch": best_epoch, "best_val_loss": best_val}, weights_path)
    hist.update({"best_epoch": best_epoch, "best_val_loss": best_val,
                 "epochs_run": len(hist["val_loss"]), "minutes": (time.time() - t0) / 60})
    return model, hist

# ---------------------------------------------------------------- metrics / store
def metrics(y_true, pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
    return {"accuracy": float(accuracy_score(y_true, pred)),
            "balanced_acc": float(balanced_accuracy_score(y_true, pred)),
            "macro_precision": float(precision_score(y_true, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0))}

class Store:
    def __init__(self, ds):
        self.dir = os.path.join(RESULTS, ds); os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "trainings.json")
        self.rows = json.load(open(self.path)) if os.path.exists(self.path) else {}
    def has(self, key):
        r = self.rows.get(key)
        return bool(r and os.path.exists(os.path.join(self.dir, r["weights"])))
    def put(self, key, row):
        self.rows[key] = row
        with open(self.path, "w") as f: json.dump(self.rows, f, indent=1)
        # flat CSV snapshot after every training
        keys = sorted({k for r in self.rows.values() for k in r if not isinstance(r[k], (dict, list))})
        with open(os.path.join(self.dir, "trainings.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["key"] + keys); wr.writeheader()
            for k in sorted(self.rows):
                wr.writerow({"key": k, **{kk: self.rows[k].get(kk) for kk in keys}})

def save_params(path, params):
    np.savez(path, **{k: v for k, v in params.items() if k != "fit_sec"})

def load_params(path):
    z = np.load(path)
    return {k: (float(z[k]) if z[k].shape == () else z[k]) for k in z.files}

# ---------------------------------------------------------------- validity indices (cell 9)
def validity_indices(X_lab_train, method, params, n_imgs=50):
    K = len(params["C"]); C = params["C"].astype(np.float64)
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(X_lab_train), min(n_imgs, len(X_lab_train)), replace=False)
    dC = ((C[:, None] - C[None])**2).sum(-1); np.fill_diagonal(dC, np.inf)
    xb_num, N, Sc, Wm, pc, pe = 0.0, 0, np.zeros(K), np.zeros(K), 0.0, 0.0
    usage = np.zeros(K); ame, sci, bpi, ps = [], [], [], []
    for i in ids:
        img = np.asarray(X_lab_train[i])
        U = membership_batch(img[None], method, params)[0].astype(np.float64)
        Uf = U.reshape(-1, K)
        imgf = img.astype(np.float64); X = imgf.reshape(-1, 3)
        Um = Uf ** M_FUZZ; wd = Um * sqd(X, C)
        xb_num += wd.sum(); N += len(X); Sc += wd.sum(0); Wm += Um.sum(0)
        pc += (Uf**2).sum(); pe += -(Uf * np.log(Uf + 1e-12)).sum(); usage += Uf.sum(0)
        ame.append(np.abs(X - Uf @ C).mean())
        sci.append(1 - 0.25 * (np.abs(U[:, 1:] - U[:, :-1]).sum(-1).mean() +
                               np.abs(U[1:] - U[:-1]).sum(-1).mean()))
        gy, gx = np.gradient(U, axis=(0, 1)); gm = np.sqrt((gx**2 + gy**2).sum(-1))
        gy, gx = np.gradient(imgf, axis=(0, 1)); gi = np.sqrt((gx**2 + gy**2).sum(-1))
        bpi.append(np.corrcoef(gi.ravel(), gm.ravel())[0, 1])
        lab = U.argmax(-1); c = lab[1:-1, 1:-1]
        ps.append(((c != lab[:-2, 1:-1]) & (c != lab[2:, 1:-1]) & (c != lab[1:-1, :-2]) & (c != lab[1:-1, 2:])).mean())
    s = np.sqrt(Sc / Wm)
    db = np.mean([max((s[a] + s[b]) / np.sqrt(dC[a, b]) for b in range(K) if b != a) for a in range(K)])
    p = usage / usage.sum()
    return {"XB": xb_num / (N * dC.min()), "FuzzyDB": float(db), "PC": pc / N, "PE": pe / N,
            "AME": float(np.mean(ame)), "SCI": float(np.mean(sci)), "BPI": float(np.nanmean(bpi)),
            "MCU": float(np.exp(-(p * np.log(p + 1e-12)).sum()) / K), "PS": float(np.mean(ps)),
            "n_images": int(len(ids))}

# ---------------------------------------------------------------- per-dataset runner
def run_dataset(ds, smoke=False):
    import torch
    from sklearn.model_selection import train_test_split, ParameterSampler
    torch.set_num_threads(2)
    store = Store(ds)
    Xtr, ytr, meta_tr = load_split(ds, "train")
    Xte, yte, meta_te = load_split(ds, "test")
    classes = meta_tr["classes"]; n_classes = len(classes)
    if ds == "thin":
        Xva, yva, _ = load_split(ds, "validation")
    else:
        Xva, yva = None, None
    log(f"=== {ds}: train={len(ytr)} test={len(yte)} classes={n_classes} {classes}")
    if ds == "thin":
        DEF["max_epochs"] = 30   # 95 steps/epoch vs scidb 30; bounds CPU time
    if smoke:
        DEF.update(max_epochs=2, patience=2)

    # pixel sample (500/img)
    sample_path = os.path.join(store.dir, "pixel_sample.npy")
    if os.path.exists(sample_path):
        sample = np.load(sample_path)
    else:
        rng = np.random.default_rng(SEED)
        parts = []
        for i in range(len(ytr)):
            pix = np.asarray(Xtr[i]).reshape(-1, 3)
            parts.append(pix[rng.choice(H*W, 500, replace=False)])
        sample = np.concatenate(parts).astype(np.float32)
        np.save(sample_path, sample)
    log(f"{ds} pixel sample {sample.shape}")

    def do_training(key, stage, method, params, hp, fit_idx, mon_X, mon_y, mon_idx, seed, eval_test=True, fit_mem=None, mon_mem=None, test_mem=None):
        if store.has(key):
            log(f"{ds} skip done {key}: acc={store.rows[key].get('accuracy')}")
            return store.rows[key]
        wname = key.replace("/", "_") + ".pt"
        log(f"{ds} START {key} method={method} K={len(params['C'])} hp={hp} fit={len(fit_idx)} mon={len(mon_idx)}")
        model, hist = train_cnn(Xtr, ytr, fit_idx, mon_X, mon_y, mon_idx, method, params,
                                n_classes, hp, seed, os.path.join(store.dir, wname),
                                fit_mem=fit_mem, mon_mem=mon_mem)
        row = {"stage": stage, "method": method, "K": int(len(params["C"])), "seed": seed,
               "weights": wname, "hp": hp, "history": {k: hist[k] for k in ("val_loss", "val_acc", "train_loss")},
               **{k: hist[k] for k in ("best_epoch", "best_val_loss", "epochs_run", "minutes")}}
        if eval_test:
            probs = predict_probs(model, Xte, np.arange(len(yte)), method, params, mem=test_mem)
            np.save(os.path.join(store.dir, key.replace("/", "_") + "_test_probs.npy"), probs)
            row.update(metrics(yte, probs.argmax(1)))
        store.put(key, row)
        log(f"{ds} DONE {key} acc={row.get('accuracy')} f1={row.get('macro_f1')} "
            f"best_epoch={row['best_epoch']} {row['minutes']:.1f}min")
        del model; gc.collect()
        return row

    # ---- Stage 1: K comparison (FCM)
    centers = {}
    for K in K_LIST:
        ppath = os.path.join(store.dir, f"fcm_centers_K{K}.npz")
        if os.path.exists(ppath):
            centers[K] = load_params(ppath)
        else:
            t0 = time.time(); centers[K] = fit_fcm(sample, K)
            centers[K]["fit_sec"] = time.time() - t0
            save_params(ppath, centers[K])
            log(f"{ds} FCM K={K} iters={centers[K]['iters']} pc={centers[K].get('pc')} {centers[K]['fit_sec']:.0f}s")
    idx_all = np.arange(len(ytr))
    i_fit, i_es = train_test_split(idx_all, test_size=0.10, stratify=ytr, random_state=SEED)
    k_rows = {}
    for K in K_LIST:
        k_rows[K] = do_training(f"kcomp/K{K}/run1", "kcomp", "FCM", centers[K], dict(DEF),
                                i_fit, Xtr, ytr, i_es, SEED)
    BEST_K = max(K_LIST, key=lambda K: k_rows[K]["macro_f1"])
    json.dump({"best_K": BEST_K, "rows": {str(K): k_rows[K] for K in K_LIST}},
              open(os.path.join(store.dir, "best_K.json"), "w"), indent=1)
    log(f"{ds} BEST_K={BEST_K}")

    # ---- Stage 2: mechanisms at BEST_K
    rng = np.random.default_rng(SEED)
    S = sample[rng.choice(len(sample), min(150_000, len(sample)), replace=False)].astype(np.float32)
    params_all = {}
    for name in METHODS:
        ppath = os.path.join(store.dir, f"mech_{name}_K{BEST_K}_params.npz")
        if os.path.exists(ppath):
            params_all[name] = load_params(ppath)
        else:
            t0 = time.time()
            if name == "FCM": p = fit_fcm(S, BEST_K)
            elif name == "KFCM": p = fit_kfcm(S, BEST_K)
            elif name == "PFCM": p = fit_pfcm(S, BEST_K)
            elif name == "GK-FCM": p = fit_gk(S, BEST_K)
            else: p = fit_flicm(Xtr, BEST_K)
            p["fit_sec"] = time.time() - t0
            params_all[name] = p; save_params(ppath, p)
            log(f"{ds} fit {name} K={BEST_K} iters={p.get('iters')} {p['fit_sec']:.0f}s")
    mech_rows = {}
    for name in METHODS:
        fm = tm = None
        if name == "GK-FCM" and ds == "scidb" and not store.has(f"mech/{name}/run1"):
            fm = membership_memmap(ds, "train", Xtr, name, params_all[name])
            tm = membership_memmap(ds, "test", Xte, name, params_all[name])
        mech_rows[name] = do_training(f"mech/{name}/run1", "mech", name, params_all[name], dict(DEF),
                                      i_fit, Xtr, ytr, i_es, SEED, fit_mem=fm, mon_mem=fm, test_mem=tm)
    # validity indices
    vpath = os.path.join(store.dir, "validity.json")
    if os.path.exists(vpath):
        validity = json.load(open(vpath))
    else:
        validity = {}
        for name in METHODS:
            t0 = time.time()
            validity[name] = validity_indices(Xtr, name, params_all[name], n_imgs=50)
            validity[name]["fit_sec"] = float(params_all[name].get("fit_sec", np.nan))
            log(f"{ds} validity {name} {validity[name]} {time.time()-t0:.0f}s")
        json.dump(validity, open(vpath, "w"), indent=1)
    BEST_METHOD = max(METHODS, key=lambda n: mech_rows[n]["macro_f1"])
    json.dump({"best_method": BEST_METHOD, "K": BEST_K,
               "rows": mech_rows, "validity": validity},
              open(os.path.join(store.dir, "best_mechanism.json"), "w"), indent=1)
    log(f"{ds} BEST_METHOD={BEST_METHOD} K={BEST_K}")

    # ---- Stage 3: HP search (4 trials)
    SPACE = {"lr": [3e-4, 5e-4, 1e-3, 2e-3], "dropout": [0.2, 0.3, 0.4, 0.5, 0.6],
             "patch": [64, 96], "weight_decay": [1e-5, 1e-4, 1e-3],
             "base_filters": [8, 16], "crops_per_img": [2, 3], "batch": [16, 32, 64]}
    trials = list(ParameterSampler(SPACE, n_iter=4, random_state=SEED))
    i_fit80, i_hold = train_test_split(idx_all, test_size=0.20, stratify=ytr, random_state=SEED)
    train_mem = None
    if ds == "scidb" and any(not store.has(f"hp/trial{t}/run1") for t in range(1, 5)):
        train_mem = membership_memmap(ds, "train", Xtr, BEST_METHOD, params_all[BEST_METHOD])
    hp_rows = []
    for t, hp0 in enumerate(trials, 1):
        hp = dict(DEF); hp.update({k: (float(v) if isinstance(v, float) else int(v)) for k, v in hp0.items()})
        hp["max_epochs"] = 2 if smoke else 20
        key = f"hp/trial{t}/run1"
        if store.has(key):
            row = store.rows[key]
        else:
            # monitor = holdout; evaluate holdout error/loss after training
            wname = key.replace("/", "_") + ".pt"
            log(f"{ds} START {key} hp={hp}")
            model, hist = train_cnn(Xtr, ytr, i_fit80, Xtr, ytr, i_hold, BEST_METHOD,
                                    params_all[BEST_METHOD], n_classes, hp, SEED,
                                    os.path.join(store.dir, wname), fit_mem=train_mem, mon_mem=train_mem)
            probs = predict_probs(model, Xtr, i_hold, BEST_METHOD, params_all[BEST_METHOD], mem=train_mem)
            m = metrics(ytr[i_hold], probs.argmax(1))
            row = {"stage": "hp", "method": BEST_METHOD, "K": BEST_K, "seed": SEED, "weights": wname,
                   "hp": hp, "holdout_error": 1 - m["accuracy"], "holdout_loss": hist["best_val_loss"],
                   **{k: hist[k] for k in ("best_epoch", "best_val_loss", "epochs_run", "minutes")}, **m}
            store.put(key, row)
            log(f"{ds} DONE {key} holdout_error={row['holdout_error']:.4f} {row['minutes']:.1f}min")
            del model; gc.collect()
        hp_rows.append(row)
    best_trial = min(hp_rows, key=lambda r: (r["holdout_error"], r["holdout_loss"]))
    BEST_HP = dict(best_trial["hp"]); BEST_HP["max_epochs"] = 2 if smoke else (30 if ds == "thin" else 40)
    json.dump({"best_hp": BEST_HP, "trials": hp_rows}, open(os.path.join(store.dir, "best_hyperparameters.json"), "w"), indent=1)
    log(f"{ds} BEST_HP={BEST_HP}")

    # ---- Stage 4: final 3 runs
    if ds == "thin":
        if len(yva) > 300:
            _, mon_idx = train_test_split(np.arange(len(yva)), test_size=300, stratify=yva, random_state=SEED)
            mon_idx = np.sort(mon_idx)
        else:
            mon_idx = np.arange(len(yva))
        mon_X, mon_y = Xva, yva
    else:
        _, mon_idx = train_test_split(idx_all, test_size=0.15, stratify=ytr, random_state=SEED)
        mon_X, mon_y = Xtr, ytr
    if ds == "scidb" and train_mem is None and any(not store.has(f"final/run{r}") for r in range(1, 4)):
        train_mem = membership_memmap(ds, "train", Xtr, BEST_METHOD, params_all[BEST_METHOD])
    mon_mem = test_mem = None
    if ds == "scidb" and any(not store.has(f"final/run{r}") for r in range(1, 4)):
        mon_mem = membership_memmap(ds, "validation", Xva, BEST_METHOD, params_all[BEST_METHOD]) if ds == "thin" else train_mem
        test_mem = membership_memmap(ds, "test", Xte, BEST_METHOD, params_all[BEST_METHOD])
    final_rows = []
    for run in range(1, 4):
        row = do_training(f"final/run{run}", "final", BEST_METHOD, params_all[BEST_METHOD],
                          dict(BEST_HP), idx_all, mon_X, mon_y, mon_idx, SEED + 100 + run,
                          fit_mem=train_mem, mon_mem=mon_mem, test_mem=test_mem)
        final_rows.append(row)
    # ensemble + summary
    probs = np.stack([np.load(os.path.join(store.dir, f"final_run{r}_test_probs.npy")) for r in range(1, 4)])
    ens_pred = probs.mean(0).argmax(1)
    from scipy import stats
    chance = 1.0 / n_classes
    summ = {}
    for mk in ["accuracy", "balanced_acc", "macro_precision", "macro_recall", "macro_f1"]:
        vals = np.array([r[mk] for r in final_rows])
        summ[mk] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(vals.min()), "max": float(vals.max()), "values": vals.tolist()}
    accs = np.array([r["accuracy"] for r in final_rows])
    t_stat, p_val = stats.ttest_1samp(accs, chance, alternative="greater") if accs.std() > 0 else (float("inf"), 0.0)
    from sklearn.metrics import classification_report, confusion_matrix
    report = classification_report(yte, ens_pred, target_names=classes, zero_division=0, output_dict=True)
    cm = confusion_matrix(yte, ens_pred, labels=np.arange(n_classes))
    final_summary = {"dataset": ds, "best_K": BEST_K, "best_method": BEST_METHOD, "best_hp": BEST_HP,
                     "classes": classes, "n_train": int(len(ytr)), "n_test": int(len(yte)),
                     "n_validation_monitor": int(len(mon_idx)),
                     "runs": final_rows, "summary": summ,
                     "ensemble_metrics": metrics(yte, ens_pred),
                     "ensemble_per_class": report, "confusion_matrix": cm.tolist(),
                     "chance": chance, "t_stat_vs_chance": float(t_stat), "p_vs_chance": float(p_val)}
    json.dump(final_summary, open(os.path.join(store.dir, "final_summary.json"), "w"), indent=1)
    log(f"{ds} FINAL acc={summ['accuracy']['mean']:.4f}±{summ['accuracy']['std']:.4f} "
        f"F1={summ['macro_f1']['mean']:.4f}±{summ['macro_f1']['std']:.4f} ens_acc={final_summary['ensemble_metrics']['accuracy']:.4f}")
    return final_summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["scidb", "thin", "both"], default="both")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    for ds in (["scidb", "thin"] if args.dataset == "both" else [args.dataset]):
        run_dataset(ds, smoke=args.smoke)
    log(f"ALL DONE in {(time.time()-t0)/60:.1f} min")
