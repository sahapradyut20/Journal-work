#!/usr/bin/env python3
"""Build LAB 224x224 npy caches + meta json for both datasets."""
import csv, json, os, sys
import numpy as np
import cv2
from PIL import Image

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(DATA, "lab")
os.makedirs(OUT, exist_ok=True)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

def preprocess_to_lab(path):
    img = np.array(Image.open(path).convert("RGB"))
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

def build(ds, split, items, classes):
    """items: list of (path,label)"""
    npy = os.path.join(OUT, f"{ds}_{split}.npy")
    meta_p = os.path.join(OUT, f"{ds}_{split}_meta.json")
    if os.path.exists(npy) and os.path.exists(meta_p):
        m = json.load(open(meta_p))
        if m["n"] == len(items):
            print(ds, split, "cached", len(items)); return
    X = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(items), 224, 224, 3))
    failed = []
    for i, (p, lab) in enumerate(items):
        try:
            X[i] = preprocess_to_lab(p)
        except Exception as e:
            failed.append((p, str(e))); X[i] = 0
        if (i + 1) % 500 == 0: print(ds, split, i + 1, "/", len(items), flush=True)
    X.flush(); del X
    meta = {"dataset": ds, "split": split, "n": len(items), "classes": classes,
            "paths": [p for p, _ in items], "labels": [l for _, l in items],
            "y": [classes.index(l) for _, l in items], "failed": failed}
    json.dump(meta, open(meta_p, "w"), indent=1)
    from collections import Counter
    print(ds, split, len(items), Counter(meta["labels"]), "failed", len(failed))

def scan_thin(root):
    splits = {}
    classes = None
    for split in ["train", "validation", "test"]:
        items = []
        sdir = os.path.join(root, split)
        for cls in sorted(os.listdir(sdir)):
            cdir = os.path.join(sdir, cls)
            if not os.path.isdir(cdir): continue
            for fn in sorted(os.listdir(cdir)):
                if fn.lower().endswith(IMG_EXTS):
                    items.append((os.path.join(cdir, fn), cls))
        splits[split] = items
        cls_set = sorted({l for _, l in items})
        if classes is None: classes = cls_set
        print("thin", split, len(items), len(cls_set), "classes")
    return splits, classes

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("scidb", "both"):
        splits = {}
        for split, csvname in [("train", "train_80.csv"), ("test", "test_20_HOLDOUT.csv")]:
            items = []
            with open(os.path.join(DATA, "scidb_splits", csvname)) as f:
                for row in csv.DictReader(f):
                    # Colab path .../scidb_data/<label>/<file>
                    parts = row["path"].split("/scidb_data/")[-1].split("/")
                    local = os.path.join(DATA, "scidb_data", *parts)
                    items.append((local, row["label"]))
            missing = [p for p, _ in items if not os.path.exists(p)]
            print("scidb", split, len(items), "missing", len(missing), missing[:5])
            if missing: raise SystemExit(f"scidb {split}: {len(missing)} files missing")
            splits[split] = items
        classes = sorted({l for _, l in splits["train"]})
        for split, items in splits.items():
            build("scidb", split, items, classes)
    if which in ("thin", "both"):
        root = None
        for cand in [os.path.join(DATA, "thin_hf"), os.path.join(DATA, "Thin_Section_Dataset")]:
            if os.path.isdir(os.path.join(cand, "train")):
                root = cand; break
        if not root: raise SystemExit("thin dataset folder not found")
        print("thin root", root)
        splits, classes = scan_thin(root)
        for split, items in splits.items():
            build("thin", split, items, classes)

if __name__ == "__main__":
    main()
