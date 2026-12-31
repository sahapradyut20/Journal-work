#!/usr/bin/env python3
"""Supplementary audit: source fingerprints (dims/format/filename pattern) by
class x split, image brightness stats, near-duplicate pair breakdown by class."""
import json, os, collections, itertools, re
import numpy as np

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
OUT = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"thin": ["train", "validation", "test"], "scidb": ["train", "test"]}

def pattern(fn):
    if re.match(r"^\d+_10X PP", fn): return "siltstone_crop"
    if "(+)withscale" in fn or "(-)withscale" in fn or "()withscale" in fn: return "withscale"
    if "(+)" in fn: return "plus_pol"
    if "(-)" in fn: return "minus_pol"
    if re.match(r"^\d+\.png$", fn): return "sequential_png"
    if re.match(r"^\d+\(\)\.jpg$", fn): return "scidb_numbered"
    if re.search(r"m\d+[+-]\.jpg$", fn): return "debris_pm"
    return "other"

out = {}
for ds, splits in SPLITS.items():
    inv = json.load(open(os.path.join(OUT, f"inventory_{ds}.json")))
    info = {}
    # dims x label, pattern x split/label
    info["dims_by_label"] = {lab: dict(collections.Counter(f"{it['width']}x{it['height']}"
                             for it in inv if it["label"] == lab))
                             for lab in sorted({it["label"] for it in inv})}
    info["pattern_by_split"] = {s: dict(collections.Counter(pattern(it["file"])
                                for it in inv if it["split"] == s)) for s in splits}
    info["pattern_by_label_split"] = {
        lab: {s: dict(collections.Counter(pattern(it["file"]) for it in inv
                                          if it["label"] == lab and it["split"] == s)) for s in splits}
        for lab in sorted({it["label"] for it in inv})}
    # brightness / near-black from LAB cache, per class (all splits pooled + test)
    stats = {}
    for split in splits:
        meta = json.load(open(os.path.join(BASE, "data/lab", f"{ds}_{split}_meta.json")))
        X = np.load(os.path.join(BASE, "data/lab", f"{ds}_{split}.npy"), mmap_mode="r")
        for lab in meta["classes"]:
            ids = [i for i, l in enumerate(meta["labels"]) if l == lab]
            Ls, dark, uniq = [], [], []
            for i in ids[::max(1, len(ids) // 30)][:30]:
                a = np.asarray(X[i])
                Ls.append(float(a[:, :, 0].mean())); dark.append(float((a[:, :, 0] < 25).mean()))
                uniq.append(len(np.unique(a.reshape(-1, 3), axis=0)))
            stats.setdefault(lab, {})[split] = dict(n=len(ids), mean_L=float(np.mean(Ls)),
                frac_L_lt25=float(np.mean(dark)), median_unique_colours=float(np.median(uniq)),
                sampled=len(Ls))
    info["brightness"] = stats
    # pHash near-dup pairs across splits by class pair
    ph = np.array([it["phash"] for it in inv], dtype=np.uint64)
    pop = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
    info["phash_pairs"] = {}
    for s1, s2 in itertools.combinations(splits, 2):
        i1 = [i for i, it in enumerate(inv) if it["split"] == s1]
        i2 = [i for i, it in enumerate(inv) if it["split"] == s2]
        for thr in [0, 4]:
            cnt = collections.Counter(); examples = []
            for a0 in range(0, len(i1), 256):
                a = i1[a0:a0 + 256]
                xor = (ph[a][:, None] ^ ph[i2][None, :]).view(np.uint8).reshape(len(a), len(i2), 8)
                ham = pop[xor].sum(-1)
                ii, jj = np.where(ham <= thr)
                for x, y in zip(ii, jj):
                    cnt[(inv[a[x]]["label"], inv[i2[y]]["label"])] += 1
                    if len(examples) < 15:
                        examples.append([f"{s1}/{inv[a[x]]['label']}/{inv[a[x]]['file']}",
                                         f"{s2}/{inv[i2[y]]['label']}/{inv[i2[y]]['file']}",
                                         int(ham[x, y])])
            info["phash_pairs"][f"{s1}-{s2}_ham_le{thr}"] = dict(
                n=int(sum(cnt.values())),
                by_class_pair={f"{a}|{b}": v for (a, b), v in cnt.most_common()},
                examples=examples)
    out[ds] = info
    print(ds, info["pattern_by_split"])
    for k, v in info["phash_pairs"].items():
        print(k, v["n"], list(v["by_class_pair"].items())[:6])
json.dump(out, open(os.path.join(OUT, "dataset_audit_extra.json"), "w"), indent=1)
print("done")
