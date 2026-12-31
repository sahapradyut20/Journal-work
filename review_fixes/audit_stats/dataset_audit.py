#!/usr/bin/env python3
"""Dataset audit: support, exact hashes, perceptual/downsample near-duplicates,
filename specimen-group overlap across splits. CPU-light; no training.
Inputs are the LAB caches + meta JSON actually used by pipeline.py, plus the
original files they point to."""
import hashlib, json, os, re, collections, itertools
import numpy as np
from PIL import Image

BASE = os.path.expanduser("~/workspace/colab/hf_journal")
OUT = os.path.dirname(os.path.abspath(__file__))
SPLITS = {"thin": ["train", "validation", "test"], "scidb": ["train", "test"]}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def phash64(lab_img):
    """DCT pHash (64-bit) on L channel of the 224x224 LAB model input."""
    g = np.asarray(Image.fromarray(lab_img[:, :, 0]).resize((32, 32), Image.BILINEAR), dtype=np.float64)
    # DCT-II via matrix
    n = 32
    k = np.arange(n)[:, None]; x = np.arange(n)[None, :]
    M = np.cos((2 * x + 1) * k * np.pi / (2 * n))
    d = M @ g @ M.T
    low = d[:8, :8]
    bits = (low > np.median(low[1:, :].ravel().tolist() + [low[0, 0]])).ravel() if False else (low > np.median(low)).ravel()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v

def specimen_group(label, fn):
    """Filename-derived source/specimen group (heuristic, documented in report).
    thin siltstones: '<id>_10X PP <view>_<crop>' -> '<id>_10X PP <view>' (5 crops)
      and coarser '<id>' specimen.
    thin (+)/(-)/withscale: '<num>(+)/(-)[withscale]' -> '<num>'.
    debris_rock: '12DX01m1+' -> '12DX01m1'.
    carbonate/coal/sandstone: sequential png numbers -> no group (None).
    scidb: '<num>()[withscale]' -> '<num>'."""
    stem = re.sub(r"^aug_rot090_", "", os.path.splitext(fn)[0])
    m = re.match(r"^(\d+_10X PP \S+)_(bc|bl|tc|tl|tr)$", stem)
    if m:
        return m.group(1), stem.split("_")[0]
    m = re.match(r"^(\d+)\([+-]\)(withscale)?$", stem)
    if m:
        return m.group(1), m.group(1)
    m = re.match(r"^(\d+)\(\)(withscale)?$", stem)
    if m:
        return m.group(1), m.group(1)
    m = re.match(r"^(.+m\d+)[+-]$", stem)
    if m:
        return m.group(1), m.group(1)
    return None, None

def main():
    result = {}
    pair_rows = []
    for ds, splits in SPLITS.items():
        items = []  # dict per image
        for split in splits:
            meta = json.load(open(os.path.join(BASE, "data/lab", f"{ds}_{split}_meta.json")))
            X = np.load(os.path.join(BASE, "data/lab", f"{ds}_{split}.npy"), mmap_mode="r")
            for i, (p, lab) in enumerate(zip(meta["paths"], meta["labels"])):
                lab_img = np.asarray(X[i])
                with Image.open(p) as im:
                    wh, mode, fmt = im.size, im.mode, im.format
                fn = os.path.basename(p)
                grp, coarse = specimen_group(lab, fn)
                # 8x8x3 downsampled LAB feature (model-input space)
                small = np.asarray(Image.fromarray(lab_img).resize((8, 8), Image.BILINEAR), dtype=np.float32).ravel()
                items.append(dict(dataset=ds, split=split, idx=i, label=lab, path=p, file=fn,
                                  group=grp, coarse_group=coarse,
                                  sha256=sha256_file(p), size=os.path.getsize(p),
                                  width=wh[0], height=wh[1], mode=mode, format=fmt,
                                  lab_sha256=hashlib.sha256(lab_img.tobytes()).hexdigest(),
                                  phash=phash64(lab_img), feat=small))
            print(ds, split, len(meta["paths"]), flush=True)
        # ---- support / formats / sizes
        support = {s: dict(collections.Counter(it["label"] for it in items if it["split"] == s)) for s in splits}
        dims = collections.Counter((it["width"], it["height"]) for it in items)
        info = dict(
            n_total=len(items), support=support,
            formats=dict(collections.Counter(it["format"] for it in items)),
            modes=dict(collections.Counter(it["mode"] for it in items)),
            n_distinct_dims=len(dims), top_dims=[[list(k), v] for k, v in dims.most_common(8)],
            size_bytes=dict(min=min(it["size"] for it in items), max=max(it["size"] for it in items),
                            median=float(np.median([it["size"] for it in items]))),
            dims_by_split={s: len({(it["width"], it["height"]) for it in items if it["split"] == s}) for s in splits},
        )
        # ---- exact duplicates (file bytes and 224 LAB model input), within/across splits
        for key in ["sha256", "lab_sha256"]:
            groups = collections.defaultdict(list)
            for it in items:
                groups[it[key]].append(it)
            dup = [g for g in groups.values() if len(g) > 1]
            cross = [g for g in dup if len({x["split"] for x in g}) > 1]
            cross_label = [g for g in dup if len({x["label"] for x in g}) > 1]
            info[key] = dict(n_dup_groups=len(dup), n_images_in_dup_groups=sum(len(g) for g in dup),
                             n_cross_split_groups=len(cross), n_cross_label_groups=len(cross_label),
                             examples=[[(x["split"], x["label"], x["file"]) for x in g] for g in dup[:20]],
                             cross_split_examples=[[(x["split"], x["label"], x["file"]) for x in g] for g in cross[:20]])
        # ---- filename group overlap across splits
        for gkey in ["group", "coarse_group"]:
            gmap = collections.defaultdict(list)
            for it in items:
                if it[gkey] is not None:
                    gmap[(it["label"], it[gkey])].append(it)
            multi = {k: v for k, v in gmap.items() if len(v) > 1}
            cross = {k: v for k, v in multi.items() if len({x["split"] for x in v}) > 1}
            # test images whose group also appears in train
            train_groups = {(it["label"], it[gkey]) for it in items if it["split"] == "train" and it[gkey]}
            val_groups = {(it["label"], it[gkey]) for it in items if it["split"] == "validation" and it[gkey]}
            test_items = [it for it in items if it["split"] == "test"]
            info[gkey] = dict(
                n_grouped_images=sum(1 for it in items if it[gkey]),
                n_groups=len(gmap), n_multi_image_groups=len(multi),
                n_cross_split_groups=len(cross),
                cross_split_examples=[[(x["split"], x["label"], x["file"]) for x in v] for v in list(cross.values())[:15]],
                test_images_with_group_in_train=sum(1 for it in test_items if (it["label"], it[gkey]) in train_groups),
                test_images_with_group_in_validation=sum(1 for it in test_items if (it["label"], it[gkey]) in val_groups),
                test_images_grouped=sum(1 for it in test_items if it[gkey]),
                by_class_test_in_train=dict(collections.Counter(
                    it["label"] for it in test_items if (it["label"], it[gkey]) in train_groups)),
            )
        # ---- near duplicates across splits: pHash Hamming + downsampled LAB distance
        feats = np.stack([it["feat"] for it in items]) / 255.0
        ph = np.array([it["phash"] for it in items], dtype=np.uint64)
        info["near_dup"] = {}
        for s1, s2 in itertools.combinations(splits, 2):
            i1 = np.array([i for i, it in enumerate(items) if it["split"] == s1])
            i2 = np.array([i for i, it in enumerate(items) if it["split"] == s2])
            # Hamming via byte popcount table
            pop = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
            ham_min = np.full(len(i2), 99); ham_arg = np.zeros(len(i2), dtype=int)
            dist_min = np.full(len(i2), 9e9); dist_arg = np.zeros(len(i2), dtype=int)
            counts_ham = {t: 0 for t in [0, 2, 4, 6, 8, 10]}
            counts_dist = {t: 0 for t in [0.01, 0.02, 0.03, 0.05]}
            for a0 in range(0, len(i1), 256):
                a = i1[a0:a0 + 256]
                xor = (ph[a][:, None] ^ ph[i2][None, :]).view(np.uint8).reshape(len(a), len(i2), 8)
                ham = pop[xor].sum(-1)
                for t in counts_ham:
                    counts_ham[t] += int((ham <= t).sum())
                j = ham.argmin(0); better = ham[j, np.arange(len(i2))] < ham_min
                ham_min[better] = ham[j, np.arange(len(i2))][better]; ham_arg[better] = a[j[better]]
                # mean abs diff of 8x8 LAB (0..1 scale), chunked over i2
                for b0 in range(0, len(i2), 256):
                    b = i2[b0:b0 + 256]
                    d = np.abs(feats[a][:, None, :] - feats[b][None, :, :]).mean(-1)
                    for t in counts_dist:
                        counts_dist[t] += int((d <= t).sum())
                    j = d.argmin(0); vals = d[j, np.arange(len(b))]
                    better = vals < dist_min[b0:b0 + len(b)]
                    idxb = np.arange(b0, b0 + len(b))[better]
                    dist_min[idxb] = vals[better]; dist_arg[idxb] = a[j[better]]
            def desc(i):
                it = items[i]; return f"{it['split']}/{it['label']}/{it['file']}"
            nearest = sorted(range(len(i2)), key=lambda j: dist_min[j])[:25]
            for j in nearest:
                pair_rows.append(dict(dataset=ds, pair=f"{s1}-{s2}", a=desc(dist_arg[j]), b=desc(i2[j]),
                                      lab8_mad=float(dist_min[j]),
                                      same_label=items[dist_arg[j]]["label"] == items[i2[j]]["label"]))
            info["near_dup"][f"{s1}-{s2}"] = dict(
                n_pairs=int(len(i1) * len(i2)),
                phash_hamming_le={str(t): counts_ham[t] for t in counts_ham},
                lab8_mad_le={str(t): counts_dist[t] for t in counts_dist},
                # distribution of each s2 image's nearest neighbour in s1
                nearest_lab8_mad_quantiles={q: float(np.quantile(dist_min, float(q)))
                                            for q in ["0", "0.01", "0.05", "0.25", "0.5"]},
                nearest_phash_hamming_quantiles={q: float(np.quantile(ham_min, float(q)))
                                                 for q in ["0", "0.01", "0.05", "0.25", "0.5"]},
                n_s2_nearest_same_label_lab8=int(sum(items[dist_arg[j]]["label"] == items[i2[j]]["label"]
                                                     for j in range(len(i2)))),
                closest_pairs=[[desc(dist_arg[j]), desc(i2[j]), float(dist_min[j])] for j in nearest[:10]],
            )
            print(ds, s1, s2, info["near_dup"][f"{s1}-{s2}"]["phash_hamming_le"],
                  info["near_dup"][f"{s1}-{s2}"]["lab8_mad_le"], flush=True)
        # within-split exact-ish near dup summary (pHash<=4 pairs)
        result[ds] = info
        # save per-image inventory (no feat)
        with open(os.path.join(OUT, f"inventory_{ds}.json"), "w") as f:
            json.dump([{k: (int(v) if k == "phash" else v) for k, v in it.items() if k != "feat"}
                       for it in items], f, indent=1)
    with open(os.path.join(OUT, "dataset_audit.json"), "w") as f:
        json.dump(result, f, indent=1)
    import csv
    with open(os.path.join(OUT, "nearest_cross_split_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys())); w.writeheader(); w.writerows(pair_rows)
    print("done")

if __name__ == "__main__":
    main()
