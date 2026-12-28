"""The edge-blind control of threshold_control.py on whole volumes.

Same 13 rules, with the 3D probe's regions, FLAIR painting and box
(foundation_probe_3d.py): raw FLAIR, painted unclipped, which is what every 3D
model in the probe receives.

Every readout is clipped to the tumour box, so each volume is cropped to that
box plus the reach of both Gaussians; the result equals the full-volume one
(test_threshold_control.py). Otsu uses 256 equal bins over the box's range.
"""
import argparse
import csv
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

import foundation_probe_3d as fp3
from foundation_probe import dice
from threshold_control import FIELDS, FRACS, otsu_threshold


def otsu_cut(values):
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return hi
    width = (hi - lo) / 256
    bins = np.minimum(((values - lo) / width).astype(int), 255)
    return lo + (otsu_threshold(bins) + 1) * width


def predict(img, inside, cuts):
    """{rule: mask}; `inside` is a tuple of slices, masks cover the box only."""
    box, smooth = img[inside], ndimage.gaussian_filter(img, 2.0)[inside]
    out = {}
    for f, t in cuts.items():
        out[f"pixel_{f}"] = box > t
        out[f"smooth_{f}"] = smooth > t
    out["otsu"] = box >= otsu_cut(box.ravel())
    return out


def run_case(job, crop=True):
    dataset, row = job
    case = fp3.load_case(row, raw=True)
    vol, gt = case["vol"], case["gt"]
    if gt.sum() == 0:
        return []
    sd, k = fp3.brain_sd(vol), fp3.margin_k(gt)
    # The box holds whole voxels between its bounds, as box_mask does.
    box = [(int(np.ceil(lo)), int(np.floor(hi)) + 1) for lo, hi in fp3.box_of(gt)]
    pad = 2 * k + 12 if crop else max(gt.shape)  # feather reach (4 * k/2) + smoothing reach (8) + slack
    lim = [(max(0, lo - pad), min(n, hi + pad)) for (lo, hi), n in zip(box, gt.shape)]
    cut = tuple(slice(*x) for x in lim)
    inside = tuple(slice(lo - a, hi - a) for (lo, hi), (a, _) in zip(box, lim))
    vol, gt = vol[cut].astype(np.float32), gt[cut]
    regs, k = fp3.regions(gt)
    mb, mt = float(vol[regs["shell"] & ~gt].mean()), float(vol[gt].mean())
    cuts = {f: mb + f * (mt - mb) for f in FRACS}
    clean, gt_in = predict(vol, inside, cuts), gt[inside]
    clean_dice = {r: round(dice(p, gt_in), 5) for r, p in clean.items()}
    rows = []
    for name, reg in regs.items():
        if reg.sum() == 0:
            continue
        target = reg[inside]
        for s in fp3.STEPS[1:]:
            sharp = predict(fp3.paint(vol, reg, s, sd, "sharp", k), inside, cuts)
            feather = predict(fp3.paint(vol, reg, s, sd, "feather", k), inside, cuts)
            for rule in clean:
                d = dice(sharp[rule], target)
                rows.append(dict(
                    dataset=dataset, slice_id=row["pid"], pid=row["pid"], rule=rule, region=name,
                    step=s, clean_dice=clean_dice[rule],
                    effect=round(d - dice(feather[rule], target), 5),
                    pull=round(d - dice(clean[rule], target), 5)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default="data/brats3d/manifest.csv")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = fp3.read_manifest(a.manifest)[: a.limit]
    with open(a.out, "w", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for out in pool.imap(run_case, [("brats3d", r) for r in rows]):
            w.writerows(out)
    print("wrote", a.out, len(rows), "volumes")


if __name__ == "__main__":
    main()
