"""Edge-blind control for the decoy-step probe, on the real slices.

A positive sharp-minus-feathered effect does not by itself show edge use: a rule
that only thresholds brightness also scores >= 0, because the feathered decoy is
darker just inside its border. This runs such rules through the same decoys,
tumour box and box-clipped Dice as foundation_probe.py.

  pixel_f    brighter than mb + f * (mt - mb), set once on the clean slice from
             the mean of the surrounding ring (mb) and of the tumour (mt)
  smooth_f   the same threshold after a Gaussian of sigma 2 px
  otsu       Otsu's threshold inside the box, recomputed on every painted slice

pixel and smooth read the reference mask, so they are controls, not baselines.
One output row per (slice, rule, region, step): effect = Dice to the decoy under
the sharp step minus under the feathered one; pull = sharp minus clean.
"""
import argparse
import csv
from multiprocessing import Pool

import cv2
import numpy as np

import foundation_probe as fp

FRACS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
FIELDS = ["dataset", "slice_id", "pid", "rule", "region", "step", "clean_dice", "effect", "pull"]


def otsu_threshold(values):
    p = np.bincount(values, minlength=256).astype(float)
    p /= p.sum()
    w, m = np.cumsum(p), np.cumsum(p * np.arange(256))
    return int(np.argmax((m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-9)))


def predict(gray, inside, cuts):
    """{rule: mask} for one 8-bit image, every mask clipped to the box."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0)
    out = {}
    for f, t in cuts.items():
        out[f"pixel_{f}"] = (gray > t) & inside
        out[f"smooth_{f}"] = (smooth > t) & inside
    out["otsu"] = (gray > otsu_threshold(gray[inside])) & inside
    return out


def run_slice(job):
    dataset, row = job
    gray, gt = fp.load(row)
    if gt.sum() == 0:
        return []
    regs, k = fp.regions(gt)
    inside = fp.box_mask(fp.box_of(gt), gt.shape)
    ring = regs["shell"] & ~gt
    mb, mt = float(gray[ring].mean()), float(gray[gt].mean())
    cuts = {f: mb + f * (mt - mb) for f in FRACS}
    clean = predict(gray, inside, cuts)
    rows = []
    for name, reg in regs.items():
        if reg.sum() == 0:
            continue
        target = reg & inside
        for s in fp.STEPS[1:]:
            sharp = predict(fp.paint(gray, reg, s, "sharp", k), inside, cuts)
            feather = predict(fp.paint(gray, reg, s, "feather", k), inside, cuts)
            for rule in clean:
                d = fp.dice(sharp[rule], target)
                rows.append(dict(
                    dataset=dataset, slice_id=row["slice_id"], pid=row["pid"], rule=rule,
                    region=name, step=s, clean_dice=round(fp.dice(clean[rule], gt), 5),
                    effect=round(d - fp.dice(feather[rule], target), 5),
                    pull=round(d - fp.dice(clean[rule], target), 5)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--slices-from", required=True, help="probe CSV whose slices to use")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.slices_from, newline="") as fh:
        ids = {r["slice_id"] for r in csv.DictReader(fh)}
    rows = fp.read_manifest(a.manifest, ids)
    assert len(rows) == len(ids), (len(rows), len(ids))
    with open(a.out, "w", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for out in pool.imap(run_slice, [(a.dataset, r) for r in rows], chunksize=16):
            w.writerows(out)
    print("wrote", a.out, len(rows), "slices")


if __name__ == "__main__":
    main()
