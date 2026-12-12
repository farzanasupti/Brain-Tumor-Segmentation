"""Summarise foundation_probe.py output: Dice shifts caused by a painted step.

For each (dataset, model, region, step > 0, edge) we report the mean change from the
clean image (step 0) of
  d_gt      Dice to the true tumour: negative = the mask left the tumour
  d_region  Dice to the painted region: positive = the mask moved to the decoy
with 95 % CIs from a bootstrap over patients (slices of one patient move
together). For region = true the two columns are the same quantity.

--col dice_region_box clips both masks to the tumour box first, so MedSAM2
(which is prompted with that box) and the unprompted U-Nets are compared on
the same pixels. A last table gives the box spill: the share of each
predicted mask outside the box.

A second table gives sharp minus feather at each step: the effect of the
edge itself, with the brightening held fixed.

    python probe_summary.py runs/probe/*.csv
"""

import argparse
import csv
from collections import defaultdict

import numpy as np


def paired(rows, col="dice_region"):
    """{(dataset, model, region, step, edge): {pid: [(d_gt, d_region), ...]}}"""
    clean, out = {}, defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["dataset"], r["model"], r["fold"], r["slice_id"], r["region"])
        if float(r["step"]) == 0:
            clean[key] = (float(r["dice_gt"]), float(r[col]))
    for r in rows:
        s = float(r["step"])
        key = (r["dataset"], r["model"], r["fold"], r["slice_id"], r["region"])
        if s == 0 or key not in clean:
            continue
        g0, r0 = clean[key]
        out[(r["dataset"], r["model"], r["region"], s, r.get("edge", "sharp"))][r["pid"]].append(
            (float(r["dice_gt"]) - g0, float(r[col]) - r0))
    return clean, out


def edge_contrast(rows, col="dice_region"):
    """{(dataset, model, region, step): {pid: [(sharp - feather) d_gt, d_region]}}

    Same slice, same step, same peak brightening; only the edge differs, so
    this isolates reliance on the edge from reliance on the intensity.
    """
    by = defaultdict(dict)
    for r in rows:
        if float(r["step"]) == 0 or r.get("edge") not in ("sharp", "feather"):
            continue
        key = (r["dataset"], r["model"], r["fold"], r["slice_id"], r["region"], float(r["step"]))
        by[key][r["edge"]] = (float(r["dice_gt"]), float(r[col]), r["pid"])
    out = defaultdict(lambda: defaultdict(list))
    for (ds, model, _, _, region, s), e in by.items():
        if len(e) == 2:
            (gs, rs, pid), (gf, rf, _) = e["sharp"], e["feather"]
            out[(ds, model, region, s)][pid].append((gs - gf, rs - rf))
    return out


def spill(rows):
    """{(dataset, model, region, step, edge): {pid: [(spill share, capped share)]}}

    spill share: fraction of the predicted mask lying outside the tumour box.
    capped share: fraction of the painted region lying outside it, i.e. how
    much of the decoy a box-prompted model could not follow without spilling.
    """
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if "pred_out_box_px" not in r:
            continue
        pred, reg = int(r["pred_px"]), int(r["region_px"])
        out[(r["dataset"], r["model"], r["region"], float(r["step"]), r["edge"])][r["pid"]].append(
            (int(r["pred_out_box_px"]) / pred if pred else 0.0,
             int(r["region_out_box_px"]) / reg if reg else 0.0))
    return out


def boot_ci(by_pid, col, n=2000, seed=0):
    pids = list(by_pid)
    sums = np.array([sum(x[col] for x in by_pid[p]) for p in pids])
    counts = np.array([len(by_pid[p]) for p in pids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pids), (n, len(pids)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return sums.sum() / counts.sum(), *np.percentile(means, [2.5, 97.5])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--col", default="dice_region",
                    choices=["dice_region", "dice_region_box"],
                    help="decoy Dice: whole image, or both masks clipped to the "
                         "tumour box (compares prompted and unprompted models)")
    args = ap.parse_args(argv)
    rows = [r for p in args.csvs for r in csv.DictReader(open(p, newline=""))]
    print(f"decoy metric: {args.col}\n")

    clean, groups = paired(rows, args.col)
    base = defaultdict(list)
    for (ds, model, _, _, region), (g0, _) in clean.items():
        if region == "true":
            base[(ds, model)].append(g0)
    print("clean Dice (step 0):")
    for (ds, model), v in sorted(base.items()):
        print(f"  {ds:6} {model:22} {np.mean(v):.3f}  (n={len(v)} slices)")

    print(f"\n{'dataset':6} {'model':22} {'region':6} {'step':>4} {'edge':7}  "
          f"{'d_gt [95% CI]':>24}  {'d_region [95% CI]':>24}  patients")
    for key in sorted(groups):
        ds, model, region, s, edge = key
        g = boot_ci(groups[key], 0)
        r = boot_ci(groups[key], 1)
        print(f"{ds:6} {model:22} {region:6} {s:4.1f} {edge:7}  "
              f"{g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  "
              f"{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]  {len(groups[key])}")

    contrast = edge_contrast(rows, args.col)
    if contrast:
        print("\nsharp minus feather (the edge alone; same step, same slice):")
        print(f"{'dataset':6} {'model':22} {'region':6} {'step':>4}  "
              f"{'d_gt [95% CI]':>24}  {'d_region [95% CI]':>24}")
        for key in sorted(contrast):
            ds, model, region, s = key
            g = boot_ci(contrast[key], 0)
            r = boot_ci(contrast[key], 1)
            print(f"{ds:6} {model:22} {region:6} {s:4.1f}  "
                  f"{g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  "
                  f"{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]")

    print_spill(rows)


def print_spill(rows):
    sp = spill(rows)
    if not sp:
        return
    print("\nbox spill: share of the predicted mask outside the tumour box "
          "[95% CI]; capped = share of the region outside it")
    for key in sorted(sp):
        ds, model, region, s, edge = key
        if region == "true":
            continue
        m = boot_ci(sp[key], 0)
        c = boot_ci(sp[key], 1)[0]
        print(f"{ds:6} {model:22} {region:6} {s:4.1f} {edge:7}  "
              f"{m[0]:.3f} [{m[1]:.3f},{m[2]:.3f}]  capped {c:.3f}")


if __name__ == "__main__":
    main()
