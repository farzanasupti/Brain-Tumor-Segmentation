"""Summarise foundation_probe.py output: Dice shifts caused by a painted step.

For each (dataset, model, region, step > 0) we report the mean change from the
clean image (step 0) of
  d_gt      Dice to the true tumour: negative = the mask left the tumour
  d_region  Dice to the painted region: positive = the mask moved to the decoy
with 95 % CIs from a bootstrap over patients (slices of one patient move
together). For region = true the two columns are the same quantity.

    python probe_summary.py runs/probe/*.csv
"""

import argparse
import csv
from collections import defaultdict

import numpy as np


def paired(rows):
    """{(dataset, model, region, step): {pid: [(d_gt, d_region), ...]}}"""
    clean, out = {}, defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["dataset"], r["model"], r["fold"], r["slice_id"], r["region"])
        if float(r["step"]) == 0:
            clean[key] = (float(r["dice_gt"]), float(r["dice_region"]))
    for r in rows:
        s = float(r["step"])
        key = (r["dataset"], r["model"], r["fold"], r["slice_id"], r["region"])
        if s == 0 or key not in clean:
            continue
        g0, r0 = clean[key]
        out[(r["dataset"], r["model"], r["region"], s)][r["pid"]].append(
            (float(r["dice_gt"]) - g0, float(r["dice_region"]) - r0))
    return clean, out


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
    args = ap.parse_args(argv)
    rows = [r for p in args.csvs for r in csv.DictReader(open(p, newline=""))]

    clean, groups = paired(rows)
    base = defaultdict(list)
    for (ds, model, _, _, region), (g0, _) in clean.items():
        if region == "true":
            base[(ds, model)].append(g0)
    print("clean Dice (step 0):")
    for (ds, model), v in sorted(base.items()):
        print(f"  {ds:6} {model:22} {np.mean(v):.3f}  (n={len(v)} slices)")

    print(f"\n{'dataset':6} {'model':22} {'region':6} {'step':>4}  "
          f"{'d_gt [95% CI]':>24}  {'d_region [95% CI]':>24}  patients")
    for key in sorted(groups):
        ds, model, region, s = key
        g = boot_ci(groups[key], 0)
        r = boot_ci(groups[key], 1)
        print(f"{ds:6} {model:22} {region:6} {s:4.1f}  "
              f"{g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  "
              f"{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]  {len(groups[key])}")


if __name__ == "__main__":
    main()
