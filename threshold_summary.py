"""Sharp-minus-feathered decoy effects: released models against edge-blind rules.

Paired on the same slices, box-clipped Dice, 95 % intervals from resampling
patients. `best rule` is the edge-blind rule with the largest mean effect for
that dataset and step, so model - best rule is the strictest comparison.

  python threshold_summary.py runs/probe/threshold_control_lgg.csv [--region core]
"""
import argparse
import csv
import glob
from collections import defaultdict

import numpy as np


def boot(vals, pids, n=2000, seed=0):
    u, idx = np.unique(pids, return_inverse=True)
    s, c = np.bincount(idx, vals), np.bincount(idx)
    pick = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    lo, hi = np.percentile(s[pick].sum(1) / c[pick].sum(1), [2.5, 97.5])
    return s.sum() / c.sum(), lo, hi


def model_effects(path, region):
    d = defaultdict(dict)
    for r in csv.DictReader(open(path, newline="")):
        if r["region"] == region and r["edge"] in ("sharp", "feather"):
            d[r["model"], float(r["step"]), r["slice_id"]][r["edge"]] = float(r["dice_region_box"])
    out = defaultdict(dict)
    for (m, s, sid), v in d.items():
        out[m, s][sid] = v["sharp"] - v["feather"]
    return out


def main(rule_csvs, region="shell"):
    for path in rule_csvs:
        rules, pid, clean = defaultdict(dict), {}, defaultdict(dict)
        for r in csv.DictReader(open(path, newline="")):
            pid[r["slice_id"]] = r["pid"]
            clean[r["rule"]][r["slice_id"]] = float(r["clean_dice"])
            if r["region"] == region:
                rules[r["rule"], float(r["step"])][r["slice_id"]] = float(r["effect"])
            ds = r["dataset"]
        print(f"\n== {ds}, {region}, {len(pid)} slices, {len(set(pid.values()))} patients")
        names = sorted({k[0] for k in rules})
        for n in names:
            print(f"  {n:12} clean {np.mean(list(clean[n].values())):.3f}  " + "  ".join(
                "s={:.1f} {:+.3f} [{:+.3f},{:+.3f}]".format(s, *boot(
                    np.array(list(rules[n, s].values())), [pid[i] for i in rules[n, s]]))
                for s in (.5, 1., 1.5)))
        best = {s: max(names, key=lambda n: np.mean(list(rules[n, s].values()))) for s in (.5, 1., 1.5)}
        print("  best rule:", best)
        for f in sorted(glob.glob(f"runs/probe/{ds}_*.csv")):
            if "medgemma" in f:
                continue
            for (m, s), e in sorted(model_effects(f, region).items()):
                ref = rules[best[s], s]
                ids = [i for i in e if i in ref]
                p = [pid[i] for i in ids]
                a = np.array([e[i] for i in ids])
                b = np.array([ref[i] for i in ids])
                o = np.array([rules["otsu", s][i] for i in ids])
                print("  {:20} s={:.1f} n={:4d} {:+.3f} | - best {:+.3f} [{:+.3f},{:+.3f}] | - otsu {:+.3f} [{:+.3f},{:+.3f}]".format(
                    m, s, len(ids), a.mean(), *boot(a - b, p), *boot(a - o, p)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rule_csvs", nargs="+")
    ap.add_argument("--region", choices=("shell", "core", "true"), default="shell")
    a = ap.parse_args()
    main(a.rule_csvs, a.region)
