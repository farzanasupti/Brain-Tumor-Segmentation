"""The contrasts the paper reports, computed from per-slice test scores.

    python contrasts.py                     # everything below, runs/ as root
    python contrasts.py --runs-dir runs --only registered

analyze.py works from results.csv, so it sees one pooled test Dice per fold.
The paper reports two fold-level outcomes instead, both rebuilt here from each
cell's test_slices.csv:

  * slice-averaged Dice: the mean over a fold's test slices;
  * patient-averaged Dice: the mean per patient first, then over patients, so a
    patient with 38 slices does not outweigh one with 3.

Each contrast is a paired comparison over the five fold-level differences, with
a t-based 95% CI, a one-sample t-test, and TOST against the registered margin.

Two families, kept apart on purpose:

  * registered (H1-H4, PREREGISTRATION.md): Holm-corrected across the four;
  * exploratory (weight decay 1e-4, bounded region arm): registered as
    exploratory before they ran, reported without correction and never pooled
    into the registered family.

Note that H4 is region - global, as registered, not global - standard.

``--brisc`` instead reports the same contrasts on BRISC 2025 (PREREGISTRATION.md,
2026-11-28): the Cheng-trained cells scored by external_eval.py into
runs/brisc-external/. Exploratory and uncorrected. BRISC has no patient IDs, so
only slice-averaged Dice is reported, at the registered de-duplication threshold
(nearest-Cheng correlation < 0.90) and at the 0.80 sensitivity threshold.

``--lgg`` reports them on TCGA-LGG (PREREGISTRATION.md, 2026-11-28): H1-H4 and the
bounded region arm, trained and tested on runs/lgg/, slice- and patient-averaged,
exploratory and uncorrected. It also compares the split protocols for prediction
(2): unet/standard on the patient-level folds (runs/lgg/) against the slice-level
folds (runs/lgg-slice-level/). That comparison is not paired, because the two
splits have different test sets, so it gives each split's mean and between-fold SD.
"""

import argparse
import csv
import os

import numpy as np

from analyze import (HAVE_SCIPY, REGISTERED_MARGIN, holm, patient_averaged,
                     per_slice_rows, tost)

if HAVE_SCIPY:
    from scipy import stats

FOLDS = (0, 1, 2, 3, 4)

#: name -> ((run, cell) of the treatment, (run, cell) of the comparator)
REGISTERED = {
    "H1 predicted-type FiLM - unconditioned": (
        ("main", "cond_unet__predicted__standard"), ("main", "unet__n-a__standard")),
    "H2 oracle-type FiLM - predicted-type FiLM": (
        ("main", "cond_unet__oracle__standard"), ("main", "cond_unet__predicted__standard")),
    "H3 region Bezier - standard": (
        ("main", "unet__n-a__region"), ("main", "unet__n-a__standard")),
    "H4 region Bezier - global Bezier": (
        ("main", "unet__n-a__region"), ("main", "unet__n-a__global")),
}

EXPLORATORY = {
    "weight decay 1e-4 - 1e-2 (standard U-Net)": (
        ("wd1e-4", "unet__n-a__standard"), ("main", "unet__n-a__standard")),
    "bounded region Bezier - standard": (
        ("region-bounded", "unet__n-a__region-bounded"), ("main", "unet__n-a__standard")),
}


#: BRISC 2025 external test: every cell lives in runs/brisc-external/.
BRISC = {f"BRISC {name}": (("brisc-external", a[1]), ("brisc-external", b[1]))
         for name, (a, b) in [*REGISTERED.items(),
                              ("bounded region Bezier - standard",
                               EXPLORATORY["bounded region Bezier - standard"])]}

BRISC_THRESHOLDS = (0.90, 0.80)

#: TCGA-LGG: every cell is trained and tested within runs/lgg/.
LGG = {f"LGG {name}": (("lgg", a[1]), ("lgg", b[1]))
       for name, (a, b) in [*REGISTERED.items(),
                            ("bounded region Bezier - standard",
                             EXPLORATORY["bounded region Bezier - standard"])]}

#: prediction (2): split protocol, unpaired. label -> (run, cell)
LGG_SPLITS = {
    "patient-level": ("lgg", "unet__n-a__standard"),
    "slice-level": ("lgg-slice-level", "unet__n-a__standard"),
}


def split_protocol(runs_dir, outcome, splits=LGG_SPLITS):
    """{label: (fold scores, mean, between-fold SD)}; empty splits are left out."""
    out = {}
    for label, (run, cell) in splits.items():
        s = fold_scores(runs_dir, run, cell, outcome)
        if s:
            v = np.array([s[f] for f in sorted(s)])
            sd = float(v.std(ddof=1)) if v.size >= 2 else float("nan")
            out[label] = (s, float(v.mean()), sd)
    return out


def report_splits(title, results, splits=LGG_SPLITS):
    print(f"\n{title}")
    for label in splits:
        if label not in results:
            print(f"  {label}: no folds with per-slice scores yet")
            continue
        s, mean, sd = results[label]
        partial = "" if len(s) == len(FOLDS) else f"  [folds {sorted(s)} only]"
        print(f"  {label:14s} {mean:.4f}  SD {sd:.4f}{partial}")
        print(f"    per fold {[round(s[f], 4) for f in sorted(s)]}")


def brisc_keep(manifest, max_corr):
    """slice_ids whose nearest Cheng slice correlates below max_corr."""
    with open(manifest, newline="") as fh:
        return {r["slice_id"] for r in csv.DictReader(fh)
                if float(r["cheng_corr"]) < max_corr}


def slice_averaged(rows, metric="dice"):
    values = []
    for r in rows:
        try:
            v = float(r[metric])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isnan(v):
            values.append(v)
    return float(np.mean(values)) if values else float("nan")


OUTCOMES = {
    "slice-averaged": slice_averaged,
    "patient-averaged": lambda rows: patient_averaged(rows)[0],
}


def fold_scores(runs_dir, run, cell, outcome, folds=FOLDS, keep=None):
    """{fold: score} for the folds that have a test_slices.csv.

    keep: optional set of slice_ids; other slices are left out.
    """
    scores = {}
    for f in folds:
        rows = per_slice_rows(os.path.join(runs_dir, run), f"{cell}__f{f}")
        if keep is not None:
            rows = [r for r in rows if r["slice_id"] in keep]
        if rows:
            scores[f] = OUTCOMES[outcome](rows)
    return scores


def paired_contrast(a_scores, b_scores, margin=REGISTERED_MARGIN):
    """Paired statistics over the folds both sides have."""
    folds = sorted(set(a_scores) & set(b_scores))
    a = np.array([a_scores[f] for f in folds])
    b = np.array([b_scores[f] for f in folds])
    d = a - b
    out = {"folds": folds, "a": a, "b": b, "diffs": d,
           "mean": float(d.mean()) if d.size else float("nan"),
           "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "tost": None}
    if d.size >= 2 and HAVE_SCIPY:
        se = d.std(ddof=1) / np.sqrt(d.size)
        q = stats.t.ppf(0.975, d.size - 1)
        out["lo"], out["hi"] = out["mean"] - q * se, out["mean"] + q * se
        out["p"] = float(stats.ttest_1samp(d, 0).pvalue) if se > 0 else float("nan")
        out["tost"] = tost(d, margin)
    return out


def family(runs_dir, contrasts, outcome, margin=REGISTERED_MARGIN, correct=False,
           keep=None):
    results = {}
    for name, ((run_a, cell_a), (run_b, cell_b)) in contrasts.items():
        results[name] = paired_contrast(
            fold_scores(runs_dir, run_a, cell_a, outcome, keep=keep),
            fold_scores(runs_dir, run_b, cell_b, outcome, keep=keep), margin)
    if correct:
        testable = [n for n, r in results.items() if not np.isnan(r["p"])]
        for n, p in zip(testable, holm([results[n]["p"] for n in testable])):
            results[n]["p_holm"] = p
    return results


def report(title, results, correct):
    print(f"\n{title}")
    for name, r in results.items():
        if not r["folds"]:
            print(f"  {name}: no folds with per-slice scores on both sides")
            continue
        partial = "" if len(r["folds"]) == len(FOLDS) else f"  [folds {r['folds']} only]"
        holm_part = f"  p_holm {r['p_holm']:.4f}" if correct and "p_holm" in r else ""
        tost_part = f"  TOST {r['tost']:.3f}" if r["tost"] is not None else ""
        print(f"  {name}{partial}")
        print(f"    {r['a'].mean():.4f} vs {r['b'].mean():.4f}  diff {r['mean']:+.4f} "
              f"[{r['lo']:+.4f}, {r['hi']:+.4f}]  p {r['p']:.4f}{holm_part}{tost_part}")
        print(f"    per fold {np.round(r['diffs'], 4).tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default="runs",
                        help="directory holding main/, wd1e-4/ and region-bounded/")
    parser.add_argument("--only", choices=("registered", "exploratory"), default=None)
    parser.add_argument("--margin", type=float, default=REGISTERED_MARGIN)
    parser.add_argument("--brisc", action="store_true",
                        help="report the BRISC 2025 external-test contrasts instead")
    parser.add_argument("--brisc-manifest", default="data/brisc/manifest.csv")
    parser.add_argument("--lgg", action="store_true",
                        help="report the TCGA-LGG contrasts instead")
    args = parser.parse_args()
    if args.brisc and args.lgg:
        parser.error("--brisc and --lgg are separate reports; pass one")

    if not HAVE_SCIPY:
        raise SystemExit("contrasts.py needs scipy")
    if args.margin != REGISTERED_MARGIN:
        print(f"NOTE: margin {args.margin} differs from the registered {REGISTERED_MARGIN}")

    if args.brisc:
        for t in BRISC_THRESHOLDS:
            keep = brisc_keep(args.brisc_manifest, t)
            title = (f"BRISC 2025, Cheng-trained cells, nearest-Cheng r < {t:.2f} "
                     f"({len(keep)} slices), slice-averaged Dice, exploratory (uncorrected)")
            report(title, family(args.runs_dir, BRISC, "slice-averaged", args.margin,
                                 keep=keep), False)
        return

    if args.lgg:
        for outcome in OUTCOMES:
            report(f"TCGA-LGG, {outcome} Dice, exploratory (uncorrected)",
                   family(args.runs_dir, LGG, outcome, args.margin), False)
            report_splits(f"TCGA-LGG split protocol, unet/standard, {outcome} Dice, "
                          "unpaired", split_protocol(args.runs_dir, outcome))
        return

    groups = [("registered", REGISTERED, True), ("exploratory", EXPLORATORY, False)]
    for outcome in OUTCOMES:
        for kind, contrasts, correct in groups:
            if args.only and args.only != kind:
                continue
            title = (f"{outcome} Dice, {kind}"
                     + (f" (Holm over {len(contrasts)})" if correct else " (uncorrected)"))
            report(title, family(args.runs_dir, contrasts, outcome, args.margin, correct),
                   correct)


if __name__ == "__main__":
    main()
