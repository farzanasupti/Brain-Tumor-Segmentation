"""Summarise a MedGemma 2 box-probe CSV (Table 3 of the probe paper and its text).

Clean box IoU with the tumour box, parse and forced-answer rates, and the edge
effect (sharp minus feathered IoU with the decoy region's box) per region, with
95 % percentile bootstrap intervals over patients (2,000 resamples, seed 0, as
probe_summary.boot_ci), for all parsed pairs and without forced answers.

    python medgemma_summary.py runs/probe/lgg_medgemma2.csv [first_n_slices]
"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else None
if n: d = d[d.slice_id.isin(d.slice_id.drop_duplicates().iloc[:n])]
def boot(df, col, B=2000, seed=0):
    order = [p for p in pd.unique(d.pid) if p in set(df.pid)]
    g = df.groupby("pid")[col].agg(["sum", "count"]).loc[order]; s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(g), (B, len(g)))
    m = s[idx].sum(1) / c[idx].sum(1); return df[col].mean(), *np.percentile(m, [2.5, 97.5])
clean = d[d.step == 0]
print("slices", d.slice_id.nunique(), "clean IoU %.3f" % clean.iou_gt.mean(), "median %.2f" % clean.iou_gt.median(),
      ">0.5 %.0f%%" % (100*(clean.iou_gt > .5).mean()), "miss(0) %.0f%%" % (100*(clean.iou_gt == 0).mean()),
      "area med %.2f" % clean.area_ratio.median(), "parse %.3f" % d.parse_ok.mean(), "forced %.3f" % d.forced.mean())
p = d[(d.step > 0) & (d.parse_ok == 1)]
for excl in [False, True]:
    q = p[p.forced == 0] if excl else p
    w = q.pivot_table(index=["slice_id", "pid", "region"], columns="edge", values="iou_region").dropna().reset_index()
    w["diff"] = w["sharp"] - w["feather"]
    for r in ["core", "shell", "true"]:
        x = w[w.region == r]; m, lo, hi = boot(x, "diff")
        print("noforced" if excl else "all", r, "%+.3f [%+.3f, %+.3f] n=%d frac>0 %.0f%%" % (m, lo, hi, len(x), 100*(x["diff"] > 0).mean()))
fr = d.groupby(["region", "edge"]).forced.mean().round(2); print(fr.to_dict())
