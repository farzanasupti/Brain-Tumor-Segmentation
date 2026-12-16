"""Edge-effect figure for the decoy-step probe paper.

One row per model, two panels (core decoy, shell decoy): sharp minus
feathered box-clipped Dice to the decoy at one step size, with 95 % bootstrap
CIs over patients (probe_summary.edge_contrast / boot_ci). BraTS and LGG are
told apart by colour and marker. Models whose CSV is missing (a 3D run still
going, so only a .csv.part exists) are left out, so rerunning the script after
a run ends adds its row.

MedGemma 2 answers with boxes, and box IoU is not on the Dice scale, so it
gets its own pair of panels below, with its own axis: sharp minus feathered IoU
of its box with the decoy region's box (parsed pairs; as medgemma_summary.py).

    python probe_figure.py --out figures/probe_edge.pdf
"""

import argparse
import csv
import os

import numpy as np

from probe_summary import boot_ci, edge_contrast

PROBE = "runs/probe"

# (label, group, [(dataset, csv file, model name in the CSV)])
MODELS = [
    ("U-Net, region aug.", "Controls (U-Net)", [("lgg", "lgg_unet.csv", "unet-region")]),
    ("U-Net, bounded aug.", "Controls (U-Net)", [("lgg", "lgg_unet.csv", "unet-region-bounded")]),
    ("U-Net, global aug.", "Controls (U-Net)", [("lgg", "lgg_unet.csv", "unet-global")]),
    ("U-Net, standard", "Controls (U-Net)", [("lgg", "lgg_unet.csv", "unet-standard")]),
    ("MedSAM", "2D", [("lgg", "lgg_medsam.csv", "medsam"), ("brats", "brats_medsam.csv", "medsam")]),
    ("MedSAM2", "2D", [("lgg", "lgg_medsam2.csv", "medsam2"), ("brats", "brats_medsam2.csv", "medsam2")]),
    ("SAM-Med2D", "2D", [("lgg", "lgg_sammed2d.csv", "sammed2d"), ("brats", "brats_sammed2d.csv", "sammed2d")]),
    ("UniverSeg", "2D", [("lgg", "lgg_universeg.csv", "universeg"), ("brats", "brats_universeg.csv", "universeg")]),
    ("SAM-Med3D", "3D", [("brats3d", "brats3d_sammed3d.csv", "sammed3d")]),
    ("nnInteractive", "3D", [("brats3d", "brats3d_nninteractive.csv", "nninteractive")]),
    ("nnU-Net v1", "3D", [("brats3d", "brats3d_nnunet.csv", "nnunet")]),
    ("BrainSegFounder", "3D", [("brats3d", "brats3d_brainsegfounder.csv", "brainsegfounder")]),
    ("SwinUNETR", "3D", [("brats3d", "brats3d_swinunetr.csv", "swinunetr")]),
]

# Categorical slots 1 and 2 of the dataviz reference palette (validated pair),
# with marker shape as the second encoding.
STYLE = {"brats": ("#257de0", "o", "BraTS"), "lgg": ("#f47230", "s", "TCGA-LGG")}


def collect(step, col="dice_region_box"):
    """[(label, group, dataset, region, (mean, lo, hi))] for the CSVs present."""
    cache, out = {}, []
    for label, group, runs in MODELS:
        for ds, fname, model in runs:
            path = os.path.join(PROBE, fname)
            if not os.path.exists(path):
                continue
            if path not in cache:
                cache[path] = edge_contrast(list(csv.DictReader(open(path, newline=""))), col)
            con = cache[path]
            for region in ("core", "shell"):
                key = (ds, model, region, step)
                if key in con:
                    out.append((label, group, "lgg" if ds == "lgg" else "brats", region,
                                boot_ci(con[key], 1)))
    return out


MEDGEMMA = [("lgg", "lgg_medgemma2.csv"), ("brats", "brats_medgemma2.csv")]


def collect_medgemma(step):
    """[("MedGemma 2", "VLM", dataset, region, (mean, lo, hi))] for the CSVs present."""
    out = []
    for ds, fname in MEDGEMMA:
        path = os.path.join(PROBE, fname)
        if not os.path.exists(path):
            continue
        rows = [r for r in csv.DictReader(open(path, newline=""))
                if r["parse_ok"] == "1" and float(r["step"]) == step]
        iou = {(r["slice_id"], r["region"], r["edge"]): (r["pid"], float(r["iou_region"]))
               for r in rows}
        for region in ("core", "shell"):
            by_pid = {}
            for (sid, reg, edge), (pid, v) in iou.items():
                if reg == region and edge == "sharp" and (sid, reg, "feather") in iou:
                    by_pid.setdefault(pid, []).append((sid, v - iou[(sid, reg, "feather")][1]))
            if by_pid:
                out.append(("MedGemma 2", "VLM", ds, region, boot_ci(by_pid, 1)))
    return out


def plot(rows, out, step, vlm=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(r[0] for r in rows))
    groups = {r[0]: r[1] for r in rows}
    ypos, y, prev = {}, 0.0, None
    for lab in labels:
        if prev is not None and groups[lab] != prev:
            y += 0.6
        ypos[lab], prev = y, groups[lab]
        y += 1
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#191919"})
    if vlm:
        fig, grid = plt.subplots(2, 2, figsize=(6.3, 0.24 * y + 1.6), sharey="row",
                                 gridspec_kw={"height_ratios": [y, 1.6], "hspace": 0.42})
        axes, vaxes = grid[0], grid[1]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 0.24 * y + 0.9), sharey=True)
        vaxes = ()
    for ax, region in zip(vaxes, ("core", "shell")):
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        for lab, _, ds, reg, (m, lo, hi) in vlm:
            if reg != region:
                continue
            off = -0.16 if ds == "lgg" else 0.16
            colour, marker, _ = STYLE[ds]
            ax.plot([lo, hi], [off] * 2, color=colour, lw=1.4, solid_capstyle="round")
            ax.plot(m, off, marker, color=colour, ms=4.5, mec="white", mew=0.6)
        ax.set_xlabel(f"sharp $-$ feathered, IoU to decoy box (s = {step:g})")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(0.5, -0.5)
        ax.set_title(f"{region} decoy, box readout", fontsize=8.5)
    if vlm:
        vaxes[0].set_yticks([0], ["MedGemma 2"])
    for ax, region in zip(axes, ("core", "shell")):
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        for lab, _, ds, reg, (m, lo, hi) in rows:
            if reg != region:
                continue
            both = sum(1 for r in rows if r[0] == lab and r[3] == region) == 2
            off = (-0.16 if ds == "lgg" else 0.16) if both else 0.0
            colour, marker, _ = STYLE[ds]
            ax.plot([lo, hi], [ypos[lab] + off] * 2, color=colour, lw=1.4, solid_capstyle="round")
            ax.plot(m, ypos[lab] + off, marker, color=colour, ms=4.5, mec="white", mew=0.6)
        ax.set_title(f"{region} decoy", fontsize=8.5)
        ax.set_xlabel(f"sharp $-$ feathered, Dice to decoy (s = {step:g})")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([ypos[l] for l in labels], labels)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker=STYLE[k][1], color=STYLE[k][0], lw=1.4, ms=4.5,
                          mec="white", label=STYLE[k][2]) for k in ("lgg", "brats")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.6, 1.0))
    if not vlm:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.subplots_adjust(top=0.905)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    if out.endswith(".pdf"):
        fig.savefig(out[:-4] + ".png", dpi=200, bbox_inches="tight")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="figures/probe_edge.pdf")
    ap.add_argument("--step", type=float, default=1.5)
    args = ap.parse_args(argv)
    rows = collect(args.step)
    vlm = collect_medgemma(args.step)
    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "dataset", "region", "step", "mean", "lo", "hi"])
        for lab, grp, ds, reg, (m, lo, hi) in rows + vlm:
            w.writerow([lab, grp, ds, reg, args.step, f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
    plot(rows, args.out, args.step, vlm)
    print(f"{len(rows)} + {len(vlm)} MedGemma points -> {args.out}")


if __name__ == "__main__":
    main()
