"""Decoy-step probe: does a segmentation model follow an intensity edge?

The region-wise augmentation arm taught our U-Nets to trace any sharp
intensity step on the mask boundary (the paper's boundary-step shortcut). This
probe asks the same question of a trained model, at test time and without
retraining: paint a step of `s` image SDs onto a region and see whether the
predicted mask moves to that region's edge.

Regions, all derived from the ground-truth tumour mask M:
  true   M itself: the step lies on the real boundary
  core   M eroded by k px: a false edge inside the tumour
  shell  M dilated by k px: a false edge in the surrounding tissue
with k = max(2, round(0.25 * sqrt(area / pi))), a quarter of the tumour's
equivalent radius, computed at the image's native resolution.

The step adds s * sd(image) to every pixel of the region (clipped to 8 bits),
the same SD units the paper's boundary-step measure uses; the region arm's
training images had a median step of about 1.5.

Each step comes in two edges. `sharp` is the hard step above. `feather`
multiplies the same shift by the region blurred with a Gaussian of sigma = k/2,
so the region gets the same peak brightening, the 50 % point stays on its
boundary, and the edge becomes a ramp. Brightening a region adds two cues at
once: higher signal (on FLAIR a genuine tumour cue) and a sharp edge. If a
model follows the sharp step but not the feathered one, it is tracing the edge;
if it follows both alike, it is tracking intensity. `painted_step` records the
boundary step (the paper's measure) of the region in the painted image, so the
two edges can be compared on that scale.

For each (slice, region, s, edge) we record Dice of the prediction against M
and against the region. A model that relies on edges loses Dice to M and gains
Dice to the decoy as s grows; s = 0 (edge `none`) is the clean reference.

Box-prompted models (MedSAM2) always get the box a clinician would draw: the
bounding box of M plus a 5 % margin, identical for every region and every s,
so only pixels change between conditions. A model that follows the shell's
false edge therefore has to spill past the box it was given. (Prompting with
the box of M union the region was tried and rejected: at s = 0 MedSAM2 already
fills the larger box, so the prompt, not the edge, moves the mask.)
Our U-Nets take no prompt; each fold's checkpoint sees only its own test
patients.

Box spill. The box caps how far a prompted model can follow the shell, so raw
Dice to the shell is not comparable between MedSAM2 and the unprompted U-Nets.
Every row therefore also records, against that same tumour box for every
model, `pred_out_box_px` (predicted pixels outside it: the spill),
`region_out_box_px` (region pixels outside it: the most a decoy can pull out)
and `dice_region_box`, Dice to the region with both masks clipped to the box,
which compares all models on the same footing.
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch

STEPS = (0.0, 0.5, 1.0, 1.5)
REGIONS = ("true", "core", "shell")
EDGES = ("sharp", "feather")
FIELDS = ["dataset", "model", "fold", "slice_id", "pid", "region", "step", "edge",
          "k", "natural_step", "painted_step", "dice_gt", "dice_region",
          "dice_region_box", "pred_px", "gt_px", "region_px",
          "pred_out_box_px", "region_out_box_px"]


# ----------------------------------------------------------------- geometry
def margin_k(mask):
    return max(2, int(round(0.25 * np.sqrt(mask.sum() / np.pi))))


def regions(mask):
    """{name: bool array} for the three probe regions of a bool mask."""
    k = margin_k(mask)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    m8 = mask.astype(np.uint8)
    out = {"true": mask,
           "core": cv2.erode(m8, disk).astype(bool),
           "shell": cv2.dilate(m8, disk).astype(bool)}
    return out, k


def paint(gray, region, step, edge="sharp", k=2):
    """gray uint8 H x W; add step * sd(gray) inside region.

    edge="feather" weights the shift by the region blurred with sigma = k/2,
    turning the step into a ramp centred on the region's boundary.
    """
    if step == 0:
        return gray
    g = gray.astype(np.float32)
    if edge == "sharp":
        weight = region.astype(np.float32)
    elif edge == "feather":
        weight = cv2.GaussianBlur(region.astype(np.float32), (0, 0), max(1.0, k / 2))
    else:
        raise ValueError(f"unknown edge {edge!r}")
    g += step * g.std() * weight
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def box_mask(box, shape):
    """bool H x W, True on pixels whose centres lie inside box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    ys, xs = np.mgrid[:shape[0], :shape[1]]
    return (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)


def box_of(mask, margin=0.05):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    my, mx = margin * (ys.max() - ys.min() + 1), margin * (xs.max() - xs.min() + 1)
    return np.array([max(0, xs.min() - mx), max(0, ys.min() - my),
                     min(w - 1, xs.max() + mx), min(h - 1, ys.max() + my)], np.float32)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def natural_step(gray, mask):
    """The paper's boundary-step measure of `mask` in `gray`."""
    from shortcut_figure import boundary_step
    v = boundary_step(gray.astype(np.float32) / 255.0, mask.astype(np.float32))
    return "" if v is None else round(v, 4)


# ------------------------------------------------------------------- models
class UNetModel:
    """One of our trained 2D U-Nets; mirrors dataloading.SliceDataset at test time."""

    def __init__(self, ckpt, image_size=192, device="cuda"):
        import backbones
        self.model = backbones.build("unet", in_channels=3, out_channels=1, img_size=image_size)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.size, self.device = image_size, device

    @torch.no_grad()
    def __call__(self, gray, box=None):
        h, w = gray.shape
        x = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = np.repeat(x[None].astype(np.float32) / 255.0, 3, axis=0)[None]
        from backbones import split_output
        logits = split_output(self.model(torch.from_numpy(x).to(self.device)))[0]
        p = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


class MedSAM2Model:
    """MedSAM2 (Ma et al. 2025) prompted with one box on a single slice."""

    needs_box = True

    def __init__(self, ckpt, config="configs/sam2.1_hiera_t512.yaml", device="cuda"):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.predictor = SAM2ImagePredictor(build_sam2(config, ckpt, device=device))

    @torch.no_grad()
    def __call__(self, gray, box):
        self.predictor.set_image(np.repeat(gray[..., None], 3, axis=2))
        masks, _, _ = self.predictor.predict(box=box[None], multimask_output=False)
        return masks[0] > 0


# --------------------------------------------------------------------- data
def read_manifest(path, ids=None):
    root = os.path.dirname(os.path.abspath(path))
    with open(path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if ids is None or r["slice_id"] in ids]
    for r in rows:
        r["image"] = os.path.join(root, r["image"])
        r["mask"] = os.path.join(root, r["mask"])
    return rows


def test_ids(cell_dir):
    with open(os.path.join(cell_dir, "test_slices.csv"), newline="") as fh:
        return {r["slice_id"] for r in csv.DictReader(fh)}


def load(row):
    gray = cv2.imread(row["image"], cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE) > 127
    return gray, mask


# --------------------------------------------------------------------- probe
def probe(model, rows, *, dataset, name, fold="", steps=STEPS, writer=None,
          needs_box=False):
    for i, row in enumerate(rows):
        gray, gt = load(row)
        if gt.sum() == 0:
            continue
        regs, k = regions(gt)
        nat = natural_step(gray, gt)
        box = box_of(gt)
        inside = box_mask(box, gt.shape)
        prompt = box if needs_box else None
        for rname in REGIONS:
            reg = regs[rname]
            if reg.sum() == 0:
                continue
            for s in steps:
                for edge in (("none",) if s == 0 else EDGES):
                    img = paint(gray, reg, s, edge if s else "sharp", k)
                    pred = model(img, prompt)
                    writer.writerow({
                        "dataset": dataset, "model": name, "fold": fold,
                        "slice_id": row["slice_id"], "pid": row["pid"],
                        "region": rname, "step": s, "edge": edge, "k": k,
                        "natural_step": nat,
                        "painted_step": natural_step(img, reg),
                        "dice_gt": round(dice(pred, gt), 5),
                        "dice_region": round(dice(pred, reg), 5),
                        "dice_region_box": round(dice(pred & inside, reg & inside), 5),
                        "pred_px": int(pred.sum()), "gt_px": int(gt.sum()),
                        "region_px": int(reg.sum()),
                        "pred_out_box_px": int((pred & ~inside).sum()),
                        "region_out_box_px": int((reg & ~inside).sum())})
        if (i + 1) % 100 == 0:
            print(f"  {dataset}/{name} f{fold}: {i + 1}/{len(rows)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, help="label written to the CSV")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True, choices=["unet", "medsam2"])
    ap.add_argument("--runs", help="U-Net run dir, e.g. runs/lgg")
    ap.add_argument("--arms", nargs="+", default=["standard", "region", "region-bounded"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--image-size", type=int, default=192)
    ap.add_argument("--medsam2-ckpt",
                    default=os.path.expanduser("~/.cache/medsam2/checkpoints/MedSAM2_latest.pt"))
    ap.add_argument("--limit", type=int, help="first N slices only (smoke test)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        if args.model == "medsam2":
            rows = read_manifest(args.manifest)[: args.limit]
            probe(MedSAM2Model(args.medsam2_ckpt), rows, dataset=args.dataset,
                  name="medsam2", writer=writer, needs_box=True)
        else:
            for arm in args.arms:
                for f in args.folds:
                    cell = os.path.join(args.runs, f"unet__n-a__{arm}__f{f}")
                    rows = read_manifest(args.manifest, test_ids(cell))[: args.limit]
                    model = UNetModel(os.path.join(cell, "best.pt"), args.image_size)
                    probe(model, rows, dataset=args.dataset, name=f"unet-{arm}",
                          fold=f, writer=writer)
                    fh.flush()
                    del model
                    torch.cuda.empty_cache()
    print("wrote", args.out)


if __name__ == "__main__":
    sys.exit(main())
