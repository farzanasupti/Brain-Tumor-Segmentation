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


class MedSAMModel:
    """MedSAM (Ma et al. 2024, ViT-B) prompted with one box.

    Weights: the authors' Hugging Face port (wanglab/medsam-vit-base). The
    preprocessing follows MedSAM_Inference.py rather than SamProcessor: resize
    to 1024 x 1024, min-max to [0, 1], no ImageNet normalisation; the 256 x 256
    low-res logits go through a sigmoid, are resized to the image and cut at 0.5.
    """

    needs_box = True

    def __init__(self, repo="wanglab/medsam-vit-base", device="cuda"):
        from transformers import SamModel
        self.model = SamModel.from_pretrained(repo).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, gray, box):
        h, w = gray.shape
        x = cv2.resize(gray, (1024, 1024), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
        x = torch.from_numpy(np.repeat(x[None], 3, axis=0)[None]).to(self.device)
        b = box * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h], np.float32)
        b = torch.from_numpy(b[None, None]).to(self.device)
        out = self.model(pixel_values=x, input_boxes=b, multimask_output=False)
        p = torch.sigmoid(out.pred_masks[0, 0])[None]
        p = torch.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        return (p[0, 0] > 0.5).cpu().numpy()


class SAMMed2DModel:
    """SAM-Med2D (Cheng et al. 2023, ViT-B + adapters, 256 px) prompted with one box.

    Code: OpenGVLab/SAM-Med2D at `src`; weights: the official sam-med2d_b.pth.
    Mirrors SammedPredictor without albumentations: normalise the 0-255 RGB
    image with SAM's pixel mean/std, resize to 256 nearest, three masks with
    the best predicted IoU kept (their test.py default), bilinear back to the
    image, sigmoid > 0.5. The checkpoint (a full training pickle: tensors, an
    Adam state, dicts; nothing else) is loaded strictly.
    """

    needs_box = True
    size = 256

    def __init__(self, src=os.path.expanduser("~/.cache/sammed2d/src"),
                 ckpt=os.path.expanduser("~/.cache/sammed2d/ckpt/sam-med2d_b.pth"),
                 device="cuda"):
        sys.path.insert(0, src)
        from argparse import Namespace
        from segment_anything import sam_model_registry
        sam = sam_model_registry["vit_b"](Namespace(image_size=self.size, encoder_adapter=True,
                                                    sam_checkpoint=None))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        sam.load_state_dict(state, strict=True)
        self.model = sam.to(device).eval()
        self.mean = np.array([123.675, 116.28, 103.53], np.float32)
        self.std = np.array([58.395, 57.12, 57.375], np.float32)
        self.device = device

    @torch.no_grad()
    def __call__(self, gray, box):
        h, w = gray.shape
        x = (np.repeat(gray[..., None], 3, axis=2).astype(np.float32) - self.mean) / self.std
        x = cv2.resize(x, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(self.device)
        b = box * np.array([self.size / w, self.size / h, self.size / w, self.size / h], np.float32)
        m = self.model
        feats = m.image_encoder(x)
        sparse, dense = m.prompt_encoder(points=None, masks=None,
                                         boxes=torch.from_numpy(b[None]).to(self.device))
        low, iou = m.mask_decoder(image_embeddings=feats, image_pe=m.prompt_encoder.get_dense_pe(),
                                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                  multimask_output=True)
        low = low[:, iou.argmax(dim=1)]
        p = torch.nn.functional.interpolate(low, size=(self.size, self.size), mode="bilinear",
                                            align_corners=False)
        p = torch.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        return (torch.sigmoid(p[0, 0]) > 0.5).cpu().numpy()


class UniverSegModel:
    """UniverSeg (Butoi et al. 2023): in-context segmentation, no prompt.

    Each query is segmented from a support set of `n` labelled slices drawn
    (seed fixed) from the other half of the patients: patients are split in two
    by their sorted order, so support and query never share a patient and every
    slice is probed. Support slices are clean (unpainted) and tumour-positive.
    Inputs are 128 x 128 in [0, 1], as the model was trained.
    """

    needs_box = False
    size = 128

    def __init__(self, rows, n=64, seed=0, device="cuda"):
        from universeg import universeg
        self.model = universeg(pretrained=True).to(device).eval()
        self.device = device
        pids = sorted({r["pid"] for r in rows})
        self.half = {p: i % 2 for i, p in enumerate(pids)}
        rng = np.random.default_rng(seed)
        self.support = {}
        for h in (0, 1):
            pool = [r for r in rows if self.half[r["pid"]] != h and int(r["tumor_pixels"]) > 0]
            pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
            imgs, labs = [], []
            for j in sorted(pick):
                g, m = load(pool[j])
                imgs.append(self._prep(g))
                labs.append(cv2.resize(m.astype(np.uint8), (self.size, self.size),
                                       interpolation=cv2.INTER_NEAREST).astype(np.float32))
            to = lambda a: torch.from_numpy(np.stack(a)[None, :, None]).to(device)
            self.support[h] = (to(imgs), to(labs))
        self.current = None

    def _prep(self, gray):
        return cv2.resize(gray, (self.size, self.size),
                          interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    def for_row(self, row):
        self.current = self.half[row["pid"]]

    @torch.no_grad()
    def __call__(self, gray, box=None):
        h, w = gray.shape
        q = torch.from_numpy(self._prep(gray)[None, None]).to(self.device)
        s_img, s_lab = self.support[self.current]
        p = torch.sigmoid(self.model(q, s_img, s_lab))
        p = torch.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        return (p[0, 0] > 0.5).cpu().numpy()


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
        if hasattr(model, "for_row"):
            model.for_row(row)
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
    ap.add_argument("--model", required=True, choices=["unet", "medsam2", "medsam", "sammed2d", "universeg"])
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
        if args.model != "unet":
            rows = read_manifest(args.manifest)
            if args.model == "medsam2":
                model = MedSAM2Model(args.medsam2_ckpt)
            elif args.model == "medsam":
                model = MedSAMModel()
            elif args.model == "sammed2d":
                model = SAMMed2DModel()
            else:  # support drawn from all rows, before --limit
                model = UniverSegModel(rows)
            probe(model, rows[: args.limit], dataset=args.dataset, name=args.model,
                  writer=writer, needs_box=model.needs_box)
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
