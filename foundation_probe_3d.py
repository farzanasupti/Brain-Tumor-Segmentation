"""Decoy-step probe in 3D: does a volumetric model follow an intensity edge?

The same test as foundation_probe.py, on whole BraTS volumes (MSD Task01,
data/brats3d from prepare_brats_volumes.py) for models that segment in 3D.
Read that module's docstring first; only the differences are listed here.

Regions, from the whole-tumour mask M (label > 0) on the 1 mm grid:
  true   M
  core   voxels of M deeper than k mm from its surface (M eroded by a ball)
  shell  voxels within k mm of M (M dilated by a ball)
with k = max(2, round(0.25 * r)), r the radius of the sphere of M's volume.

The step adds s * sd to the FLAIR channel inside the region, sd being the
standard deviation of the case's brain (non-zero) FLAIR voxels; `feather`
weights the shift by the region blurred with a 3D Gaussian of sigma = k/2.
Only FLAIR is painted: the decoy is the FLAIR hyperintensity edge, and
models that read all four sequences see the other three unchanged.
Models that take 8-bit input get the volume from prepare_brats_volumes.py's
8-bit FLAIR, clipped to [0, 255] after painting, like the 2D probe; models
that normalise intensities themselves get the raw FLAIR, unclipped.

`natural_step` / `painted_step` are the 2D measure carried to 3D: |mean of
the region's inner surface layer - mean of the layer just outside| / sd, with
6-connected one-voxel layers and the same brain sd.

The prompt is fixed per case (computed from M on the clean volume) and is the
same for every region, step and edge, so only voxels change between
conditions. Box metrics use M's 3D bounding box plus a 5 % margin per axis.
The clean prediction (step 0) is run once per case and written for every
region, so a case costs 1 + 3 regions x 3 steps x 2 edges = 19 passes.

Rows use foundation_probe.py's columns, so probe_summary.py reads them as is:
`slice_id` holds the case id (one row set per volume) and `fold` stays empty.
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
from scipy import ndimage

from foundation_probe import EDGES, FIELDS, REGIONS, STEPS, dice

FLAIR = 0


# ----------------------------------------------------------------- geometry
def margin_k(mask):
    r = (3 * mask.sum() / (4 * np.pi)) ** (1 / 3)
    return max(2, int(round(0.25 * r)))


def regions(mask):
    """{name: bool array} for the three probe regions of a bool 3D mask."""
    k = margin_k(mask)
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return {"true": mask, "core": inside > k, "shell": mask | (outside <= k)}, k


def brain_sd(vol):
    return float(vol[vol > 0].std())


def paint(vol, region, step, sd, edge="sharp", k=2, clip=None):
    """vol float/uint8 Z x Y x X; add step * sd inside region (float32 out).

    clip=(lo, hi) rounds and clips the result, for 8-bit inputs.
    """
    if step == 0:
        return vol.astype(np.float32)
    if edge == "sharp":
        weight = region.astype(np.float32)
    elif edge == "feather":
        weight = ndimage.gaussian_filter(region.astype(np.float32), max(1.0, k / 2))
    else:
        raise ValueError(f"unknown edge {edge!r}")
    out = vol.astype(np.float32) + step * sd * weight
    if clip is not None:
        out = np.clip(np.round(out), *clip)
    return out


def boundary_step(vol, mask, sd):
    """3D analogue of shortcut_figure.boundary_step, scaled by `sd`."""
    inner = mask & ~ndimage.binary_erosion(mask)
    outer = ndimage.binary_dilation(mask) & ~mask
    if inner.sum() == 0 or outer.sum() == 0:
        return ""
    return round(float(abs(vol[inner].mean() - vol[outer].mean()) / (sd + 1e-6)), 4)


def box_of(mask, margin=0.05):
    """[(lo, hi)] per axis, inclusive voxel indices, M's extent + margin."""
    out = []
    for ax, n in enumerate(mask.shape):
        idx = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))
        m = margin * (idx[-1] - idx[0] + 1)
        out.append((max(0.0, idx[0] - m), min(n - 1.0, idx[-1] + m)))
    return out


def box_mask(box, shape):
    grids = np.ogrid[tuple(slice(0, n) for n in shape)]
    inside = np.ones(shape, bool)
    for g, (lo, hi) in zip(grids, box):
        inside &= (g >= lo) & (g <= hi)
    return inside


# ------------------------------------------------------------------- models
class SAMMed3DModel:
    """SAM-Med3D-turbo (Wang et al. 2023/2024), one positive point.

    Code: uni-medical/SAM-Med3D @ f3de1fa in `src`; weights: the official
    sam_med3d_turbo.pth (tensors only, loaded with weights_only=True, strict
    into vit_b_ori). Mirrors utils/infer_utils.validate_paired_img_gt with
    num_clicks=1: torchio resample to 1.5 mm, ToCanonical, CropOrPad to 128^3
    centred on the tumour, ZNormalization over voxels > 0, one positive click
    drawn at random from the tumour in that ROI (their protocol; seed fixed per
    case and reused for every condition), an empty previous mask, trilinear
    upsampling, sigmoid > 0.5, nearest resampling back to the volume grid.
    One mask (multimask_output=False), the default of the medim model their
    inference script loads.
    Takes the raw FLAIR, as their pipeline reads NIfTI intensities unchanged.
    """

    raw = True
    size = 128

    def __init__(self, src=os.path.expanduser("~/.cache/sammed3d/src"),
                 ckpt=os.path.expanduser("~/.cache/sammed3d/ckpt/sam_med3d_turbo.pth"),
                 spacing=1.5, seed=233, device="cuda"):
        sys.path.insert(0, src)
        from segment_anything.build_sam3D import sam_model_registry3D
        import torchio as tio
        self.tio = tio
        model = sam_model_registry3D["vit_b_ori"](checkpoint=None)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
        model.load_state_dict(state, strict=True)
        self.model = model.to(device).eval()
        self.spacing, self.seed, self.device = spacing, seed, device

    def _subject(self, vol_zyx, label_zyx):
        tio = self.tio
        xyz = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 1, 0))[None])
        return tio.Subject(image=tio.ScalarImage(tensor=xyz(vol_zyx).float(), affine=self.affine),
                           label=tio.LabelMap(tensor=xyz(label_zyx.astype(np.uint8)),
                                              affine=self.affine))

    def _roi(self, vol):
        tio = self.tio
        s = self._subject(vol, self.gt)
        s = tio.ToCanonical()(tio.Resample(target=self.spacing)(s))
        crop = tio.CropOrPad(mask_name="label", target_shape=(self.size,) * 3)
        s = crop(s)
        img = tio.ZNormalization(masking_method=lambda x: x > 0)(s.image.data.clone())
        return img[None].float(), s.label.data[0].bool(), s.image.affine.copy()

    def prepare(self, case):
        """Fix the click for this case from its clean volume."""
        self.affine = case["affine_crop"]
        self.gt = case["gt"]
        self.shape = case["gt"].shape
        _, roi_label, _ = self._roi(case["vol"])
        pts = torch.argwhere(roi_label)
        rng = np.random.default_rng(self.seed)
        self.point = pts[rng.integers(len(pts))].float().reshape(1, 1, 3)

    @torch.no_grad()
    def __call__(self, vol):
        tio = self.tio
        img, _, roi_affine = self._roi(vol)
        m = self.model
        emb = m.image_encoder(img.to(self.device))
        sparse, dense = m.prompt_encoder(
            points=[self.point.to(self.device), torch.ones(1, 1, dtype=torch.int64, device=self.device)],
            boxes=None, masks=torch.zeros(1, 1, *(self.size // 4,) * 3, device=self.device))
        low, _ = m.mask_decoder(image_embeddings=emb, image_pe=m.prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                multimask_output=False)  # medim default, as in their train.py
        p = torch.nn.functional.interpolate(low, size=img.shape[-3:], mode="trilinear",
                                            align_corners=False)
        roi_pred = (torch.sigmoid(p) > 0.5)[0].float().cpu()
        back = tio.Resample(target=tio.ScalarImage(
            tensor=torch.zeros((1,) + self.shape[::-1]), affine=self.affine),
            image_interpolation="nearest")
        pred = back(tio.LabelMap(tensor=roi_pred, affine=roi_affine)).data[0].numpy()
        return pred.transpose(2, 1, 0) > 0


class NNInteractiveModel:
    """nnInteractive v1.0 (Isensee et al. 2025), one 2D box.

    pip nnInteractive 2.7.1, checkpoint nnInteractive_v1.0 (CC BY-NC-SA 4.0;
    an nnU-Net checkpoint whose pickle holds only tensors, numpy scalars and
    dicts). The released model takes 2D boxes only, so the prompt is the box a
    clinician would draw on the axial slice where the tumour is largest: that
    slice's tumour extent plus a 5 % margin. Raw FLAIR in, as its README
    insists (no windowing, no 8-bit); voxel space, AutoZoom on, no
    torch.compile. Each condition starts a fresh session image, so no
    interaction carries over.
    """

    raw = True

    def __init__(self, model_dir=os.path.expanduser("~/.cache/nninteractive"), device="cuda"):
        os.environ.setdefault("NNINTERACTIVE_MODEL_DIR", model_dir)
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        from nnInteractive.model_management import ensure_model_available
        self.session = nnInteractiveInferenceSession(
            device=torch.device(device), use_torch_compile=False, verbose=False,
            torch_n_threads=os.cpu_count(), do_autozoom=True)
        self.session.initialize_from_trained_model_folder(
            str(ensure_model_available("nnInteractive_v1.0")))

    def prepare(self, case):
        gt = case["gt"]
        z = int(np.argmax(gt.sum(axis=(1, 2))))
        box = box_of(gt[z][None].repeat(3, 0))  # axes 1, 2 of a one-slice stack
        self.bbox = [[z, z + 1]] + [[int(np.floor(lo)), int(np.ceil(hi)) + 1] for lo, hi in box[1:]]

    @torch.no_grad()
    def __call__(self, vol):
        s = self.session
        s.set_image(vol.astype(np.float32)[None])
        target = torch.zeros(vol.shape, dtype=torch.uint8)
        s.set_target_buffer(target)
        s.add_bbox_interaction(self.bbox, include_interaction=True)
        return target.numpy() > 0


def _patch_merging_a23c7f54():
    """MONAI a23c7f54's 3D PatchMerging, sub-grid order included (see BrainSegFounderModel)."""
    from monai.networks.nets.swin_unetr import PatchMergingV2
    import torch.nn.functional as F

    class PatchMergingA23C7F54(PatchMergingV2):
        def forward(self, x):
            b, d, h, w, c = x.shape
            if d % 2 or h % 2 or w % 2:
                x = F.pad(x, (0, 0, 0, d % 2, 0, w % 2, 0, h % 2))  # their order, verbatim
            x = torch.cat([x[:, 0::2, 0::2, 0::2], x[:, 1::2, 0::2, 0::2],
                           x[:, 0::2, 1::2, 0::2], x[:, 0::2, 0::2, 1::2],
                           x[:, 1::2, 0::2, 1::2], x[:, 0::2, 1::2, 0::2],
                           x[:, 0::2, 0::2, 1::2], x[:, 1::2, 1::2, 1::2]], -1)
            return self.reduction(self.norm(x))

    return PatchMergingA23C7F54


def _chunk_window_attention(model, chunk=128):
    """Run each WindowAttention over `chunk` windows at a time: same arithmetic, less memory.

    MONAI materialises all windows' scores at once: at 128^3 the first stage has
    ~1,000 windows x 3 heads x 343^2 floats = 1.3 GiB, which OOMs a 4 GB GPU.
    Windows are independent, so slicing them (and the shift mask with them) changes
    nothing but the peak.
    """
    from monai.networks.nets.swin_unetr import WindowAttention
    for mod in model.modules():
        if isinstance(mod, WindowAttention) and not hasattr(mod, "_full_forward"):
            mod._full_forward = mod.forward

            def forward(x, mask, _m=mod):
                if x.shape[0] <= chunk:
                    return _m._full_forward(x, mask)
                nw = None if mask is None else mask.shape[0]
                outs = []
                for i in range(0, x.shape[0], chunk):
                    j = min(i + chunk, x.shape[0])
                    if mask is None:
                        sub = None
                    else:  # x is (batch * nw) windows, batch-major; mask is per window
                        sub = mask[torch.arange(i, j, device=mask.device) % nw]
                    outs.append(_m._full_forward(x[i:j], sub))
                return torch.cat(outs)

            mod.forward = forward
    return model


class BrainSegFounderModel:
    """BrainSegFounder (Cox et al. 2024, Medical Image Analysis), BraTS fine-tune.

    No prompt: a SwinUNETR (feature size 48) fine-tuned on BraTS 2021 after
    UK Biobank + BraTS self-supervised pretraining. Weights:
    model_weights_BRATS-finetune.pt from huggingface.co/smilelab/BrainSegFounder
    (UK Biobank MTA terms; sha256 6fd4ec5d...; epoch 249, best_acc 0.903),
    loaded with weights_only=True and strict.
    Mirrors downstream/BraTS/finetuning/test.py in lab-smile/BrainSegFounder:
    four channels in their brats21_folds.json order (FLAIR, T1ce, T1, T2),
    NormalizeIntensity(nonzero=True, channel_wise=True), sliding windows of
    128^3 with overlap 0.6, sigmoid > 0.5; channel 1 of (TC, WT, ET) is the
    whole tumour. Axes go back to NIfTI (x, y, z), as MONAI's LoadImage reads them.

    Input: the raw FLAIR (painted) plus the other three sequences unchanged
    from prepare_brats_volumes.py's 8-bit copies (raw is kept for FLAIR only).
    Channel-wise z-scoring makes the 8-bit rescale linear up to its 0.5/99.5
    percentile clip, so only the clip differs from their raw input.
    Caveat: BraTS 2021 contains the MSD Task01 cases, so the clean Dice is
    optimistic; the probe's within-model contrasts are what matter.

    Patch merging: their README pins MONAI commit a23c7f54 (2022-06-12), whose
    3D PatchMerging concatenates the eight 2x2x2 sub-grids with two repeated
    (x5 = x2, x6 = x3) and two never used; MONAI 1.6's "merging" has the
    corrected order. Same shapes, so a strict load cannot tell them apart;
    `merging="a23c7f54"` (default) rebuilds the old layer, "monai" keeps 1.6's.
    """

    raw = True
    roi = 128
    overlap = 0.6

    def __init__(self, ckpt=os.path.expanduser(
            "~/.cache/brainsegfounder/model_weights_BRATS-finetune.pt"), device="cuda",
            merging="a23c7f54"):
        from monai.networks.nets import SwinUNETR
        down = {"a23c7f54": _patch_merging_a23c7f54(), "monai": "merging"}[merging]
        model = SwinUNETR(in_channels=4, out_channels=3, feature_size=48,
                          depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24),
                          drop_rate=0.0, attn_drop_rate=0.0, dropout_path_rate=0.0,
                          downsample=down)
        if ckpt is not None:
            # A training checkpoint {epoch, best_acc, state_dict}: tensors plus numpy
            # scalars, so weights_only needs those (and only those) allowed.
            import codecs
            safe = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                    codecs.encode] + [type(np.dtype(t)) for t in ("f4", "f8", "i4", "i8")]
            with torch.serialization.safe_globals(safe):
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            model.load_state_dict(state, strict=True)
        self.model = _chunk_window_attention(model).to(device).eval()
        self.device = device

    def prepare(self, case):
        self.others = case["others"]  # T1w, T1gd, T2w (MSD order), never painted

    def inputs(self, vol):
        """1 x 4 x X x Y x Z float tensor: FLAIR, T1ce, T1, T2, each z-scored."""
        t1w, t1gd, t2w = self.others
        chans = [vol, t1gd, t1w, t2w]
        out = np.zeros((4,) + vol.shape[::-1], np.float32)
        for c, a in enumerate(chans):
            a = np.asarray(a, np.float32).transpose(2, 1, 0)
            nz = a != 0
            if nz.any():
                mu, sd = a[nz].mean(), a[nz].std()
                out[c][nz] = (a[nz] - mu) / (sd if sd > 0 else 1.0)
        return torch.from_numpy(out)[None]

    @torch.no_grad()
    def __call__(self, vol):
        from monai.inferers import sliding_window_inference
        x = self.inputs(vol).to(self.device)
        logits = sliding_window_inference(x, (self.roi,) * 3, 1, self.model, overlap=self.overlap)
        wt = (torch.sigmoid(logits[0, 1]) > 0.5).cpu().numpy()
        return wt.transpose(2, 1, 0)


class SwinUNETRBraTS21Model(BrainSegFounderModel):
    """Supervised SwinUNETR baseline: MONAI's BraTS 2021 fold-0 model, no pretraining.

    Project-MONAI/research-contributions SwinUNETR/BRATS21 (Hatamizadeh et al.
    2022; Apache-2.0), checkpoint fold0_f48_ep300_4gpu_dice0_8854 from
    MONAI-extra-test-data release 0.8.1 (zip sha256 47ba4797...; epoch 279,
    best_acc 0.885). Its main.py trains from scratch (it never loads SSL
    weights), and BrainSegFounder's test.py is a copy of its test.py, so the two
    differ only in pretraining: same architecture, BraTS 2021 data and
    brats21_folds.json split (fold 0 is the fold in BrainSegFounder's launch.sh),
    channel order, normalisation and sliding-window inference. Trained with
    MONAI 0.8.x, hence the same a23c7f54 patch merging. The same caveat holds:
    BraTS 2021 contains the MSD cases.
    """

    def __init__(self, ckpt=os.path.expanduser("~/.cache/swinunetr-brats21/fold0_model.pt"),
                 device="cuda", merging="a23c7f54"):
        super().__init__(ckpt=ckpt, device=device, merging=merging)


def nnunet_v1_folds(keys):
    """nnU-Net v1's default 5-fold split (nnUNetTrainerV2.do_split): KFold(5, shuffle,
    random_state=12345) over the sorted case keys. Returns {case: fold that held it out}."""
    from sklearn.model_selection import KFold
    keys = np.sort(list(keys))
    out = {}
    for fold, (_, val) in enumerate(KFold(n_splits=5, shuffle=True, random_state=12345).split(keys)):
        out.update({str(k): fold for k in keys[val]})
    return out


class NNUNetV1Model:
    """Supervised nnU-Net baseline: the released nnU-Net v1 Task001_BrainTumour models.

    3d_fullres, nnUNetTrainerV2__nnUNetPlansv2.1, five folds trained by the nnU-Net
    authors on the MSD Task01 training cases themselves (Zenodo record 4003545,
    CC BY-NC 4.0; zip md5 08f648c1...). Each case is segmented by the fold whose
    validation split held it out, so unlike every other model here the probe sees
    no training case. The split is nnU-Net's seeded default (nnunet_v1_folds); the
    release does not list its validation cases, so this assumes the authors kept it.

    Mirrors nnU-Net v1.7.1 (source in ~/.cache/nnunet-v1/src, network code only):
    the four MSD sequences in MSD order (FLAIR, T1w, T1gd, T2w = plans' modalities),
    crop to the hole-filled union of non-zero voxels of all channels, z-score each
    channel inside that mask and zero it outside (nonCT, use_mask_for_norm), no
    resampling (1 mm, as planned), Generic_UNet as nnUNetTrainerV2.initialize_network
    builds it, predict_3D with Gaussian-weighted 128^3 sliding windows at step 0.5,
    fp16 on GPU, argmax; whole tumour = label > 0. Test-time mirroring is off by
    default (`mirror=False`): it is 8x the cost (~100 h for the probe on a GTX 1650).
    Raw FLAIR (painted) plus the 8-bit T1w/T1gd/T2w, as for BrainSegFounder.
    """

    raw = True

    def __init__(self, root=os.path.expanduser(
            "~/.cache/nnunet-v1/3d_fullres/Task001_BrainTumour/nnUNetTrainerV2__nnUNetPlansv2.1"),
            src=os.path.expanduser("~/.cache/nnunet-v1/src"), device="cuda", mirror=False,
            manifest="data/brats3d/manifest.csv"):
        import pickle
        import codecs
        if src not in sys.path:
            sys.path.insert(0, src)
        from torch import nn
        from nnunet.network_architecture.generic_UNet import Generic_UNet
        from nnunet.network_architecture.initialization import InitWeights_He
        from nnunet.utilities.nd_softmax import softmax_helper

        ok = {("collections", "OrderedDict"), ("numpy", "dtype"), ("numpy", "ndarray"),
              ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar")}

        class Safe(pickle.Unpickler):  # plans.pkl holds only these (audited)
            def find_class(self, mod, name):
                if (mod, name) not in ok:
                    raise pickle.UnpicklingError(f"refused {mod}.{name}")
                return super().find_class(mod.replace("numpy.core", "numpy._core"), name)

        with open(os.path.join(root, "plans.pkl"), "rb") as fh:
            plans = Safe(fh).load()
        stage = plans["plans_per_stage"][0]
        assert list(plans["transpose_forward"]) == [0, 1, 2]
        assert np.allclose(stage["current_spacing"], 1.0)
        self.patch = tuple(int(x) for x in stage["patch_size"])
        net = Generic_UNet(
            plans["num_modalities"], plans["base_num_features"], plans["num_classes"] + 1,
            len(stage["pool_op_kernel_sizes"]), 2, 2, nn.Conv3d, nn.InstanceNorm3d,
            {"eps": 1e-5, "affine": True}, nn.Dropout3d, {"p": 0, "inplace": True},
            nn.LeakyReLU, {"negative_slope": 1e-2, "inplace": True}, True, False,
            lambda x: x, InitWeights_He(1e-2), stage["pool_op_kernel_sizes"],
            stage["conv_kernel_sizes"], False, True, True)
        net.inference_apply_nonlin = softmax_helper
        net.do_ds = False
        self.net = net.to(device).eval()

        safe = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                codecs.encode, np.ndarray,
                (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")] + \
               [type(np.dtype(t)) for t in ("f4", "f8", "i4", "i8")]
        self.states = []
        for f in range(5):
            with torch.serialization.safe_globals(safe):
                ck = torch.load(os.path.join(root, f"fold_{f}", "model_final_checkpoint.model"),
                                map_location="cpu", weights_only=True)
            self.states.append(ck["state_dict"])
        self.fold_of = nnunet_v1_folds(r["pid"] for r in read_manifest(manifest))
        self.fold = None
        self.device, self.mirror = device, mirror

    def prepare(self, case):
        fold = self.fold_of[case["pid"]]
        if fold != self.fold:
            self.net.load_state_dict(self.states[fold], strict=True)
            self.fold = fold
        self.others = case["others"]  # T1w, T1gd, T2w (MSD order = nnU-Net's), never painted

    def inputs(self, vol):
        """(4 x Z x Y x X normalised crop, its slices): nnU-Net v1's crop and nonCT norm."""
        data = np.stack([vol] + list(self.others)).astype(np.float32)
        mask = ndimage.binary_fill_holes((data != 0).any(0))
        idx = np.argwhere(mask)
        lo, hi = idx.min(0), idx.max(0) + 1
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        data, mask = data[(slice(None),) + sl], mask[sl]
        for c in range(len(data)):
            d = data[c]
            d[mask] = (d[mask] - d[mask].mean()) / (d[mask].std() + 1e-8)
            d[~mask] = 0
        return data, sl

    @torch.no_grad()
    def __call__(self, vol):
        data, sl = self.inputs(vol)
        seg, _ = self.net.predict_3D(
            data, do_mirroring=self.mirror, mirror_axes=(0, 1, 2), use_sliding_window=True,
            step_size=0.5, patch_size=self.patch, use_gaussian=True, pad_border_mode="constant",
            pad_kwargs={"constant_values": 0}, all_in_gpu=False, verbose=False,
            mixed_precision=self.device == "cuda")
        out = np.zeros(vol.shape, bool)
        out[sl] = seg > 0
        return out


MODELS = {"sammed3d": SAMMed3DModel, "nninteractive": NNInteractiveModel,
          "brainsegfounder": BrainSegFounderModel, "swinunetr": SwinUNETRBraTS21Model,
          "nnunet": NNUNetV1Model}


# --------------------------------------------------------------------- data
def read_manifest(path):
    root = os.path.dirname(os.path.abspath(path))
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["file"] = os.path.join(root, r["file"])
    return rows


def load_case(row, raw):
    with np.load(row["file"]) as z:
        vol = z["flair_raw"] if raw else z["image"][FLAIR]
        others = z["image"][1:]  # T1w, T1gd, T2w, 8-bit, for multi-sequence models
        gt = z["label"] > 0
        bbox, affine = z["bbox"], z["affine"]
    # The crop's own affine: shift the origin to its first (x, y, z) voxel.
    shift = np.eye(4)
    shift[:3, 3] = [bbox[2, 0], bbox[1, 0], bbox[0, 0]]
    return {"vol": vol, "gt": gt, "affine_crop": affine @ shift, "others": others,
            "pid": row["pid"]}


# --------------------------------------------------------------------- probe
def probe(model, rows, *, dataset, name, steps=STEPS, writer=None, fh=None, skip=()):
    clip = None if model.raw else (0, 255)
    for i, row in enumerate(rows):
        if row["pid"] in skip:
            continue
        case = load_case(row, model.raw)
        vol, gt = case["vol"], case["gt"]
        if gt.sum() == 0:
            continue
        regs, k = regions(gt)
        sd = brain_sd(vol)
        nat = boundary_step(vol.astype(np.float32), gt, sd)
        inside = box_mask(box_of(gt), gt.shape)
        model.prepare(case)
        clean = model(vol.astype(np.float32))

        def write(rname, reg, s, edge, img, pred):
            writer.writerow({
                "dataset": dataset, "model": name, "fold": "",
                "slice_id": row["pid"], "pid": row["pid"],
                "region": rname, "step": s, "edge": edge, "k": k,
                "natural_step": nat, "painted_step": boundary_step(img, reg, sd),
                "dice_gt": round(dice(pred, gt), 5),
                "dice_region": round(dice(pred, reg), 5),
                "dice_region_box": round(dice(pred & inside, reg & inside), 5),
                "pred_px": int(pred.sum()), "gt_px": int(gt.sum()),
                "region_px": int(reg.sum()),
                "pred_out_box_px": int((pred & ~inside).sum()),
                "region_out_box_px": int((reg & ~inside).sum())})

        for rname in REGIONS:
            reg = regs[rname]
            if reg.sum() == 0:
                continue
            write(rname, reg, 0.0, "none", vol.astype(np.float32), clean)
            for s in steps:
                if s == 0:
                    continue
                for edge in EDGES:
                    img = paint(vol, reg, s, sd, edge, k, clip)
                    write(rname, reg, s, edge, img, model(img))
        if fh is not None:
            fh.flush()
        print(f"  {dataset}/{name}: {i + 1}/{len(rows)} {row['pid']}", flush=True)


def resume_rows(path):
    """Rows of a partial CSV worth keeping, and the cases they finish.

    A run writes a case's rows as it goes and flushes when the case ends, so a
    killed run can leave the last case half-written: its rows are dropped and
    the case is run again. A file with another header is refused, not mixed.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return [], set()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f"{path}: header differs from this script's; not resuming")
        rows = list(reader)
    if not rows:
        return [], set()
    last = rows[-1]["pid"]
    kept = [r for r in rows if r["pid"] != last]
    return kept, {r["pid"] for r in kept}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="brats3d", help="label written to the CSV")
    ap.add_argument("--manifest", default="data/brats3d/manifest.csv")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--limit", type=int, help="first N cases only (smoke test)")
    ap.add_argument("--sample", type=int,
                    help="a seeded random subset of N cases (after --limit), kept in manifest order")
    ap.add_argument("--seed", type=int, default=0, help="seed for --sample")
    ap.add_argument("--mirror", action="store_true",
                    help="nnU-Net only: test-time mirroring over all three axes (8x the cost)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="keep the finished cases already in --out and run only the rest")
    args = ap.parse_args(argv)

    rows = read_manifest(args.manifest)[: args.limit]
    if args.sample:
        keep = set(np.random.default_rng(args.seed).choice(len(rows), args.sample, replace=False))
        rows = [r for i, r in enumerate(rows) if i in keep]
    if args.mirror and args.model != "nnunet":
        ap.error("--mirror applies to --model nnunet only")
    model = MODELS[args.model](mirror=True) if args.mirror else MODELS[args.model]()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    kept, done = resume_rows(args.out) if args.resume else ([], set())
    if done:
        print(f"resuming {args.out}: {len(done)} cases kept, the last partial one rerun", flush=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(kept)
        fh.flush()
        probe(model, rows, dataset=args.dataset, name=args.model, writer=writer, fh=fh,
              skip=done)
    print("wrote", args.out)


if __name__ == "__main__":
    sys.exit(main())
