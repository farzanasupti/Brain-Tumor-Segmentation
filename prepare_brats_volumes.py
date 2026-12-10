"""Convert MSD Task01_BrainTumour (BraTS 2016/17) into compact 3D volumes.

The 3D decoy-step probe (foundation_probe_3d.py) needs whole volumes, and the
7.6 GB tar does not fit on the laptop beside everything else. So this script
reads the tar as a stream (from a file or stdin, e.g. `curl ... | python
prepare_brats_volumes.py --tar -`) and keeps per case:

  data/brats3d/<case>.npz
    image  uint8 4 x Z x Y x X, the four sequences (FLAIR, T1w, T1gd, T2w, in
           the MSD channel order), cropped to the brain's bounding box
    flair_raw  int16 (or float32 if not integral) Z x Y x X, FLAIR as stored
           in the MSD file, same crop: for models that normalise intensities
           themselves (nnInteractive asks for raw input, never 8-bit)
    label  uint8 Z x Y x X, the MSD labels (1 oedema, 2 non-enhancing tumour,
           3 enhancing tumour), same crop
    bbox   int 3 x 2, the crop in the original 240 x 240 x 155 grid
    spacing float 3, voxel size in mm, (z, y, x) (1 mm isotropic for MSD Task01)
    affine float 4 x 4, the NIfTI affine of the uncropped (x, y, z) volume, for
           models that reorient to RAS before inference

Each sequence is scaled to 8 bits on its own, with the 0.5 and 99.5
percentiles of brain (non-zero) voxels, as prepare_brats_msd.py does for the
2D slices; voxels outside the brain stay 0. Axes are reordered from NIfTI's
(x, y, z) to (z, y, x).

The tar may list all images before any label, and 484 images do not fit in
memory, so each image is written as soon as it is read and its label is added
to the file when it arrives (a label that comes first is held as its small
compressed bytes). A manifest (data/brats3d/manifest.csv) records each case.
"""

import argparse
import csv
import gzip
import os
import sys
import tarfile

import numpy as np

SEQUENCES = ("FLAIR", "T1w", "T1gd", "T2w")
FLAIR = 0


def nifti(raw):
    import nibabel as nib
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    return (np.asanyarray(img.dataobj), tuple(float(v) for v in img.header.get_zooms()[:3]),
            img.affine)


def to_u8(volume):
    brain = volume[volume > 0]
    if brain.size == 0:
        return np.zeros(volume.shape, np.uint8)
    lo, hi = np.percentile(brain, [0.5, 99.5])
    out = np.clip((volume - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    out[volume <= 0] = 0
    return np.round(out).astype(np.uint8)


def brain_bbox(vol4):
    """(3, 2) [lo, hi) per axis of voxels non-zero in any sequence."""
    any_ = (vol4 > 0).any(axis=0)
    out = []
    for ax in range(3):
        idx = np.flatnonzero(any_.any(axis=tuple(a for a in range(3) if a != ax)))
        out.append((int(idx[0]), int(idx[-1]) + 1))
    return np.array(out)


def crop(vol, bbox):
    (z0, z1), (y0, y1), (x0, x1) = bbox
    return vol[..., z0:z1, y0:y1, x0:x1]


def zyx(vol):
    """NIfTI (x, y, z[, c]) -> ([c,] z, y, x)."""
    if vol.ndim == 4:
        return np.ascontiguousarray(np.transpose(vol, (3, 2, 1, 0)))
    return np.ascontiguousarray(np.transpose(vol, (2, 1, 0)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tar", required=True, help="Task01_BrainTumour.tar, or - for stdin")
    ap.add_argument("--out", default="data/brats3d")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    src = sys.stdin.buffer if args.tar == "-" else open(args.tar, "rb")
    written, pending, rows = set(), {}, []   # pending: case -> raw label bytes

    def path(case):
        return os.path.join(args.out, case + ".npz")

    def add_label(case, raw):
        with np.load(path(case)) as z:
            data = dict(z)
        lab = crop(zyx(nifti(raw)[0]).astype(np.uint8), data["bbox"])
        np.savez_compressed(path(case), label=lab, **data)
        wt = lab > 0
        rows.append({"pid": case, "file": case + ".npz", "shape": "x".join(map(str, lab.shape)),
                     "tumour_voxels": int(wt.sum()), "et_voxels": int((lab == 3).sum())})
        print(f"{case}: {lab.shape} tumour {int(wt.sum())}", flush=True)

    with tarfile.open(fileobj=src, mode="r|") as tar:
        for m in tar:
            name = m.name.lstrip("./")
            base = os.path.basename(name)
            if not m.isfile() or base.startswith("._") or not base.endswith(".nii.gz"):
                continue
            kind = name.split("/")[-2]
            if kind not in ("imagesTr", "labelsTr"):
                continue  # imagesTs has no labels
            case = base[: -len(".nii.gz")]
            raw = tar.extractfile(m).read()
            if kind == "imagesTr":
                vol, zoom, affine = nifti(raw)
                vol = zyx(vol)
                u8 = np.stack([to_u8(c) for c in vol])
                bbox = brain_bbox(u8)
                flair = crop(vol[FLAIR], bbox)
                del vol
                if np.array_equal(flair, np.round(flair)) and np.abs(flair).max() < 32768:
                    flair = flair.astype(np.int16)
                else:
                    flair = flair.astype(np.float32)
                np.savez_compressed(path(case), image=crop(u8, bbox), flair_raw=flair, bbox=bbox,
                                    spacing=np.array(zoom[::-1], np.float32), affine=affine)
                written.add(case)
                if case in pending:
                    add_label(case, pending.pop(case))
            elif case in written:
                add_label(case, raw)
            else:
                pending[case] = raw

    left = sorted(set(pending) | (written - {r["pid"] for r in rows}))
    if left:
        print("unpaired cases:", left)
    rows.sort(key=lambda r: r["pid"])
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cases -> {args.out}")


if __name__ == "__main__":
    main()
