"""Convert MSD Task01_BrainTumour (BraTS 2016/17) into 2D FLAIR slice pairs.

The Medical Segmentation Decathlon re-released 484 labelled BraTS cases under
CC BY-SA 4.0, downloadable without registration:
https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar

Each case is a 4D NIfTI (FLAIR, T1w, T1gd, T2w; 240 x 240 x 155) plus a label
volume (1 oedema, 2 non-enhancing tumour, 3 enhancing tumour). We keep FLAIR
and the whole-tumour mask (label > 0), the region FLAIR shows, which is also
the modality of the TCGA-LGG set.

Per case we take three axial slices: the one with the largest tumour area and
the ones at the 25th and 75th percentile of the tumour's axial extent. FLAIR
is scaled to 8 bits per volume, using the 0.5 and 99.5 percentiles of brain
(non-zero) voxels, so every slice of a case shares one intensity mapping.

Reads the tar in place; nothing is unpacked to disk.
"""

import argparse
import csv
import gzip
import json
import os
import tarfile

import cv2
import numpy as np

FLAIR = 0
MIN_TUMOUR_PX = 100


def load_nifti(tar, member):
    import nibabel as nib  # only needed for the conversion itself
    raw = tar.extractfile(member).read()
    return np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(raw)).dataobj)


def to_u8(volume):
    brain = volume[volume > 0]
    lo, hi = np.percentile(brain, [0.5, 99.5])
    out = np.clip((volume - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    out[volume <= 0] = 0
    return out.astype(np.uint8)


def pick_slices(wt):
    """{tag: z} for the max-area slice and the 25th/75th percentile slices."""
    areas = wt.sum(axis=(0, 1))
    zs = np.flatnonzero(areas >= MIN_TUMOUR_PX)
    if zs.size == 0:
        return {}
    picks = {"max": int(np.argmax(areas)),
             "q25": int(zs[int(0.25 * (zs.size - 1) + 0.5)]),   # round half up,
             "q75": int(zs[int(0.75 * (zs.size - 1) + 0.5)])}   # not to even
    seen, out = set(), {}
    for tag, z in picks.items():
        if z not in seen:
            seen.add(z)
            out[tag] = z
    return out


def axial(volume, z):
    # Rotate so anterior is up, as radiologists view it; models don't care.
    return np.ascontiguousarray(np.rot90(volume[:, :, z]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tar", required=True)
    ap.add_argument("--out", default="data/brats",
                    help="where images/ and masks/ go (gitignored under data/brats)")
    ap.add_argument("--manifest", default="data/brats/manifest.csv")
    args = ap.parse_args(argv)

    tar = tarfile.open(args.tar)
    members = {m.name.lstrip("./"): m for m in tar.getmembers()
               if not os.path.basename(m.name).startswith("._")}
    meta = json.load(tar.extractfile(members["Task01_BrainTumour/dataset.json"]))
    assert meta["modality"][str(FLAIR)] == "FLAIR", meta["modality"]

    for sub in ("images", "masks"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    os.makedirs(os.path.dirname(args.manifest), exist_ok=True)

    def rel(sub, sid):  # manifest paths resolve against the manifest's folder
        return os.path.relpath(os.path.join(args.out, sub, sid + ".png"),
                               os.path.dirname(os.path.abspath(args.manifest)))

    rows = []
    for entry in meta["training"]:
        case = os.path.basename(entry["image"]).replace(".nii.gz", "")
        label = load_nifti(tar, members["Task01_BrainTumour/" + entry["label"].lstrip("./")])
        wt = (label > 0).astype(np.uint8)
        picks = pick_slices(wt)
        if not picks:
            print(f"{case}: no slice with >= {MIN_TUMOUR_PX} tumour px, skipped")
            continue
        flair = to_u8(load_nifti(tar, members["Task01_BrainTumour/" + entry["image"].lstrip("./")])[..., FLAIR])
        for tag, z in picks.items():
            sid = f"{case}_z{z:03d}"
            img, msk = axial(flair, z), axial(wt, z) * 255
            cv2.imwrite(os.path.join(args.out, "images", sid + ".png"), img)
            cv2.imwrite(os.path.join(args.out, "masks", sid + ".png"), msk)
            rows.append({"slice_id": sid, "pid": case, "z": z, "pick": tag,
                         "image": rel("images", sid), "mask": rel("masks", sid),
                         "height": img.shape[0], "width": img.shape[1],
                         "tumor_pixels": int((msk > 0).sum())})
        print(f"{case}: {len(picks)} slices", flush=True)

    with open(args.manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} slices from {len({r['pid'] for r in rows})} cases -> {args.manifest}")


if __name__ == "__main__":
    main()
