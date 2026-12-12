"""Tests for foundation_probe_3d.py and prepare_brats_volumes.py.

Run: python test_foundation_probe_3d.py. Synthetic volumes only; no
checkpoints and no GPU.
"""

import gzip
import io
import os
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

import foundation_probe_3d as fp

RESULTS = []
HERE = os.path.dirname(os.path.abspath(__file__))


def test(fn):
    RESULTS.append(fn)
    return fn


def ball(shape=(48, 56, 64), c=(24, 28, 32), r=10):
    zz, yy, xx = np.ogrid[tuple(slice(0, n) for n in shape)]
    return (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r ** 2


def scene(r=10):
    rng = np.random.default_rng(0)
    m = ball(r=r)
    v = rng.normal(100, 3, m.shape)
    v[m] += 15
    return v.astype(np.float32), m


@test
def regions_nest_and_margin_follows_equivalent_radius():
    _, m = scene()
    regs, k = fp.regions(m)
    r = (3 * m.sum() / (4 * np.pi)) ** (1 / 3)
    assert k == max(2, round(0.25 * r)) == 2, k
    assert (regs["core"] & ~m).sum() == 0
    assert (m & ~regs["shell"]).sum() == 0
    assert regs["core"].sum() < m.sum() < regs["shell"].sum()


@test
def core_and_shell_are_erosion_and_dilation_by_a_ball_of_k():
    from scipy import ndimage
    m = ball(r=13) | ball(c=(24, 28, 46), r=6)  # not a sphere, so k > 2 and shape matters
    regs, k = fp.regions(m)
    assert k == 3, k
    se = ball(shape=(2 * k + 1,) * 3, c=(k, k, k), r=k)
    assert np.array_equal(regs["core"], ndimage.binary_erosion(m, se))
    assert np.array_equal(regs["shell"], ndimage.binary_dilation(m, se))


@test
def paint_adds_step_in_sd_units_only_inside_region():
    v, m = scene()
    sd = fp.brain_sd(v)
    out = fp.paint(v, m, 1.0, sd)
    d = out - v
    assert np.allclose(d[~m], 0) and np.allclose(d[m], sd)
    assert np.array_equal(fp.paint(v, m, 0.0, sd), v)


@test
def feather_keeps_peak_and_softens_the_edge():
    v, m = scene(r=12)
    sd = fp.brain_sd(v)
    regs, k = fp.regions(m)
    sharp = fp.paint(v, m, 1.0, sd, "sharp", k) - v
    soft = fp.paint(v, m, 1.0, sd, "feather", k) - v
    assert abs(soft[24, 28, 32] - sharp[24, 28, 32]) < 0.05 * sd  # centre: same shift
    assert fp.boundary_step(v + soft, m, sd) < fp.boundary_step(v + sharp, m, sd)


@test
def paint_clips_for_8_bit_inputs():
    v = np.full((10, 10, 10), 250, np.uint8)
    m = np.zeros(v.shape, bool)
    m[3:6, 3:6, 3:6] = True
    out = fp.paint(v, m, 1.0, 20.0, clip=(0, 255))
    assert out.max() == 255 and out[~m].max() == 250


@test
def sharp_step_raises_boundary_step_by_s():
    v, m = scene()
    sd = fp.brain_sd(v)
    base = fp.boundary_step(v, m, sd)
    painted = fp.boundary_step(fp.paint(v, m, 1.5, sd), m, sd)
    assert abs(painted - base - 1.5) < 1e-3, (base, painted)


@test
def box_covers_tumour_with_margin_and_clips_to_volume():
    m = np.zeros((20, 30, 40), bool)
    m[0:10, 5:15, 30:40] = True
    box = fp.box_of(m)
    assert box[0] == (0.0, 9.5) and box[1] == (4.5, 14.5) and box[2] == (29.5, 39.0), box
    inside = fp.box_mask(box, m.shape)
    assert (m & ~inside).sum() == 0
    assert inside[0:10, 5:15, 30:40].all() and not inside[10].any()


def nifti_gz(a):
    import nibabel as nib
    return gzip.compress(nib.Nifti1Image(a, np.diag([-1.0, -1.0, 1.0, 1.0])).to_bytes())


@test
def prepare_volumes_streams_pairs_in_either_order():
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print("    (skipped: needs nibabel)")
        return
    rng = np.random.default_rng(0)
    img = np.zeros((40, 30, 20, 4), np.float32)
    img[5:35, 4:26, 3:17] = rng.integers(1, 500, (30, 22, 14, 4))
    lab = np.zeros((40, 30, 20), np.uint8)
    lab[10:20, 10:15, 5:9] = 2
    lab[12:14, 11:13, 6] = 3
    with tempfile.TemporaryDirectory() as tmp:
        tpath = os.path.join(tmp, "t.tar")
        with tarfile.open(tpath, "w") as t:
            for name, a in [("imagesTr/BRATS_001", img), ("labelsTr/BRATS_001", lab),
                            ("labelsTr/BRATS_002", lab), ("imagesTr/BRATS_002", img),
                            ("imagesTs/BRATS_900", img)]:
                d = nifti_gz(a)
                ti = tarfile.TarInfo(f"Task01_BrainTumour/{name}.nii.gz")
                ti.size = len(d)
                t.addfile(ti, io.BytesIO(d))
        out = os.path.join(tmp, "out")
        with open(tpath, "rb") as fh:
            subprocess.run([sys.executable, os.path.join(HERE, "prepare_brats_volumes.py"),
                            "--tar", "-", "--out", out], stdin=fh, check=True,
                           capture_output=True)
        assert sorted(os.listdir(out)) == ["BRATS_001.npz", "BRATS_002.npz", "manifest.csv"]
        for case in ("BRATS_001", "BRATS_002"):
            z = np.load(os.path.join(out, case + ".npz"))
            b = z["bbox"]
            assert z["image"].shape == (4, 14, 22, 30) and z["image"].dtype == np.uint8
            assert z["flair_raw"].dtype == np.int16
            raw = img[..., 0].transpose(2, 1, 0)[b[0, 0]:b[0, 1], b[1, 0]:b[1, 1], b[2, 0]:b[2, 1]]
            assert np.array_equal(z["flair_raw"], raw)
            assert (z["label"] > 0).sum() == (lab > 0).sum()
            assert z["affine"][0, 0] == -1.0
            row = fp.read_manifest(os.path.join(out, "manifest.csv"))[int(case[-1]) - 1]
            c = fp.load_case(row, raw=True)
            # crop affine: voxel (0, 0, 0) of the crop is voxel bbox-start of the original
            start = np.array([b[2, 0], b[1, 0], b[0, 0], 1.0])
            assert np.allclose(c["affine_crop"] @ [0, 0, 0, 1], z["affine"] @ start)


@test
def brainsegfounder_inputs_follow_their_channel_order_axes_and_zscore():
    m = fp.BrainSegFounderModel.__new__(fp.BrainSegFounderModel)
    rng = np.random.default_rng(0)
    shape = (5, 6, 7)  # z, y, x
    flair, t1w, t1gd, t2w = (rng.uniform(1, 100, shape).astype(np.float32) for _ in range(4))
    for a in (flair, t1w, t1gd, t2w):
        a[0] = 0  # background stays 0 and is left out of the statistics
    m.prepare({"others": np.stack([t1w, t1gd, t2w])})
    x = m.inputs(flair)
    assert x.shape == (1, 4, 7, 6, 5), x.shape
    for c, src in enumerate((flair, t1gd, t1w, t2w)):  # FLAIR, T1ce, T1, T2
        nz = src != 0
        want = (src[nz] - src[nz].mean()) / src[nz].std()
        got = x[0, c].numpy().transpose(2, 1, 0)
        assert np.allclose(got[nz], want, atol=1e-5), c
        assert (got[~nz] == 0).all(), c


@test
def brainsegfounder_merging_reproduces_monai_a23c7f54_order():
    import torch
    from monai.networks.nets.swin_unetr import PatchMerging
    old, new = fp._patch_merging_a23c7f54()(dim=1), PatchMerging(dim=1)
    for layer in (old, new):  # expose the raw concatenation
        layer.norm, layer.reduction = torch.nn.Identity(), torch.nn.Identity()
    x = torch.arange(8.0).reshape(1, 2, 2, 2, 1)  # value = 4 d + 2 h + w
    assert old(x).flatten().tolist() == [0, 4, 2, 1, 5, 2, 1, 7]  # x5 = x2, x6 = x3
    assert new(x).flatten().tolist() == [0, 4, 2, 1, 6, 5, 3, 7]


@test
def brainsegfounder_runs_end_to_end_and_returns_a_zyx_mask():
    m = fp.BrainSegFounderModel(ckpt=None, device="cpu")  # untrained net: shapes only
    m.roi, m.overlap = 64, 0.25
    vol = np.random.default_rng(1).uniform(0, 50, (40, 48, 56)).astype(np.float32)
    m.prepare({"others": np.stack([vol, vol, vol])})
    pred = m(vol)
    assert pred.shape == vol.shape and pred.dtype == bool, (pred.shape, pred.dtype)


@test
def chunked_window_attention_matches_monai_exactly():
    import torch
    from monai.networks.nets import SwinUNETR
    torch.manual_seed(0)
    kw = dict(in_channels=4, out_channels=3, feature_size=12, depths=(2, 2, 2, 2),
              num_heads=(3, 6, 12, 24))
    ref = SwinUNETR(**kw).eval()
    chunked = SwinUNETR(**kw).eval()
    chunked.load_state_dict(ref.state_dict())
    fp._chunk_window_attention(chunked, chunk=5)  # odd chunk: crosses mask period
    x = torch.randn(2, 4, 64, 64, 64)  # batch 2: shift mask must repeat per sample
    with torch.no_grad():
        a, b = ref(x), chunked(x)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


@test
def swinunetr_baseline_shares_brainsegfounder_inference():
    assert fp.MODELS["swinunetr"].__mro__[1] is fp.BrainSegFounderModel
    m = fp.MODELS["swinunetr"](ckpt=None, device="cpu")
    assert (m.roi, m.overlap) == (128, 0.6)
    merge = m.model.swinViT.layers1[0].downsample
    assert type(merge).__name__ == "PatchMergingA23C7F54", type(merge)


@test
def nnunet_folds_are_nnunet_v1s_seeded_five_fold_split():
    keys = [f"BRATS_{i:03d}" for i in range(484, 0, -1)]  # order must not matter
    folds = fp.nnunet_v1_folds(keys)
    assert folds == fp.nnunet_v1_folds(sorted(keys))
    sizes = sorted(np.bincount(list(folds.values())).tolist())
    assert sizes == [96, 97, 97, 97, 97], sizes
    from sklearn.model_selection import KFold  # what do_split does, written out
    _, val0 = next(KFold(5, shuffle=True, random_state=12345).split(np.sort(keys)))
    assert {k for k, f in folds.items() if f == 0} == set(np.sort(keys)[val0])


@test
def nnunet_inputs_crop_to_filled_nonzero_union_and_zscore_inside():
    m = fp.NNUNetV1Model.__new__(fp.NNUNetV1Model)
    rng = np.random.default_rng(2)
    vol = np.zeros((10, 12, 14), np.float32)
    vol[2:8, 3:9, 4:11] = rng.uniform(5, 50, (6, 6, 7))
    vol[4, 5, 6] = 0  # an interior hole: filled, so normalised like brain
    others = np.zeros((3,) + vol.shape, np.float32)
    others[:, 2:8, 3:9, 4:12] = rng.uniform(1, 9, (3, 6, 6, 8))  # one column wider
    m.others = others
    data, sl = m.inputs(vol)
    assert sl == (slice(2, 8), slice(3, 9), slice(4, 12)), sl
    assert data.shape == (4, 6, 6, 8)
    mask = np.ones((6, 6, 8), bool)  # union of non-zero, hole filled
    for c in range(4):
        d = data[c]
        assert abs(d[mask].mean()) < 1e-5 and abs(d[mask].std() - 1) < 1e-3, c
    flair = vol[sl]
    want = (flair - flair.mean()) / (flair.std() + 1e-8)
    assert np.allclose(data[0], want, atol=1e-5)


@test
def resume_keeps_finished_cases_and_drops_the_last_partial_one():
    import csv
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out.csv.part")
        assert fp.resume_rows(path) == ([], set())
        row = {f: "" for f in fp.FIELDS}
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fp.FIELDS)
            w.writeheader()
            for pid, n in (("A", 3), ("B", 2), ("C", 1)):
                w.writerows([dict(row, pid=pid)] * n)
        kept, done = fp.resume_rows(path)
        assert done == {"A", "B"}, done
        assert [r["pid"] for r in kept] == ["A"] * 3 + ["B"] * 2
        with open(path, "w") as fh:
            fh.write("other,header\n1,2\n")
        try:
            fp.resume_rows(path)
        except SystemExit:
            pass
        else:
            raise AssertionError("a foreign header was accepted")


if __name__ == "__main__":
    failed = 0
    for fn in RESULTS:
        try:
            fn()
            print(f"  pass  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except Exception as exc:
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed")
    raise SystemExit(1 if failed else 0)
