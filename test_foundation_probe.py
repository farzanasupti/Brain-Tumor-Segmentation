"""Tests for foundation_probe.py and prepare_brats_msd.py. Run: python test_foundation_probe.py

Synthetic images only; no checkpoints and no GPU.
"""

import csv
import io

import numpy as np

import foundation_probe as fp
from prepare_brats_msd import pick_slices, to_u8

RESULTS = []


def test(fn):
    RESULTS.append(fn)
    return fn


def disk(h=96, w=96, cy=48, cx=48, r=16):
    yy, xx = np.mgrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def scene(r=16, noise=3.0):
    """A textured grey image with a faintly brighter disk as the 'tumour'."""
    rng = np.random.default_rng(0)
    m = disk(r=r)
    g = rng.normal(100, noise, m.shape) if noise else np.full(m.shape, 100.0)
    g[m] += 15
    return np.clip(g, 0, 255).astype(np.uint8), m


@test
def regions_nest_core_inside_true_inside_shell():
    _, m = scene()
    regs, k = fp.regions(m)
    assert k == max(2, round(0.25 * np.sqrt(m.sum() / np.pi))), k
    assert (regs["core"] & ~m).sum() == 0
    assert (m & ~regs["shell"]).sum() == 0
    assert regs["core"].sum() < m.sum() < regs["shell"].sum()


@test
def margin_is_at_least_two_pixels_for_tiny_tumours():
    m = disk(r=2)
    assert fp.margin_k(m) == 2


@test
def paint_adds_step_in_sd_units_only_inside_region():
    g, m = scene()
    out = fp.paint(g, m, 1.0)
    diff = out.astype(int) - g.astype(int)
    assert (diff[~m] == 0).all()
    assert abs(diff[m].mean() - g.std()) < 1.0, (diff[m].mean(), g.std())
    assert fp.paint(g, m, 0.0) is g


@test
def feathered_step_keeps_the_peak_but_softens_the_edge():
    g, m = scene(noise=0)
    regs, k = fp.regions(m)
    m = regs["shell"]        # flat at its boundary, so any step there is painted
    assert float(fp.natural_step(g, m)) == 0.0
    sharp, soft = fp.paint(g, m, 1.0, "sharp", k), fp.paint(g, m, 1.0, "feather", k)
    centre = (48, 48)
    assert abs(int(sharp[centre]) - int(soft[centre])) <= 1   # same peak shift
    step_sharp = float(fp.natural_step(sharp, m))
    step_soft = float(fp.natural_step(soft, m))
    assert step_soft < 0.7 * step_sharp, (step_sharp, step_soft)
    try:
        fp.paint(g, m, 1.0, "fuzzy")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown edge accepted")


@test
def clean_reference_is_written_once_per_region():
    oracle = lambda img, box: scene()[1]
    rows = run_probe(oracle)
    none = [r for r in rows if r["edge"] == "none"]
    assert len(none) == len(fp.REGIONS) and all(float(r["step"]) == 0 for r in none)


@test
def summary_edge_contrast_is_sharp_minus_feather_per_slice():
    import probe_summary as ps
    base = dict(dataset="d", model="m", fold="0", region="shell", step="1.0")
    rows = [dict(base, slice_id="a", pid="p", edge="sharp", dice_gt="0.5", dice_region="0.9"),
            dict(base, slice_id="a", pid="p", edge="feather", dice_gt="0.7", dice_region="0.6"),
            dict(base, slice_id="b", pid="q", edge="sharp", dice_gt="0.4", dice_region="0.8")]
    out = ps.edge_contrast(rows)
    assert list(out) == [("d", "m", "shell", 1.0)]
    (dg, dr), = out[("d", "m", "shell", 1.0)]["p"]
    assert abs(dg + 0.2) < 1e-9 and abs(dr - 0.3) < 1e-9
    assert "q" not in out[("d", "m", "shell", 1.0)]      # unpaired slice dropped


@test
def box_mask_covers_pixel_centres_inside_the_box():
    inside = fp.box_mask(np.array([1.5, 2.0, 4.0, 3.0]), (6, 6))
    assert inside.sum() == 3 * 2                       # x 2..4, y 2..3
    assert inside[2, 2] and inside[3, 4] and not inside[2, 1] and not inside[4, 2]


@test
def spill_is_measured_against_the_tumour_box_for_every_model():
    _, m = scene()
    regs, _ = fp.regions(m)
    inside = fp.box_mask(fp.box_of(m), m.shape)
    shell = regs["shell"]
    expected_cap = int((shell & ~inside).sum())
    assert expected_cap > 0          # the shell pokes out of the tumour box
    follower = lambda img, box: shell        # always predicts the shell
    for needs_box in (False, True):
        rows = run_probe(follower, needs_box=needs_box)
        r = next(r for r in rows if r["region"] == "shell" and r["edge"] == "none")
        assert int(r["pred_out_box_px"]) == expected_cap
        assert int(r["region_out_box_px"]) == expected_cap
        assert float(r["dice_region_box"]) == 1.0 and float(r["dice_region"]) == 1.0
        t = next(r for r in rows if r["region"] == "true" and r["edge"] == "none")
        assert int(t["region_out_box_px"]) == 0


@test
def summary_spill_and_box_metric():
    import probe_summary as ps
    base = dict(dataset="d", model="m", fold="0", region="shell", slice_id="a",
                pid="p", dice_gt="0.8", pred_px="100", region_px="200",
                pred_out_box_px="25", region_out_box_px="50")
    rows = [dict(base, step="0.0", edge="none", dice_region="0.5", dice_region_box="0.6"),
            dict(base, step="1.0", edge="sharp", dice_region="0.9", dice_region_box="0.7")]
    sp = ps.spill(rows)
    assert sp[("d", "m", "shell", 1.0, "sharp")]["p"] == [(0.25, 0.25)]
    _, g = ps.paired(rows, "dice_region_box")
    (dg, dr), = g[("d", "m", "shell", 1.0, "sharp")]["p"]
    assert abs(dg) < 1e-9 and abs(dr - 0.1) < 1e-9


@test
def paint_clips_to_eight_bits():
    g = np.full((8, 8), 250, np.uint8)
    g[0, 0] = 0
    out = fp.paint(g, np.ones((8, 8), bool), 10.0)
    assert out.dtype == np.uint8 and out.max() == 255


@test
def box_has_five_percent_margin_and_stays_in_image():
    m = np.zeros((50, 50), bool)
    m[10:30, 20:40] = True     # 20 x 20
    x0, y0, x1, y1 = fp.box_of(m)
    assert (x0, y0, x1, y1) == (19.0, 9.0, 40.0, 30.0), (x0, y0, x1, y1)
    m[:, :] = True
    assert tuple(fp.box_of(m)) == (0.0, 0.0, 49.0, 49.0)


@test
def dice_edge_cases():
    a = np.zeros((4, 4), bool)
    assert fp.dice(a, a) == 1.0
    b = a.copy(); b[0, 0] = True
    assert fp.dice(a, b) == 0.0 and fp.dice(b, b) == 1.0


def run_probe(model, needs_box=False, noise=3.0):
    g, m = scene(noise=noise)
    path = "/tmp/_unused"
    rows = [{"slice_id": "s1", "pid": "p1"}]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fp.FIELDS)
    w.writeheader()
    orig = fp.load
    fp.load = lambda row: (g, m)
    try:
        fp.probe(model, rows, dataset="syn", name="m", writer=w, needs_box=needs_box)
    finally:
        fp.load = orig
    return list(csv.DictReader(io.StringIO(buf.getvalue())))


@test
def an_edge_follower_moves_to_the_decoy_and_an_oracle_does_not():
    _, m = scene()
    # noise-free scene; the follower marks everything brighter than background,
    # so it traces whatever edge is painted
    follower = lambda img, box: img > 100.5
    oracle = lambda img, box: m
    rows = run_probe(follower, noise=0)
    assert len(rows) == len(fp.REGIONS) * (1 + len(fp.EDGES) * (len(fp.STEPS) - 1))
    shell = {float(r["step"]): r for r in rows
             if r["region"] == "shell" and r["edge"] in ("none", "sharp")}
    assert float(shell[1.5]["dice_region"]) > float(shell[0.0]["dice_region"])
    assert float(shell[1.5]["dice_region"]) > 0.95
    for r in run_probe(oracle):
        assert float(r["dice_gt"]) == 1.0


@test
def box_prompt_is_the_tumour_box_for_every_region_and_step():
    seen = []
    _, m = scene()

    def model(img, box):
        seen.append(tuple(box))
        return m
    run_probe(model, needs_box=True)
    assert len(set(seen)) == 1 and seen[0] == tuple(fp.box_of(m))


@test
def brats_slice_picks_are_max_and_quartiles_without_duplicates():
    wt = np.zeros((20, 20, 10), np.uint8)
    for z, side in zip(range(2, 9), [10, 11, 12, 14, 12, 11, 10]):
        wt[:side, :side, z] = 1
    assert pick_slices(wt) == {"max": 5, "q25": 4, "q75": 7}, pick_slices(wt)
    tiny = np.zeros((20, 20, 3), np.uint8)
    tiny[:5, :5, 1] = 1                       # 25 px < MIN_TUMOUR_PX
    assert pick_slices(tiny) == {}


@test
def brats_scaling_keeps_background_black_and_uses_brain_percentiles():
    v = np.zeros((10, 10, 2), np.float32)
    v[2:8, 2:8] = np.linspace(1, 1000, 72).reshape(6, 6, 2)
    u = to_u8(v)
    assert u.dtype == np.uint8 and (u[v <= 0] == 0).all()
    assert u[v > 0].max() == 255 and u[v > 0].min() == 0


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
