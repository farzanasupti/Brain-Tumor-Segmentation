"""Tests for threshold_control.py. Run: python test_threshold_control.py

Synthetic images only; no checkpoints and no GPU.
"""
import os
import tempfile

import cv2
import numpy as np

import foundation_probe as fp
import threshold_control as tc
import threshold_control_3d as tc3
from test_foundation_probe import scene


def otsu_matches_opencv():
    g, _ = scene()
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert np.array_equal(g > tc.otsu_threshold(g.ravel()), g > t)


def masks_stay_inside_the_box():
    g, m = scene()
    inside = fp.box_mask(fp.box_of(m), m.shape)
    for rule, p in tc.predict(g, inside, {0.5: 107.0}).items():
        assert not (p & ~inside).any(), rule


def a_pixel_rule_scores_a_positive_shell_effect():
    """The reason for the control: thresholding alone gives sharp > feathered."""
    g, m = scene(noise=0)
    with tempfile.TemporaryDirectory() as d:
        row = dict(slice_id="s", pid="p", image=os.path.join(d, "i.png"), mask=os.path.join(d, "m.png"))
        cv2.imwrite(row["image"], g)
        cv2.imwrite(row["mask"], m.astype(np.uint8) * 255)
        rows = tc.run_slice(("synthetic", row))
    assert len(rows) == 3 * 3 * (2 * len(tc.FRACS) + 1), len(rows)
    # The full 1.5 SD step (about 6 grey levels) passes this cut (about 5); the
    # ramp's half-height at the border does not.
    e = [r["effect"] for r in rows
         if (r["region"], r["rule"], r["step"]) == ("shell", "pixel_0.35", 1.5)]
    assert len(e) == 1 and e[0] > 0, e


def cropping_a_volume_changes_nothing():
    rng = np.random.default_rng(0)
    zz, yy, xx = np.mgrid[:80, :90, :84]
    m = (zz - 30) ** 2 + (yy - 45) ** 2 + (xx - 60) ** 2 <= 12 ** 2
    v = np.clip(rng.normal(100, 8, m.shape) + 25 * m, 1, 255).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "v.npz")
        np.savez(f, image=np.stack([v] * 4), flair_raw=v.astype(np.int16) * 3, label=m.astype(np.uint8),
                 bbox=np.zeros((3, 2), int), affine=np.eye(4))
        job = ("synthetic", dict(pid="p", file=f))
        a, b = tc3.run_case(job), tc3.run_case(job, crop=False)
        assert a == b and len(a) == 9 * 13, len(a)


if __name__ == "__main__":
    tests = (otsu_matches_opencv, masks_stay_inside_the_box, a_pixel_rule_scores_a_positive_shell_effect,
             cropping_a_volume_changes_nothing)
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} passed")
