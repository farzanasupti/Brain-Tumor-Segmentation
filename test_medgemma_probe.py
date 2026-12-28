"""Tests for medgemma_probe.py that need no model: parsing, box geometry, readout, resume.

Run: python test_medgemma_probe.py
"""

import csv
import io
import os
import tempfile

import cv2
import numpy as np

import medgemma_probe as mp
from test_foundation_probe import scene

RESULTS = []


def test(fn):
    RESULTS.append(fn)
    return fn


@test
def parser_reads_json_blocks_bare_json_and_falls_back_to_four_numbers():
    a = 'Reasoning...\nFinal Answer: ```json[{"box_2d": [100, 200, 300, 400], "label": "tumor"}]```'
    assert mp.extract_boxes(a) == [{"box_2d": [100, 200, 300, 400], "label": "tumor"}]
    b = 'Final Answer: **[{"box_2d": [1, 2, 3, 4], "label": "x"}, {"box_2d": [5, 6, 7, 8], "label": "y"}]**'
    assert [x["box_2d"] for x in mp.extract_boxes(b)] == [[1, 2, 3, 4], [5, 6, 7, 8]]
    c = "Final Answer: the tumour is at [10, 20, 30, 40] roughly"
    assert mp.extract_boxes(c) == [{"box_2d": [10, 20, 30, 40], "label": mp.OBJECT}]
    assert mp.extract_boxes("Final Answer: I cannot see a tumour.") == []


@test
def normalised_boxes_map_to_original_pixels_through_the_square_padding():
    gray = np.zeros((100, 200), np.uint8)
    rgb, top, left = mp.pad_to_square(gray)
    assert rgb.shape == (200, 200, 3) and (top, left) == (50, 0)
    b = mp.to_pixels([250, 500, 750, 1000], 200, top, left)  # y in padded 50..150 -> 0..100
    assert np.allclose(b, [0, 100, 100, 200]), b
    assert np.allclose(mp.to_pixels([700, 900, 300, 100], 200), [60, 20, 140, 180])  # reordered


@test
def tight_box_iou_and_union_are_pixel_edge_boxes():
    m = np.zeros((20, 20), bool)
    m[5:10, 2:12] = True
    assert np.array_equal(mp.tight_box(m), [5, 2, 10, 12])
    assert mp.area(mp.tight_box(m)) == 50 == m.sum()
    assert mp.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert abs(mp.iou([0, 0, 10, 10], [0, 5, 10, 15]) - 50 / 150) < 1e-9
    assert mp.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert np.array_equal(mp.union_box([[0, 5, 4, 9], [2, 1, 8, 6]]), [0, 1, 8, 9])


@test
def readout_scores_the_union_against_gt_and_region_boxes():
    gt = np.zeros((40, 40), bool)
    gt[10:20, 10:20] = True
    shell = np.zeros_like(gt)
    shell[6:24, 6:24] = True
    r = mp.readout([np.array([6.0, 6, 24, 24])], gt, shell)
    assert r["parse_ok"] == 1 and r["n_boxes"] == 1
    assert r["iou_region"] == 1.0 and abs(r["iou_gt"] - 100 / 324) < 1e-4
    assert abs(r["area_ratio"] - 3.24) < 1e-4
    miss = mp.readout([], gt, shell)
    assert miss["parse_ok"] == 0 and "iou_gt" not in miss


@test
def conditions_ask_clean_once_then_every_region_step_and_edge():
    c = mp.conditions()
    assert c[0] == ("none", 0.0, "none") and len(c) == 1 + 3 * 3 * 2
    assert len(set(c)) == len(c)
    assert mp.conditions([0, 1.5], ["shell"]) == [("none", 0.0, "none"),
                                                   ("shell", 1.5, "sharp"), ("shell", 1.5, "feather")]


@test
def thought_state_tells_no_thought_an_ended_one_and_a_cut_off_one():
    assert mp.thought_state("Reasoning.\nFinal Answer: [1, 2, 3, 4]") == "none"
    assert mp.thought_state("<|channel>thought\nhmm<channel|>Final Answer: x") == "closed"
    # the real smoke-test failure: re-verifying until the cap, never closing
    assert mp.thought_state("<|channel>thought\nLet's re-verify the coordinates.\ny0 = ") == "open"


@test
def forced_continuation_extends_every_token_aligned_input():
    import torch
    inputs = {"input_ids": torch.tensor([[5, 6, 7]]),
              "attention_mask": torch.tensor([[1, 1, 1]]),
              "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
              "pixel_values": torch.zeros(1, 3, 4, 4)}
    out = mp.extend_inputs(inputs, torch.tensor([[8, 9]]))
    assert out["input_ids"].tolist() == [[5, 6, 7, 8, 9]]
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]
    assert out["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0]]
    assert out["pixel_values"] is inputs["pixel_values"]


class FakeModel:
    """Answers with the tight box of the brightest pixels, like an edge follower."""

    def __init__(self):
        self.calls = 0

    def __call__(self, gray):
        self.calls += 1
        m = gray >= np.percentile(gray, 99)
        return [mp.tight_box(m)], "Final Answer: fake", 7


def write_brats_like_set(d):
    """Three synthetic patients, two picks each, laid out like data/brats."""
    fields = ["slice_id", "pid", "z", "pick", "image", "mask", "height", "width", "tumor_pixels"]
    path = os.path.join(d, "manifest.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for p in (3, 1, 2):
            for pick, r in (("max", 16), ("q25", 12)):
                gray, m = scene(r=r)
                sid = f"P{p}_{pick}"
                image, mask = f"{sid}_image.png", f"{sid}_mask.png"
                assert cv2.imwrite(os.path.join(d, image), gray)
                assert cv2.imwrite(os.path.join(d, mask), m.astype(np.uint8) * 255)
                w.writerow(dict(slice_id=sid, pid=f"P{p}", z=0, pick=pick, image=image, mask=mask,
                                height=m.shape[0], width=m.shape[1], tumor_pixels=int(m.sum())))
    return path


@test
def probe_writes_one_row_per_query_and_resume_skips_them():
    conds = mp.conditions([0, 1.5], ["core", "shell"])
    with tempfile.TemporaryDirectory() as d:
        rows = mp.select(mp.read_manifest(write_brats_like_set(d)), pick="max", cases=2)
        assert sorted(r["slice_id"] for r in rows) == ["P1_max", "P2_max"]
        out = os.path.join(d, "x.csv")
        with open(out, "w", newline="") as fh, open(out + ".jsonl", "w") as log:
            w = csv.DictWriter(fh, fieldnames=mp.FIELDS)
            w.writeheader()
            fake = FakeModel()
            mp.probe(fake, rows, dataset="brats", name="fake", conds=conds, writer=w, fh=fh, log=log)
        assert fake.calls == 2 * 5
        with open(out, newline="") as fh:
            got = list(csv.DictReader(fh))
        assert len(got) == 10 and all(r["parse_ok"] == "1" for r in got)
        assert sum(1 for _ in open(out + ".jsonl")) == 10
        done = mp.done_keys(out)
        assert len(done) == 10
        again = FakeModel()
        mp.probe(again, rows, dataset="brats", name="fake", conds=conds,
                 writer=csv.DictWriter(io.StringIO(), fieldnames=mp.FIELDS), fh=io.StringIO(),
                 log=io.StringIO(), done=done)
        assert again.calls == 0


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
