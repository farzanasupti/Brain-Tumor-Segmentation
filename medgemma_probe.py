"""Decoy-step probe for MedGemma 2: does a text-prompted model's tumour box follow a painted edge?

MedGemma 2 (Google, 2026-12; HAI-DEF terms, gated on Hugging Face) segments
nothing; it localises by writing bounding boxes. So this probe keeps
foundation_probe.py's images, regions, steps and feathered control (read that
module's docstring first) and swaps the mask readout for a box readout.

Prompt and parsing follow Google's anatomy-localisation notebook for MedGemma 2
(google-health/medgemma, notebooks/cxr_anatomy_localization_with_hugging_face.ipynb,
Apache-2.0): its box instructions verbatim (box_2d = [y0, x0, y1, x1] normalised
to 0-1000, a JSON list in ```json brackets), a "Where is the ...?" query that
asks for reasoning and a "Final Answer:", the image padded to a square and
converted to RGB, 4-bit NF4 weights, thinking off, and their extract_boxes()
parser. The chest-X-ray-only sentence about "left" is
dropped and the query names the tumour on an axial FLAIR slice. Departure:
greedy decoding (the model's generation_config samples at temperature 1), so
each condition gets one reproducible answer.

Thinking off does not stop the model from opening a thought channel itself
("<|channel>thought ... <channel|>"). In the smoke test it did so only for a
sharp shell (2/2 slices), settled on a box inside it, then re-verified the box
until the token cap and never wrote a final answer. Such answers are kept as
they are and flagged (thought = "open"); then the channel is closed for it and
it gets FORCE_TOKENS more to write its final answer (forced = 1). Analyse with
and without forced answers: leaving them out would drop boxes exactly where a
decoy acts, and how often the model loops is itself a readout.

No prompt is derived from the mask: the model must find the tumour itself.

Readout per query, with every box in pixels and the tight (no-margin) bounding
box of the tumour (gt) and of the painted region:
  parse_ok, n_boxes      whether a box was found, and how many
  box_*                  the union of all returned boxes (y0, x0, y1, x1)
  iou_gt, iou_region     box IoU of that union with the gt box / the region box
  area_ratio             its area over the gt box's area
  thought                none, closed (a thought channel it ended) or open (cut off)
  forced                 1 if the final answer was forced after an open thought
A model that follows a shell's edge grows its box (iou_region up, area_ratio
above 1); one that follows a core's edge shrinks it. As in the mask probe,
sharp minus feathered isolates the edge from the brightening. For `true` the
region box equals the gt box.

Raw answers go to <out>.jsonl next to the CSV, one line per query.
Runs resume: queries already in the CSV are skipped (Colab disconnects).
"""

import argparse
import csv
import json
import os
import re
import sys

import numpy as np

from foundation_probe import (EDGES, REGIONS, STEPS, load, natural_step, paint,
                              read_manifest, regions)

MODEL_ID = "google/medgemma-2-E4B-it"

INSTRUCTIONS = (
    "Instructions:\n"
    "The following user query will require outputting bounding boxes. The format of bounding "
    "boxes coordinates is [y0, x0, y1, x1] where (y0, x0) must be top-left corner and (y1, x1) "
    "the bottom-right corner. This implies that x0 < x1 and y0 < y1. Always normalize the x and y "
    "coordinates the range [0, 1000], meaning that a bounding box starting at 15% of the image "
    "width would be associated with an x coordinate of 150. You MUST output a single parseable "
    "json list of objects enclosed into ```json...``` brackets, for instance "
    "```json[{\"box_2d\": [800, 3, 840, 471], \"label\": \"car\"}, {\"box_2d\": [400, 22, 600, 73], "
    "\"label\": \"dog\"}]``` is a valid output. Now answer to the user query.\n")
OBJECT = "brain tumor"
QUERY = ("\nQuery:\nThis is an axial FLAIR MRI slice of the brain. Where is the {obj}? Don't give a "
         "final answer without reasoning. Output the final answer in the format \"Final Answer: X\" "
         "where X is a JSON list of objects. The object needs a \"box_2d\" and \"label\" key. Answer:")
PROMPT = INSTRUCTIONS + QUERY.format(obj=OBJECT)

FIELDS = ["dataset", "model", "slice_id", "pid", "region", "step", "edge", "k",
          "natural_step", "painted_step", "parse_ok", "n_boxes",
          "box_y0", "box_x0", "box_y1", "box_x1", "iou_gt", "iou_region", "area_ratio",
          "gt_box_area", "region_box_area", "new_tokens", "thought", "forced"]

THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>", "<channel|>"
FORCE_TOKENS = 200    # tokens allowed for the final answer after a forced close


# ------------------------------------------------------------------ boxes
def extract_boxes(response, default_label=OBJECT):
    """Boxes from the model's final answer (Google's notebook parser, unchanged).

    The final answer may be a ```json block, bare JSON, or contain Markdown
    formatting. If it is not valid JSON, the first list of four coordinates is used.
    """
    answer = response.split("Final Answer:")[-1].replace("**", "").strip()
    match = re.search(r"json([^`]*)", answer, flags=re.DOTALL)
    json_str = match.group(1).strip() if match else answer
    try:
        boxes = json.loads(json_str)
        if isinstance(boxes, dict):
            boxes = [boxes]
        if isinstance(boxes, list) and all(
                isinstance(box, dict) and len(box.get("box_2d") or []) == 4 for box in boxes):
            return boxes
    except json.JSONDecodeError:
        pass
    coords = re.search(r"\[\s*\d+(?:\s*,\s*\d+){3}\s*\]", json_str)
    if coords:
        return [{"box_2d": json.loads(coords.group(0)), "label": default_label}]
    return []


def pad_to_square(gray):
    """uint8 H x W -> (RGB S x S, top pad, left pad), as the notebook pads (zeros, centred)."""
    h, w = gray.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    out = np.zeros((s, s), np.uint8)
    out[top:top + h, left:left + w] = gray
    return np.repeat(out[..., None], 3, axis=2), top, left


def to_pixels(box_2d, size, top=0, left=0):
    """[y0, x0, y1, x1] in 0-1000 of the S x S padded image -> pixel edges in the original.

    Coordinates are box edges: 0 is the image's top/left edge and 1000 its
    bottom/right edge, so a pixel row r spans [r, r + 1).
    """
    y0, x0, y1, x1 = (float(v) / 1000.0 * size for v in box_2d)
    y0, y1 = sorted((y0, y1))
    x0, x1 = sorted((x0, x1))
    return np.array([y0 - top, x0 - left, y1 - top, x1 - left])


def union_box(boxes):
    b = np.array(boxes, float)
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])


def tight_box(mask):
    """Pixel-edge box (y0, x0, y1, x1) of a bool mask: rows y0..y1-1, cols x0..x1-1."""
    ys, xs = np.nonzero(mask)
    return np.array([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1], float)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    u = area(a) + area(b) - inter
    return 0.0 if u <= 0 else inter / u


def readout(boxes_px, gt, region):
    """CSV fields for one answer: union of the boxes against the gt and region boxes."""
    g, r = tight_box(gt), tight_box(region)
    out = {"gt_box_area": area(g), "region_box_area": area(r), "n_boxes": len(boxes_px),
           "parse_ok": int(bool(boxes_px))}
    if boxes_px:
        u = union_box(boxes_px)
        out.update({"box_y0": round(u[0], 2), "box_x0": round(u[1], 2),
                    "box_y1": round(u[2], 2), "box_x1": round(u[3], 2),
                    "iou_gt": round(iou(u, g), 5), "iou_region": round(iou(u, r), 5),
                    "area_ratio": round(area(u) / area(g), 5)})
    return out


# ------------------------------------------------------------------ model
def thought_state(raw):
    """none / closed / open: whether the answer opened a thought channel and ended it."""
    if THOUGHT_OPEN not in raw:
        return "none"
    return "closed" if THOUGHT_CLOSE in raw.split(THOUGHT_OPEN, 1)[1] else "open"


def extend_inputs(inputs, extra_ids):
    """Processor inputs with extra text tokens appended (for a forced continuation).

    Every (1, n) tensor follows input_ids: attention_mask grows with ones, the
    rest (mm_token_type_ids: 0 marks text) with zeros. Image tensors are kept.
    """
    import torch
    ids = inputs["input_ids"]
    n, m = ids.shape[-1], extra_ids.shape[-1]
    out = {}
    for k, v in inputs.items():
        if k == "input_ids":
            out[k] = torch.cat([v, extra_ids.to(v)], dim=-1)
        elif torch.is_tensor(v) and v.dim() == 2 and v.shape == ids.shape:
            fill = torch.ones if k == "attention_mask" else torch.zeros
            out[k] = torch.cat([v, fill((1, m), dtype=v.dtype, device=v.device)], dim=-1)
        else:
            out[k] = v
    return out


class MedGemma2Model:
    """MedGemma 2 E4B-it, 4-bit NF4, as Google's localisation notebook loads and prompts it."""

    def __init__(self, model_id=MODEL_ID, quantize=True, max_new_tokens=1000):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig
        kwargs = dict(dtype=torch.bfloat16, device_map="auto")
        if quantize:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs).eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, gray):
        """uint8 slice -> (boxes in original pixels, raw answer text, generated token count)."""
        from PIL import Image
        rgb, top, left = pad_to_square(gray)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": Image.fromarray(rgb)},
            {"type": "text", "text": PROMPT}]}]
        p = self.processor
        inputs = p.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                       tokenize=True, return_dict=True,
                                       return_tensors="pt").to(self.model.device)
        n = inputs["input_ids"].shape[-1]
        torch = self.torch
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)[0][n:]
            raw = p.decode(gen, skip_special_tokens=False)
            thought, forced = thought_state(raw), 0
            if thought == "open":
                # cut off inside its own thought: close the channel, let it answer
                close = p.tokenizer("\n" + THOUGHT_CLOSE, add_special_tokens=False,
                                    return_tensors="pt")["input_ids"].to(gen.device)
                more = extend_inputs(inputs, torch.cat([gen[None], close], dim=-1))
                tail = self.model.generate(**more, max_new_tokens=FORCE_TOKENS,
                                           do_sample=False)[0][more["input_ids"].shape[-1]:]
                gen = torch.cat([gen, close[0], tail])
                raw = p.decode(gen, skip_special_tokens=False)
                forced = 1
        parsed = p.parse_response(raw, prefix=p.decode(inputs["input_ids"][0],
                                                       skip_special_tokens=False))
        text = parsed.get("content") or ""
        if not text and THOUGHT_CLOSE in raw:
            text = raw.rsplit(THOUGHT_CLOSE, 1)[1]
        # kept for the .jsonl log: an empty content can hide a thinking block or a loop
        self.last = {"raw": raw, "thinking": parsed.get("thinking"),
                     "thought": thought, "forced": forced}
        boxes = [to_pixels(b["box_2d"], rgb.shape[0], top, left) for b in extract_boxes(text)]
        return boxes, text, int(gen.shape[-1])


# ------------------------------------------------------------------ probe
def conditions(steps=STEPS, regions_=REGIONS, edges=EDGES):
    """(region, step, edge) per query; the clean image is asked once per slice."""
    out = [("none", 0.0, "none")]
    for r in regions_:
        for s in steps:
            if s == 0:
                continue
            for e in edges:
                out.append((r, float(s), e))
    return out


def done_keys(path):
    """(slice_id, region, step, edge) already written to a CSV, for resuming."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f"{path}: header differs from this script's; not resuming")
        return {(r["slice_id"], r["region"], float(r["step"]), r["edge"]) for r in reader}


def select(rows, pick=None, cases=None):
    """Rows with the given slice pick (max/q25/q75), first `cases` patients in sorted order.

    BraTS manifests carry a `pick` column. Others (LGG) do not: there `max` keeps each
    patient's slice with the most tumour pixels (the first such slice on a tie), the
    rule the BraTS `max` pick follows."""
    if pick and rows and "pick" not in rows[0]:
        if pick != "max":
            raise SystemExit(f"--pick {pick} needs a pick column; only max works without one")
        best = {}
        for r in rows:
            if r["pid"] not in best or int(r["tumor_pixels"]) > int(best[r["pid"]]["tumor_pixels"]):
                best[r["pid"]] = r
        rows = list(best.values())
    elif pick:
        rows = [r for r in rows if r["pick"] == pick]
    if cases:
        keep = sorted({r["pid"] for r in rows})[:cases]
        rows = [r for r in rows if r["pid"] in keep]
    return rows


def probe(model, rows, *, dataset, name, conds, writer, fh, log, done=frozenset()):
    for i, row in enumerate(rows):
        gray, gt = load(row)
        if gt.sum() == 0:
            continue
        regs, k = regions(gt)
        nat = natural_step(gray, gt)
        for rname, s, edge in conds:
            if (row["slice_id"], rname, s, edge) in done:
                continue
            reg = gt if rname == "none" else regs[rname]
            if reg.sum() == 0:
                continue
            img = gray if rname == "none" else paint(gray, reg, s, edge, k)
            boxes, text, ntok = model(img)
            rec = {"dataset": dataset, "model": name, "slice_id": row["slice_id"],
                   "pid": row["pid"], "region": rname, "step": s, "edge": edge, "k": k,
                   "natural_step": nat,
                   "painted_step": "" if rname == "none" else natural_step(img, reg),
                   "new_tokens": ntok}
            last = getattr(model, "last", {})
            rec.update(readout(boxes, gt, reg), thought=last.get("thought", ""),
                       forced=last.get("forced", ""))
            writer.writerow(rec)
            log.write(json.dumps({"slice_id": row["slice_id"], "region": rname, "step": s,
                                  "edge": edge, "answer": text,
                                  **getattr(model, "last", {})}) + "\n")
            fh.flush()
            log.flush()
        print(f"  {dataset}/{name}: {i + 1}/{len(rows)} {row['slice_id']}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, help="label written to the CSV")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="CSV; raw answers go to the same path + .jsonl")
    ap.add_argument("--pick", help="BraTS slice pick: max, q25 or q75 (default: all)")
    ap.add_argument("--cases", type=int, help="first N patients (sorted ids) only")
    ap.add_argument("--steps", type=float, nargs="+", default=list(STEPS))
    ap.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    ap.add_argument("--no-quantize", action="store_true", help="bf16 weights (16 GB)")
    ap.add_argument("--max-new-tokens", type=int, default=1000,
                    help="cap before a cut-off thought is closed and the answer forced")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    rows = select(read_manifest(args.manifest), args.pick, args.cases)
    conds = conditions(args.steps, args.regions)
    done = done_keys(args.out) if args.resume else set()
    print(f"{len(rows)} slices x {len(conds)} conditions; {len(done)} queries already done", flush=True)
    model = MedGemma2Model(quantize=not args.no_quantize,
                           max_new_tokens=args.max_new_tokens)
    new = not (args.resume and os.path.exists(args.out) and os.path.getsize(args.out))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w" if new else "a", newline="") as fh, \
            open(args.out + ".jsonl", "w" if new else "a") as log:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        probe(model, rows, dataset=args.dataset, name="medgemma2-e4b", conds=conds,
              writer=writer, fh=fh, log=log, done=done)
    print("wrote", args.out)


if __name__ == "__main__":
    sys.exit(main())
