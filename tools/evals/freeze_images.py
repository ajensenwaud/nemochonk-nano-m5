#!/usr/bin/env python3
"""Freeze the image-eval items: ChartQA test and DocVQA validation, with their images as PNG files.

  freeze_images.py OUT_DIR [--seed 1234] [--chartqa 200] [--docvqa 200]

- Rows come from the Hub's datasets-server rows API through curl, as freeze_items.py does. Each split is read
  whole once for a sha256 over its rows (image URLs left out, since they are signed per request); then each
  sampled row is fetched again and its image downloaded at once.
- ChartQA (HuggingFaceM4/ChartQA, test): stratified 100/100 over human and machine questions with one
  random.Random(seed). DocVQA (HuggingFaceM4/DocumentVQA, validation): random.Random(seed).sample, sorted.
- Every image becomes an 8-bit RGB PNG (the server decodes PNG; alpha is put on white, as mistral-common does).
  An image whose longer side exceeds 1540 px is downscaled first by mistral-common 1.13.1's own size rule
  (ratio = max(h, w) / 1540, sides round(x / ratio) half to even) with PIL bicubic. That keeps every image within
  the default --vision-image-tokens 4096 (at most 55 x 55 merged tokens plus 55 breaks = 3080).
Writes OUT_DIR/items-<task>.json, OUT_DIR/images/<task>/<id>.png and OUT_DIR/manifest-images.json (revisions,
source and PNG sha256 per image, items sha256).
"""
import argparse
import hashlib
import io
import json
import random
import sys
import time
import urllib.parse
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from freeze_items import PARQUET, REV, curl, sha  # noqa: E402

ROWS = "https://datasets-server.huggingface.co/rows?dataset={d}&config={c}&split={s}&offset={o}&length={n}"
SOURCES = {"chartqa": ("HuggingFaceM4/ChartQA", "default", "test"),
           "docvqa": ("HuggingFaceM4/DocumentVQA", "default", "validation")}
MAX_SIDE = 1540


def rows_page(name: str, off: int, n: int) -> dict:
    d, c, s = SOURCES[name]
    return json.loads(curl(ROWS.format(d=urllib.parse.quote(d, safe="/"), c=c, s=s, o=off, n=n)))


def split_meta(name: str) -> tuple:
    """All rows without image URLs, and the split's revisions and hashes."""
    d, c, s = SOURCES[name]
    rows, off, total = [], 0, None
    while total is None or off < total:
        page = rows_page(name, off, 100)
        total = page["num_rows_total"]
        for r in page["rows"]:
            row = dict(r["row"])
            row["image"] = {k: v for k, v in row["image"].items() if k != "src"}
            rows.append(row)
        off += 100
    q = urllib.parse.quote
    files = [f for f in json.loads(curl(PARQUET.format(d=d)))["parquet_files"] if f["config"] == c and f["split"] == s]
    meta = {"dataset": d, "config": c, "split": s, "rows": total, "via": "datasets-server rows API (curl)",
            "revision_main": json.loads(curl(REV.format(d=d, r="main")))["sha"],
            "revision_parquet": json.loads(curl(REV.format(d=d, r=q("refs/convert/parquet", safe=""))))["sha"],
            "parquet": [{"url": f["url"], "bytes": f["size"]} for f in files],
            "rows_sha256_without_image_urls": sha(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())}
    return rows, meta


def mc_size(w: int, h: int) -> tuple:
    """mistral-common's _image_to_num_tokens resize: the longer side fit to 1540, Python's round."""
    ratio = max(h / MAX_SIDE, w / MAX_SIDE)
    if ratio <= 1:
        return w, h
    return max(round(w / ratio), 1), max(round(h / ratio), 1)


def to_png(raw: bytes) -> tuple:
    im = Image.open(io.BytesIO(raw))
    fmt, mode, size = im.format, im.mode, im.size
    im.load()
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    new = mc_size(*im.size)
    if new != im.size:
        im = im.resize(new, Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), {"source_format": fmt, "source_mode": mode, "source_size": list(size),
                            "png_size": list(im.size), "downscaled": new != tuple(size)}


def fetch_image(name: str, idx: int) -> tuple:
    for attempt in range(5):
        r = rows_page(name, idx, 1)["rows"][0]
        assert r["row_idx"] == idx
        try:
            return r["row"], curl(r["row"]["image"]["src"])
        except SystemExit:
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"{name} row {idx}: image download failed")


def freeze(name: str, idx: list, out: Path) -> tuple:
    imdir = out / "images" / name
    imdir.mkdir(parents=True, exist_ok=True)
    items = []
    for i in idx:
        row, raw = fetch_image(name, i)
        png, im = to_png(raw)
        iid = f"{name}-{i:04d}"
        (imdir / f"{iid}.png").write_bytes(png)
        im.update(source_sha256=sha(raw), source_bytes=len(raw), png_sha256=sha(png), png_bytes=len(png))
        it = {"id": iid, "row": i, "image": f"images/{name}/{iid}.png", "image_meta": im}
        if name == "chartqa":
            it.update(question=row["query"], answers=row["label"],
                      source=["human", "machine"][row["human_or_machine"]])
        else:
            it.update(question=row["question"], answers=row["answers"], question_id=row["questionId"],
                      doc_id=row["docId"], question_types=row["question_types"])
        items.append(it)
        time.sleep(0.2)
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--chartqa", type=int, default=200)
    ap.add_argument("--docvqa", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out)
    manifest = {"seed": a.seed, "png": "8-bit RGB PNG via PIL (venv Pillow " + Image.__version__ + "), alpha on white",
                "downscale": "longer side > 1540: mistral-common 1.13.1 size rule, PIL bicubic; server flag "
                             "--vision-image-tokens left at its default 4096", "tasks": {}}

    rows, meta = split_meta("chartqa")
    rng = random.Random(a.seed)
    by = {0: [], 1: []}
    for i, r in enumerate(rows):
        by[r["human_or_machine"]].append(i)
    half = a.chartqa // 2
    idx = sorted(rng.sample(by[0], half) + rng.sample(by[1], a.chartqa - half))
    items = freeze("chartqa", idx, out)
    meta.update(n=len(items), strata={"human": half, "machine": a.chartqa - half})
    manifest["tasks"]["chartqa"] = meta
    (out / "items-chartqa.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")

    rows, meta = split_meta("docvqa")
    idx = sorted(random.Random(a.seed).sample(range(len(rows)), a.docvqa))
    items = freeze("docvqa", idx, out)
    manifest["tasks"]["docvqa"] = dict(meta, n=len(items))
    (out / "items-docvqa.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")

    for t, m in manifest["tasks"].items():
        its = json.loads((out / f"items-{t}.json").read_text())
        m.update(items_file=f"items-{t}.json", items_sha256=sha((out / f"items-{t}.json").read_bytes()),
                 images_downscaled=sum(x["image_meta"]["downscaled"] for x in its),
                 source_formats=sorted({x["image_meta"]["source_format"] for x in its}),
                 png_bytes_total=sum(x["image_meta"]["png_bytes"] for x in its))
    (out / "manifest-images.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for t, m in manifest["tasks"].items():
        print(f"{t}: n={m['n']} of {m['rows']} rev={m['revision_main'][:12]} downscaled={m['images_downscaled']} "
              f"png={m['png_bytes_total'] / 2**20:.1f} MiB sha256={m['items_sha256'][:16]}")


if __name__ == "__main__":
    sys.exit(main())
