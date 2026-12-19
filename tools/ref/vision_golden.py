"""g6 image goldens: three frozen test images, mistral-common's prompt ids, the tower's embeddings, greedy replies.

  python -m tools.ref.vision_golden images --out results/g6/images
  python -m tools.ref.vision_golden golden --images results/g6/images --out results/g6/golden
  python -m tools.ref.vision_golden reply --golden results/g6/golden --out results/g6/ref [--case chart_describe]
"""
import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .config import REVISION, SNAPSHOT, Config
from .model import Model, Precision
from .run import decode, tokenizer, top
from .vision import VisionArgs, checkpoint_getter, install_cv2_shim, tower
from .weights import Weights

MONO = "/System/Library/Fonts/Menlo.ttc"
DESCRIBE = "Describe this image."
QUESTIONS = {
    "chart": "Which fruit sold the most, and how many?",
    "scene": "What colour is the sail of the boat?",
    "code": "What does this code print?",
}
CODE = "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint(fibonacci(10))"


def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(MONO, size) if mono and Path(MONO).exists() else ImageFont.load_default(size=size)


def chart() -> Image.Image:
    """A bar chart with a title, four labelled bars and their values."""
    im = Image.new("RGB", (460, 330), "white")
    d = ImageDraw.Draw(im)
    d.text((230, 22), "Fruit sales 2026", fill="black", font=font(24), anchor="mm")
    d.line([(48, 60), (48, 280), (440, 280)], fill="black", width=2)
    bars = [("Apples", 42, (200, 40, 40)), ("Pears", 17, (60, 160, 60)), ("Plums", 29, (110, 50, 150)), ("Kiwis", 35, (140, 100, 50))]
    for i, (name, n, colour) in enumerate(bars):
        x = 70 + i * 90
        top_y = 280 - n * 5
        d.rectangle([x, top_y, x + 60, 279], fill=colour)
        d.text((x + 30, top_y - 14), str(n), fill="black", font=font(20), anchor="mm")
        d.text((x + 30, 302), name, fill="black", font=font(18), anchor="mm")
    return im


def scene() -> Image.Image:
    """A photo-like dusk scene: a sky gradient, the sun, mountains, a lake and a boat with a red sail."""
    w, h = 400, 270
    y = np.linspace(0, 1, 170)[:, None]
    sky = (np.array([40, 90, 190]) * (1 - y) + np.array([250, 170, 90]) * y).astype(np.uint8)
    lake_y = np.linspace(0, 1, h - 170)[:, None]
    lake = (np.array([30, 70, 120]) * (1 - lake_y) + np.array([10, 30, 60]) * lake_y).astype(np.uint8)
    rows = np.concatenate([sky, lake])[:, None, :].repeat(w, 1)
    im = Image.fromarray(rows, "RGB")
    d = ImageDraw.Draw(im)
    d.ellipse([250, 70, 310, 130], fill=(255, 220, 80))
    d.polygon([(0, 170), (70, 95), (140, 150), (210, 80), (300, 160), (400, 110), (400, 170)], fill=(50, 45, 60))
    d.polygon([(120, 235), (200, 235), (185, 250), (135, 250)], fill=(90, 60, 30))
    d.line([(160, 235), (160, 175)], fill=(60, 40, 20), width=3)
    d.polygon([(163, 178), (163, 230), (198, 230)], fill=(220, 30, 30))
    return im


def code() -> Image.Image:
    """A dark editor screenshot of a short Python function and a print call."""
    im = Image.new("RGB", (572, 250), (30, 30, 30))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(CODE.split("\n")):
        d.text((16, 14 + i * 32), f"{i + 1}", fill=(120, 120, 120), font=font(18, True))
        d.text((52, 14 + i * 32), line, fill=(220, 220, 170), font=font(18, True))
    return im


def wide() -> Image.Image:
    """Preprocessing only: wider than 1540 (scaled down), noisy, half transparent (composited over white)."""
    rng = np.random.default_rng(6)
    y, x = np.mgrid[0:210, 0:1700]
    rgb = np.stack([x * 255 // 1699, y * 255 // 209, (x + y) % 256], -1) + rng.integers(-40, 41, (210, 1700, 3))
    alpha = (128 + 127 * np.sin(x / 90.0))[..., None]
    return Image.fromarray(np.concatenate([rgb, alpha], -1).clip(0, 255).astype(np.uint8), "RGBA")


def make_images(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, f in (("chart", chart), ("scene", scene), ("code", code), ("wide", wide)):
        f().save(out / f"{name}.png", optimize=False)


def request(image: Path, question: str) -> dict:
    """The OpenAI chat request the server takes: the image as a data URI, then the question."""
    uri = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    return {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": question}]}]}


def cases(images: Path) -> list[tuple[str, Path, str]]:
    out = []
    for name, q in QUESTIONS.items():
        out.append((f"{name}_describe", images / f"{name}.png", DESCRIBE))
        out.append((f"{name}_question", images / f"{name}.png", q))
    return out


def encode(req: dict) -> tuple[list[int], list[np.ndarray], str]:
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    tok = tokenizer()
    t = tok.encode_chat_completion(ChatCompletionRequest.from_openai(req["messages"]))
    return t.tokens, t.images, t.text


def golden(images: Path, out: Path) -> None:
    from safetensors.torch import save_file

    install_cv2_shim()
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads((SNAPSHOT / "params.json").read_text())
    args = VisionArgs.from_params(params)
    get = checkpoint_getter(Weights(SNAPSHOT, fp8_weights=False))
    done: dict[str, dict] = {}
    records = []
    for name, path, question in cases(images):
        ids, pix, text = encode(request(path, question))
        assert len(pix) == 1
        img = path.stem
        if img not in done:
            t0 = time.time()
            px = torch.from_numpy(pix[0].copy())
            emb = tower(get, args, px)
            save_file({"pixels": px.contiguous(), "embeds": emb.to(torch.bfloat16).contiguous()}, out / f"{img}.safetensors")
            done[img] = {"height": px.shape[1], "width": px.shape[2], "rows": emb.shape[0], "seconds": round(time.time() - t0, 1)}
            print(img, done[img])
        records.append({"name": name, "image": path.name, "question": question, "ids": ids, "text": text.replace("[IMG]", "")})
        assert ids.count(10) == done[img]["rows"]
    from mistral_common.protocol.instruct.chunk import ImageURLChunk

    uri = request(images / "wide.png", "")["messages"][0]["content"][0]["image_url"]["url"]
    enc = tokenizer().instruct_tokenizer.image_encoder(ImageURLChunk(image_url=uri))
    px = torch.from_numpy(enc.image.copy())
    save_file({"pixels": px.contiguous()}, out / "wide.safetensors")
    extra = [{"image": "wide.png", "tokens": enc.tokens, "height": px.shape[1], "width": px.shape[2]}]
    doc = {"oracle": "mistral-common 1.13.1 (cv2.resize ported to numpy: tools/ref/vision.py)", "revision": REVISION,
           "images": done, "cases": records, "pixels_only": extra}
    (out / "cases.json").write_text(json.dumps(doc, indent=1))


def reply(golden_dir: Path, out: Path, only: str | None, max_new: int, chunk: int) -> None:
    """Greedy bf16 replies with the golden embeddings in place of the [IMG] rows."""
    from safetensors.torch import load_file

    doc = json.loads((golden_dir / "cases.json").read_text())
    w = Weights(SNAPSHOT, fp8_weights=False)
    model = Model(Config.load(SNAPSHOT / "params.json"), w, Precision("bf16", False))
    out.mkdir(parents=True, exist_ok=True)
    for c in doc["cases"]:
        if only and c["name"] != only:
            continue
        ids = c["ids"]
        emb = load_file(golden_dir / Path(c["image"]).with_suffix(".safetensors").name)["embeds"].float()
        rows = w.embed_rows(ids)
        at = [i for i, t in enumerate(ids) if t == 10]
        rows[at] = emb
        t0 = time.time()
        model.reset()
        logits = torch.cat([model.forward(ids[s : s + chunk], rows[s : s + chunk]) for s in range(0, len(ids), chunk)])
        last, new, tops = logits[-1], [], []
        for _ in range(max_new):
            nxt = int(torch.argmax(last))
            tops.append(top(last))
            new.append(nxt)
            last = model.forward([nxt])[0]
        rec = {"name": c["name"], "flags": {"precision": "bf16", "chunk": chunk, "device": "cpu"}, "prompt_ids": ids,
               "new_ids": new, "new_text": decode(new), "seconds": round(time.time() - t0, 1),
               "top_note": "top-20 [id, fp32 logit] before each new token", "top": tops}
        (out / f"{c['name']}.json").write_text(json.dumps(rec, indent=1))
        print(c["name"], repr(rec["new_text"]), rec["seconds"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["images", "golden", "reply"])
    ap.add_argument("--images", type=Path, default=Path("results/g6/images"))
    ap.add_argument("--golden", type=Path, default=Path("results/g6/golden"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    if a.what == "images":
        make_images(a.out)
    elif a.what == "golden":
        golden(a.images, a.out)
    else:
        reply(a.golden, a.out, a.case, a.max_new, a.chunk)


if __name__ == "__main__":
    main()
