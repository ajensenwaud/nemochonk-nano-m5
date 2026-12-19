"""g6 server proof: the golden image chats and a few text chats through a running tensorfold-native serve.

  python tools/vision_serve.py run --url http://127.0.0.1:8899 --label vision_drafts [--images] [--text] [--max-new 48]
  python tools/vision_serve.py compare

Each run writes results/g6/serve/<label>/<case>.json (the full response) and ids.json (prompt and reply token ids).
`compare` writes results/g6/serve/summary.md: prompt ids against mistral-common's, replies against tools/ref's,
text ids with --vision on and off, and drafted against plain with an image in the prompt.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ref.vision_golden import request  # noqa: E402

G6 = Path("results/g6")
TEXT = {
    "text_paris": "What is the capital of France?",
    "text_haiku": "Write a haiku about the sea.",
    "text_hashmap": "Explain what a hash map is in two sentences.",
}
MAX_NEW = 48


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def chat(url: str, messages: list, max_new: int) -> tuple[dict, list[int], list[int]]:
    tok = post(url, "/tokenize", {"messages": messages})
    reply = post(url, "/v1/chat/completions", {"messages": messages, "max_tokens": max_new, "temperature": 0, "return_token_ids": True})
    return reply, tok.get("tokens") or tok.get("ids") or [], reply["tensorfold"]["token_ids"]


def run(url: str, label: str, images: bool, text: bool, max_new: int) -> None:
    out = G6 / "serve" / label
    out.mkdir(parents=True, exist_ok=True)
    ids = {}
    cases = []
    if images:
        doc = json.loads((G6 / "golden/cases.json").read_text())
        cases += [(c["name"], request(G6 / "images" / c["image"], c["question"])["messages"]) for c in doc["cases"]]
    if text:
        cases += [(name, [{"role": "user", "content": q}]) for name, q in TEXT.items()]
    for name, messages in cases:
        reply, prompt, new = chat(url, messages, max_new)
        (out / f"{name}.json").write_text(json.dumps(reply, indent=1))
        ids[name] = {"prompt": prompt, "reply": new}
        m = reply["choices"][0]["message"]
        print(name, len(prompt), "prompt ids;", repr((m.get("reasoning_content") or "") + "|" + (m.get("content") or ""))[:160])
    (out / "ids.json").write_text(json.dumps(ids))


def first_diff(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare() -> None:
    serve = G6 / "serve"
    load = lambda label: json.loads((serve / label / "ids.json").read_text()) if (serve / label / "ids.json").exists() else {}
    on, plain, off = load("vision_drafts"), load("vision_plain"), load("text_drafts")
    doc = json.loads((G6 / "golden/cases.json").read_text())
    lines = ["# g6 server proof", "", "Release pack, greedy, 48 tokens, `--parallel 1 --context 4096`.", ""]
    lines += ["## Images: prompt ids and replies against tools/ref (bf16, source checkpoint)", "",
              "| case | prompt ids = mistral-common | same first tokens as ref | drafted = plain |", "|---|---|---|---|"]
    for c in doc["cases"]:
        name = c["name"]
        ref = json.loads((G6 / "ref" / f"{name}.json").read_text())["new_ids"]
        got = on.get(name)
        if not got:
            continue
        same_prompt = got["prompt"] == c["ids"]
        d = first_diff(got["reply"], ref)
        agree = "all 48" if d is None else f"first {d}"
        dp = "yes" if plain.get(name, {}).get("reply") == got["reply"] else ("no" if name in plain else "not run")
        lines.append(f"| {name} | {'yes' if same_prompt else 'NO'} | {agree} | {dp} |")
    lines += ["", "Where a reply leaves tools/ref's, the reference's own logits there (bf16 source, top-20 before the token):", ""]
    from tools.ref.run import decode
    for c in doc["cases"]:
        ref = json.loads((G6 / "ref" / f"{c['name']}.json").read_text())
        got = on.get(c["name"])
        d = first_diff(got["reply"], ref["new_ids"]) if got else None
        if d is None:
            continue
        r, s = ref["new_ids"][d], got["reply"][d]
        top = {int(i): v for i, v in ref["top"][d]}
        gap = f"{top[r] - top[s]:.2f}" if s in top else "> top-20"
        lines.append(f"- {c['name']}, token {d}: ref {decode([r])!r}, served {decode([s])!r}; ref logit gap {gap}; "
                     f"after {decode(ref['new_ids'][:d])[-40:]!r}")
    full = serve / "vision_full"
    if full.exists():
        lines += ["", "## Full replies (release pack, greedy, up to 1024 tokens, --vision with drafts)", ""]
        for c in doc["cases"]:
            m = json.loads((full / f"{c['name']}.json").read_text())["choices"][0]["message"]
            lines.append(f"- {c['name']} ({c['question']}): {(m.get('content') or '').strip()!r}")
    lines += ["", "## Text with --vision on and off (drafts on in both)", "", "| case | same prompt ids | same reply ids |", "|---|---|---|"]
    for name in TEXT:
        if name in on and name in off:
            lines.append(f"| {name} | {on[name]['prompt'] == off[name]['prompt']} | {on[name]['reply'] == off[name]['reply']} |")
    (serve / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "compare"])
    ap.add_argument("--url", default="http://127.0.0.1:8899")
    ap.add_argument("--label")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    a = ap.parse_args()
    if a.what == "run":
        run(a.url, a.label, a.images, a.text, a.max_new)
    else:
        compare()


if __name__ == "__main__":
    main()
