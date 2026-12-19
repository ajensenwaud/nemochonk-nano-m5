#!/usr/bin/env python3
"""Frozen rows for the pack quality gate: wiki, code and chat, 2048 Tekken ids a row, BOS first.

  make_rows.py SNAPSHOT TENSORFOLD_DIR OUT_DIR

Writes OUT_DIR/rows.jsonl ({"row", "domain", "ids"} a line) and OUT_DIR/rows_meta.json (sources, hashes, counts).
  wiki: wikitext-2-raw-v1 test, the Hub's rows API (the venv has no pyarrow for the parquet), lines joined with
        "\\n\\n" as the HF perplexity guide does; the parquet's sha256 is recorded beside the text's.
  code: Python from the venv's stdlib and Zig from TensorFold's zig/src, files in a fixed order, joined with "\\n\\n".
  chat: chat_golden's 28 prompts with the teacher's greedy replies (gen_chat.py), conversation after conversation;
        as many rows as that text fills.
Each domain's text is tokenised once (no BOS or EOS); row i takes the next 2047 ids after a BOS.
"""
import hashlib
import json
import os
import sys
import sysconfig
import urllib.request

from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROW = 2048
WIKI_ROWS, CODE_ROWS, CHAT_ROWS = 12, 12, 8
DATASET = "Salesforce/wikitext"
ROWS_API = "https://datasets-server.huggingface.co/rows?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=test"
PARQUET = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/wikitext-2-raw-v1/test-00000-of-00001.parquet"
PY_FILES = ["textwrap.py", "heapq.py", "bisect.py", "fractions.py", "statistics.py", "shlex.py", "difflib.py",
            "string.py", "json/decoder.py", "json/encoder.py", "csv.py", "argparse.py"]
ZIG_FILES = ["zig/src/core/safetensors.zig", "zig/src/core/checkpoint.zig", "zig/src/metal/command.zig",
             "zig/src/metal/library.zig", "zig/src/metal/device.zig", "zig/src/families/mistral5/config.zig",
             "zig/src/families/mistral5/weights.zig", "zig/src/families/mistral5/metal_forward.zig"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def wiki():
    rev = json.loads(get(f"https://huggingface.co/api/datasets/{DATASET}/revision/main"))["sha"]
    lines, off = [], 0
    while True:
        page = json.loads(get(f"{ROWS_API}&offset={off}&length=100"))
        lines += [r["row"]["text"] for r in page["rows"]]
        off += 100
        if off >= page["num_rows_total"]:
            break
    text = "\n\n".join(lines)
    meta = {"dataset": DATASET, "config": "wikitext-2-raw-v1", "split": "test", "revision": rev, "lines": len(lines),
            "text_sha256": sha(text.encode()), "parquet_sha256": sha(get(PARQUET.format(rev=rev))),
            "join": "\\n\\n", "via": "datasets-server rows API"}
    return text, meta


def files(root, names):
    parts, meta = [], []
    for n in names:
        b = open(os.path.join(root, n), "rb").read()
        parts.append(b.decode())
        meta.append({"file": n, "sha256": sha(b), "bytes": len(b)})
    return parts, meta


def code(tf_dir):
    stdlib = sysconfig.get_paths()["stdlib"]
    py, py_meta = files(stdlib, PY_FILES)
    zg, zig_meta = files(tf_dir, ZIG_FILES)
    commit = os.popen(f"git -C {tf_dir} rev-parse HEAD").read().strip()
    meta = {"python_stdlib": stdlib, "python_files": py_meta, "tensorfold_commit": commit, "zig_files": zig_meta}
    return "\n\n".join(py), "\n\n".join(zg), meta


def rows_from(ids, n, domain, start):
    need = n * (ROW - 1)
    if len(ids) < need:
        sys.exit(f"{domain}: {len(ids)} ids, {need} needed for {n} rows")
    return [{"row": start + i, "domain": domain, "ids": [1] + ids[i * (ROW - 1):(i + 1) * (ROW - 1)]} for i in range(n)]


def main(snapshot, tf_dir, out):
    tok = MistralTokenizer.from_file(os.path.join(snapshot, "tekken.json")).instruct_tokenizer.tokenizer
    enc = lambda s: tok.encode(s, bos=False, eos=False)
    meta = {"tokenizer": os.path.join(snapshot, "tekken.json"),
            "tokenizer_sha256": sha(open(os.path.join(snapshot, "tekken.json"), "rb").read()), "row_ids": ROW}
    rows = []
    text, meta["wiki"] = wiki()
    rows += rows_from(enc(text), WIKI_ROWS, "wiki", len(rows))
    py, zg, meta["code"] = code(tf_dir)
    rows += rows_from(enc(py), CODE_ROWS // 2, "code", len(rows))
    rows += rows_from(enc(zg), CODE_ROWS // 2, "code", len(rows))
    chat_path = os.path.join(out, "chat_replies.json")
    chat = json.load(open(chat_path))
    ids = []
    for c in chat["cases"]:
        ids += c["prompt_ids"][1:] + c["reply_ids"]  # each conversation without its own BOS
    n = min(CHAT_ROWS, len(ids) // (ROW - 1))
    rows += rows_from(ids, n, "chat", len(rows))
    meta["chat"] = {"replies": "chat_replies.json", "replies_sha256": sha(open(chat_path, "rb").read()),
                    "ids": len(ids), "rows": n, "wanted": CHAT_ROWS}
    body = "".join(json.dumps(r) + "\n" for r in rows)
    open(os.path.join(out, "rows.jsonl"), "w").write(body)
    meta["rows_sha256"] = sha(body.encode())
    meta["rows"] = {d: sum(r["domain"] == d for r in rows) for d in ("wiki", "code", "chat")}
    json.dump(meta, open(os.path.join(out, "rows_meta.json"), "w"), indent=1)
    print(json.dumps(meta["rows"]), meta["rows_sha256"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
