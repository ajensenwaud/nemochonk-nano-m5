#!/usr/bin/env python3
"""A tiny OpenAI-compatible mock for dry-running the eval harness without a model (stdlib only).

  mock_openai.py --port 8899 --items results/evals/items --log /tmp/mock-requests.jsonl

Knows the frozen items, so it can answer them a planned way: per sha256 of --salt and the prompt, 10 % truncated (finish "length",
empty content), 10 % wrong, 10 % without an answer line, the rest right. HumanEval prompts get the canonical
solution in a fence; image prompts must carry one PNG data URL (else HTTP 400) and get the first answer. Requests with tools get one call to the first tool; anything else gets 'Answer: 0'.
Every request body is appended to --log; GET /stats returns the request count and the peak in-flight count.
"""
import argparse
import base64
import hashlib
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_evals import TASKS, prompt  # noqa: E402

LOCK = threading.Lock()
STATE = {"requests": 0, "inflight": 0, "peak": 0}


SALT = [""]


def plan(text: str) -> int:
    return int(hashlib.sha256((SALT[0] + text).encode()).hexdigest()[:8], 16) % 10


def reply_for(known: dict, body: dict) -> tuple:
    """(message, finish_reason, completion_tokens)"""
    user = next((m.get("content") for m in reversed(body.get("messages", [])) if m.get("role") == "user"), "") or ""
    text = user
    if isinstance(user, list):  # image tasks: the image must be a PNG data URL; the key is the text and the image
        urls = [p["image_url"]["url"] for p in user if p.get("type") == "image_url"]
        png = base64.b64decode(urls[0].split(",", 1)[1]) if urls and urls[0].startswith("data:image/png;base64,") else b""
        if len(urls) != 1 or png[:8] != b"\x89PNG\r\n\x1a\n":
            return None, "bad image", 0
        text = next(p["text"] for p in user if p.get("type") == "text")
        user = text + "|" + hashlib.sha256(png).hexdigest()
    if body.get("tools"):
        f = body["tools"][0]["function"]["name"]
        call = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": f, "arguments": "{}"}}
        return {"role": "assistant", "content": None, "reasoning_content": "call a tool", "tool_calls": [call]}, "tool_calls", 12
    hit = known.get(user)
    if hit is None:
        return {"role": "assistant", "content": "Answer: 0\nANSWER: 0", "reasoning_content": "guess"}, "stop", 8
    task, it = hit
    p = plan(text)
    if task == "humaneval":
        body_ = f"```python\n{it['prompt']}{it['canonical_solution']}```"
        return {"role": "assistant", "content": body_, "reasoning_content": "write it"}, "stop", 200
    if p == 0:
        return {"role": "assistant", "content": "", "reasoning_content": "wait " * 50}, "length", body.get("max_tokens", 50)
    if task == "gsm8k":
        ans = {1: str(int(float(it["gold"])) + 1), 2: None}.get(p, it["gold"])
    elif task in ("chartqa", "docvqa"):
        ans = {1: "zzzz qqqq xxxx", 2: None}.get(p, it["answers"][0])
    else:
        ans = {1: "ABCDEFGHIJ"[("ABCDEFGHIJ".index(it["gold"]) + 1) % len(it["options"])], 2: None}.get(p, it["gold"])
    content = "I worked it out." + (f"\n**Answer:** {ans}" if ans is not None else " No answer line.")
    return {"role": "assistant", "content": content, "reasoning_content": "think " * 20}, "stop", 120


def make_handler(known: dict, log: Path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code: int, obj: dict) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/v1/models":
                return self.send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
            if self.path == "/stats":
                with LOCK:
                    return self.send(200, dict(STATE))
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send(404, {"error": "not found"})
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with LOCK:
                STATE["requests"] += 1
                STATE["inflight"] += 1
                STATE["peak"] = max(STATE["peak"], STATE["inflight"])
                with log.open("a") as f:
                    f.write(json.dumps(body) + "\n")
            try:
                time.sleep(0.02)
                if body.get("stream"):
                    return self.send(400, {"error": {"message": "the mock does not stream"}})
                msg, finish, n = reply_for(known, body)
                if msg is None:
                    return self.send(400, {"error": {"message": finish}})
                self.send(200, {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "model": "mock",
                                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                "usage": {"prompt_tokens": len(json.dumps(body["messages"])) // 4,
                                          "completion_tokens": n, "total_tokens": n,
                                          "prompt_tokens_details": {"cached_tokens": 0},
                                          "completion_tokens_details": {"reasoning_tokens": n // 2}}})
            finally:
                with LOCK:
                    STATE["inflight"] -= 1
    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--items", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--salt", default="", help="changes the planned outcomes, to mimic a second arm")
    a = ap.parse_args()
    SALT[0] = a.salt
    known = {}
    for t in TASKS:
        f = Path(a.items) / f"items-{t}.json"
        for it in json.loads(f.read_text()) if f.exists() else []:
            known[prompt(t, it) + ("|" + it["image_meta"]["png_sha256"] if "image_meta" in it else "")] = (t, it)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(known, Path(a.log)))
    print(f"mock listening on {a.port} with {len(known)} known prompts", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
