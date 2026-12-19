#!/usr/bin/env python3
"""Token ids from mistral-common for a fixed, varied text set: the oracle for TensorFold's Tekken port.

  tekken_golden.py TEKKEN_JSON OUT_JSON
"""
import json
import random
import sys

import mistral_common
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

FIXED = [
    "The capital of France is", "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "1, 2, 3, 5, 8, 13, 21,", "1234567 12 123 1234 3.14159 -42 1e10 0x1F", "  leading and   inner   spaces  ",
    "tabs\tand\nnew\r\nlines\n\n\n", "trailing space ", "ÉCOLE École école Straße İstanbul", "naïve café résumé",
    "日本語のテキストです。中文文本。한국어 텍스트", "Привет, мир! Ελληνικά κείμενα", "مرحبا بالعالم שלום עולם",
    "हिन्दी पाठ বাংলা লেখা தமிழ்", "emoji 👍🏽 👨‍👩‍👧 🇫🇷 ✨", "punct!!! ??? ... --- /// \\\\ <<>> {{}}",
    "CamelCaseWord HTTPServer getHTTPResponse iPhone XMLHttpRequest", "snake_case_name and kebab-case-name",
    "URL https://example.com/a/b?c=1&d=2#e and path /usr/local/bin/", "a/b/c\n/d", "\u00a0nbsp\u2009thin\u3000ideo",
    "combining e\u0301 a\u0308 n\u0303", "<s>[INST] not special in plain text [/INST]</s>", "\x00\x01\x7f control bytes",
    "Ⅻ ½ ² ٣ ४ numbers in other scripts", "", " ", "\n", "a", "A1b2C3", "```python\nprint('hi')\n```",
]
SCRIPTS = [(0x20, 0x7E), (0xC0, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF), (0x900, 0x97F),
           (0x3040, 0x30FF), (0x4E00, 0x4FFF), (0xAC00, 0xAD00), (0x1F300, 0x1F64F), (0x2000, 0x206F)]


def fuzz(rng, n):
    """Random strings mixing scripts, digits, spaces and newlines."""
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 40)):
            r = rng.random()
            if r < 0.15:
                parts.append(rng.choice([" ", "  ", "\n", "\t", "\r\n", " \n "]))
            elif r < 0.25:
                parts.append(str(rng.randint(0, 10**rng.randint(1, 9))))
            else:
                lo, hi = rng.choice(SCRIPTS)
                parts.append("".join(chr(rng.randint(lo, hi)) for _ in range(rng.randint(1, 8))))
        out.append("".join(parts))
    return out


def main(tekken_json, out):
    tok = Tekkenizer.from_file(tekken_json)
    rng = random.Random(1234)
    texts = FIXED + fuzz(rng, 400)
    cases = [{"text": t, "ids": tok.encode(t, bos=False, eos=False)} for t in texts]
    with open(out, "w") as f:
        json.dump({"oracle": f"mistral-common {mistral_common.__version__}", "cases": cases}, f, ensure_ascii=False)
    print(f"{len(cases)} cases, {sum(len(c['ids']) for c in cases)} ids -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
