"""Perplexity of the reference forward on 512 tokens of public-domain English.

  python -m tools.ref.ppl --dump results/g1/ref/ppl.json

The passage is the opening of Jane Austen's Pride and Prejudice (1813), public domain.
It is famous, so a working model should find it easy: expect a low perplexity.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .config import REVISION
from .run import encode_text, load_model, prefill

PASSAGE = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.

However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful property of some one or other of their daughters.

"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?"

Mr. Bennet replied that he had not.

"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it."

Mr. Bennet made no answer.

"Do you not want to know who has taken it?" cried his wife impatiently.

"You want to tell me, and I have no objection to hearing it."

This was invitation enough.

"Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England; that he came down on Monday in a chaise and four to see the place, and was so much delighted with it, that he agreed with Mr. Morris immediately; that he is to take possession before Michaelmas, and some of his servants are to be in the house by the end of next week."

"What is his name?"

"Bingley."

"Is he married or single?"

"Oh! Single, my dear, to be sure! A single man of large fortune; four or five thousand a year. What a fine thing for our girls!"

"How so? How can it affect them?"

"My dear Mr. Bennet," replied his wife, "how can you be so tiresome! You must know that I am thinking of his marrying one of them."

"Is that his design in settling here?"

"Design! Nonsense, how can you talk so! But it is very likely that he may fall in love with one of them, and therefore you must visit him as soon as he comes."

"I see no occasion for that. You and the girls may go, or you may send them by themselves, which perhaps will be still better, for as you are as handsome as any of them, Mr. Bingley may like you the best of the party."

"My dear, you flatter me. I certainly have had my share of beauty, but I do not pretend to be anything extraordinary now. When a woman has five grown-up daughters, she ought to give over thinking of her own beauty."

"In such cases, a woman has not often much beauty to think of."

"But, my dear, you must indeed go and see Mr. Bingley when he comes into the neighbourhood."

"It is more than I engage for, I assure you."

"But consider your daughters. Only think what an establishment it would be for one of them. Sir William and Lady Lucas are determined to go, merely on that account, for in general, you know, they visit no newcomers. Indeed you must go, for it will be impossible for us to visit him if you do not."

"You are over-scrupulous, surely. I dare say Mr. Bingley will be very glad to see you; and I will send a few lines by you to assure him of my hearty consent to his marrying whichever he chooses of the girls; though I must throw in a good word for my little Lizzy."

"I desire you will do no such thing. Lizzy is not a bit better than the others; and I am sure she is not half so handsome as Jane, nor half so good-humoured as Lydia. But you are always giving her the preference."
"""

N_TOKENS = 512


def passage_ids(n: int = N_TOKENS) -> list[int]:
    """BOS + the first n - 1 passage tokens: n positions, n - 1 scored predictions."""
    ids = encode_text(PASSAGE)
    assert len(ids) >= n, f"passage has only {len(ids)} tokens"
    return ids[:n]


def perplexity(model, ids: list[int], chunk: int) -> tuple[float, list[float]]:
    """exp(mean NLL) of tokens 1..n-1 given their prefixes."""
    model.reset()
    logits = prefill(model, ids, chunk)
    logp = torch.log_softmax(logits[:-1].double(), -1)
    nll = -logp.gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
    return math.exp(float(nll.mean())), [round(float(x), 4) for x in nll]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--precision", choices=["vllm", "bf16", "fp32"], default="vllm")
    ap.add_argument("--fp32-residual", action="store_true")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ids = passage_ids()
    model = load_model(a.precision, a.fp32_residual)
    t0 = time.time()
    ppl, nll = perplexity(model, ids, a.chunk)
    out = {
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "revision": REVISION,
        "flags": {"precision": a.precision, "fp32_residual": a.fp32_residual, "chunk": a.chunk, "device": "cpu"},
        "passage": "Pride and Prejudice, ch. 1 (Austen, 1813)",
        "tokens": len(ids),
        "perplexity": round(ppl, 4),
        "seconds": round(time.time() - t0, 1),
        "ids": ids,
        "nll": nll,
    }
    a.dump.parent.mkdir(parents=True, exist_ok=True)
    a.dump.write_text(json.dumps(out, indent=1))
    print(f"perplexity {ppl:.3f} over {len(ids) - 1} predictions")


if __name__ == "__main__":
    main()
