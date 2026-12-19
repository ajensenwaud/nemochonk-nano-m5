"""Opt-in checks on the real checkpoint (minutes on CPU): NEMOCHONK_REF_REAL=1 pytest tests/ref."""
import os

import pytest

from tools.ref.config import SNAPSHOT

pytestmark = pytest.mark.skipif(
    os.environ.get("NEMOCHONK_REF_REAL") != "1" or not all((SNAPSHOT / f"consolidated-0000{i}-of-00004.safetensors").exists() for i in range(1, 5)),
    reason="set NEMOCHONK_REF_REAL=1 with all four shards downloaded",
)


@pytest.fixture(scope="module")
def model():
    from tools.ref.run import load_model

    return load_model("vllm", fp32_residual=False)


@pytest.mark.parametrize(
    "text,expect",
    [("The capital of France is", "Paris"), ("1, 2, 3, 5, 8, 13, 21,", "34, 55")],
)
def test_greedy(model, text, expect):
    from tools.ref.run import decode, encode_text, generate

    new, _ = generate(model, encode_text(text), 8, chunk=256)
    assert expect in decode(new)


def test_perplexity(model):
    from tools.ref.ppl import passage_ids, perplexity

    ppl, _ = perplexity(model, passage_ids(), chunk=512)
    assert ppl < 10
