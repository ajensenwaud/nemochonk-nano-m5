---
license: other
license_name: mistral-5-ecosystem-open-weight
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: tensorfold
tags:
- tfq
- mixture-of-experts
- tensorfold
- apple-silicon
- metal
---

# NemoChonk-Nano-95B-A7B, TFQ (4-bit dense, MXFP4 experts)

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B
mixture of experts, 7B active) packed for TensorFold. Made to run on one Apple M5 Max at 1M context with its own
MTP drafter. The project that serves it:
[ajensenwaud/nemochonk-nano-m5](https://github.com/ajensenwaud/nemochonk-nano-m5).

| | |
|---|---|
| Weights | 57.05 GB on disk, 21 files; 53.1 GiB mapped |
| Routed experts | MXFP4 exactly as released (4.25 bpw) |
| Dense layers | TFP6 4.0 bpw; output head TFP6 6.0 bpw |
| Kept in bf16 | embeddings, routers, norms, gates, vision tower, @ `734979ee` |
| Drafter | the model's own MTP head, experts MXFP4 as released |
| Vision | served (Pixtral tower on Metal; PNG input) |

## Quality

Thinking on (effort high), temperature 1.0, top_p 1.0, min_p 0.005, seed 1234. Reference: the source checkpoint on the
same engine.

| Task | This pack | Source |
|---|---|---|
| GSM8K (250) | 98.4 % | 98.4 % |
| MMLU-Pro (300) | 86.7 % | 87.3 % |

No difference is statistically significant (paired McNemar, exact p 1.0 and 0.82). On frozen text:
- perplexity +2.2 % on wiki and +1.5 % on code against the source;
- mean KL 0.03.

## Speed (one M5 Max, 128 GB)

Greedy, one stream, thinking on.

| | 1M-token window |
|---|---|
| Decode, short context, plain / with the drafter | 79 tok/s / 73-102 tok/s by prompt |
| Decode at 128K / 1M, plain | 64 / 51 tok/s |
| Reading a prompt | about 2,300 tok/s at 20K, 1,100 tok/s at 1M |

A cold 1M-token prompt takes about 16 minutes to read.

## Use

With nemochonk-nano-m5: `scripts/prepare.sh`, `scripts/fetch_pack.sh`, then `./start.sh`.

The pack needs TensorFold `main` with that recipe's `patches-zig/`. Released TensorFold cannot load it yet.

## Acknowledgements

- Mistral for the model and its MTP head.
- Ash Hart for TensorFold and TFQ.
- David Kinnes for the Tekken tokenizer port.

Evaluation data: GSM8K (MIT), MMLU-Pro (MIT), WikiText-2 (CC BY-SA 4.0).

## Licence

Mistral 5 Ecosystem Open-Weight License, as the source model (see `LICENSE.md`). Attribution notice: 2026 - Mistral.
