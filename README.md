# nemochonk-nano-m5: NemoChonk-Nano on one M5 Max with TensorFold

Mistral's NemoChonk-Nano-95B-A7B-Preview (95B MoE, 7B active and sparse attention) served on
one Apple M5 Max from our own TFQ pack, on a pinned TensorFold build. The recipe uses MTP as the drafter.

Key settings: 53 GiB pack (4-bit dense, 6-bit head, Mistral's own MXFP4 experts), 1M context window, drafter on.

| 128K context, one M5 Max | Before | After | Gain |
|---|---|---|---|
| Reading the prompt | 88 tok/s (24 min 48 s) | 2,245 tok/s (58 s) | 25x |
| Decode | 29 tok/s | 67 tok/s | 2.3x |

Same 131,072-token prompt and pack, greedy, one stream. Before: the first working build. After: the 47-patch build.

## Running it

What you need:
- an Apple M5 Max with 128 GB
- Zig 0.17.0 and Xcode's Metal Toolchain;
- ~60 GB of free disk.


It runs natively, not in Docker: Docker on macOS cannot reach Metal. The model API runs on port 8888.

Commands:
```bash
scripts/prepare.sh        # TensorFold e4a07fee3 + patches-zig/ (54), tree-checked, built for Metal
scripts/fetch_pack.sh     # the pack from Hugging Face (pinned, about 57 GB), verified
./start.sh                # OpenAI API on :8888, model id nemochonk-nano
./stop.sh
```

The model: [ajensenwaud/NemoChonk-Nano-95B-A7B-TFQ](https://huggingface.co/ajensenwaud/NemoChonk-Nano-95B-A7B-TFQ).

Settings in `scripts/config.sh` (override in `scripts/local.sh`):
- `SHAPE=long` (one conversation at 1M) or `SHAPE=agents` (four at 256K each);
- `DRAFTER=1|0`;
- `VISION=1` by default for PNG images (`image_url` data URIs), `0` for text only;
- `PROMPT_CACHE_GIB=0.25` by default, `0` to disable text reuse.

Upgrading from 47 patches? Stop the server, update the recipe, run `scripts/prepare.sh` and start it again.
The TFQ pack hasn't changed. No need to download it again.

Each idle stream can reuse one text prefix.
The server keeps the last complete chunk before the end of the prompt (4,096 tokens per chunk by default).
The prefix and `cache_salt` must match, as must the next token when the drafter is loaded. Images bypass
the cache. The existing KV buffers stay in place. Token IDs and recurrent state cost another 31 MiB
in `long` mode or 112 MiB across all four `agents` streams.

Check the defaults on a fresh server with Python 3.9 or newer:
```bash
python3 tools/check_prefix.py
NEMOCHONK_VISION_URL=http://127.0.0.1:8888 python3 -m unittest discover -s tools/tests -v
```

The first check covers reuse, edits and reply IDs. The second checks PNG input, image order,
follow-up questions and drafted versus plain replies using synthetic images.

## Model

| | |
|---|---|
| Size | 57.05 GB on disk, 53.1 GiB mapped |
| Routed experts | MXFP4 as released by Mistral (4.25 bpw), 44.6 GiB |
| Dense layers | TFP6 4.0 bpw |
| Output head | TFP6 6.0 bpw |
| Kept at source precision | embeddings, routers, norms, gates, vision tower (BF16), from rev `734979ee` |
| Drafter | the model's own MTP head (depth up to 3), experts MXFP4 as released |
| Vision | Pixtral tower on Metal, BF16 |

## Quality

Settings: thinking on (effort high), temperature 1.0, top_p 1.0, min_p 0.005, seed 1234, 4 streams, 64K context.

| Task | This pack | Source |
|---|---|---|
| GSM8K (250) | 98.4 % | 98.4 % |
| MMLU-Pro (300) | 86.7 % | 87.3 % |

Against the source on 27 frozen texts of 2,048 tokens:
- perplexity +2.2 % on wiki and +1.5 % on code;
- mean KL 0.03;
- top-1 agreement 92 % on wiki and 96 % on code.

## Speed

### Agent turns (54 patches)

Time to first token, one M5 Max, one stream. Cold and warm replies had identical token IDs.
The 8K case extends a prompt. The longer tests replay retrieval prompts, with the drafter on
for the cold run and off for the warm run.

| Prompt tokens | Reused | Cold | Warm |
|---:|---:|---:|---:|
| 8,218 | 8,192 | 3.19 s | 0.12 s |
| 131,072 | 126,976 | 60.89 s | 2.01 s |
| 1,047,552 | 1,044,480 | 659.04 s | 2.72 s |

The longest test left 1,024 tokens for the reply. It recovered all three codes.
A cache miss still pays the full prompt cost.

With reuse off, median sampled Python decode went from 82.8 to 92.2 tok/s with the drafter
(four short runs per build). Four simultaneous requests went from 74.0 to 78.4 tok/s total
(six runs per build, including prompt time). Queuing verification with `TF_M5_BATCH_VERIFY=1`
added little, so it stays off. The first baseline overlapped a CPU build. Treat these short runs
as indicative. [Measurements](https://github.com/ajensenwaud/nemochonk-nano-m5/releases/tag/v1.0.0).

### Original release (47 patches)

One stream, greedy, thinking on, 512-token replies, through the server.

| Prompt | With the drafter | Plain |
|---|---|---|
| Prose essay | 72.9 tok/s | 73.6 tok/s |
| Python function | 81.7 tok/s | 73.4 tok/s |
| Tool call | 102.0 tok/s | 75.6 tok/s |

Decode, plain, by context depth, and how fast a prompt is read:

| Context | Decode | Reading the prompt |
|---|---|---|
| short | 79 tok/s | about 2,300 tok/s (a 20K prompt) |
| 128K | 67 tok/s | about 2,200 tok/s |
| 512K | 56 tok/s | |
| 1M | 51 tok/s | about 1,100 tok/s |

A cold 1M-token prompt takes about 16 minutes to read. Streams take turns on the GPU: four at once share about the speed of one.

## Credits and licence

Thanks to:
- Mistral for NemoChonk-Nano and its MTP head;
- Ash Hart for [TensorFold](https://github.com/ashhart/TensorFold) and [TFQ](https://github.com/ashhart/TFQ);
- David Kinnes for the Tekken tokenizer port and `params.json` reader from TensorFold #10229.

Evaluation data: GSM8K (MIT), MMLU-Pro (MIT), WikiText-2 (CC BY-SA). Full list in `CREDITS.md`.

Recipe code: BSD 3-Clause. `patches-zig/` keep TensorFold's Apache-2.0. The model and the pack are under the Mistral 5
Ecosystem Open-Weight License (a modified MIT licence with a commercial clause for model-as-a-service businesses and
companies above USD 1 billion revenue).
