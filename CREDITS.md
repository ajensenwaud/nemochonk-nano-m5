# Credits

This recipe stands on other people's work. Thank you to:

- **Mistral** for [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  (Mistral 5 Ecosystem Open-Weight License), the model this recipe serves, with its MTP head and vision tower.
  Its vLLM model code is the architecture reference for the port.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0) by Ash Hart. The engine,
  its server, shared kernels and build are TensorFold's. This recipe is a set of patches on `main` e4a07fee3
  (`patches-zig/`), and those patches stay under Apache-2.0.
- **TFQ** ([ashhart/TFQ](https://github.com/ashhart/TFQ)) by Ash Hart: the TFP6 format and quantiser used for the
  dense layers, at `main` b937a2f.
- **David Kinnes** (@davidkinnes): the Tekken tokenizer port and `params.json` reader from TensorFold #10229.
- **mistral-common** ([mistralai/mistral-common](https://github.com/mistralai/mistral-common), Apache-2.0): the oracle
  for the tokenizer, chat prompt and image token tests.
- **inference-skills** ([ajensenwaud/inference-skills](https://github.com/ajensenwaud/inference-skills), BSD-3-Clause):
  the method, and `kl_score.py`, `pair_compare.py` and `fetch_hf_pinned.sh`.
- **Zig** ([ziglang.org](https://ziglang.org), MIT): the compiler TensorFold's engine is built with.
- Evaluation data: [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT),
  [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (MIT),
  [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA 4.0).

Any errors in this recipe are mine, not theirs.
