---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
datasets:
- openai/gsm8k
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- math
- gsm8k
---
# Qwen2.5 0.5B SFT on GSM8K

Research checkpoint for English grade-school word problems. [Study and limitations](https://github.com/sevastopaul2047/math-reasoning-post-training) · [Training source](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/38a74770b18b6b87056e65a71c3eb0b913c55141) · [Predictions and metrics](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-grpo/tree/f8362ba258b0bf37d9b072fa0eb6c1a8c8cbd6a7/results-greedy)

## Training

Full-parameter training on [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), one A100 80 GB, seed 42, BF16 mixed precision and FP32 master weights. PyTorch 2.8.0, Transformers 4.57.1 and TRL 0.24.0.

One shuffled, drop-last pass through 7,217 available training rows: 7,200 examples, 225 AdamW updates, constant LR 1e-5, effective batch 32 (8 × 4), maximum sequence length 1,024. Only assistant solution tokens and the terminal EOS contribute to loss. The 256 validation rows are excluded.

[Parent weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) · [Published weight revision](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-sft/tree/d196df66a3ce5c934a102e03e7542aaa508bfce5)

## Corrected evaluation

On the same 500 held-out GSM8K test questions, with greedy decoding, one beam and 320 new tokens:

- **Strict: 170/500 (34.0%)**. One standalone final `#### number` line, exact numeric match.
- Relaxed: 34.0%. Post-hoc relaxed plus terminal LaTeX box: 34.0%.
- Parseable final answer: 96.6%. Mean length: 123.3 tokens. Truncated: 3.6%.

The original Instruct checkpoint scored 0.6% strict. The change includes improved answer formatting, not just mathematical ability. The archived 0.5B `results/` files belong to the original, inconsistent decoding run; use the corrected results linked above.

## Using this checkpoint

Apply the tokenizer's chat template with `add_generation_prompt=True` to one user message: the following instruction, two newlines, then the problem.

```text
Show your worked calculations. End with exactly one line in the format #### <answer>, using only a number after ####.
```

The saved generation defaults are **not** the evaluation protocol. See [evaluate.py](https://github.com/sevastopaul2047/math-reasoning-post-training/blob/main/evaluate.py) for the explicit `GenerationConfig`, `use_model_defaults=False`, left padding and EOS handling.

## Limits

This is a one-seed, one-benchmark study. Bootstrap intervals resample questions, not training runs. A correct final number can mask invalid intermediate calculations. Responses can be wrong or truncated. Check calculations independently; do not rely on this model for consequential decisions.
