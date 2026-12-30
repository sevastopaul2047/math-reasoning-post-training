---
license: apache-2.0
base_model: sevastopaul2041/qwen2.5-0.5b-gsm8k-sft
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
# Qwen2.5 0.5B continued SFT · timed on GSM8K

Research checkpoint for English grade-school word problems. [Study and limitations](https://github.com/sevastopaul2047/math-reasoning-post-training) · [Training source](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/7a8a3159794cbdb5301dd4bb1dfff0237f54d02d) · [Predictions and metrics](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-continued-sft/tree/181dc5288d7454bb6dda89817e8659b7def64801/results)

## Training

Full-parameter training on [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), one A100 80 GB, seed 42, BF16 mixed precision and FP32 master weights. PyTorch 2.8.0, Transformers 4.57.1 and TRL 0.24.0.

Restarted AdamW from the original SFT weights at 1e-5. Assistant-only loss, effective batch 32 (8 × 4), 1,024-token limit. An additional 2,133 updates consumed 68,256 examples across nine full passes plus 108 batches, reshuffling with seeds 43–52. Timed training took 1,794.017 seconds excluding validation and publication. This approximately matches 0.5B GRPO GPU training time, not FLOPs.

[Parent weights](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-sft/tree/d196df66a3ce5c934a102e03e7542aaa508bfce5) · [Published weight revision](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-continued-sft/tree/3a25f5a8345b7fccc17e67185ad013233975cd76)

## Corrected evaluation

On the same 500 held-out GSM8K test questions, with greedy decoding, one beam and 320 new tokens:

- **Strict: 162/500 (32.4%)**. One standalone final `#### number` line, exact numeric match.
- Relaxed: 32.4%. Post-hoc relaxed plus terminal LaTeX box: 32.4%.
- Parseable final answer: 98.6%. Mean length: 119.4 tokens. Truncated: 0.8%.

This is the final timed control, not the 200-step snapshot (35.6% strict). Validation loss rose from 0.418 to 0.879, consistent with overfitting. The 0.5B GRPO comparison was +4.8 points in favor of GRPO (paired 95% bootstrap interval [0.6, 9.2]).

## Using this checkpoint

Apply the tokenizer's chat template with `add_generation_prompt=True` to one user message: the following instruction, two newlines, then the problem.

```text
Show your worked calculations. End with exactly one line in the format #### <answer>, using only a number after ####.
```

The saved generation defaults are **not** the evaluation protocol. See [evaluate.py](https://github.com/sevastopaul2047/math-reasoning-post-training/blob/main/evaluate.py) for the explicit `GenerationConfig`, `use_model_defaults=False`, left padding and EOS handling.

## Limits

This is a one-seed, one-benchmark study. Bootstrap intervals resample questions, not training runs. A correct final number can mask invalid intermediate calculations. Responses can be wrong or truncated. Check calculations independently; do not rely on this model for consequential decisions.
