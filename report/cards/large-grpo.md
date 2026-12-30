---
license: apache-2.0
base_model: sevastopaul2041/qwen2.5-1.5b-gsm8k-sft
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
# Qwen2.5 1.5B SFT + GRPO on GSM8K

Research checkpoint for English grade-school word problems. [Study and limitations](https://github.com/sevastopaul2047/math-reasoning-post-training) · [Training source](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/7a8a3159794cbdb5301dd4bb1dfff0237f54d02d) · [Predictions and metrics](https://huggingface.co/sevastopaul2041/qwen2.5-1.5b-gsm8k-grpo/tree/015a3969e7655113fda4efdefe1a3ac95dd69f45/results)

## Training

Full-parameter training on [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), one A100 80 GB, seed 42, BF16 mixed precision and FP32 master weights. PyTorch 2.8.0, Transformers 4.57.1 and TRL 0.24.0.

Starting from the completed 1.5B SFT model, TRL GRPOTrainer performed 200 updates with AdamW at a constant 1e-6, four prompts per update and four sampled completions per prompt (3,200 completions). Four microbatches of four per update. Temperature 0.9, top-p 0.8, repetition penalty 1.1, 320-token cap, no KL penalty. The binary reward checks only the final number in the required format. It does not validate reasoning.

[Parent weights](https://huggingface.co/sevastopaul2041/qwen2.5-1.5b-gsm8k-sft/tree/93276eaa8c593ef6c14703410febe7fc91d7cd89) · [Published weight revision](https://huggingface.co/sevastopaul2041/qwen2.5-1.5b-gsm8k-grpo/tree/d988d0655bbf935e8b685df517d38db414fdace4)

## Corrected evaluation

On the same 500 held-out GSM8K test questions, with greedy decoding, one beam and 320 new tokens:

- **Strict: 264/500 (52.8%)**. One standalone final `#### number` line, exact numeric match.
- Relaxed: 52.8%. Post-hoc relaxed plus terminal LaTeX box: 52.8%.
- Parseable final answer: 93.2%. Mean length: 145.1 tokens. Truncated: 6.6%.

Relative to SFT: +0.4 percentage points (paired 95% bootstrap interval [-3.6, 4.6]). This interval includes zero. Truncation rose from 1.8% to 6.6%.

## Using this checkpoint

Apply the tokenizer's chat template with `add_generation_prompt=True` to one user message: the following instruction, two newlines, then the problem.

```text
Show your worked calculations. End with exactly one line in the format #### <answer>, using only a number after ####.
```

The saved generation defaults are **not** the evaluation protocol. See [evaluate.py](https://github.com/sevastopaul2047/math-reasoning-post-training/blob/main/evaluate.py) for the explicit `GenerationConfig`, `use_model_defaults=False`, left padding and EOS handling.

## Limits

This is a one-seed, one-benchmark study. Bootstrap intervals resample questions, not training runs. A correct final number can mask invalid intermediate calculations. Responses can be wrong or truncated. Check calculations independently; do not rely on this model for consequential decisions.
