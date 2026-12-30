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
# Qwen2.5 0.5B SFT + GRPO on GSM8K

Research checkpoint for English grade-school word problems. [Study and limitations](https://github.com/sevastopaul2047/math-reasoning-post-training) · [Training source](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/38a74770b18b6b87056e65a71c3eb0b913c55141) · [Predictions and metrics](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-grpo/tree/f8362ba258b0bf37d9b072fa0eb6c1a8c8cbd6a7/results-greedy)

## Training

Full-parameter training on [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), one A100 80 GB, seed 42, BF16 mixed precision and FP32 master weights. PyTorch 2.8.0, Transformers 4.57.1 and TRL 0.24.0.

Starting from the completed 0.5B SFT model, TRL GRPOTrainer performed 200 updates with AdamW at a constant 1e-6, four prompts per update and four sampled completions per prompt (3,200 completions). One batch of 16 per update. Temperature 0.9, top-p 0.8, repetition penalty 1.1, 320-token cap, no KL penalty. The binary reward checks only the final number in the required format. It does not validate reasoning.

[Parent weights](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-sft/tree/d196df66a3ce5c934a102e03e7542aaa508bfce5) · [Published weight revision](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-grpo/tree/d80e12eabab344a60ab89ae1894d8f88b855495f)

## Corrected evaluation

On the same 500 held-out GSM8K test questions, with greedy decoding, one beam and 320 new tokens:

- **Strict: 186/500 (37.2%)**. One standalone final `#### number` line, exact numeric match.
- Relaxed: 37.2%. Post-hoc relaxed plus terminal LaTeX box: 37.2%.
- Parseable final answer: 92.0%. Mean length: 135.7 tokens. Truncated: 7.6%.

Relative to SFT: +3.2 percentage points (paired 95% bootstrap interval [-0.6, 6.8]). This interval includes zero. Truncation rose from 3.6% to 7.6%. The archived 0.5B `results/` files belong to the original, inconsistent decoding run; use the corrected results linked above.

## Using this checkpoint

Apply the tokenizer's chat template with `add_generation_prompt=True` to one user message: the following instruction, two newlines, then the problem.

```text
Show your worked calculations. End with exactly one line in the format #### <answer>, using only a number after ####.
```

The saved generation defaults are **not** the evaluation protocol. See [evaluate.py](https://github.com/sevastopaul2047/math-reasoning-post-training/blob/main/evaluate.py) for the explicit `GenerationConfig`, `use_model_defaults=False`, left padding and EOS handling.

## Limits

This is a one-seed, one-benchmark study. Bootstrap intervals resample questions, not training runs. A correct final number can mask invalid intermediate calculations. Responses can be wrong or truncated. Check calculations independently; do not rely on this model for consequential decisions.
