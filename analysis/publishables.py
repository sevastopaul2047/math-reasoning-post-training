"""Build Markdown tables in place and render five local model cards. Does not publish."""

import csv
import json
from pathlib import Path

from analysis.fetch import MODELS, SOURCES

GH = "https://github.com/sevastopaul2047/math-reasoning-post-training"
HF = "https://huggingface.co/"
NAMES = [
    "0.5B Instruct",
    "0.5B SFT",
    "0.5B SFT + GRPO",
    "0.5B continued SFT · 200",
    "0.5B continued SFT · timed",
    "1.5B Instruct",
    "1.5B SFT",
    "1.5B SFT + GRPO",
]
PAIRS = [
    "0.5B SFT − Instruct",
    "0.5B GRPO − SFT",
    "0.5B GRPO − step control",
    "0.5B GRPO − time control",
    "1.5B SFT − Instruct",
    "1.5B GRPO − SFT",
    "GRPO gain: 1.5B − 0.5B",
]


def read(name):
    with open("report/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def pct(row, key):
    return f"{100 * float(row[key]):.1f}%"


def make_table(headers, rows):
    def line(v):
        return "| " + " | ".join(v) + " |"

    return "\n".join(
        [
            line(headers),
            line([":---"] + ["---:"] * (len(headers) - 1)),
            *map(line, rows),
        ]
    )


def tables():
    yield (
        "scores",
        make_table(
            [
                "State",
                "Correct",
                "Strict",
                "Relaxed",
                "+ box¹",
                "Valid",
                "Tokens²",
                "Truncated",
            ],
            [
                [
                    name,
                    r["correct"],
                    *[
                        pct(r, k)
                        for k in [
                            "strict_accuracy",
                            "relaxed_accuracy",
                            "supplementary_accuracy",
                            "valid_rate",
                        ]
                    ],
                    f"{float(r['mean_tokens']):.1f}",
                    pct(r, "truncation_rate"),
                ]
                for name, r in zip(NAMES, read("metrics"), strict=True)
            ],
        ),
    )
    yield (
        "effects",
        make_table(
            ["Comparison", "Gained", "Lost", "Δ (pp)", "95% interval (pp)"],
            [
                [
                    name,
                    r["gains"] or "—",
                    r["losses"] or "—",
                    f"{float(r['delta_pp']):+.1f}",
                    f"[{float(r['low_pp']):+.1f}, {float(r['high_pp']):+.1f}]",
                ]
                for name, r in zip(PAIRS, read("contrasts"), strict=True)
            ],
        ),
    )
    yield (
        "jobs",
        make_table(
            ["HF Job", "GPU runtime", "Elapsed incl. queue"],
            [
                [
                    f"[{r['worker']}](https://huggingface.co/jobs/sevastopaul2041/{r['id']})",
                    *[
                        f"{int(r[k]) // 60}m {int(r[k]) % 60:02d}s"
                        for k in ["running_s", "total_s"]
                    ],
                ]
                for r in read("jobs")
                if r["stage"] == "COMPLETED"
            ],
        ),
    )


def cards():
    out = Path("report/cards")
    out.mkdir(exist_ok=True)
    ext = json.loads(Path("extension.json").read_text())
    cfg = json.loads(Path("config.json").read_text())
    metrics = read("metrics")
    effects = read("contrasts")
    for key, i, parent, group in [
        ("small-sft", 1, "small-base", "greedy"),
        ("small-grpo", 2, "small-sft", "greedy"),
        ("continued", 4, "small-sft", "control"),
        ("large-sft", 6, "large-base", "scale"),
        ("large-grpo", 7, "large-sft", "scale"),
    ]:
        src, rev, folder = SOURCES[group]
        results = f"{HF}{MODELS[src][0]}/tree/{rev}/{folder}"
        base, base_rev = MODELS[parent]
        repo, weight_rev = MODELS[key]
        r = metrics[i]
        name = NAMES[i]
        size = "1.5B" if key.startswith("large") else "0.5B"
        code = (
            ext["original_commit"]
            if key.startswith("small")
            else "7a8a3159794cbdb5301dd4bb1dfff0237f54d02d"
        )
        if key.endswith("grpo"):
            effect = effects[1 if size == "0.5B" else 5]
            train = f"""Starting from the completed {size} SFT model, TRL GRPOTrainer performed 200 updates with AdamW at a constant 1e-6, four prompts per update and four sampled completions per prompt (3,200 completions). {"One batch of 16" if size == "0.5B" else "Four microbatches of four"} per update. Temperature 0.9, top-p 0.8, repetition penalty 1.1, 320-token cap, no KL penalty. The binary reward checks only the final number in the required format. It does not validate reasoning."""
            note = f"Relative to SFT: {float(effect['delta_pp']):+.1f} percentage points (paired 95% bootstrap interval [{effect['low_pp']}, {effect['high_pp']}]). This interval includes zero. Truncation rose from {pct(metrics[i - 1], 'truncation_rate')} to {pct(r, 'truncation_rate')}."
        elif key == "continued":
            train = "Restarted AdamW from the original SFT weights at 1e-5. Assistant-only loss, effective batch 32 (8 × 4), 1,024-token limit. An additional 2,133 updates consumed 68,256 examples across nine full passes plus 108 batches, reshuffling with seeds 43–52. Timed training took 1,794.017 seconds excluding validation and publication. This approximately matches 0.5B GRPO GPU training time, not FLOPs."
            note = "This is the final timed control, not the 200-step snapshot (35.6% strict). Validation loss rose from 0.418 to 0.879, consistent with overfitting. The 0.5B GRPO comparison was +4.8 points in favor of GRPO (paired 95% bootstrap interval [0.6, 9.2])."
        else:
            train = "One shuffled, drop-last pass through 7,217 available training rows: 7,200 examples, 225 AdamW updates, constant LR 1e-5, effective batch 32 (8 × 4), maximum sequence length 1,024. Only assistant solution tokens and the terminal EOS contribute to loss. The 256 validation rows are excluded."
            note = f"The original Instruct checkpoint scored {pct(metrics[i - 1], 'strict_accuracy')} strict. The change includes improved answer formatting, not just mathematical ability."
        warning = (
            " The archived 0.5B `results/` files belong to the original, inconsistent decoding run; use the corrected results linked above."
            if key.startswith("small")
            else ""
        )
        text = f"""---
license: apache-2.0
base_model: {base}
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
# Qwen2.5 {name} on GSM8K

Research checkpoint for English grade-school word problems. [Study and limitations]({GH}) · [Training source]({GH}/tree/{code}) · [Predictions and metrics]({results})

## Training

Full-parameter training on [GSM8K main]({HF}datasets/openai/gsm8k/tree/{cfg["dataset_revision"]}), one A100 80 GB, seed 42, BF16 mixed precision and FP32 master weights. PyTorch 2.8.0, Transformers 4.57.1 and TRL 0.24.0.

{train}

[Parent weights]({HF}{base}/tree/{base_rev}) · [Published weight revision]({HF}{repo}/tree/{weight_rev})

## Corrected evaluation

On the same 500 held-out GSM8K test questions, with greedy decoding, one beam and 320 new tokens:

- **Strict: {r["correct"]}/500 ({pct(r, "strict_accuracy")})**. One standalone final `#### number` line, exact numeric match.
- Relaxed: {pct(r, "relaxed_accuracy")}. Post-hoc relaxed plus terminal LaTeX box: {pct(r, "supplementary_accuracy")}.
- Parseable final answer: {pct(r, "valid_rate")}. Mean length: {float(r["mean_tokens"]):.1f} tokens. Truncated: {pct(r, "truncation_rate")}.

{note}{warning}

## Using this checkpoint

Apply the tokenizer's chat template with `add_generation_prompt=True` to one user message: the following instruction, two newlines, then the problem.

```text
{cfg["instruction"]}
```

The saved generation defaults are **not** the evaluation protocol. See [evaluate.py]({GH}/blob/main/evaluate.py) for the explicit `GenerationConfig`, `use_model_defaults=False`, left padding and EOS handling.

## Limits

This is a one-seed, one-benchmark study. Bootstrap intervals resample questions, not training runs. A correct final number can mask invalid intermediate calculations. Responses can be wrong or truncated. Check calculations independently; do not rely on this model for consequential decisions.
"""
        (out / (key + ".md")).write_text(text)


if __name__ == "__main__":
    cards()
    file = Path("README.md")
    text = file.read_text()
    for key, block in tables():
        begin = "<!-- " + key + " -->"
        end = "<!-- /" + key + " -->"
        assert text.count(begin) == text.count(end) == 1
        text = (
            text.split(begin)[0]
            + begin
            + "\n"
            + block
            + "\n"
            + end
            + text.split(end)[1]
        )
    file.write_text(text)
