# math-reasoning-post-training

Compare Qwen2.5-0.5B-Instruct, full SFT, then TRL GRPO on GSM8K main. This is the implementation, not a results report. Base weights: Apache-2.0; GSM8K: MIT. See `config.json` for revisions and settings.

## Execution

- Training environment: pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime (amd64 digest in `submit.py`), `pip install -r requirements.txt`. `python -m unittest` checks the verifier. `OMP_NUM_THREADS=3 python cpu_check.py` exercises tiny random Qwen with real tokenization, simulated mixed rewards and mocked publication, not research metrics.
- Submission environment: `huggingface_hub==2.8.0`, authenticated with repo, bucket, billing-read and Jobs permissions. `python submit.py` only checks readiness. `python submit.py --launch` submits one paid job. Guards are deliberately account-, grant- and date-specific. The verified public Git commit is packed with git archive, checksum checked inside the container, and run with a writable private bucket. Do not resubmit to resume.
- `hf jobs inspect ID`, `hf jobs logs ID`, `hf jobs stats ID`; emergency stop: `hf jobs cancel ID`. No automatic paid retries.

## Protocol

`prepare.py` shuffles official training indices with seed 42, holds out 256, and samples test indices without replacement. The validation decoding pilot selects a fixed test prefix before baseline evaluation. `evaluate.py` uses left-padded greedy decoding. Strict scoring requires one standalone final `#### number` line; relaxed also accepts a bare number, currency or answer label. Exact rational arithmetic, no judge. Length includes EOS when generated. Incomplete passes are marked and should not be compared as full evaluations.

`train.py` checks masking, overfits a long batch for two steps, reloads the checkpoint, then resets to the untouched base. SFT uses PyTorch AdamW, FP32 parameters with BF16 autocast, assistant-only loss, constant LR, and a time-limited prefix of complete batches (up to 225). Online loss is separate from token-weighted held-out loss. The published SFT files are reloaded locally for evaluation and GRPO. Four completions per group, four groups per update, no KL penalty (`beta=0`). The callback estimates remaining steps from elapsed rollout and optimizer time and reserves the measured evaluation time plus upload margin.

Private bucket `hf://buckets/sevastopaul2041/math-reasoning-post-training`: `checkpoints/{stage}-{step}/` holds selected intermediate model/tokenizer snapshots (not optimizer state); `results/` contains config, splits, metadata, events, stage metrics and predictions. Final weights go to `sevastopaul2041/qwen2.5-0.5b-gsm8k-{sft,grpo}` with results under `results/`. Failed weight uploads fall back to `recovery/`. Inspect events and actual step counts before interpreting any run.
