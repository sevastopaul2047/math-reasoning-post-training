# math-reasoning-post-training

Compare Qwen2.5-Instruct before and after SFT and GRPO on GSM8K main. Models: Apache-2.0; GSM8K: MIT. See `config.json` and `extension.json` for revisions, settings and provenance.

The [original run](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/38a74770b18b6b87056e65a71c3eb0b913c55141) is archived. Its evaluation inadvertently inherited sampling defaults. Do not mix those predictions with corrected results. New workers explicitly disable model defaults, request greedy decoding, verify the resolved configuration and record it per evaluation. The pinned original split manifest must match its SHA-256 and all regenerated IDs (7,217 train, 256 validation, 500 test).

## Extension workers

Each worker runs on a separate A100. Full-parameter BF16 autocast with FP32 master weights, one training seed (42), AdamW and assistant-response-only SFT. No test-based checkpoint selection.

- `results-greedy/`: reevaluate the three exact original 0.5B checkpoints without training. Also on the original GRPO repo under `results-greedy/`, separate from `results/`.
- `continued-sft/results/`: restart AdamW from the completed 0.5B SFT weights at 1e-5. Reshuffle each pass (seed 43 + pass index), drop incomplete batches. Publish the step-200 snapshot to `continued-sft/checkpoints/continued-sft-200/` and final weights to `sevastopaul2041/qwen2.5-0.5b-gsm8k-continued-sft`. Time synchronized training steps for 1,794 seconds, excluding validation, saving, loading and evaluation. This approximates the original GRPO elapsed training time, not equal FLOPs. Record training examples, nonpadding and supervised token counts, steps, passes and held-out loss.
- `scale-1.5b/results/`: smoke test, base evaluation, SFT, SFT evaluation, GRPO and final evaluation. Checkpoints at `sevastopaul2041/qwen2.5-1.5b-gsm8k-{sft,grpo}`. Up to 225 SFT updates and 200 GRPO updates, with time reserves. Smaller GRPO microbatches with accumulation retain 16 completions/update. Match original effective rollout sampling (temperature 0.9, top-p 0.8, no top-k filtering, repetition penalty 1.1, four samples/prompt, 320 tokens, beta 0). `train.py` provides shared training and publication functions.

Paths above are relative to `hf://buckets/sevastopaul2041/math-reasoning-post-training/`. Model repos mirror essential results. Inspect `events.jsonl` for progress and actual step counts. A `COMPLETE` marker identifies finished intermediate snapshots (weights/tokenizer, not optimizer state).

## Evaluation and analysis

Strict: a single standalone final `#### number` line. Relaxed: also accept a bare number, currency or answer label. Exact rational comparisons. Supplementary, **post-hoc**: only if relaxed fails, accept a single numeric terminal LaTeX box, rejecting conflicting markers. Only strict correctness trains GRPO. JSONL files contain predictions and per-question flags. Each worker publishes paired transitions and bootstrap intervals, then looks for other completed workers without waiting. The last worker with all eight states writes `paired.json` and `comparison.md` in its own result directory. Rerun `python compare.py LOCAL_BUCKET_ROOT > paired.json` after downloading all three result directories if needed.

The final comparison should report GRPO minus both continued-SFT controls and the difference between 1.5B and 0.5B GRPO gains over SFT. Shared bootstrap resamples (10,000, seed 42) pair by test question. These intervals measure question uncertainty only, not training randomness; conclusions are limited by a single seed, one small benchmark, approximate GPU-time matching and different microbatching. Do not infer results from pending jobs.

## Execution

Training: PyTorch 2.8.0 CUDA 12.8 image pinned by digest in `submit.py`; install `requirements.txt`. Run `python -m unittest` and `OMP_NUM_THREADS=3 python cpu_check.py` (tiny random Qwen with synthetic group rewards and mocked uploads). Submission uses a separate `huggingface_hub==2.8.0` environment. `python submit.py` checks account, budget, outputs and public main; `python submit.py --launch` submits three paid detached jobs once, with no automatic retries. The script is specific to the original account, grant and deadline. Inspect via `hf jobs inspect ID`, `hf jobs logs --tail 50 ID` or `hf jobs stats ID`.

### Recovery of the first three extension jobs

The first extension workers (corrected evaluation `6b34ef84d7c8c7969f52d565`, continued SFT `6b34ef8462d8b2d468cf295e`, and scale `6b34ef84d7c8c7969f52d563`) exited during worker preparation with `AttributeError: module 'train' has no attribute 'set_seed'`. The shared imports for `set_seed`, `AutoTokenizer`, `prepare` and `encode` had been removed. No model was loaded or trained by those jobs. Tests now cover all three worker preparation paths with mocked remote calls.

One explicit retry is supported only for those three startup failures, only if the destination folders still contain their failure event logs and no trained weights or completed predictions. The worker archives the existing bucket event under `failed-startup/<failed-job-id>/` before writing fresh results. Existing public model repository history also retains the failure records.

From a clean checkout of the updated public main branch, install the pinned training dependencies in the training environment and run `python -m unittest -v test_verifier test_extension test_worker_prepared`. Then in the separate, authenticated submission environment, run `python submit.py --retry-failed-startup` to verify the current budget, deadline and destinations without spending credits. Only after successful preflight and explicit authorization, run `python submit.py --retry-failed-startup --launch`. No automated retry loop is enabled.
