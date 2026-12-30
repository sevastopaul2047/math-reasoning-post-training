# Does GRPO improve math answers beyond supervised fine-tuning?

**Qwen2.5-Instruct · GSM8K · 0.5B and 1.5B parameters · 500 matched test questions**

At 0.5B, GRPO answered **24 more questions correctly** than spending roughly the same additional GPU time on supervised fine-tuning (SFT). But it answered only **eight more** than stopping continued SFT after 200 updates. The first difference has a paired 95% interval above zero; the second does not. At 1.5B, GRPO added just **two net correct answers** over SFT, with 57 gains and 55 losses.

The clearest improvement came from learning the worked solutions and answer format through SFT. The clearest cost of GRPO was **longer responses that more often ran out of space**. This study measures final answers, not the correctness of every reasoning step.

[Results](#results-at-a-glance) · [Paired comparisons](#what-improved) · [Failure cases](#what-did-not-improve) · [Training](#training-dynamics) · [Checkpoints](#checkpoints-and-evidence) · [Reproduce on CPU](#reproduce-on-cpu)

## Results at a glance

![Strict accuracy on 500 matched questions, ranging from 0.6% for 0.5B Instruct to 52.8% for 1.5B GRPO](figures/accuracy.png)

All eight rows use the same questions in the same order, the same user instruction, and verified greedy decoding. The two continued-SFT rows are snapshots of **one** control run. GRPO always starts from SFT.

<!-- scores -->
| State | Correct | Strict | Relaxed | + box¹ | Valid | Tokens² | Truncated |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B Instruct | 3 | 0.6% | 0.6% | 4.0% | 9.6% | 115.8 | 16.0% |
| 0.5B SFT | 170 | 34.0% | 34.0% | 34.0% | 96.6% | 123.3 | 3.6% |
| 0.5B SFT + GRPO | 186 | 37.2% | 37.2% | 37.2% | 92.0% | 135.7 | 7.6% |
| 0.5B continued SFT · 200 | 178 | 35.6% | 35.6% | 35.6% | 98.4% | 125.4 | 2.0% |
| 0.5B continued SFT · timed | 162 | 32.4% | 32.4% | 32.4% | 98.6% | 119.4 | 0.8% |
| 1.5B Instruct | 159 | 31.8% | 32.4% | 36.6% | 45.4% | 186.0 | 6.8% |
| 1.5B SFT | 262 | 52.4% | 52.4% | 52.4% | 98.4% | 122.8 | 1.8% |
| 1.5B SFT + GRPO | 264 | 52.8% | 52.8% | 52.8% | 93.2% | 145.1 | 6.6% |
<!-- /scores -->

¹ **+ box** is a separate, post-hoc score: relaxed parsing plus a terminal numeric LaTeX box. It was never used for reward or checkpoint selection. **Valid** means strict parsing succeeded, even if the number was wrong. ² Mean generated tokens, including the first end token when present. [Exact counts and rates](report/metrics.csv)

## What improved

**SFT changed both arithmetic performance and how often the answer could be scored.** Strict accuracy rose from 0.6% to 34.0% at 0.5B and from 31.8% to 52.4% at 1.5B. SFT also raised the share of parseable answers from 9.6% to 96.6% and from 45.4% to 98.4%, respectively. The strict gains cannot be interpreted as pure improvements in reasoning.

**GRPO versus the SFT starting point.** At 0.5B, 53 previously wrong answers became correct, while 37 correct answers became wrong. At 1.5B, 112 answers changed correctness for a net gain of two. Both intervals include zero. The larger model had the best absolute score, but there is no clear evidence that the *incremental* gain depends on size.

![GRPO minus SFT by model size and the difference of those gains, with paired bootstrap intervals](figures/gains.png)

**GRPO versus continued supervision.** Both branches started from exactly the same 0.5B SFT weights. At equal update counts, GRPO led by 1.6 percentage points (pp), an inconclusive result. Against the longer, roughly time-matched run it led by 4.8 pp, with 71 gains and 47 losses. This supports a narrow conclusion about the two schedules tested, not a general ranking of training algorithms.

![GRPO outscored 200 more SFT steps by 1.6 points and time-matched SFT by 4.8 points](figures/controls.png)

### Paired estimates

Gained and lost refer to the **first model relative to the second** in each subtraction. A gain is a wrong-to-right transition on one question. The final row compares two changes rather than two checkpoints.

<!-- effects -->
| Comparison | Gained | Lost | Δ (pp) | 95% interval (pp) |
| :--- | ---: | ---: | ---: | ---: |
| 0.5B SFT − Instruct | 169 | 2 | +33.4 | [+29.2, +37.6] |
| 0.5B GRPO − SFT | 53 | 37 | +3.2 | [-0.6, +6.8] |
| 0.5B GRPO − step control | 64 | 56 | +1.6 | [-2.8, +6.0] |
| 0.5B GRPO − time control | 71 | 47 | +4.8 | [+0.6, +9.2] |
| 1.5B SFT − Instruct | 157 | 54 | +20.6 | [+15.2, +26.0] |
| 1.5B GRPO − SFT | 57 | 55 | +0.4 | [-3.6, +4.6] |
| GRPO gain: 1.5B − 0.5B | — | — | -2.8 | [-8.4, +3.0] |
<!-- /effects -->

For each contrast, subtract the two binary correctness flags per question and average. We resampled 500 question IDs with replacement 10,000 times (NumPy seed 42), using the **same resample across all states**, and took the 2.5th and 97.5th percentiles. The size comparison subtracts the 0.5B gain from the 1.5B gain inside each resample. These are pointwise intervals without a multiple-comparison correction. They describe uncertainty over questions, **not variability across training seeds**. An interval containing zero does not establish equivalence. [All 84 pairwise estimates across three scoring rules](report/pairs.csv)

## What did not improve

### Longer answers, fewer valid endings

![SFT versus GRPO: valid answers decline, token counts and truncation increase at both sizes](figures/behavior.png)

- **0.5B:** GRPO added 12.3 tokens on average. Valid answers fell by 4.6 pp, and truncations rose from 18 to 38.
- **1.5B:** GRPO added 22.3 tokens on average. Valid answers fell by 5.2 pp, and truncations rose from 9 to 33.

The 320-token cap matters, but it does not explain most regressions. Of the 40 invalid 0.5B GRPO responses, 38 hit the limit; at 1.5B it was 33 of 34. Yet only **4 of 37** previously correct answers lost at 0.5B and **2 of 55** lost at 1.5B ended at the cap. Most lost answers were completed, not cut short. We did not test whether a higher limit would rescue any of them.

### A correct answer is not a proof

The counts above are computed from all saved predictions. The examples below are **AI-assisted qualitative inspection** of selected, real outputs, not a random sample or an estimate of error prevalence. Row numbers are zero-based GSM8K test IDs. [Read the complete questions and unedited responses](report/examples.md).

**A missed day and a bad subtraction.** In [row 678](report/examples.md#row-678), Karen works three hours per day for two days. The 0.5B SFT model treated one day's earnings as the total. GRPO kept the time units straight:

```text
SFT:  Karen earns $20 x 3 = $<<20*3=60>>60 in two days.
      #### 60
GRPO: Karen earns $20 x 3 = $<<20*3=60>>60 per day.
      Karen earns $60 x 2 = $<<60*2=120>>120 in two days.
      #### 120
```

In [row 884](report/examples.md#row-884), 1.5B SFT wrote `<<200-40-80-30=190>>`. GRPO summed the 150 toys given away, then subtracted them from 200 to get 50. The calculator-style annotations are generated text; no calculator executed them.

**Correct work, wrong quantity.** In [row 305](report/examples.md#row-305), the question asks how many matches John *lost*. The 1.5B SFT answer was four. GRPO also found four losses, then computed the wins and returned those instead:

```text
He beat 80% of the people so he lost 20*.20 = <<20*.20=4>>4 people
He beat 20-4 = <<20-4=16>>16 people
#### 16
```

In [row 940](report/examples.md#row-940), 0.5B GRPO counted `7*5=35` rows instead of multiplying by the eight children in each row. SFT had returned 280.

**Solved, then truncated.** In [row 181](report/examples.md#row-181), 1.5B GRPO reached `<<40*4=160>>160 red roses` in its second sentence. It continued adding unrelated quantities until token 320, ending at “Sandra had ordered”. SFT stopped with `#### 160`. In [row 111](report/examples.md#row-111), 0.5B GRPO finished but appended `liters` after the number, so the strict parser rejected it. A format failure does not imply the number itself was right.

**Right number, flawed reasoning.** In [row 289](report/examples.md#row-289), 0.5B GRPO wrote `<<480/60=80>>` instead of 8. That intermediate result was not needed: the model later computed `480/30=16` and earned full credit. In [row 464](report/examples.md#row-464), 1.5B GRPO wrote `<<1-5=6>>` and reversed several race-position changes, yet finished with the correct `#### 6`. The reward cannot distinguish these responses from sound derivations.

### Why the baseline is sensitive to formatting

Only 48 of 500 original 0.5B responses were strictly parseable. **193** contained multiple `####` markers and **90** contained none. The relaxed parser accepts some bare or labeled numeric endings, but not arbitrary numbers embedded in prose. [Row 1002](report/examples.md#row-1002) correctly solves `8x = 64` and concludes with `\boxed{8}` rather than `#### 8`.

The supplementary parser accepts one terminal numeric `\boxed{…}` when relaxed parsing fails, rejecting conflicting answer markers. It recovers **17** additional 0.5B baseline answers (3 → 20 correct) and **21** additional 1.5B baseline answers beyond relaxed scoring (162 → 183). It changes none of the six trained-state accuracies. It is a sensitivity check, not a replacement primary metric or an exhaustive measure of mathematical competence.

## Experimental design

![The two Instruct checkpoints each receive SFT then GRPO. The 0.5B SFT checkpoint also branches to continued SFT at two stopping points.](figures/pipeline.png)

**Questions.** Does GRPO improve on the supervised checkpoint? Could additional supervision produce a similar gain at equal update count or GPU time? Does the gain differ between two sizes of the same model family?

**Data.** We used [GSM8K `main` at a fixed revision](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866). Seed 42 shuffled the 7,473 training rows. We held out 256 for validation, leaving 7,217 for training. The initial SFT pass dropped the last incomplete batch, so each size saw 7,200 worked solutions. We sampled 500 distinct rows without replacement from the official 1,319-question test split. The extension checked the original manifest hash and regenerated all IDs. No test row trained a model or selected a checkpoint. [Split code](prepare.py) · [Question IDs and targets](evidence/questions.jsonl)

**Prompt.** The tokenizer's chat template wraps one user message: this instruction, two newlines, then the problem. A generation prompt starts the assistant turn.

```text
Show your worked calculations. End with exactly one line in the format #### <answer>, using only a number after ####.
```

**Supervised fine-tuning (SFT)** teaches the model to predict the demonstration one token at a time. Prompt and padding labels are masked. Only the assistant's worked solution and end token contribute to the loss. Each size used 225 full-parameter AdamW updates at a constant `1e-5`, effective batch 32 (eight microbatches of four), a 1,024-token ceiling, zero weight decay and gradient clipping at norm 1.

**Group Relative Policy Optimization (GRPO)** samples several answers to the same question. The model gets a relative learning signal when some do better than others. A correct, unambiguous final number earns 1; everything else earns 0. The [verifier](verifier.py) uses exact rational arithmetic to normalize signed decimals, grouped thousands and simple fractions. Strict scoring requires exactly one `####` marker on a final line containing only the marker, whitespace and number. There is no LLM judge, reward for intermediate steps or explicit length penalty.

Both GRPO runs used TRL `GRPOTrainer`, 200 updates, constant `1e-6`, four prompts × four sampled completions per update, 320 new tokens, temperature 0.9 and no KL penalty (`beta=0`). The original rollout logs show inherited top-p 0.8 and repetition penalty 1.1; the larger run set them explicitly. Top-k filtering was disabled. The 0.5B batch held 16 completions; 1.5B accumulated four microbatches of four. Each run generated 3,200 completions, not 3,200 distinct problems.

**Controls.** Continued SFT restarted AdamW from the same 0.5B SFT weights with the original SFT learning rate and batch size. The run reshuffled each pass with seeds 43–52 and saved both checkpoints without consulting the test scores. Step 200 took 168.2 training seconds. Step 2,133 took 1,794.017 seconds, covering 68,256 example presentations (nine full passes plus 108 updates). This is **approximate compute matching**: the target was the original GRPO training interval of about 29m 54s, including rollout and some overhead. The control timed synchronized training steps, excluding validation and checkpoint publication. Equal wall time does not imply equal FLOPs, tokens, data exposure or equally tuned learning rates.

### Corrected evaluation and engineering issues

The original evaluation requested greedy decoding but allowed Transformers to inherit model-specific defaults. The [saved warnings](evidence/jobs.json) show sampling and other overrides. We reloaded the exact original 0.5B weight revisions, disabled `use_model_defaults`, explicitly set `do_sample=False` and `num_beams=1`, and checked the resolved configuration before generation. Every corrected state used left padding, batches of 32, a 320-token limit, the same stop IDs and no repetition penalty. [Evaluation code](evaluate.py) · [Effective settings](report/decoding.csv)

The [original archive](evidence/original.zip) remains separate. Its 0.5B strict scores were **0.6%, 28.6%, 32.4%** for Instruct, SFT and GRPO. All 500 Instruct response strings matched the corrected run, but only two SFT and one GRPO strings did. We do not assume the override affected every checkpoint equally. The old GRPO score of 32.4% is unrelated to the corrected time control's identical score. [Archive comparison](report/original.csv)

Three extension workers initially stopped before training because shared imports had been removed. The [fix](https://github.com/sevastopaul2047/math-reasoning-post-training/commit/7a8a3159794cbdb5301dd4bb1dfff0237f54d02d) restored the imports, tested all preparation paths, archived the failure logs and allowed one guarded retry. The workers used separate artifact paths. GPU smoke tests checked loss, parameter changes and checkpoint reloads before training; smoke weights were discarded.

## Training dynamics

![SFT training loss at every update and trailing 15-update means for both model sizes](figures/online-loss.png)

**Online loss** measures a changing model on changing mini-batches. Mean loss over the first and last 25 updates fell from 0.480 to 0.418 at 0.5B and from 0.390 to 0.349 at 1.5B. **Validation loss** instead scores a fixed checkpoint on all 256 held-out solutions, weighted by assistant tokens. After initial SFT it was 0.418 and 0.351, respectively.

![0.5B held-out loss rises from 0.418 at SFT to 0.879 after 2,133 additional updates](figures/validation.png)

The continued-SFT run's held-out loss was 0.438 at step 200, dipped to 0.432 at 225, then reached 0.879 at 2,133. Meanwhile the last logged training batch had loss 0.028. Fitting repeated demonstrations more closely while assigning lower likelihood to unseen solutions is **consistent with overfitting**. It does not establish why time-matched accuracy fell. Reference-solution likelihood and final-answer accuracy measure different things: at step 200, validation loss was already higher even though strict accuracy improved. Stopping time, optimizer restart, learning rate and the sampled questions also matter. [Validation series](report/validation.csv) · [Online control samples](report/continued-online.csv)

![GRPO training reward and share of four-answer groups containing both correct and incorrect responses](figures/reward.png)

Across the first versus last 25 updates, training reward rose from 35.8% to 47.3% at 0.5B and from 53.0% to 64.3% at 1.5B. Only **378/800** and **389/800** groups, respectively, mixed successes and failures. Uniform groups provide no within-group reward contrast. Higher sampled training reward did not translate into a comparably large greedy test gain, particularly at 1.5B. [Rollout series](report/rollouts.csv) · [Training summary](report/training.csv)

## Compute and provenance

Each job used one NVIDIA A100 80 GB. Both sizes used full-parameter BF16 autocast with FP32 master weights, not LoRA. PyTorch 2.8.0 CUDA 12.8, Transformers 4.57.1, TRL 0.24.0 and Accelerate 1.11.0. Training seed: 42. [Original configuration](config.json) · [Extension configuration](extension.json) · [Pinned dependencies](requirements.txt)

<!-- jobs -->
| HF Job | GPU runtime | Elapsed incl. queue |
| :--- | ---: | ---: |
| [original](https://huggingface.co/jobs/sevastopaul2041/6b34e39362d8b2d468cf1a87) | 42m 17s | 42m 25s |
| [results-greedy](https://huggingface.co/jobs/sevastopaul2041/6b34f7c862d8b2d468cf35ca) | 8m 01s | 9m 51s |
| [continued-sft](https://huggingface.co/jobs/sevastopaul2041/6b34f7c862d8b2d468cf35c8) | 36m 48s | 38m 19s |
| [scale-1.5b](https://huggingface.co/jobs/sevastopaul2041/6b34f7c862d8b2d468cf35c6) | 52m 10s | 52m 40s |
<!-- /jobs -->

Successful jobs used 2h 19m 16s of GPU runtime in aggregate. Three failed startups added 98 seconds. At the recorded $2.50/hour rate, rounding each job up to a minute gives about **$6.04** across all seven jobs. This includes evaluation, uploads and startup, not just optimizer time. [All job records](report/jobs.csv) (live job pages may require account access).

## Checkpoints and evidence

- **0.5B:** [Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) → [SFT](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-sft) → [GRPO](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-grpo) · [Corrected predictions](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-grpo/tree/f8362ba258b0bf37d9b072fa0eb6c1a8c8cbd6a7/results-greedy)
- **0.5B controls:** [Time-matched weights](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-continued-sft) · [Both evaluations](https://huggingface.co/sevastopaul2041/qwen2.5-0.5b-gsm8k-continued-sft/tree/181dc5288d7454bb6dda89817e8659b7def64801/results). The 200-step weights are a private bucket snapshot, not a sixth public model.
- **1.5B:** [Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) → [SFT](https://huggingface.co/sevastopaul2041/qwen2.5-1.5b-gsm8k-sft) → [GRPO](https://huggingface.co/sevastopaul2041/qwen2.5-1.5b-gsm8k-grpo) · [Predictions and paired results](https://huggingface.co/sevastopaul2041/qwen2.5-1.5b-gsm8k-grpo/tree/015a3969e7655113fda4efdefe1a3ac95dd69f45/results)
- [Published revisions](report/checkpoints.csv) · [Hub weight sizes and SHA-256 identifiers](evidence/checkpoints.json) · [Pinned source URLs and file hashes](evidence/sources.json) · [Model and generation configurations](evidence/models.zip)
- Local snapshots: [greedy](evidence/greedy.zip), [control](evidence/control.zip), [scale](evidence/scale.zip), [original](evidence/original.zip). These contain public JSON and JSONL, not weights. The [private bucket](https://huggingface.co/buckets/sevastopaul2041/math-reasoning-post-training) retains intermediate weights, logs and recovery records.

## Reproduce on CPU

From a clean checkout with Python 3.11, no Hub credentials or GPU are required for the report. The commands below **do not train models or submit jobs**.

```bash
git clone https://github.com/sevastopaul2047/math-reasoning-post-training.git
cd math-reasoning-post-training
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python -m unittest -v test_verifier test_extension
python -m analysis.audit
python -m analysis.figures
python -m analysis.publishables
```

The audit checks archive hashes, regenerates the split, validates targets, separately parses the strict answers, checks the relaxed and post-hoc flags, and recomputes 4,000 corrected and 1,500 historical scores. It uses integer bootstrap counts to independently check all saved pairs and contrasts. Lengths and stop flags come from logged generation records, not retokenized text. `analysis.figures` regenerates all eight PNGs. `analysis.publishables` rebuilds the tables and [model card sources](report/cards) locally. To refresh public snapshots from pinned revisions and re-extract the 500 questions from the official test parquet, run `python -m analysis.fetch` before the audit.

For implementation details see [the original experiment](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/38a74770b18b6b87056e65a71c3eb0b913c55141), [extension workers](extension.py), [training functions](train.py), [worker tests](test_worker_prepared.py) and [tiny CPU integration test](cpu_check.py). The latter two need the training environment. The historical paid [submission script](submit.py) is account-, deadline- and destination-specific; it is not part of report reproduction.

## Limitations

This is one seed, two related checkpoints and one 500-question subset of a public English math benchmark. The same questions were revisited during the evaluation correction. The models' pretraining exposure is unknown. Different initial capabilities, formatting habits and microbatch schedules complicate size comparisons. There is no 1.5B continued-SFT control, no sweep over stopping times or learning rates and no independent grading of reasoning traces. A stronger test would repeat seeds, tune the control on validation data, and evaluate on fresh questions under multiple output budgets.

## References

- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), 2021. GSM8K question text: [OpenAI, MIT](evidence/GSM8K-LICENSE).
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024. GRPO implementation: [TRL 0.24.0](https://huggingface.co/docs/trl/v0.24.0/en/grpo_trainer).
- Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115), 2024. Model weights: [Apache 2.0](MODEL_LICENSE).
