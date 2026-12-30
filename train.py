"""Single-device full-parameter training. FP32 master weights, BF16 autocast."""

import gc
import json
import os
import shutil
import statistics
import time
import traceback
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from evaluate import evaluate
from prepare import encode, prepare
from verifier import score

C = json.loads(Path("config.json").read_text())
OUT = Path("results")
OUT.mkdir(exist_ok=True)
BUCKET = Path(os.environ.get("BUCKET", "/artifacts"))
END = float(os.getenv("END", "0"))
OWNER = "sevastopaul2041"
API = HfApi()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


RESULT_PATH = "results"
BUCKET_RESULTS = "results"
SIZE = "0.5b"


def repo(stage):
    return f"{OWNER}/qwen2.5-{SIZE}-gsm8k-{stage}"


def left():
    return int(END - time.time())


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2))


def log(event, **kw):
    line = json.dumps(
        dict(
            event=event,
            utc=time.strftime("%FT%TZ", time.gmtime()),
            remaining_s=left(),
            **kw,
        ),
        default=str,
        allow_nan=False,
    )
    print(line, flush=True)
    with (OUT / "events.jsonl").open("a") as f:
        print(line, file=f)


def copy_files(src, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for f in Path(src).iterdir():
        if f.is_file():
            shutil.copyfile(f, dest / f.name)


def sync(public=None):
    try:
        copy_files(OUT, BUCKET / BUCKET_RESULTS)
    except Exception as e:
        log("bucket_sync_error", kind=type(e).__name__)
    if public:
        API.upload_folder(
            repo_id=repo(public),
            folder_path=str(OUT),
            path_in_repo=RESULT_PATH,
            commit_message="Publish experiment records",
        )


def save(model, tok, path):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    model.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    assert any(path.glob("*.safetensors"))
    assert (path / "model.safetensors").exists() or (
        path / "model.safetensors.index.json"
    ).exists()
    return path


def intermediate(model, tok, stage, step):
    path = save(model, tok, "intermediate")
    dest = BUCKET / "checkpoints" / f"{stage}-{step}"
    copy_files(path, dest)
    (dest / "COMPLETE").write_text(str(step))
    log("snapshot", stage=stage, step=step)
    sync()


def publish(model, tok, stage, steps, partial=False):
    assert steps > 0
    log("publishing", stage=stage, steps=steps, partial=partial)
    path = save(model, tok, stage)
    shutil.copyfile(Path(__file__).with_name("MODEL_LICENSE"), path / "LICENSE")
    base = C["base"] if stage == "sft" else repo("sft")
    (path / "README.md").write_text(f"""---
license: apache-2.0
base_model: {base}
datasets: [openai/gsm8k]
library_name: transformers
pipeline_tag: text-generation
---
# GSM8K {stage.upper()}
Full-parameter update of {base}, {steps} optimizer steps. Partial run: {partial}.
Experimental checkpoint. No accuracy claim. See `results/` for available evaluations.
Use the tokenizer chat template with this user instruction followed by the question:

{C["instruction"]}

[Source](https://github.com/sevastopaul2047/math-reasoning-post-training/tree/{os.getenv("COMMIT", "main")})
""")
    try:
        info = API.upload_folder(
            repo_id=repo(stage),
            folder_path=str(path),
            commit_message=f"{stage} step {steps}",
        )
        for weight in path.glob("*.safetensors*"):
            assert API.file_exists(repo(stage), weight.name, revision=info.oid)
    except Exception:
        copy_files(path, BUCKET / "recovery" / stage)
        raise
    log("published", stage=stage, revision=info.oid)
    sync()


def batch(rows, pad):
    size = max(len(x) for x, y in rows)

    def tensor(k, p):
        return torch.tensor(
            [r[k] + [p] * (size - len(r[k])) for r in rows], device=DEVICE
        )

    x, y = tensor(0, pad), tensor(1, -100)
    mask = (
        torch.arange(size, device=DEVICE)[None, :]
        < torch.tensor([len(r[0]) for r in rows], device=DEVICE)[:, None]
    )
    return dict(input_ids=x, labels=y, attention_mask=mask.long())


def amp():
    return torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda")


def loss(model, rows, tok, opt=None):
    model.train(opt is not None)
    micro = C["sft"]["micro"]
    total = 0.0
    tokens = 0
    if opt:
        opt.zero_grad(set_to_none=True)
    for i in range(0, len(rows), micro):
        x = batch(rows[i : i + micro], tok.pad_token_id)
        count = (x["labels"] != -100).sum().item()
        with torch.set_grad_enabled(opt is not None), amp():
            value = model(**x, use_cache=False).loss
        assert torch.isfinite(value)
        if opt:
            (value / (len(rows) // micro)).backward()
        total += value.item() * count
        tokens += count
    if opt:
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        assert norm.item() > 0
        opt.step()
    return total / tokens


def probe(model):
    return model.model.layers[0].self_attn.v_proj.weight.detach().clone()


def load(src, **kw):
    return AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, **kw).to(
        DEVICE
    )


def smoke(model, train, tok):
    b = C["sft"]["batch"]
    rows = sorted(train, key=lambda r: -len(r[0]))[:b]
    opt = torch.optim.AdamW(model.parameters(), lr=C["sft"]["lr"], weight_decay=0.0)
    original = probe(model)
    start = time.monotonic()
    a = loss(model, rows, tok, opt)
    updated = probe(model)
    assert not torch.equal(original, updated)
    second = loss(model, rows, tok, opt)
    assert second < a, (a, second)
    sec = (time.monotonic() - start) / 2
    save(model, tok, "smoke")
    reloaded = load("smoke")
    assert torch.equal(probe(model), probe(reloaded))
    log(
        "smoke_passed",
        initial_loss=a,
        second_loss=second,
        seconds_per_step=sec,
        peak_bytes=torch.cuda.max_memory_allocated() if DEVICE == "cuda" else 0,
    )
    return sec


def run_eval(stage, model, tok, rows):
    log("evaluation", stage=stage)
    with amp():
        metrics = evaluate(model, tok, rows, C, OUT / f"{stage}.jsonl", log, left)
    dump(stage + ".json", metrics)
    log("evaluation_metrics", stage=stage, **metrics)
    sync()
    if not metrics["complete"]:
        raise TimeoutError("Partial evaluation")
    return metrics["seconds"]


def sft(model, tok, train, val, budget, step_s):
    cfg = C["sft"]
    b = cfg["batch"]
    n = min(len(train) // b, int(budget / (1.2 * step_s)))
    if n < 1:
        raise TimeoutError("No SFT budget")
    log("sft_start", planned=n)
    start = time.monotonic()
    done = 0
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    try:
        for i in range(n):
            if i and time.monotonic() - start + 2 * step_s > budget:
                break
            t = time.monotonic()
            value = loss(model, train[i * b : (i + 1) * b], tok, opt)
            done = i + 1
            step_s = time.monotonic() - t
            log("sft_online", step=done, loss=value, examples_per_second=b / step_s)
            if done == max(1, n // 2) and done < n:
                intermediate(model, tok, "sft", done)
            elif done % 25 == 0:
                sync()
    except BaseException:
        if done:
            publish(model, tok, "sft", done, True)
        raise
    opt.zero_grad(set_to_none=True)
    publish(model, tok, "sft", done, done < n)
    log(
        "sft_validation", step=done, examples=len(val), fixed_loss=loss(model, val, tok)
    )


class Guard(TrainerCallback):
    def __init__(self, tok, reserve):
        self.tok = tok
        self.reserve = reserve
        self.done = 0
        self.snapshot = False

    def on_train_begin(self, args, state, control, **kw):
        self.start = time.monotonic()

    def on_step_end(self, args, state, control, model, **kw):
        self.done = state.global_step
        elapsed = time.monotonic() - self.start
        sec = elapsed / self.done
        feasible = min(
            args.max_steps,
            self.done + max(0, int((left() - self.reserve) / (1.3 * sec))),
        )
        log("grpo_step", step=self.done, seconds_per_step=sec, estimated_total=feasible)
        if self.done >= feasible:
            control.should_training_stop = True
        elif not self.snapshot and self.done >= max(3, feasible // 2):
            intermediate(model, self.tok, "grpo", self.done)
            self.snapshot = True
        elif self.done % 10 == 0:
            sync()
        return control

    def on_log(self, args, state, control, logs, **kw):
        log("trl", step=state.global_step, values=logs)


def grpo(model, tok, rows, reserve):
    cfg = C["grpo"]
    group = cfg["num_generations"]
    guard = Guard(tok, reserve)
    data = Dataset.from_list(
        [dict(prompt=r["prompt"], target=r["target"]) for r in rows]
    )

    def reward(completions, target, completion_ids, prompts, **kw):
        values = [score(s, t) for s, t in zip(completions, target, strict=True)]
        assert len(values) % group == 0
        assert all(
            len(set(prompts[i : i + group])) == 1 for i in range(0, len(values), group)
        )
        totals = [sum(values[i : i + group]) for i in range(0, len(values), group)]
        log(
            "rollout",
            step=guard.done + 1,
            mean=statistics.mean(values),
            variance=statistics.pvariance(values),
            mixed=statistics.mean(0 < x < group for x in totals),
            zero=totals.count(0) / len(totals),
            lengths=list(map(len, completion_ids)),
            truncation=statistics.mean(
                x[-1] not in [tok.eos_token_id, tok.pad_token_id]
                for x in completion_ids
            ),
        )
        return values

    args = GRPOConfig(
        **cfg,
        output_dir="trainer",
        seed=C["seed"],
        bf16=DEVICE == "cuda",
        use_cpu=DEVICE == "cpu",
        save_strategy="no",
        report_to="none",
        logging_steps=1,
        disable_tqdm=True,
        weight_decay=0.0,
    )
    tok.padding_side = "left"
    model.config.use_cache = True
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        args=args,
        reward_funcs=reward,
        train_dataset=data,
        callbacks=[guard],
    )
    actual, _ = model._prepare_generation_config(trainer.generation_config)
    log("rollout_config", settings=actual.to_dict())
    if SIZE == "1.5b":
        assert (
            actual.do_sample
            and actual.temperature == 0.9
            and actual.top_p == 0.8
            and actual.repetition_penalty == 1.1
            and actual.top_k in (None, 0)
        )
    before = probe(model)
    log("grpo_start", reserve=reserve)
    failure = None
    try:
        trainer.train()
    except Exception as e:
        failure = type(e).__name__
        traceback.print_exc()
        log("grpo_interrupted", kind=failure)
        if trainer.optimizer:
            trainer.optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    if (
        not guard.done
        or not torch.isfinite(probe(model)).all()
        or torch.equal(before, probe(model))
    ):
        raise RuntimeError("No verified GRPO update")
    publish(
        model, tok, "grpo", guard.done, bool(failure) or guard.done < cfg["max_steps"]
    )
    return failure


if __name__ == "__main__":
    raise SystemExit(
        "Library only. The original training run is archived. Use submit.py for new workers."
    )
