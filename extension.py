"""Three disjoint workers; no job schedules or waits for another job."""

import gc
import hashlib
import json
import os
import random
import signal
import time
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

import train as t
from compare import STAGES, paired, read_group, readme_section
from retry_guard import archive_failed_event

X = json.loads(Path("extension.json").read_text())
A, B, C = STAGES
SMALL = t.C["base"]
SMALL_REV = t.C["revision"]
SOURCE = f"{t.OWNER}/qwen2.5-0.5b-gsm8k-"
DEST = {
    A: SOURCE + "grpo",
    B: SOURCE + "continued-sft",
    C: f"{t.OWNER}/qwen2.5-1.5b-gsm8k-grpo",
}
FINAL = {A: "grpo", B: "continued-sft", C: "grpo"}


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def prepared(kind):
    if kind == C:
        t.SIZE = "1.5b"
        scale = X["scale"]
        t.C.update(base=scale["base"], revision=scale["revision"])
        t.C["grpo"].update(scale["grpo"])
    assert t.repo(FINAL[kind]) == DEST[kind]
    t.set_seed(t.C["seed"])
    t.dump("config.json", t.C)
    t.dump("extension.json", X)
    t.dump(
        "metadata.json",
        dict(
            commit=os.environ["COMMIT"],
            job=kind,
            image=os.environ["IMAGE"],
            end=t.END,
            gpu=torch.cuda.get_device_name(),
            versions={
                p: version(p)
                for p in [
                    "transformers",
                    "datasets",
                    "trl",
                    "torch",
                    "accelerate",
                    "huggingface_hub",
                ]
            },
        ),
    )
    t.log("preparing", kind=kind)
    t.copy_files(t.OUT, t.BUCKET / t.BUCKET_RESULTS)
    path = hf_hub_download(
        SOURCE + "grpo", "results/splits.json", revision=X["original_results_revision"]
    )
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == X["split_sha256"]
    tok = t.AutoTokenizer.from_pretrained(t.C["base"], revision=t.C["revision"])
    manifest, rows = t.prepare(t.C, tok)
    assert manifest == json.loads(raw) and len(manifest["test"]) == 500
    (t.OUT / "splits.json").write_bytes(raw)
    t.sync()
    if kind != A:
        for k in ["train", "validation"]:
            items = [t.encode(r, tok) for r in rows[k]]
            for x, y in items:
                off = next(i for i, v in enumerate(y) if v != -100)
                assert (
                    off > 0
                    and len(x) <= 1024
                    and y[:off] == [-100] * off
                    and y[off:] == x[off:]
                )
            rows[k + "_encoded"] = items
    return tok, rows, manifest


def corrected(tok, rows):
    for stage, source, rev in [
        ("base", SMALL, SMALL_REV),
        ("sft", SOURCE + "sft", X["original_sft"]),
        ("grpo", SOURCE + "grpo", X["original_grpo"]),
    ]:
        t.log("loading", source=source, revision=rev)
        model = t.load(source, revision=rev)
        t.run_eval(stage, model, tok, rows["test"])
        del model
        clear()


def fence():
    if t.DEVICE == "cuda":
        torch.cuda.synchronize()


def control_train(model, tok, train, val):
    cfg = X["control"]
    target = cfg["training_seconds"]
    match = cfg["step_match"]
    b = t.C["sft"]["batch"]
    per_epoch = len(train) // b
    steps = examples = tokens = supervised = 0
    elapsed = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=t.C["sft"]["lr"], weight_decay=0.0)

    def counts():
        return dict(
            steps=steps,
            examples=examples,
            nonpadding_tokens=tokens,
            assistant_tokens=supervised,
            training_seconds=elapsed,
            full_passes=steps // per_epoch,
            steps_in_pass=steps % per_epoch,
            passes_started=(steps + per_epoch - 1) // per_epoch,
        )

    def monitor(tag):
        record = dict(
            **counts(),
            validation_loss=t.loss(model, val, tok),
            validation_examples=len(val),
        )
        t.log("control_validation", tag=tag, **record)
        t.dump(tag + "-training.json", record)
        t.sync()

    t.log(
        "control_start",
        target_seconds=target,
        step_match=match,
        steps_per_pass=per_epoch,
    )
    initial = t.probe(model)
    try:
        while elapsed < target and t.left() > 780:
            j = steps % per_epoch
            if j == 0:
                order = list(range(len(train)))
                seed = cfg["reshuffle_seed"] + steps // per_epoch
                random.Random(seed).shuffle(order)
                t.log("reshuffle", seed=seed)
            batch = [train[i] for i in order[j * b : (j + 1) * b]]
            fence()
            start = time.monotonic()
            value = t.loss(model, batch, tok, opt)
            fence()
            elapsed += time.monotonic() - start
            steps += 1
            examples += b
            tokens += sum(len(x) for x, _ in batch)
            supervised += sum(len(y) - y.count(-100) for _, y in batch)
            if steps == 1:
                assert not torch.equal(initial, t.probe(model))
            if steps % 10 == 0 or steps == 1:
                t.log("control_online", loss=value, **counts())
            if steps == match:
                t.intermediate(model, tok, "continued-sft", steps)
                monitor("step200")
            elif steps % per_epoch == 0:
                monitor(f"pass-{steps // per_epoch}")
            elif steps % 100 == 0:
                t.sync()
    except BaseException:
        if steps:
            t.publish(model, tok, "continued-sft", steps, True)
        raise
    if not steps:
        raise TimeoutError("No training time")
    opt.zero_grad(set_to_none=True)
    t.publish(model, tok, "continued-sft", steps, elapsed < target)
    monitor("time")
    return steps, elapsed


def control(tok, rows):
    model = t.load(SOURCE + "sft", revision=X["original_sft"])
    steps, seconds = control_train(
        model, tok, rows["train_encoded"], rows["validation_encoded"]
    )
    del model
    clear()
    if steps >= X["control"]["step_match"]:
        t.run_eval("step200", t.load("intermediate"), tok, rows["test"])
    clear()
    t.run_eval("time", t.load("continued-sft"), tok, rows["test"])
    if steps < X["control"]["step_match"] or seconds < X["control"]["training_seconds"]:
        raise TimeoutError("Partial control")


def scale(tok, rows):
    def base():
        return t.load(t.C["base"], revision=t.C["revision"])

    train = rows["train_encoded"]
    val = rows["validation_encoded"]
    for micro in (4, 2, 1):
        clear()
        torch.cuda.reset_peak_memory_stats()
        t.C["sft"]["micro"] = micro
        t.log("scale_smoke", micro=micro)
        try:
            step = t.smoke(base(), train, tok)
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise
            t.log("smoke_oom", micro=micro)
            continue
        peak = (
            torch.cuda.max_memory_allocated()
            / torch.cuda.get_device_properties(0).total_memory
        )
        if peak < 0.85 or micro == 1:
            break
    if peak > 0.72:
        t.C["grpo"].update(per_device_train_batch_size=2, gradient_accumulation_steps=8)
    t.dump("config.json", t.C)
    t.log("scale_ready", peak_fraction=peak, seconds_per_step=step)
    clear()
    t.set_seed(t.C["seed"])
    model = base()
    pilot = t.run_eval("validation_pilot", model, tok, rows["validation"][:32])
    estimate = max(16 * pilot * 1.4, 120)
    if t.left() < 3 * estimate + 1200:
        raise TimeoutError("Insufficient time for fixed manifest")
    base_seconds = t.run_eval("base", model, tok, rows["test"])
    estimate = max(estimate, base_seconds * 1.4)
    t.sft(model, tok, train, val, (t.left() - 2 * estimate - 1200) * 0.48, step)
    del model
    clear()
    model = t.load("sft")
    sec = t.run_eval("sft", model, tok, rows["test"])
    t.sync("sft")
    reserve = max(estimate, 1.5 * sec) + 720
    if t.left() < reserve + 90:
        raise TimeoutError("No GRPO time")
    failure = t.grpo(model, tok, rows["train"], reserve)
    del model
    clear()
    t.run_eval("grpo", t.load("grpo"), tok, rows["test"])
    if failure:
        raise RuntimeError(failure)


def collect(kind, ids):
    group = read_group(kind, t.OUT, ids)
    t.dump("paired-local.json", paired(group, **X["bootstrap"]))
    t.dump("ready.json", dict(commit=os.environ["COMMIT"], kind=kind))
    t.sync(FINAL[kind])
    # Publication precedes discovery: the last finisher can see both other commits.
    for other in STAGES:
        if other == kind:
            continue
        try:
            prefix = "results-greedy" if other == A else "results"
            rev = t.API.model_info(DEST[other]).sha

            def fetch(name):
                return Path(
                    hf_hub_download(DEST[other], f"{prefix}/{name}", revision=rev)
                )

            if (
                json.loads(fetch("ready.json").read_text())["commit"]
                != os.environ["COMMIT"]
            ):
                continue
            for stage in STAGES[other]:
                root = fetch(stage + ".jsonl").parent
            group.update(read_group(other, root, ids))
            t.log("paired_source", repo=DEST[other], revision=rev)
        except Exception as exc:
            t.log("peer_unavailable", kind=other, reason=type(exc).__name__)
    report = paired(group, **X["bootstrap"])
    t.dump("paired.json", report)
    t.log("paired", states=list(group))
    if len(group) == 8:
        (t.OUT / "comparison.md").write_text(readme_section(report))


def main(kind):
    assert kind in STAGES and t.DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    assert t.BUCKET.is_dir()
    failed_job = os.environ.get("RETRY_FAILED_JOB")
    if failed_job:
        path = archive_failed_event(t.BUCKET, kind, failed_job)
        print(f"Preserved startup failure at {path}", flush=True)
    t.BUCKET = t.BUCKET / kind
    if kind == A:
        t.RESULT_PATH = "results-greedy"
        t.BUCKET_RESULTS = "."

    def stop(*_):
        raise TimeoutError("Termination signal")

    signal.signal(signal.SIGTERM, stop)
    try:
        tok, rows, manifest = prepared(kind)
        {A: corrected, B: control, C: scale}[kind](tok, rows)
        collect(kind, manifest["test"])
        t.log("complete", kind=kind)
    except BaseException as exc:
        t.log("failed", reason=type(exc).__name__)
        raise
    finally:
        t.sync(FINAL[kind])


if __name__ == "__main__":
    main(os.environ["WORKER"])
