"""Launch once using huggingface_hub==2.8.0 outside the training environment."""

import argparse
import base64
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

from retry_guard import FAILED_JOBS, safe_startup_paths

OWNER = "sevastopaul2041"
PROJECT = "math-reasoning-post-training"
BUCKET = f"{OWNER}/{PROJECT}"
IMAGE = "pytorch/pytorch@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385"
DEADLINE = int(datetime.datetime.fromisoformat("2026-12-30T16:30:00+00:00").timestamp())
QUEUE = 600
BOOT = """set -euo pipefail
mkdir -p /tmp/math-run; cd /tmp/math-run
now=$(date +%s)
export END=$((now+RUN_SECONDS-300))
if (( END > HARD_STOP-300 )); then END=$((HARD_STOP-300)); fi
limit=$((END+180-now))
(( limit > 600 )) || exit 70
printf '%s' "$SOURCE" | base64 -d > source.tgz
echo "$DIGEST  source.tgz" | sha256sum -c -
tar -xzf source.tgz
unset SOURCE
echo "commit=$COMMIT internal_end=$END"
exec timeout --kill-after=30s "$limit" bash -ec '
python -m pip install --disable-pip-version-check -q -r requirements.txt
python -m unittest -v test_verifier test_extension test_worker_prepared
exec python -u extension.py'
"""


def git(*args):
    return subprocess.check_output(["git", *args])


def require(ok, what):
    if not ok:
        raise SystemExit("Preflight failed: " + what)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--retry-failed-startup", action="store_true", help="Explicit one-time retry of the three known startup-only failures")
    args = parser.parse_args()
    sha = git("rev-parse", "HEAD").decode().strip()
    remote = f"https://github.com/sevastopaul2047/{PROJECT}"
    require(
        not git("status", "--porcelain")
        and git("ls-remote", remote, "refs/heads/main").decode().split()[0] == sha,
        "clean public main",
    )
    source = git("archive", "--format=tar.gz", sha)
    h = HfApi()
    require(h.whoami()["name"] == OWNER and get_token(), "account")
    config = json.loads(Path("extension.json").read_text())
    limits = config["minutes"]
    require(h.bucket_info(BUCKET).private, "private bucket")
    roots = {
        item.path.strip("/") for item in h.list_bucket_tree(BUCKET, recursive=False)
    }
    require("results" in roots, "original results")
    retry = args.retry_failed_startup
    if retry:
        require(
            set(limits) == set(FAILED_JOBS)
            and safe_startup_paths(item.path for item in h.list_bucket_tree(BUCKET, recursive=True)),
            "only verified startup failure artifacts allowed",
        )
    else:
        require(not roots.intersection(limits), "unused destinations")
    for model in ["0.5b-gsm8k-continued-sft", "1.5b-gsm8k-sft", "1.5b-gsm8k-grpo"]:
        allowed = {".gitattributes"}
        if retry and model != "1.5b-gsm8k-sft":
            allowed.add("results/events.jsonl")
        files = set(h.list_repo_files(f"{OWNER}/qwen2.5-{model}"))
        require(files <= allowed, "no trained destination weights or successful outputs")
        if retry and model != "1.5b-gsm8k-sft":
            require("results/events.jsonl" in files, "expected startup log")
    for stage in ("sft", "grpo"):
        r = f"{OWNER}/qwen2.5-0.5b-gsm8k-{stage}"
        require(
            h.file_exists(r, "model.safetensors", revision=config["original_" + stage]),
            stage,
        )
        corrected = {x for x in h.list_repo_files(r) if x.startswith("results-greedy/")}
        expected = {"results-greedy/events.jsonl"} if retry and stage == "grpo" else set()
        require(corrected == expected, "no prior corrected predictions")
    require(
        h.inspect_job(job_id=config["original_job"]).status.stage == "COMPLETED",
        "original",
    )
    labels = {"math-" + k.replace(".", "-"): k for k in limits}
    if retry:
        for failed_id in FAILED_JOBS.values():
            require(h.inspect_job(job_id=failed_id).status.stage == "ERROR", "verified failed job")
    for j in h.list_jobs():
        require(
            j.status.stage in ["COMPLETED", "CANCELED", "ERROR", "DELETED"],
            "concurrent job",
        )
        label = (j.labels or {}).get("name")
        if label in labels:
            require(
                retry and j.id == FAILED_JOBS[labels[label]] and j.status.stage == "ERROR",
                "unexpected prior worker; second retry prohibited",
            )
    gpu = next(g for g in h.list_jobs_hardware() if g.name == "a100-large")
    require(
        gpu.unit_label == "minute"
        and gpu.unit_cost_micro_usd <= 41667
        and gpu.availability == "available",
        "hardware",
    )
    credits = h.get_credits()
    require(credits.billing_mode == "prepaid", "prepaid")
    grant = sum(
        b.balance_usd
        for b in credits.balances
        if b.type == "granted"
        and b.name == "Free coupon HuggingFacexNeurIPS2026Repro20b"
        and b.expires_at.timestamp() >= DEADLINE + 1800
    )
    purchased = sum(b.balance_usd for b in credits.balances if b.type == "purchased")
    available = int((DEADLINE - time.time() - QUEUE - 900) // 60)
    limits = {k: min(v, available) for k, v in limits.items()}
    cost = (sum(limits.values()) + 3 * len(limits)) * gpu.unit_cost_micro_usd / 1e6
    prior = 18.074978 - grant
    require(
        available >= 90
        and 0 <= prior
        and prior + cost < 17
        and cost <= min(11.25, grant - 1)
        and purchased == 5,
        "time or funding",
    )
    print(
        dict(
            sha=sha,
            minutes=limits,
            queue=QUEUE,
            cost_with_three_extra_minutes_each=cost,
            grant=grant,
            purchased=purchased,
            prior=prior,
            source_bytes=len(source),
        ),
        flush=True,
    )
    if not args.launch:
        return
    # Submission is asynchronous. No wait between job requests and no retry loop.
    for kind in reversed(limits):
        seconds = limits[kind] * 60
        job = h.run_job(
            image=IMAGE,
            command=["bash", "-c", BOOT],
            namespace=OWNER,
            name="math-" + kind.replace(".", "-"),
            flavor=gpu.name,
            timeout=seconds,
            scheduling_timeout=QUEUE,
            attempts=1,
            secrets={"HF_TOKEN": get_token()},
            volumes=[
                Volume(
                    type="bucket",
                    source=BUCKET,
                    mount_path="/artifacts",
                    read_only=False,
                )
            ],
            env=dict(
                WORKER=kind,
                RETRY_FAILED_JOB=FAILED_JOBS[kind] if retry else "",
                OMP_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="2",
                SOURCE=base64.b64encode(source).decode(),
                DIGEST=hashlib.sha256(source).hexdigest(),
                IMAGE=IMAGE,
                COMMIT=sha,
                HARD_STOP=str(DEADLINE - 360),
                RUN_SECONDS=str(seconds),
                HF_HUB_DISABLE_PROGRESS_BARS="1",
                TOKENIZERS_PARALLELISM="false",
                HF_HUB_DOWNLOAD_TIMEOUT="90",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            ),
        )
        print(kind, job.id, job.url, job.status.stage, flush=True)


if __name__ == "__main__":
    main()
