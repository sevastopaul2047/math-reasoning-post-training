"""Launch once using huggingface_hub==2.8.0 outside the training environment."""

import argparse
import base64
import datetime
import hashlib
import subprocess
import time

from huggingface_hub import HfApi, Volume, get_token

OWNER = "sevastopaul2041"
PROJECT = "math-reasoning-post-training"
BUCKET = f"{OWNER}/{PROJECT}"
IMAGE = "pytorch/pytorch@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385"
DEADLINE = int(datetime.datetime.fromisoformat("2026-12-30T16:30:00+00:00").timestamp())
QUEUE = 600
BOOT = """set -euo pipefail
mkdir -p /tmp/math-run; cd /tmp/math-run
now=$(date +%s)
export END=$((now+RUN_SECONDS-600))
if (( END > HARD_STOP-300 )); then END=$((HARD_STOP-300)); fi
limit=$((END+180-now))
(( limit > 1500 )) || exit 70
printf '%s' "$SOURCE" | base64 -d > source.tgz
echo "$DIGEST  source.tgz" | sha256sum -c -
tar -xzf source.tgz
unset SOURCE
echo "commit=$COMMIT internal_end=$END"
exec timeout --kill-after=30s "$limit" bash -ec '
python -m pip install --disable-pip-version-check -q -r requirements.txt
python -m unittest -v test_verifier
exec python -u train.py'
"""


def git(*args):
    return subprocess.check_output(["git", *args])


def require(ok, what):
    if not ok:
        raise SystemExit("Preflight failed: " + what)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", action="store_true")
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
    require(
        h.bucket_info(BUCKET).private and not h.bucket_info(BUCKET).total_files,
        "fresh private bucket",
    )
    for suffix in ["sft", "grpo"]:
        require(
            set(h.list_repo_files(f"{OWNER}/qwen2.5-0.5b-gsm8k-{suffix}"))
            <= {".gitattributes"},
            "empty target",
        )
    for j in h.list_jobs():
        require(
            j.labels.get("name") != PROJECT
            and j.status.stage in ["COMPLETED", "CANCELED", "ERROR", "DELETED"],
            "prior or concurrent job",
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
    seconds = min(18000, (DEADLINE - int(time.time()) - QUEUE - 900) // 60 * 60)
    cost = (seconds // 60 + 2) * gpu.unit_cost_micro_usd / 1e6
    require(
        seconds >= 3600 and cost <= min(17, grant - 1) and purchased == 5,
        "time or funding",
    )
    print(
        dict(
            sha=sha,
            timeout=seconds,
            queue=QUEUE,
            cost_with_two_extra_minutes=cost,
            grant=grant,
            purchased=purchased,
            source_bytes=len(source),
        ),
        flush=True,
    )
    if args.launch:
        job = h.run_job(
            image=IMAGE,
            command=["bash", "-c", BOOT],
            namespace=OWNER,
            name=PROJECT,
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
        print(job.id, job.url, job.status.stage, flush=True)


if __name__ == "__main__":
    main()
