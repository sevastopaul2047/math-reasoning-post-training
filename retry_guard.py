"""One explicitly requested retry of the three verified startup-only failures."""
import json
from pathlib import Path

FAILED_JOBS = {
    "results-greedy": "6b34ef84d7c8c7969f52d565",
    "continued-sft": "6b34ef8462d8b2d468cf295e",
    "scale-1.5b": "6b34ef84d7c8c7969f52d563",
}


def event_path(kind):
    if kind not in FAILED_JOBS:
        raise ValueError("Unknown worker")
    return Path(kind) / ("events.jsonl" if kind == "results-greedy" else "results/events.jsonl")


def safe_startup_paths(paths):
    """Permit only the three known failure logs and their containing directories."""
    events = {str(event_path(kind)) for kind in FAILED_JOBS}
    parents = {
        str(parent)
        for kind in FAILED_JOBS
        for parent in event_path(kind).parents
        if str(parent) != "."
    }
    actual = {p.strip("/") for p in paths if p.strip("/").split("/")[0] in FAILED_JOBS}
    return events <= actual <= events | parents


def archive_failed_event(bucket, kind, failed_job_id):
    """Preserve the old failure record before a new worker uses the same result path."""
    if FAILED_JOBS.get(kind) != failed_job_id:
        raise ValueError("Unexpected failed job ID")
    bucket = Path(bucket)
    raw = (bucket / event_path(kind)).read_bytes()
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(events) != 1 or events[0].get("event") != "failed" or events[0].get("reason") != "AttributeError":
        raise ValueError("Prior artifacts are not the verified startup failure")
    dest = bucket / "failed-startup" / failed_job_id / event_path(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_bytes() != raw:
        raise ValueError("Conflicting failure archive")
    dest.write_bytes(raw)
    if dest.read_bytes() != raw:
        raise OSError("Failure archive verification failed")
    return dest
