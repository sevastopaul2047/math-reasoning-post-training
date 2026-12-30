"""Matched, question-level analysis. Can run offline given the three result directories."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

STAGES = {
    "results-greedy": ["base", "sft", "grpo"],
    "continued-sft": ["step200", "time"],
    "scale-1.5b": ["base", "sft", "grpo"],
}
METRICS = {
    "strict": "correct",
    "relaxed": "relaxed_correct",
    "posthoc_relaxed_box": "supplementary_correct",
}


def read_group(kind, root, ids):
    group = {}
    for stage in STAGES[kind]:
        records = [
            json.loads(line)
            for line in (root / f"{stage}.jsonl").read_text().splitlines()
        ]
        if [r["id"] for r in records] != ids:
            raise ValueError("Incomplete or mismatched test set")
        group[kind + "/" + stage] = records
    return group


def paired(group, seed=42, replicates=10000):
    first = next(iter(group.values()))
    n = len(first)
    assert n == len({x["id"] for x in first})
    assert all(
        [(x["id"], x["target"]) for x in records]
        == [(x["id"], x["target"]) for x in first]
        for records in group.values()
    )
    # Each row gives multiplicities in one bootstrap resample of the same question IDs.
    weights = (
        np.random.default_rng(seed)
        .multinomial(n, np.full(n, 1 / n), size=replicates)
        .astype("float32")
    )

    def interval(d):
        ci = np.percentile(weights @ d.astype("float32") * (100 / n), [2.5, 97.5])
        return dict(delta_pp=float(d.mean() * 100), percentile_95_pp=ci.tolist())

    results = {
        "n": n,
        "seed": seed,
        "resamples": replicates,
        "states": list(group),
        "metrics": {},
    }
    for metric, k in METRICS.items():
        a = {s: np.array([int(r[k]) for r in rows]) for s, rows in group.items()}
        table = []
        for x, y in itertools.combinations(a, 2):
            d = a[y] - a[x]
            table.append(
                dict(
                    before=x,
                    after=y,
                    **interval(d),
                    both_correct=int((a[x] * a[y]).sum()),
                    both_wrong=int(((1 - a[x]) * (1 - a[y])).sum()),
                    gained=int((d == 1).sum()),
                    lost=int((d == -1).sum()),
                    gained_ids=[r["id"] for r, v in zip(first, d) if v == 1],
                    lost_ids=[r["id"] for r, v in zip(first, d) if v == -1],
                )
            )
        m = results["metrics"][metric] = {"pairs": table}
        if len(group) == 8:
            g = a["results-greedy/grpo"]
            s = a["results-greedy/sft"]
            m["grpo_minus_time_control"] = interval(g - a["continued-sft/time"])
            m["grpo_minus_step_control"] = interval(g - a["continued-sft/step200"])
            m["large_minus_small_grpo_gain"] = interval(
                a["scale-1.5b/grpo"] - a["scale-1.5b/sft"] - (g - s)
            )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    group = {}
    ids = json.loads((root / "results-greedy/splits.json").read_text())["test"]
    for kind in STAGES:
        group.update(
            read_group(
                kind,
                root / kind if kind == "results-greedy" else root / kind / "results",
                ids,
            )
        )
    print(json.dumps(paired(group), indent=2))


def readme_section(report):
    """Generate a short results section only from an eight-state matched run."""
    strict = report["metrics"]["strict"]
    lines = [
        "## Matched greedy evaluation",
        "",
        f"Strict accuracy differences over {report['n']} identical GSM8K test questions, in percentage points (paired 95% percentile bootstrap intervals).",
        "",
    ]
    for key, label in [
        ("grpo_minus_step_control", "0.5B GRPO minus 200 additional SFT steps"),
        ("grpo_minus_time_control", "0.5B GRPO minus time-matched continued SFT"),
        (
            "large_minus_small_grpo_gain",
            "GRPO gain over SFT at 1.5B minus that gain at 0.5B",
        ),
    ]:
        entry = strict[key]
        lo, hi = entry["percentile_95_pp"]
        lines.append(f"- {label}: {entry['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}].")
    lines.extend(
        [
            "",
            "Positive differences favor GRPO over the control, or a larger gain at 1.5B, respectively. Intervals spanning zero are inconclusive. Matching GPU training time is approximate, not equal FLOPs. These estimates use a single training seed and one limited benchmark. Intervals reflect question sampling, not training variance. The control restarts AdamW and reshuffles data; 1.5B uses smaller GRPO microbatches with accumulation. The relaxed-plus-box metric is post-hoc, never a training signal.",
        ]
    )
    return "\n".join(lines) + "\n"
