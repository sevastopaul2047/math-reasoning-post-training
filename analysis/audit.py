"""Regenerate report tables from public snapshots. Run from repo root with python -m analysis.audit."""

import csv
import json
import random
import re
import zipfile
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from analysis.fetch import MODELS, sha
from verifier import parse, supplementary

ROOT = Path("evidence")
OUT = Path("report")
GROUPS = {"greedy": "results-greedy", "control": "continued-sft", "scale": "scale-1.5b"}
STATES = [
    "greedy/base",
    "greedy/sft",
    "greedy/grpo",
    "control/step200",
    "control/time",
    "scale/base",
    "scale/sft",
    "scale/grpo",
]
RULES = {
    "strict": "correct",
    "relaxed": "relaxed_correct",
    "posthoc_relaxed_box": "supplementary_correct",
}


def table(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load():
    sources = json.loads((ROOT / "sources.json").read_text())
    data = {}
    for key, info in sources.items():
        group, file = key.split("/", 1)
        with zipfile.ZipFile(ROOT / (group + ".zip")) as z:
            raw = z.read(file)
        assert sha(raw) == info["sha256"], key
        data[key] = (
            [json.loads(s) for s in raw.splitlines()]
            if file.endswith("jsonl")
            else json.loads(raw)
        )
    return data


def independent_strict(text):
    """Cross-check the primary outcome without calling the training verifier."""
    if text.count("####") != 1:
        return None
    last = text.strip().split("\n")[-1].strip()
    number = r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:[.][0-9]+)?|[.][0-9]+)"
    match = re.fullmatch(r"####[ \t]+(" + number + r")(?:/([0-9]+))?", last)
    if not match or len(last[4:].strip()) > 100:
        return None
    divisor = int(match[2] or 1)
    return Fraction(match[1].replace(",", "")) / divisor if divisor else None


def validate_rows(records, questions, summary, original=False):
    assert [r["id"] for r in records] == list(questions) and len(records) == 500
    for r in records:
        gold = Fraction(questions[r["id"]]["target"])
        assert gold == Fraction(r["target"])
        text = r["response"]
        values = [parse(text), parse(text, True), supplementary(text)]
        assert independent_strict(text) == values[0]
        assert r["valid"] == (values[0] is not None)
        for (name, flag), v in zip(
            zip(["strict", "relaxed", "supplementary"], RULES.values()), values
        ):
            if name == "supplementary" and original:
                continue
            assert r[flag] == (v == gold) and r[name] == (
                str(v) if v is not None else None
            )
        assert 0 < r["length"] <= 320 and (not r["truncated"] or r["length"] == 320)
    n = len(records)

    def total(k):
        return sum(r[k] for r in records)

    metrics = dict(
        n=n,
        complete=True,
        valid_rate=total("valid") / n,
        mean_tokens=total("length") / n,
        truncation_rate=total("truncated") / n,
    )
    for name in ("strict", "relaxed", "supplementary"):
        if name == "supplementary" and original:
            continue
        prefix = "" if name == "strict" else name + "_"
        count = total(prefix + "correct")
        metrics.update(
            {
                name + "_accuracy": count / n,
                prefix + "correct": count,
                prefix + "incorrect": n - count,
            }
        )
    assert all(summary[k] == v for k, v in metrics.items()), summary
    return dict(
        **metrics,
        valid=total("valid"),
        truncated=total("truncated"),
        invalid_truncated=sum(not r["valid"] and r["truncated"] for r in records),
        missing_marker=sum("####" not in r["response"] for r in records),
        multiple_markers=sum(r["response"].count("####") > 1 for r in records),
        correct_truncated=sum(r["truncated"] and r["correct"] for r in records),
    )


def bootstrap(rows, reference):
    # Independent, integer-count implementation. Reuse the same question weights for every contrast.
    assert (
        reference["seed"] == 42
        and reference["resamples"] == 10000
        and reference["n"] == 500
    )
    rng = np.random.default_rng(42)
    w = rng.multinomial(500, [0.002] * 500, size=10000).astype(np.int16)

    def interval(d):
        low, high = np.percentile((w @ d) / 5, [2.5, 97.5])
        return dict(
            delta_pp=float(d.sum() / 5),
            low_pp=round(float(low), 4),
            high_pp=round(float(high), 4),
        )

    def check(stats, ref):
        a = [ref["delta_pp"], *ref["percentile_95_pp"]]
        b = list(stats.values())
        np.testing.assert_allclose(a, b, atol=0.0001, rtol=0)

    out = []
    focus = []
    ids = np.array([r["id"] for r in rows[STATES[0]]])
    idx = {
        s.replace(g + "/", GROUPS[g] + "/"): i
        for i, s in enumerate(STATES)
        for g in [s.split("/")[0]]
    }
    for rule, flag in RULES.items():
        x = np.array([[r[flag] for r in rows[s]] for s in STATES], dtype=np.int16)
        ref = reference["metrics"][rule]
        assert len({frozenset((p["before"], p["after"])) for p in ref["pairs"]}) == 28
        for p in ref["pairs"]:
            i, j = idx[p["before"]], idx[p["after"]]
            d = x[j] - x[i]
            assert (
                ids[d == 1].tolist() == p["gained_ids"]
                and ids[d == -1].tolist() == p["lost_ids"]
            )
            assert (
                int((d == 1).sum()) == p["gained"] and int((d == -1).sum()) == p["lost"]
            )
            assert (
                int((x[i] * x[j]).sum()) == p["both_correct"]
                and int(((1 - x[i]) * (1 - x[j])).sum()) == p["both_wrong"]
            )
            check(interval(d), p)
        for i, j in combinations(range(8), 2):
            if i == 2 and j in (3, 4):
                i, j = j, i
            a, b = x[i], x[j]
            d = b - a
            row = dict(
                metric=rule,
                before=STATES[i],
                after=STATES[j],
                gains=int((d == 1).sum()),
                losses=int((d == -1).sum()),
                both_correct=int((a * b).sum()),
                both_wrong=int(((1 - a) * (1 - b)).sum()),
                lost_to_truncation=sum(
                    v == -1 and r["truncated"] for v, r in zip(d, rows[STATES[j]])
                ),
                **interval(d),
            )
            out.append(row)
            if rule == "strict" and (i, j) in [
                (0, 1),
                (1, 2),
                (3, 2),
                (4, 2),
                (5, 6),
                (6, 7),
            ]:
                focus.append(row)
        for key, d in [
            ("grpo_minus_time_control", x[2] - x[4]),
            ("grpo_minus_step_control", x[2] - x[3]),
            ("large_minus_small_grpo_gain", x[7] - x[6] - x[2] + x[1]),
        ]:
            stats = interval(d)
            check(stats, ref[key])
            if key.startswith("large") and rule == "strict":
                focus.append(
                    dict(metric=rule, before="0.5B gain", after="1.5B gain", **stats)
                )
    table("pairs", out)
    table("contrasts", focus)


def training(data, events):
    weights = json.loads((ROOT / "checkpoints.json").read_text())
    records = []
    losses = []
    rollouts = []
    dynamics = []
    for key, (repo, rev) in MODELS.items():
        m = weights[key]
        assert (m["repo"], m["revision"]) == (repo, rev) and m["weights"]
        cfg = data["models/" + key + "/config.json"]
        assert cfg["model_type"] == "qwen2"
        assert data["models/" + key + "/generation_config.json"]["eos_token_id"] == [
            151645,
            151643,
        ]
    assert [(e["source"], e["revision"]) for e in events("greedy", "loading")] == [
        MODELS["small-" + s] for s in ["base", "sft", "grpo"]
    ]
    for group, size in [
        ("original", "small"),
        ("scale", "large"),
        ("control", "continued"),
    ]:
        for start, end in zip(
            events(group, "publishing"), events(group, "published"), strict=True
        ):
            key = size if group == "control" else size + "-" + start["stage"]
            assert (
                start["stage"] == end["stage"]
                and not start["partial"]
                and MODELS[key][1] == end["revision"]
            )
            assert (
                start["steps"]
                == {"sft": 225, "grpo": 200, "continued-sft": 2133}[start["stage"]]
            )
            records.append(
                dict(
                    model=key,
                    steps=start["steps"],
                    revision=end["revision"],
                    published=end["utc"],
                )
            )
        if group == "control":
            continue
        sft = events(group, "sft_online")
        roll = events(group, "rollout")
        steps = events(group, "grpo_step")
        for seq, n in [(sft, 225), (roll, 200), (steps, 200)]:
            assert [e["step"] for e in seq] == list(range(1, n + 1))
        assert all(len(r["lengths"]) == 16 for r in roll)
        val = events(group, "sft_validation")[0]
        assert val["step"] == 225 and val["examples"] == 256
        losses.extend(dict(size=size, step=e["step"], loss=e["loss"]) for e in sft)
        rollouts.extend(
            dict(
                size=size,
                step=e["step"],
                reward=e["mean"],
                mixed=e["mixed"],
                zero=e["zero"],
                length=mean(e["lengths"]),
                truncation=e["truncation"],
            )
            for e in roll
        )
        dynamics.append(
            dict(
                size=size,
                first25_loss=mean(e["loss"] for e in sft[:25]),
                last25_loss=mean(e["loss"] for e in sft[-25:]),
                validation_loss=val["fixed_loss"],
                first25_reward=mean(e["mean"] for e in roll[:25]),
                last25_reward=mean(e["mean"] for e in roll[-25:]),
                mean_reward=mean(e["mean"] for e in roll),
                mixed_groups=sum(int(e["mixed"] * 4) for e in roll),
                zero_groups=sum(int(e["zero"] * 4) for e in roll),
                grpo_seconds=200 * steps[-1]["seconds_per_step"],
            )
        )
    assert len(records) == 5 and events("control", "snapshot")[0]["step"] == 200
    assert [e["seed"] for e in events("control", "reshuffle")] == list(range(43, 53))
    sampled = events("scale", "rollout_config")[0]["settings"]
    assert (
        sampled["do_sample"]
        and sampled["temperature"] == 0.9
        and sampled["top_p"] == 0.8
    )
    assert sampled["top_k"] is None and sampled["repetition_penalty"] == 1.1
    validation = [
        dict(
            steps=0,
            validation_loss=dynamics[0]["validation_loss"],
            examples=0,
            training_seconds=0,
        )
    ]
    for e in events("control", "control_validation"):
        info = data["control/" + e["tag"] + "-training.json"]
        assert all(e[k] == v for k, v in info.items())
        assert (
            info["examples"] == 32 * e["steps"] and info["validation_examples"] == 256
        )
        validation.append({k: e[k] for k in validation[0]})
    assert validation[-1]["steps"] == 2133 and validation[1]["steps"] == 200
    online = events("control", "control_online")
    table("continued-online", [dict(steps=e["steps"], loss=e["loss"]) for e in online])
    table("validation", validation)
    table("training", dynamics)
    table("checkpoints", records)
    table("sft", losses)
    table("rollouts", rollouts)


def examples(records, questions):
    lines = [
        "# Selected GSM8K responses",
        "",
        "Verbatim predictions in full. Selection and interpretations in the report are qualitative, not a random sample. IDs are zero-based test rows. Questions: OpenAI, [MIT license](../evidence/GSM8K-LICENSE).",
    ]
    for i, group, stages in [
        (678, "greedy", ["sft", "grpo"]),
        (884, "scale", ["sft", "grpo"]),
        (305, "scale", ["sft", "grpo"]),
        (940, "greedy", ["sft", "grpo"]),
        (181, "scale", ["sft", "grpo"]),
        (1002, "greedy", ["base"]),
        (111, "greedy", ["grpo"]),
        (289, "greedy", ["grpo"]),
        (464, "scale", ["grpo"]),
    ]:
        q = questions[i]
        lines.extend(
            ["", f"## Row {i}", "", q["question"], "", f"Reference: **{q['target']}**"]
        )
        for stage in stages:
            r = next(v for v in records[group + "/" + stage] if v["id"] == i)
            size = "0.5B" if group == "greedy" else "1.5B"
            lines.extend(
                [
                    "",
                    f"**{size} {stage.upper()}** · strict correct: {r['correct']} · valid: {r['valid']} · tokens: {r['length']} · truncated: {r['truncated']}",
                    "",
                    "```text",
                    r["response"],
                    "```",
                ]
            )
    (OUT / "examples.md").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    data = load()
    questions = {
        q["id"]: q
        for q in map(json.loads, (ROOT / "questions.jsonl").read_text().splitlines())
    }
    jobs = json.loads((ROOT / "jobs.json").read_text())
    table(
        "jobs",
        [
            dict(id=i, **{k: v for k, v in j.items() if k != "warnings"})
            for i, j in jobs.items()
        ],
    )
    rng = random.Random(42)
    order = list(range(7473))
    rng.shuffle(order)
    manifest = dict(
        validation=order[:256], train=order[256:], test=rng.sample(range(1319), 500)
    )
    assert (
        manifest["test"] == list(questions)
        and len({q["question"] for q in questions.values()}) == 500
    )

    def events(group, name):
        return [e for e in data[group + "/events.jsonl"] if e["event"] == name]

    cfg = json.loads(Path("config.json").read_text())
    ext = json.loads(Path("extension.json").read_text())
    for group in ["original", *GROUPS]:
        assert data[group + "/splits.json"] == manifest
        meta = data[group + "/metadata.json"]
        job = next(
            j
            for j in jobs.values()
            if j["worker"] == GROUPS.get(group, group) and j["stage"] == "COMPLETED"
        )
        assert meta["commit"] == job["commit"] and "A100" in meta["gpu"]
        expected = (
            cfg
            if group != "scale"
            else cfg | ext["scale"] | {"grpo": cfg["grpo"] | ext["scale"]["grpo"]}
        )
        assert data[group + "/config.json"] == expected
        if group != "original":
            assert data[group + "/extension.json"] == ext
    training(data, events)
    rows = {}
    metrics = []
    archive = []
    decode = []
    for state in STATES:
        g, s = state.split("/")
        name = s + ".jsonl"
        rows[state] = data[g + "/" + name]
        (ev,) = [e for e in events(g, "effective_decoding") if e["file"] == name]
        settings = ev["settings"]
        assert (
            ev["use_model_defaults"] is False
            and settings["do_sample"] is False
            and settings["num_beams"] == 1
            and settings["max_new_tokens"] == 320
            and settings["repetition_penalty"] == 1
        )
        assert [e["count"] for e in events(g, "decoded") if e["file"] == name] == [
            *range(32, 500, 32),
            500,
        ]
        decode.append(
            dict(
                state=state,
                use_model_defaults=False,
                **{
                    k: settings[k]
                    for k in [
                        "do_sample",
                        "num_beams",
                        "max_new_tokens",
                        "repetition_penalty",
                        "eos_token_id",
                        "pad_token_id",
                    ]
                },
            )
        )
        metrics.append(
            dict(
                state=state,
                **validate_rows(rows[state], questions, data[g + "/" + s + ".json"]),
            )
        )
        if g == "greedy":
            old = data["original/" + name]
            archive.append(
                dict(
                    stage=s,
                    identical_responses=sum(
                        a["response"] == b["response"] for a, b in zip(old, rows[state])
                    ),
                    **validate_rows(
                        old, questions, data["original/" + s + ".json"], True
                    ),
                )
            )
    assert all(list(row.values())[1:] == list(decode[0].values())[1:] for row in decode)
    table("decoding", decode)
    table("metrics", metrics)
    table("original", archive)
    bootstrap(rows, data["scale/paired.json"])
    examples(rows, questions)
    print(
        "Verified 4,000 greedy + 1,500 archived predictions, 84 paired comparisons and 9 saved contrasts."
    )


if __name__ == "__main__":
    main()
