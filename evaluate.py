import json
import statistics
import time
from fractions import Fraction

import torch
from transformers import GenerationConfig

from verifier import parse, supplementary


@torch.inference_mode()
def evaluate(model, tok, rows, c, path, log, remaining):
    model.eval()
    tok.padding_side = "left"
    opts = c["evaluation"].copy()
    b = opts.pop("batch")
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    config = GenerationConfig(
        **opts, eos_token_id=eos, pad_token_id=tok.pad_token_id, use_cache=True
    )
    effective, _ = model._prepare_generation_config(
        config, use_model_defaults=False, do_sample=False, num_beams=1
    )
    assert effective.get_generation_mode().value == "greedy_search"
    assert (
        not effective.do_sample
        and effective.num_beams == 1
        and effective.repetition_penalty == 1.0
    )
    assert (
        effective.max_new_tokens == opts["max_new_tokens"]
        and effective.eos_token_id == eos
    )
    log(
        "effective_decoding",
        file=path.name,
        use_model_defaults=False,
        settings=effective.to_dict(),
    )
    start = time.monotonic()
    results = []
    with path.open("w") as f:
        for i in range(0, len(rows), b):
            if remaining() < 100:
                break
            batch = rows[i : i + b]
            x = tok(
                [r["prompt"] for r in batch],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)
            ids = model.generate(
                **x,
                generation_config=config,
                use_model_defaults=False,
                do_sample=False,
                num_beams=1,
            )[:, x.input_ids.shape[1] :].tolist()
            for r, seq in zip(batch, ids):
                end = next((j for j, t in enumerate(seq) if t in stops), None)
                text = tok.decode(seq[:end], skip_special_tokens=False)
                a, d = parse(text), parse(text, True)
                gold = Fraction(r["target"])
                extra = supplementary(text)
                item = dict(
                    id=r["id"],
                    target=str(gold),
                    response=text,
                    strict=str(a) if a is not None else None,
                    relaxed=str(d) if d is not None else None,
                    correct=a == gold,
                    supplementary=str(extra) if extra is not None else None,
                    supplementary_correct=extra == gold,
                    relaxed_correct=d == gold,
                    valid=a is not None,
                    length=len(seq) if end is None else end + 1,
                    truncated=end is None,
                )
                results.append(item)
                print(json.dumps(item), file=f)
            f.flush()
            log("decoded", file=path.name, count=len(results), total=len(rows))
    if not results:
        raise TimeoutError("No evaluation time")
    n = len(results)

    def mean(k):
        return statistics.mean(r[k] for r in results)

    return dict(
        n=n,
        complete=n == len(rows),
        seconds=time.monotonic() - start,
        strict_accuracy=mean("correct"),
        relaxed_accuracy=mean("relaxed_correct"),
        valid_rate=mean("valid"),
        supplementary_accuracy=mean("supplementary_correct"),
        mean_tokens=mean("length"),
        truncation_rate=mean("truncated"),
        **{
            prefix + k: sum(r[prefix + "correct"] == flag for r in results)
            for prefix in ("", "relaxed_", "supplementary_")
            for k, flag in [("correct", True), ("incorrect", False)]
        },
    )
