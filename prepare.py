import random

from datasets import load_dataset

from verifier import parse


def prepare(c, tok):
    ds = load_dataset(c["dataset"], c["configuration"], revision=c["dataset_revision"])
    rng = random.Random(c["seed"])
    train = list(range(len(ds["train"])))
    rng.shuffle(train)
    n = c["validation"]
    manifest = {
        "validation": train[:n],
        "train": train[n:],
        "test": rng.sample(range(len(ds["test"])), c["test"]),
    }

    def row(split, i):
        r = ds[split][i]
        prompt = tok.apply_chat_template(
            [dict(role="user", content=c["instruction"] + "\n\n" + r["question"])],
            tokenize=False,
            add_generation_prompt=True,
        )
        gold = parse(r["answer"])
        assert gold is not None, (split, i)
        return dict(id=i, prompt=prompt, target=str(gold), answer=r["answer"])

    rows = {
        k: [row("test" if k == "test" else "train", i) for i in ids]
        for k, ids in manifest.items()
    }
    return manifest, rows


def encode(row, tok):
    prefix = tok.encode(row["prompt"], add_special_tokens=False)
    response = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
    return prefix + response, [-100] * len(prefix) + response
