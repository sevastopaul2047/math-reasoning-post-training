"""Offline-capable integration test with tiny random Qwen and synthetic rollout labels. No uploads."""

import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from transformers import Qwen2Config, Qwen2ForCausalLM

import train as t


def check():
    t.DEVICE = "cpu"
    t.END = time.time() + 1000
    t.set_seed(42)
    c = t.C
    tok = t.AutoTokenizer.from_pretrained(c["base"], revision=c["revision"])
    manifest, rows = t.prepare(c, tok)
    assert not set(manifest["train"]) & set(manifest["validation"])
    assert len(set(manifest["test"])) == 500
    train = [t.encode(r, tok) for r in rows["train"]]
    assert max(len(x) for x, _ in train) <= 1024
    x, y = train[0]
    k = len(tok.encode(rows["train"][0]["prompt"], add_special_tokens=False))
    assert y[:k] == [-100] * k and y[k:] == x[k:]
    c["sft"].update(micro=1, batch=2, lr=0.001)
    c["grpo"].update(
        max_steps=2,
        gradient_accumulation_steps=2,
        top_p=0.8,
        repetition_penalty=1.1,
        per_device_train_batch_size=4,
        max_completion_length=5,
        learning_rate=0.001,
    )
    c["evaluation"].update(max_new_tokens=4, batch=2)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tok),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    )
    sample = sorted(train, key=lambda r: len(r[0]))[:4]
    t.smoke(model, sample, tok)
    t.sft(model, tok, sample, sample, 100, 1)
    model = t.load("sft")
    model.generation_config.do_sample = True
    model.generation_config.top_p = 0.8
    model.generation_config.repetition_penalty = 1.1
    t.run_eval("sft", model, tok, rows["validation"][:2])
    t.SIZE = "1.5b"
    with patch.object(t, "score", side_effect=iter([1.0, 0.0, 0.0, 0.0] * 4)):
        assert t.grpo(model, tok, rows["train"][:8], 10) is None
    assert not t.torch.equal(t.probe(t.load("sft")), t.probe(t.load("grpo")))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        t.OUT.mkdir()
        t.BUCKET = Path("mock-bucket")
        t.BUCKET.mkdir()
        with patch.object(t, "API") as mock:
            mock.upload_folder.return_value.oid = "mock"
            check()
