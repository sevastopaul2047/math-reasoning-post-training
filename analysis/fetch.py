"""Refresh public CPU-analysis inputs only. No model weights, auth, or job calls."""

import hashlib
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("evidence")
PREFIX = "sevastopaul2041/qwen2.5-"
MODELS = {
    "small-base": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
    ),
    "small-sft": (
        PREFIX + "0.5b-gsm8k-sft",
        "d196df66a3ce5c934a102e03e7542aaa508bfce5",
    ),
    "small-grpo": (
        PREFIX + "0.5b-gsm8k-grpo",
        "d80e12eabab344a60ab89ae1894d8f88b855495f",
    ),
    "continued": (
        PREFIX + "0.5b-gsm8k-continued-sft",
        "3a25f5a8345b7fccc17e67185ad013233975cd76",
    ),
    "large-base": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    ),
    "large-sft": (
        PREFIX + "1.5b-gsm8k-sft",
        "93276eaa8c593ef6c14703410febe7fc91d7cd89",
    ),
    "large-grpo": (
        PREFIX + "1.5b-gsm8k-grpo",
        "d988d0655bbf935e8b685df517d38db414fdace4",
    ),
}
SOURCES = {
    "original": ("small-grpo", "ce2e992622921d8916120bddbdd59469bb87c7d9", "results"),
    "greedy": (
        "small-grpo",
        "f8362ba258b0bf37d9b072fa0eb6c1a8c8cbd6a7",
        "results-greedy",
    ),
    "control": ("continued", "181dc5288d7454bb6dda89817e8659b7def64801", "results"),
    "scale": ("large-grpo", "015a3969e7655113fda4efdefe1a3ac95dd69f45", "results"),
}
TEST = "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as stream:
                return stream.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    manifest = {}
    files = {}
    for group, (key, rev, folder) in SOURCES.items():
        repo = MODELS[key][0]
        meta = json.loads(
            get(f"https://huggingface.co/api/models/{repo}/revision/{rev}")
        )
        assert meta["sha"] == rev
        for item in meta["siblings"]:
            name = item["rfilename"]
            if name.startswith(folder + "/") and name.endswith((".json", ".jsonl")):
                files[group + "/" + Path(name).name] = (
                    f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
                )
    for key, (repo, rev) in MODELS.items():
        for filename in ["config.json", "generation_config.json"]:
            files[f"models/{key}/{filename}"] = (
                f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"
            )
    with ThreadPoolExecutor(6) as pool:
        blobs = dict(zip(files, pool.map(get, files.values())))
    for group in [*SOURCES, "models"]:
        with zipfile.ZipFile(OUT / (group + ".zip"), "w") as z:
            for name in sorted(blobs):
                if not name.startswith(group + "/"):
                    continue
                data = blobs[name]
                json.loads(data.splitlines()[0] if name.endswith("jsonl") else data)
                manifest[name] = {"url": files[name], "sha256": sha(data)}
                z.writestr(
                    zipfile.ZipInfo(name.split("/", 1)[1]),
                    data,
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
    (OUT / "sources.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print("Verified JSON downloads:", len(files))
    questions(get(TEST))


def questions(raw):
    import io

    import pyarrow.parquet as pq

    assert (
        sha(raw) == "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
    )
    data = pq.read_table(io.BytesIO(raw)).to_pylist()
    assert len(data) == 1319
    ids = json.loads(zipfile.ZipFile(OUT / "original.zip").read("splits.json"))["test"]
    with (OUT / "questions.jsonl").open("w") as f:
        for i in ids:
            print(
                json.dumps(
                    dict(
                        id=i,
                        question=data[i]["question"],
                        target=data[i]["answer"]
                        .rsplit("####", 1)[1]
                        .strip()
                        .replace(",", ""),
                    )
                ),
                file=f,
            )


if __name__ == "__main__":
    main()
