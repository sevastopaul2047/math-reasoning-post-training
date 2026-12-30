"""Exercise the shared startup path for every worker without GPU, network or uploads."""
import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extension as ext
import train as t


class WorkerPreparationTests(unittest.TestCase):
    def test_prepared_all_workers(self):
        # Missing shared imports must fail immediately, even when calls are mocked.
        for name in ("set_seed", "AutoTokenizer", "prepare", "encode"):
            self.assertTrue(callable(getattr(t, name)))
        manifest = {"train": [0], "validation": [1], "test": list(range(500))}
        raw = json.dumps(manifest).encode()
        row = {"id": 0, "prompt": "q", "target": "1", "answer": "#### 1"}
        for kind in ext.STAGES:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                source = root / "splits-original.json"
                source.write_bytes(raw)
                out = root / "local-results"
                out.mkdir()
                bucket = root / "bucket"
                bucket.mkdir()
                rows = {"train": [row], "validation": [row], "test": [row] * 500}
                with (
                    patch.object(t, "C", copy.deepcopy(t.C)),
                    patch.object(t, "SIZE", "0.5b"),
                    patch.object(t, "OUT", out),
                    patch.object(t, "BUCKET", bucket),
                    patch.object(t, "BUCKET_RESULTS", "results"),
                    patch.object(t, "set_seed") as seed,
                    patch.object(t.AutoTokenizer, "from_pretrained", return_value=object()),
                    patch.object(t, "prepare", return_value=(manifest, rows)),
                    patch.object(t, "encode", return_value=([1, 2], [-100, 2])) as encode,
                    patch.object(ext, "hf_hub_download", return_value=str(source)),
                    patch.object(ext, "version", return_value="mock"),
                    patch.object(ext.torch.cuda, "get_device_name", return_value="mock GPU"),
                    patch.dict(ext.X, {"split_sha256": hashlib.sha256(raw).hexdigest()}),
                    patch.dict(os.environ, {"COMMIT": "test", "IMAGE": "test"}),
                ):
                    _, prepared, seen = ext.prepared(kind)
                    self.assertEqual(seen, manifest)
                    seed.assert_called_once_with(t.C["seed"])
                    self.assertEqual((out / "splits.json").read_bytes(), raw)
                    self.assertEqual(encode.call_count, 0 if kind == ext.A else 2)
                    if kind != ext.A:
                        self.assertEqual(prepared["train_encoded"], [([1, 2], [-100, 2])])
