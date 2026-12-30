import json
import unittest
from pathlib import Path

from compare import paired
from verifier import supplementary


class Checks(unittest.TestCase):
    def test_contrasts(self):
        def build(flags):
            return [
                dict(
                    id=i,
                    target="1",
                    correct=v,
                    relaxed_correct=v,
                    supplementary_correct=v,
                )
                for i, v in enumerate(flags)
            ]

        a = build([True, False, False, True])
        b = build([False, True, True, True])
        pair = paired({"a": a, "b": b}, replicates=100)["metrics"]["strict"]["pairs"][0]
        self.assertEqual((pair["gained"], pair["lost"], pair["delta_pp"]), (2, 1, 25))
        with self.assertRaises(AssertionError):
            paired({"a": a, "b": b[::-1]}, replicates=10)

    def test_boxes(self):
        self.assertIsNone(supplementary("#### 3\n" + r"\boxed{12}"))
        self.assertEqual(supplementary("#### 12\n" + r"\boxed{12}"), 12)

    def test_config(self):
        c = json.loads(Path("extension.json").read_text())
        self.assertEqual(c["control"]["training_seconds"], 1794)
        self.assertEqual(
            c["decoding"], dict(use_model_defaults=False, do_sample=False, num_beams=1)
        )
        self.assertLess((sum(c["minutes"].values()) + 9) * 0.041667, 11.25)
