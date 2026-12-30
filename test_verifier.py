import unittest

from verifier import parse, score


class Tests(unittest.TestCase):
    def test_equal(self):
        for s in ["1,200", "1200.00", "+1200", "2400/2"]:
            self.assertEqual(score("steps\n#### " + s, "1200"), 1)
        self.assertEqual(score("#### -.5", "-1/2"), 1)

    def test_negative(self):
        for s in [
            "",
            "12",
            "#### 13",
            "#### 12 or 13",
            "#### 12\n#### 12",
            "#### 12.0.0",
            "#### 1,2",
            "#### 12\nmore",
            "#### 12/0",
            "#### 12%",
            "x #### 12",
            "####12",
            "#### 12 dollars",
        ]:
            self.assertEqual(score(s, "12"), 0, s)

    def test_relaxed(self):
        self.assertEqual(parse("Answer: $12.", True), 12)
        self.assertIsNone(parse("#### 10 or 12", True))


class BoxTests(unittest.TestCase):
    def test_posthoc(self):
        from verifier import supplementary

        for x in [r"Therefore \(\boxed{12}\).", r"\[ \boxed{12.0} \]", r"\boxed{24/2}"]:
            self.assertEqual(supplementary(x), 12)
            self.assertIsNone(parse(x, True))
            self.assertEqual(score(x, "12"), 0)
        for x in [
            r"\boxed{12} or \boxed{3}",
            r"\boxed{3} cookies",
            r"\boxed{3+9}",
            r"12 or \boxed{3}",
            r"\boxed{1/0}",
            r"\boxed{12,3}",
        ]:
            self.assertIsNone(supplementary(x))
        self.assertEqual(supplementary("#### 12"), 12)
