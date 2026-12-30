"""Exact numeric equality; the reward never falls back to the relaxed parser."""

import re
from fractions import Fraction

NUMBER = (
    r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:/[0-9]+)?"
)


def numeric(text):
    if len(text) > 100 or not re.fullmatch(NUMBER, text):
        return None
    num, _, den = text.replace(",", "").partition("/")
    if den and not int(den):
        return None
    return Fraction(num) / int(den or "1")


def parse(text, relaxed=False):
    text = text.strip()
    if text.count("####") > 1:
        return None
    line = text.split("\n")[-1].strip()
    if line.startswith("####") and not line.startswith("#####"):
        tail = line[4:].strip()
        if re.match(r"####[ \t]+", line) and numeric(tail) is not None:
            return numeric(tail)
    elif "####" in text:
        return None
    else:
        tail = line
    if relaxed:
        m = re.fullmatch(
            r"(?:(?:the )?(?:final )?answer(?: is|:)?\s*)?\$?(" + NUMBER + r")\.?",
            tail,
            re.I,
        )
        if m:
            return numeric(m[1])
    return None


def score(text, target):
    value = parse(text)
    return float(value is not None and value == Fraction(target))


def supplementary(text):
    """Post-hoc relaxed+box metric only. Not a training reward."""
    original = parse(text, True)
    if original is not None:
        return original
    if text.count(r"\boxed") != 1:
        return None
    match = re.search(
        r"\\boxed\s*\{\s*(" + NUMBER + r")\s*\}\s*(?:\\[)\]]|\${1,2})?\s*[.!]?\s*\Z",
        text,
    )
    if not match:
        return None
    prefix = text[: match.start()].rstrip()
    if re.search(r"\b(?:or|and)\s*(?:\\\(|\$)?$", prefix, re.I):
        return None
    value = numeric(match[1])
    markers = [numeric(line.strip()) for line in re.findall(r"####([^\n]*)", text)]
    if any(n != value for n in markers):
        return None
    return value
