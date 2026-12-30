"""Render the report from the audited CSV tables, without GPU or network."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#142d41"
MUTED = "#465d6e"
GRID = "#dce5eb"
BLUE = "#245b9d"
GREEN = "#00786b"
AMBER = "#a95418"
SLATE = "#647e91"
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelpad": 9,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def read(name):
    with open(f"report/{name}.csv") as f:
        return list(csv.DictReader(f))


def layout(title, note, h=4.7, n=1, left=0.105, bottom=0.17, top=0.75, gap=0.27):
    f, axes = plt.subplots(1, n, figsize=(11, h), squeeze=False)
    f.subplots_adjust(left=left, right=0.96, bottom=bottom, top=top, wspace=gap)
    f.text(0.035, 1 - 0.38 / h, title, fontsize=17, weight="bold")
    f.text(0.035, 1 - 0.72 / h, note, fontsize=10.8, color=MUTED)
    return f, axes[0]


def save(f, name):
    f.savefig(
        OUT / (name + ".png"),
        dpi=155,
        facecolor="white",
        metadata={"Software": "Matplotlib"},
    )
    plt.close(f)


def accuracy():
    rows = read("metrics")
    names = [
        "0.5B   Instruct",
        "0.5B   SFT",
        "0.5B   SFT + GRPO",
        "0.5B   SFT + 200 SFT steps",
        "0.5B   SFT + timed SFT",
        "1.5B   Instruct",
        "1.5B   SFT",
        "1.5B   SFT + GRPO",
    ]
    f, (a,) = layout(
        "Strict final-answer accuracy across eight model states",
        "GSM8K  /  Same 500 test questions  ·  Greedy decoding  ·  Timed SFT: 1,794 additional training seconds",
        5.55,
        left=0.305,
        top=0.82,
        bottom=0.155,
    )
    y = [0, 1, 2, 3, 4, 5.45, 6.45, 7.45]
    values = [100 * float(r["strict_accuracy"]) for r in rows]
    a.barh(
        y,
        values,
        height=0.63,
        color=[SLATE, BLUE, GREEN, AMBER, AMBER, SLATE, BLUE, GREEN],
    )
    a.set_yticks(y, names)
    a.set_ylim(8, -0.55)
    a.set_xlim(0, 60)
    a.xaxis.set_major_formatter(PercentFormatter(100, 0))
    a.grid(axis="x", color=GRID)
    a.axhline(4.73, color=GRID)
    a.set_xlabel("Share of questions answered correctly")
    for pos, v in zip(y, values):
        a.text(v + 0.7, pos, f"{v:.1f}%", va="center", weight="bold")
    save(f, "accuracy")


def contrast(control=False):
    rows = read("contrasts")
    indices = [2, 3] if control else [1, 5, 6]
    labels = (
        ["GRPO − 200 more SFT steps", "GRPO − time-matched SFT"]
        if control
        else ["0.5B    GRPO − SFT", "1.5B    GRPO − SFT", "1.5B gain − 0.5B gain"]
    )
    title = (
        "0.5B: GRPO versus continued supervision"
        if control
        else "Does the gain from GRPO differ by model size?"
    )
    f, (a,) = layout(
        title,
        "GSM8K  /  500 matched questions  ·  Strict greedy accuracy  ·  Paired 95% intervals, 10,000 bootstrap samples",
        h=3.55 if control else 3.95,
        left=0.31 if control else 0.252,
        bottom=0.235,
        top=0.72,
    )
    f.subplots_adjust(right=0.78)
    a.set_ylim(len(indices) - 0.5, -0.5)
    a.set_yticks(range(len(indices)), labels)
    a.set_xlim(-10, 10)
    a.set_xticks(range(-10, 11, 5))
    a.grid(axis="x", color=GRID)
    a.axvline(0, color=MUTED, lw=1.2)
    for i, k in enumerate(indices):
        v, lo, hi = [float(rows[k][p]) for p in ("delta_pp", "low_pp", "high_pp")]
        c = AMBER if control else [BLUE, GREEN, SLATE][i]
        a.errorbar(
            v,
            i,
            xerr=[[v - lo], [hi - v]],
            fmt="o",
            ms=8,
            color=c,
            lw=2.6,
            capsize=5,
            capthick=2,
        )
        a.text(
            1.028,
            i,
            f"{v:+.1f}  [{lo:+.1f}, {hi:+.1f}]",
            transform=a.get_yaxis_transform(),
            va="center",
            fontsize=10.5,
            weight="bold",
        )
    a.set_xlabel("Difference in accuracy (percentage points)")
    save(f, "controls" if control else "gains")


def rolling(values, n):
    return np.convolve(values, np.ones(n) / n, "valid")


def lines(a, rows, column, window, show_raw=False):
    for key, c, label, style in [
        ("small", BLUE, "0.5B", "-"),
        ("large", GREEN, "1.5B", "--"),
    ]:
        y = np.array([float(r[column]) for r in rows if r["size"] == key])
        x = np.arange(1, len(y) + 1)
        if show_raw:
            a.plot(x, y, lw=0.7, color=c, alpha=0.2)
        a.plot(x[window - 1 :], rolling(y, window), style, lw=2.4, color=c, label=label)
    a.grid(axis="y", color=GRID)
    a.set_xlim(0, len(y))
    a.legend(ncol=2, loc="upper right")


def dynamics():
    f, (a,) = layout(
        "Online SFT loss fell during the first pass",
        "GSM8K  /  225 updates per model  ·  32 examples per update  ·  Faint: each batch; bold: trailing 15-update mean",
        top=0.775,
    )
    lines(a, read("sft"), "loss", 15, True)
    a.set_ylabel("Assistant token loss (nats)")
    a.set_xlabel("SFT optimizer update")
    a.set_xticks([1, 50, 100, 150, 200, 225])
    a.set_ylim(0.20, 1.02)
    save(f, "online-loss")
    f, (a,) = layout(
        "0.5B: held-out loss rose with continued SFT",
        "GSM8K  /  Same 256 validation examples at each checkpoint  ·  Token-weighted loss, no smoothing",
        top=0.765,
    )
    vals = read("validation")
    x = [int(r["steps"]) for r in vals]
    y = [float(r["validation_loss"]) for r in vals]
    a.grid(axis="y", color=GRID)
    a.plot(x, y, "o-", color=AMBER, lw=2.25, ms=6)
    a.set_ylim(0.32, 0.98)
    a.set_xlim(-70, 2220)
    a.set_xticks([0, 200, 450, 900, 1350, 1800, 2133])
    a.set_ylabel("Validation loss (nats / assistant token)")
    a.set_xlabel("Additional SFT optimizer updates after the original checkpoint")
    for i, name, offset in [
        (0, "SFT", (0.0, -22)),
        (1, "Step-matched", (0, 36)),
        (-1, "Time-matched", (-104, 10)),
    ]:
        a.annotate(
            f"{name}  {y[i]:.3f}",
            (x[i], y[i]),
            xytext=offset,
            textcoords="offset points",
            fontsize=10.25,
            weight="bold",
        )
    save(f, "validation")
    f, axes = layout(
        "GRPO training rewards and within-question variation",
        "GSM8K  /  200 updates per model  ·  Four groups of four responses per update  ·  Trailing 20-update means",
        h=5,
        top=0.708,
        left=0.083,
        gap=0.21,
    )
    for a, k, title in zip(
        axes,
        ["reward", "mixed"],
        ["Correct completions", "Groups with both rewards (0 and 1)"],
    ):
        lines(a, read("rollouts"), k, 20)
        a.set_title(title, fontsize=12, pad=12)
        a.set_xlabel("GRPO optimizer update")
        a.set_ylim(0, 1)
        a.set_xticks([20, 50, 100, 150, 200])
        a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    save(f, "reward")


def behavior():
    f, axes = layout(
        "After GRPO, responses grew longer and hit the limit more often",
        "GSM8K  /  500 greedy responses per checkpoint  ·  320-token limit  ·  Valid means parseable, not necessarily correct",
        h=4.5,
        n=3,
        top=0.67,
        left=0.136,
        bottom=0.145,
        gap=0.23,
    )
    rows = [read("metrics")[i] for i in (1, 2, 6, 7)]
    names = ["0.5B   SFT", "+ GRPO", "1.5B   SFT", "+ GRPO"]
    y = [0, 1, 2.55, 3.55]
    for i, (a, k, title, mx) in enumerate(
        zip(
            axes,
            ["valid_rate", "mean_tokens", "truncation_rate"],
            ["Valid answers (%)", "Mean tokens", "Truncated (%)"],
            [125, 185, 10],
        )
    ):
        a.set_title(title, fontsize=12, pad=12)
        values = [float(r[k]) * (1 if i == 1 else 100) for r in rows]
        a.barh(y, values, height=0.6, color=[BLUE, GREEN] * 2)
        a.set_xlim(0, mx)
        a.set_ylim(4.2, -0.62)
        a.set_yticks(y, names if i == 0 else [""] * 4)
        a.grid(axis="x", color=GRID)
        a.set_xticks([[0, 50, 100], [0, 75, 150], [0, 4, 8]][i])
        a.axhline(1.775, color=GRID)
        for yi, v in zip(y, values):
            a.text(
                v + mx * 0.02, yi, f"{v:.1f}", va="center", fontsize=10, weight="bold"
            )
    save(f, "behavior")


def pipeline():
    from matplotlib.patches import FancyBboxPatch

    f, a = plt.subplots(figsize=(11, 4.4))
    f.subplots_adjust(0, 0, 1, 1)
    a.set(xlim=(0, 11), ylim=(0, 4.4))
    a.axis("off")
    a.text(
        0.32, 3.98, "Two model sizes, one matched test set", fontsize=17, weight="bold"
    )
    a.text(
        0.32,
        3.62,
        "GSM8K  /  Each box is evaluated on the same 500 questions with greedy decoding.",
        color=MUTED,
        fontsize=11,
    )

    def box(x, y, label, color, width=2.12):
        a.add_patch(
            FancyBboxPatch(
                (x, y - 0.34),
                width,
                0.68,
                boxstyle="round,pad=0.015,rounding_size=0.06",
                facecolor=color + "0e",
                edgecolor=color,
                linewidth=1.25,
            )
        )
        a.text(
            x + width / 2,
            y,
            label,
            ha="center",
            va="center",
            color=color,
            weight="bold",
            fontsize=10.4,
        )

    def arrow(x, y, end):
        a.annotate(
            "",
            xy=(end - 0.02, y),
            xytext=(x + 0.02, y),
            arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.3, mutation_scale=12),
        )

    for y, size in [(2.93, "0.5B"), (0.62, "1.5B")]:
        box(0.33, y, size + " Instruct", SLATE)
        arrow(2.45, y, 3.14)
        box(3.14, y, "SFT · 225 steps", BLUE)
        arrow(5.26, y, 6.05)
        box(6.05, y, "GRPO · 200 steps", GREEN, 2.25)
    a.plot([4.2, 4.2], [2.56, 1.78], c=SLATE, lw=1.25)
    arrow(4.2, 1.78, 5.04)
    box(5.04, 1.78, "+ 200 SFT steps", AMBER)
    arrow(7.16, 1.78, 7.8)
    box(7.8, 1.78, "+ 2,133 SFT steps total", AMBER, 2.83)
    a.text(
        0.34,
        1.79,
        "0.5B control branch\nOne continued-SFT run",
        color=AMBER,
        va="center",
        fontsize=11,
    )
    save(f, "pipeline")


if __name__ == "__main__":
    accuracy()
    contrast()
    contrast(True)
    dynamics()
    behavior()
    pipeline()
