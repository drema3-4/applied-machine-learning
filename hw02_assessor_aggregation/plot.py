"""Draw the overlap experiment and decompose the gain from aggregation."""

from io import StringIO

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from experiment import RESULTS

NAVY = "#162e46"
TEAL = "#00766d"
ORANGE = "#bd4c23"
GREY = "#516477"


def accuracy_plot(ax: Axes) -> None:
    raw = np.loadtxt(RESULTS / "overlap.csv", delimiter=",", skiprows=1)
    sizes = np.unique(raw[:, 1])
    series = [
        ("Большинство", NAVY, "o"),
        ("С весами", ORANGE, "s"),
        ("Dawid–Skene", TEAL, "D"),
    ]
    for column, (name, color, marker) in enumerate(series, start=2):
        groups = [raw[raw[:, 1] == k, column] * 100 for k in sizes]
        mean = np.mean(groups, axis=1)
        std = np.std(groups, axis=1, ddof=1)
        ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.1)
        ax.plot(sizes, mean, marker=marker, lw=2.3, label=name, color=color)
    ax.set_xticks(sizes)
    ax.set_yticks(range(75, 96, 5))
    ax.set_ylim(75, 95)
    ax.set_xlabel("Оценок на одну пару", labelpad=9)
    ax.set_title("Точность, %", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=9)


def gain_plot(ax: Axes) -> None:
    data = np.loadtxt(RESULTS / "agreement.csv", delimiter=",", skiprows=1)
    gain = data[:, 3:5] - data[:, 2, None]
    x = np.arange(len(data))
    for j, (name, color) in enumerate([("С весами", ORANGE), ("Dawid–Skene", TEAL)]):
        heights = gain[:, j]
        bars = ax.bar(x + (j - 0.5) * 0.39, heights, 0.37, color=color, label=name)
        labels = [f"{h:+g}".replace(".", ",") if h else "" for h in heights]
        ax.bar_label(bars, labels=labels, fontsize=9, padding=4, color=color)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, [f"{k}∶{10 - k}" for k in range(5, 11)])
    ax.set_ylim(-4, 27)
    ax.set_xlabel("Распределение десяти голосов", labelpad=9)
    ax.set_title("Разница с большинством, верных ответов", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=9)


def draw() -> Figure:
    mpl.rcParams.update(
        {
            "svg.hashsalt": "rte1",
            "svg.fonttype": "none",
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": GREY,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    fig = Figure(figsize=(11.8, 4.7))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.055, bottom=0.22, right=0.985, top=0.81, wspace=0.22)
    for ax in axes:
        ax.tick_params(length=0, pad=6, colors=GREY)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ee", linewidth=0.9)
    accuracy_plot(axes[0])
    gain_plot(axes[1])
    fig.text(
        0.055,
        0.935,
        "Как число голосов и разногласия влияют на результат",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.055,
        0.045,
        "Слева — среднее и ±1 стандартное отклонение за 30 повторов."
        "    Справа — при ничьей большинство получает 0,5 балла.",
        fontsize=9.6,
        color=GREY,
    )
    # Normalize SVG whitespace across platforms for clean Git diffs.
    buffer = StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    lines = (line.rstrip() for line in buffer.getvalue().splitlines())
    (RESULTS / "comparison.svg").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    return fig


if __name__ == "__main__":
    draw()
