"""Headless plots for test scores and validation histories."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from hw1.report import SCENARIOS

INK = "#142e46"
TEAL = "#007d78"
BLUE = "#315ea7"
COLORS = (BLUE, TEAL, "#bd561d", "#82459a")
TITLES = ("YOLO11n", "Faster R-CNN MobileNetV3")


def _figure(title: str, synthetic: bool, smoke: bool) -> Figure:
    fig = Figure(figsize=(12, 6.6), dpi=150, facecolor="white")
    fig.text(0.073, 0.90, title, color=INK, fontsize=20, weight="bold")
    fig.text(
        0.073,
        0.965,
        "СИНТЕТИЧЕСКАЯ ПРОВЕРКА  /  ИСКУССТВЕННЫЕ ДАННЫЕ"
        if synthetic
        else "DUT  /  SMOKE  /  МАЛАЯ ВЫБОРКА VAL"
        if smoke
        else "DUT ANTI-UAV  /  DETECTION",
        color="#a4451f" if synthetic else TEAL,
        fontsize=10,
        weight="bold",
    )
    return fig


def _style(ax: Axes, maximum: float = 1.0) -> None:
    ax.set_ylim(0, maximum * 1.12)
    ax.set_yticks(np.linspace(0, maximum, 6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde6ed")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=INK, labelsize=10)


def _limit(values: Iterable[float | None], smoke: bool) -> float:
    # Use the same zero-based scale for both panels.
    if not smoke:
        return 1.0
    peak = max((v for v in values if v is not None), default=0)
    return next(x for x in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if x >= peak)


def plot_comparison(
    summary: list[dict], path: Path, *, synthetic: bool = False, smoke: bool = False
) -> None:
    """Compare the two detectors within each training scenario."""
    fig = _figure(
        "Лучшая mAP на валидации" if smoke else "Точность детекции на тестовой выборке",
        synthetic,
        smoke,
    )
    ax = fig.add_axes([0.08, 0.23, 0.89, 0.50])
    maximum = _limit((r["map50_95"] for r in summary), smoke)
    _style(ax, maximum)
    ax.set_ylabel("mAP50–95", color=INK, labelpad=10)
    legend = []
    for j, color in enumerate((BLUE, TEAL)):
        legend.append(Patch(color=color, label=TITLES[j]))
        for i in range(4):
            row = summary[i + 4 * j]
            x = i + (j - 0.5) * 0.34
            value = row["map50_95"]
            if value is not None:
                ax.bar(x, value, width=0.3, color=color)
                ax.text(
                    x,
                    value + maximum * 0.024,
                    f"{value:.3f}",
                    ha="center",
                    color=INK,
                    weight="bold",
                    fontsize=11,
                )
            else:
                ax.text(x, maximum * 0.025, "нет оценки", ha="center", color="#687785", fontsize=8)
    ax.set_xlim(-0.53, 3.53)
    ax.set_xticks(range(4), [name.replace(" + ", "\n+ ") for name in SCENARIOS])
    fig.legend(
        handles=legend, loc="upper left", bbox_to_anchor=(0.065, 0.86), ncol=2, frameon=False
    )
    fig.text(
        0.08,
        0.046,
        "Для каждой модели все четыре сценария стартуют с одних и тех же весов.",
        color="#516479",
        fontsize=10,
    )
    fig.savefig(path)


def plot_learning(
    events: dict, path: Path, *, synthetic: bool = False, smoke: bool = False
) -> None:
    """Plot validation mAP against optimizer steps on a shared vertical scale."""
    fig = _figure("Качество на валидации по шагам обучения", synthetic, smoke)
    handles = [
        Line2D([], [], color=c, marker=m, lw=2, label=s)
        for c, m, s in zip(COLORS, "os^D", SCENARIOS, strict=True)
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.86), ncol=2, frameon=False
    )
    for j, title in enumerate(TITLES):
        ax = fig.add_axes([0.08 + j * 0.48, 0.18, 0.405, 0.48])
        _style(ax, _limit((y for points in events.values() for _, y in points), smoke))
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=12)
        ax.set_xlabel("Шаг оптимизатора", color=INK, labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if j == 0:
            ax.set_ylabel("mAP50–95", color=INK, labelpad=10)
        missing = []
        for i, color in enumerate(COLORS):
            rid = f"{4 * j + i + 1:02d}"
            points = events[rid]
            if not points:
                missing.append(rid)
                continue
            x, y = zip(*points, strict=True)
            ax.plot(x, y, color=color, lw=2, marker="os^D"[i], ms=5, markevery=max(1, len(x) // 12))
        if missing:
            ax.text(
                0.02,
                0.94,
                "Нет данных val для " + ", ".join(missing),
                transform=ax.transAxes,
                color="#687785",
                fontsize=9,
            )
    fig.text(
        0.08,
        0.036,
        "Каждая точка соответствует валидации после успешного обновления весов.",
        color="#516479",
        fontsize=10,
    )
    fig.savefig(path)
