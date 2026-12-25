"""All figures. Each one is drawn only from results/tables/summary.csv.

Every model keeps the same colour in every figure. The thin black lines are
95% bootstrap intervals.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

MODEL_COLOURS = {"minilm": "#257de0", "labse": "#f47230", "e5-small": "#00b894"}
INK, SOFT_INK, GRID = "#191919", "#666666", "#e6e6e6"
SCRIPT_NAMES = {"en": "English", "ur": "Urdu script", "roman": "Roman Urdu"}
CONDITION_NAMES = {"raw": "as typed", "plain": "lower case,\nno punctuation", "normalised": "normalised\nspelling"}


def _pick(summary: pd.DataFrame, metric: str, condition: str = "raw") -> pd.DataFrame:
    rows = summary[(summary["metric"] == metric) & (summary["condition"] == condition)]
    return rows.set_index("model")


def _models(summary: pd.DataFrame) -> list[str]:
    present = set(summary["model"])
    return [m for m in MODEL_COLOURS if m in present] + sorted(present - set(MODEL_COLOURS))


def _colour(model: str) -> str:
    return MODEL_COLOURS.get(model, SOFT_INK)


def _style(ax, title: str, note: str, grid_axis: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=24, fontweight="bold")
    ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=9, color=SOFT_INK, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=SOFT_INK, labelsize=9, length=0, pad=6)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _errors(rows: pd.DataFrame) -> np.ndarray:
    """Distances below and above the estimate, the shape matplotlib wants."""
    return np.array([rows["estimate"] - rows["low"], rows["high"] - rows["estimate"]])


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def tokens_per_word(summary: pd.DataFrame, note: str, out: Path) -> Path:
    """E1: grouped bars, one group per script, one bar per model."""
    models = _models(summary)
    scripts = [s for s in SCRIPT_NAMES if f"tokens_per_word_{s}" in set(summary["metric"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        rows = pd.concat([_pick(summary, f"tokens_per_word_{s}").loc[[model]] for s in scripts])
        x = np.arange(len(scripts)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, rows["estimate"], width, color=_colour(model), edgecolor="white", linewidth=2, label=model)
        ax.errorbar(x, rows["estimate"], yerr=_errors(rows), fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.set_xticks(np.arange(len(scripts)), [SCRIPT_NAMES[s] for s in scripts])
    ax.set_ylabel("tokens per word", color=SOFT_INK, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=SOFT_INK, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax, "Tokens per word, by script", note, "y")
    return _save(fig, out / "e1_tokens_per_word.png")


def _dot_chart(summary, metric, title, xlabel, note, path, chance: float | None = None,
               reference: str | None = None) -> Path:
    """One dot per model with its interval; used for E2 and E3.

    `reference` is a second metric drawn as hollow dots, to compare against.
    """
    rows = _pick(summary, metric).loc[_models(summary)]
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.6 * len(rows)))
    y = np.arange(len(rows))[::-1]
    for position, (model, row) in zip(y, rows.iterrows()):
        ax.errorbar(
            row["estimate"], position, xerr=[[row["estimate"] - row["low"]], [row["high"] - row["estimate"]]],
            fmt="o", color=_colour(model), ecolor=INK, elinewidth=1, capsize=3, markersize=9,
        )
        ax.text(row["high"] + 0.02, position, f"{row['estimate']:.0%}", va="center", fontsize=9, color=INK)
    if reference and reference in set(summary["metric"]):
        other = _pick(summary, reference).loc[rows.index]
        ax.plot(other["estimate"], y, "o", color="white", markeredgecolor=SOFT_INK, markeredgewidth=1.5, markersize=9)
        ax.text(other["estimate"].iloc[0], len(rows) - 0.55, "from Urdu script", fontsize=8, color=SOFT_INK, ha="center", va="bottom")
        ax.text(rows["estimate"].iloc[0], len(rows) - 0.55, "from Roman Urdu", fontsize=8, color=SOFT_INK, ha="center", va="bottom")
    if chance is not None:
        ax.axvline(chance, color=SOFT_INK, linewidth=1, linestyle=":")
        ax.text(chance + 0.01, len(rows) - 0.55, "guessing", fontsize=8, color=SOFT_INK, va="bottom")
    ax.set_yticks(y, rows.index)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 1.12)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel(xlabel, color=SOFT_INK, fontsize=9)
    _style(ax, title, note, "x")
    return _save(fig, path)


def retrieval(summary: pd.DataFrame, note: str, out: Path, n_sentences: int) -> Path:
    return _dot_chart(
        summary, "retrieval_roman_to_en", "How often the right English sentence is found",
        "share matched to the correct sentence", note, out / "e2_retrieval.png", chance=1 / n_sentences,
        reference="retrieval_ur_to_en",
    )


def flip_rate(summary: pd.DataFrame, note: str, out: Path) -> Path:
    return _dot_chart(
        summary, "flip_rate", "Same sentence, two writers, different predicted sentiment",
        "share of writer pairs given different labels (lower is better)", note, out / "e3_flip_rate.png",
    )


def normalisation(summary: pd.DataFrame, note: str, out: Path) -> Path:
    """E4: each model across the three text conditions, for two metrics side by side."""
    models = _models(summary)
    conditions = [c for c in CONDITION_NAMES if c in set(summary["condition"])]
    panels = [("retrieval_roman_to_en", "Correct English sentence found"), ("flip_rate", "Sentiment flips between writers")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        for i, model in enumerate(models):
            rows = pd.concat([_pick(summary, metric, c).loc[[model]] for c in conditions])
            x = np.arange(len(conditions)) + (i - (len(models) - 1) / 2) * 0.08  # nudge so intervals do not overlap
            ax.plot(x, rows["estimate"], color=_colour(model), linewidth=2, marker="o", markersize=8, label=model)
            ax.errorbar(x, rows["estimate"], yerr=_errors(rows), fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        ax.set_xticks(np.arange(len(conditions)), [CONDITION_NAMES[c] for c in conditions])
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        _style(ax, title, note if ax is axes[0] else "", "y")
    axes[1].legend(frameon=False, fontsize=9, labelcolor=SOFT_INK, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save(fig, out / "e4_normalisation.png")


def make_all(summary: pd.DataFrame, n_sentences: int, n_writers: int, out: Path) -> list[Path]:
    note = f"{n_sentences} sentences, {n_writers} writers. Black lines: 95% bootstrap intervals."
    out = Path(out)
    return [
        tokens_per_word(summary, note, out),
        retrieval(summary, note, out, n_sentences),
        flip_rate(summary, note, out),
        normalisation(summary, note, out),
    ]
