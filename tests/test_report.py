from pathlib import Path

import pandas as pd

from rur.report import END, START, highlights, intervals_overlap, render, update_readme
from rur.stats import Interval

ROOT = Path(__file__).parents[1]

BLOCK = f"{START}\nnew numbers\n{END}"


def test_block_is_added_when_markers_are_missing(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n\nHand-written text.\n", encoding="utf-8")
    update_readme(readme, BLOCK)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Title\n\nHand-written text.\n")
    assert text.endswith(BLOCK + "\n")


def test_only_the_text_between_markers_is_replaced(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{START}\nold numbers\n{END}\nafter\n", encoding="utf-8")
    update_readme(readme, BLOCK)
    assert readme.read_text(encoding="utf-8") == f"before\n{BLOCK}\nafter\n"


def test_intervals_overlap():
    assert intervals_overlap(Interval(2, 1, 3), Interval(4, 2.5, 5))
    assert intervals_overlap(Interval(4, 2.5, 5), Interval(2, 1, 3))
    assert not intervals_overlap(Interval(2, 1, 3), Interval(5, 4, 6))


def test_readme_and_report_match_the_saved_tables():
    tables = ROOT / "results" / "tables"
    assert highlights(tables) in (ROOT / "README.md").read_text(encoding="utf-8")
    assert render(tables) + "\n" == (ROOT / "results" / "results.md").read_text(encoding="utf-8")
    summary = pd.read_csv(tables / "summary.csv")
    labse = summary[(summary.model == "labse") & (summary.metric == "retrieval_roman_to_en") & (summary.condition == "raw")]
    assert f"**{labse.estimate.iloc[0] * 100:.1f}%**" in highlights(tables)
