from rur.report import END, START, intervals_overlap, update_readme
from rur.stats import Interval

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
