from rur.report import END, START, update_readme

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
