from pathlib import Path

import pytest

from rur.data import (
    DataError,
    clean_text,
    load_parallel,
    read_raw,
    validate,
    writers_per_sentence,
)

FIXTURE = Path(__file__).parent / "fixtures" / "parallel_small.csv"


@pytest.fixture
def raw():
    """The fixture as raw text cells, ready to be broken on purpose."""
    return read_raw(FIXTURE)


def test_fixture_loads():
    df = load_parallel(FIXTURE)
    assert len(df) == 25
    assert df["sentence_id"].nunique() == 5
    assert df["sentence_id"].dtype.kind == "i"
    assert df["writer_id"].dtype.kind == "i"
    assert set(df["script"]) == {"en", "ur", "roman"}


def test_writers_per_sentence():
    counts = writers_per_sentence(load_parallel(FIXTURE))
    assert counts.tolist() == [3, 3, 3, 3, 3]


def test_clean_text_only_changes_spacing():
    assert clean_text("  mujhe   nahi\tpata \n") == "mujhe nahi pata"
    assert clean_text("Nahi") == "Nahi"


def test_valid_fixture_has_no_problems(raw):
    assert validate(raw) == []


def test_spelling_that_looks_like_a_missing_value_is_kept(raw, tmp_path):
    raw.loc[2, "text"] = "NA"
    path = tmp_path / "parallel.csv"
    raw.to_csv(path, index=False, encoding="utf-8")
    df = load_parallel(path)
    assert "NA" in df["text"].tolist()


# Each case breaks one rule and names a phrase the error message must contain.
def _bad_script(df):
    df.loc[2, "script"] = "urdu"
    return df


def _bad_label(df):
    df.loc[0, "label"] = "happy"
    return df


def _empty_text(df):
    df.loc[3, "text"] = "   "
    return df


def _id_not_a_number(df):
    df.loc[4, "writer_id"] = "w3"
    return df


def _urdu_letters_in_roman_row(df):
    df.loc[2, "text"] = df.loc[1, "text"]
    return df


def _no_urdu_letters_in_ur_row(df):
    df.loc[1, "text"] = "aaj bohat acha din tha"
    return df


def _same_writer_twice(df):
    df.loc[3, "writer_id"] = df.loc[2, "writer_id"]
    return df


def _labels_disagree(df):
    df.loc[2, "label"] = "negative"
    return df


def _no_english_row(df):
    return df.drop(index=0)


def _no_roman_rows(df):
    return df.drop(index=[2, 3, 4])


@pytest.mark.parametrize(
    "break_it, expected",
    [
        (_bad_script, "script 'urdu'"),
        (_bad_label, "label 'happy'"),
        (_empty_text, "text is empty"),
        (_id_not_a_number, "writer_id is not a whole number"),
        (_urdu_letters_in_roman_row, "has Urdu letters"),
        (_no_urdu_letters_in_ur_row, "no Urdu letters"),
        (_same_writer_twice, "more than one 'roman' row"),
        (_labels_disagree, "disagree on the label"),
        (_no_english_row, "exactly one 'en' row"),
        (_no_roman_rows, "no 'roman' rows"),
    ],
)
def test_each_rule_is_caught(raw, break_it, expected):
    problems = validate(break_it(raw))
    assert any(expected in p for p in problems), problems


def test_missing_column_is_reported(raw):
    assert validate(raw.drop(columns=["label"])) == ["missing column(s): label"]


def test_load_reports_all_problems_at_once(raw, tmp_path):
    _bad_label(raw)
    _empty_text(raw)
    path = tmp_path / "parallel.csv"
    raw.to_csv(path, index=False, encoding="utf-8")
    with pytest.raises(DataError) as error:
        load_parallel(path)
    message = str(error.value)
    # the wrong label is reported twice: as a bad value and as a disagreement
    assert "3 problem(s)" in message
    assert "label 'happy'" in message
    assert "text is empty" in message
