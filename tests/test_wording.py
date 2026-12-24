from pathlib import Path

import pandas as pd
import pytest

from rur.data import DataError, load_parallel
from rur.wording import keep_decisions, roman_consonants, same_words_mask, suggest, urdu_consonants

FIXTURE = Path(__file__).parent / "fixtures" / "parallel_small.csv"


def answers(*texts):
    return pd.DataFrame(
        [(1, "ur", 0, "پیپر بہت مشکل تھا", "negative")]
        + [(1, "roman", i, t, "negative") for i, t in enumerate(texts, start=1)],
        columns=["sentence_id", "script", "writer_id", "text", "label"],
    )


@pytest.mark.parametrize(
    "urdu, spellings",
    [("کتاب", ["kitab", "kitaab", "ktab"]), ("بہت", ["bohat", "bht", "bohot"]), ("فون", ["phone", "fone"]),
     ("کلاس", ["class", "klaas"]), ("سات", ["saat", "7"]), ("خوش", ["khush", "khosh"])],
)
def test_spellings_reduce_to_the_same_consonants_as_the_urdu_word(urdu, spellings):
    assert {roman_consonants(s) for s in spellings} == {urdu_consonants(urdu)}


def test_respelled_fixture_has_no_changed_words():
    assert set(suggest(load_parallel(FIXTURE))["same_words"]) == {"yes"}


def test_swapped_and_missing_words_are_flagged():
    out = suggest(answers("paper bht mushkl tha", "exam bohat mushkil tha", "paper mushkil tha")).set_index("writer_id")
    assert out["same_words"].tolist() == ["yes", "no", "no"]
    assert out.loc[2, "unusual_words"] == "exam"
    assert out.loc[2, "missing_words"] == "پیپر"
    assert out.loc[3, "missing_words"] == "بہت"


def test_joined_words_are_not_changed_words():
    df = pd.DataFrame(
        [(1, "ur", 0, "یہ کتاب کس نے رکھی", "neutral"), (1, "roman", 1, "ye kitab kisne rakhi", "neutral")],
        columns=["sentence_id", "script", "writer_id", "text", "label"],
    )
    assert suggest(df)["same_words"].tolist() == ["yes"]


def test_corrections_survive_importing_again(tmp_path):
    path = tmp_path / "wording.csv"
    first = suggest(answers("paper tha", "paper tha", "exam tha"))
    first.loc[first.text == "exam tha", "same_words"] = "yes"  # corrected by hand
    first.to_csv(path, index=False)
    again = keep_decisions(suggest(answers("naya paper", "paper tha", "paper tha", "exam tha")), path)
    assert again.loc[again.text == "exam tha", "same_words"].tolist() == ["yes"]


def test_mask_keeps_yes_answers_and_checks_the_file(tmp_path):
    path = tmp_path / "wording.csv"
    df = answers("paper bohat mushkil tha", "papar bht mushkil tha", "exam tha")
    suggest(df).to_csv(path, index=False)
    assert same_words_mask(df, path).tolist() == [True, True, True, False]  # the Urdu row is always kept
    with pytest.raises(DataError, match="import again"):
        same_words_mask(answers("something else", "papar bht mushkil tha", "exam tha"), path)
