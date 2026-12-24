import zipfile

import pandas as pd
import pytest

from rur.collect import (
    CONSENT_NO,
    CONSENT_QUESTION,
    CONSENT_YES,
    convert_responses,
    form_script,
    load_sentences,
    read_export,
    sentence_advice,
)
from rur.data import DataError, validate

UR1, UR2 = "آج بہت اچھا دن تھا۔", "تم کل کیا کر رہے ہو؟"


@pytest.fixture
def sentences():
    return pd.DataFrame(
        [(1, "positive", "Today was a very good day.", UR1), (2, "neutral", "What are you doing tomorrow?", UR2)],
        columns=["sentence_id", "label", "en", "ur"],
    )


def export(*responses):
    """A pretend Google Forms export: timestamp, email, consent, then the questions."""
    rows = [("2026/12/22 5:00:00 PM", "someone@example.com", *r) for r in responses]
    return pd.DataFrame(
        rows, columns=["Timestamp", "Email Address", CONSENT_QUESTION, f"1. {UR1}", f"2. {UR2}"]
    )


GOOD_1 = (CONSENT_YES, "aaj bohat acha din tha", "tum kal kya kar rahe ho")
GOOD_2 = (CONSENT_YES, "aj bht acha din tha", "tum kal kia kr rhe ho")


def test_responses_become_one_row_per_sentence_per_writer(sentences):
    table, notes = convert_responses(export(GOOD_1, GOOD_2), sentences)
    assert notes == []
    assert len(table) == 2 * (2 + 2)  # per sentence: English, Urdu script, two writers
    row = table[(table.sentence_id == 2) & (table.writer_id == 2)].iloc[0]
    assert (row.script, row.text, row.label) == ("roman", "tum kal kia kr rhe ho", "neutral")
    assert validate(table.astype(str)) == []


def test_nothing_personal_reaches_the_output(sentences):
    table, _ = convert_responses(export(GOOD_1), sentences)
    text = table.to_csv()
    assert "example.com" not in text and "2026" not in text
    assert list(table.columns) == ["sentence_id", "script", "writer_id", "text", "label"]


def test_people_who_did_not_agree_are_left_out(sentences):
    table, notes = convert_responses(export((CONSENT_NO, "secret", "secret"), GOOD_1), sentences)
    assert "secret" not in table["text"].tolist()
    assert table["writer_id"].max() == 1
    assert "did not agree" in notes[0]


def test_empty_urdu_script_and_repeated_answers_are_left_out(sentences):
    table, notes = convert_responses(export(GOOD_1, GOOD_1, (CONSENT_YES, UR1, "")), sentences)
    assert table["writer_id"].max() == 1
    assert len(notes) == 3


def test_suspicious_length_is_kept_but_reported(sentences):
    table, notes = convert_responses(export((CONSENT_YES, "asdf", GOOD_1[2])), sentences)
    assert "asdf" in table["text"].tolist()
    assert "check it" in notes[0]


def test_someone_replying_instead_of_typing_is_left_out(sentences):
    table, notes = convert_responses(export((CONSENT_YES, "Han", "Ok"), GOOD_1), sentences)
    assert "Han" not in table["text"].tolist()
    assert table["writer_id"].max() == 1
    assert "2 of 2 answers" in notes[0]


def test_changed_sentence_is_refused(sentences):
    sentences.loc[0, "ur"] = "کل بہت اچھا دن تھا۔"
    with pytest.raises(DataError, match="not the sentence people were shown"):
        convert_responses(export(GOOD_1), sentences)


def test_missing_question_is_refused(sentences):
    with pytest.raises(DataError, match="same questions"):
        convert_responses(export(GOOD_1).drop(columns=[f"2. {UR2}"]), sentences)


def test_export_can_be_a_zip(tmp_path):
    path = tmp_path / "responses.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("form.csv", export(GOOD_1).to_csv(index=False))
    assert read_export(path).iloc[0, 3] == GOOD_1[1]


def test_blank_template_is_refused_with_line_numbers(tmp_path):
    path = tmp_path / "sentences.csv"
    path.write_text("sentence_id,label,en,ur\n1,positive,,\n", encoding="utf-8")
    with pytest.raises(DataError, match="line 2: English sentence is empty"):
        load_sentences(path)


def test_advice_compares_with_the_plan(sentences):
    advice = " ".join(sentence_advice(sentences))
    assert "the plan is 36" in advice and "sentence 1 has 5 Urdu words" in advice


def test_form_script_has_every_question_and_no_roman_version(sentences):
    script = form_script(sentences)
    assert f'"1. {UR1}"' in script and f'"2. {UR2}"' in script
    assert "Today was" not in script
    assert CONSENT_YES in script
