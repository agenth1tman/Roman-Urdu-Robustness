"""Collecting the data: sentences -> Google Form -> data/parallel.csv.

Three jobs:

1. `load_sentences` reads and checks data/sentences.csv (the sentences,
   each in English and Urdu script, with its label).
2. `form_script` turns them into a small Google Apps Script program. Pasted
   into script.google.com, it creates the form, so nobody has to type the
   questions by hand.
3. `convert_responses` turns the CSV that Google Forms exports (one row per
   person, one column per question) into the shape the experiments need (one
   row per sentence per writer), leaving out everything personal.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

from rur.data import COLUMNS, LABELS, DataError, clean_text, has_urdu_letters, read_raw

SENTENCE_COLUMNS = ["sentence_id", "label", "en", "ur"]

# 30 sentences as in the brief, plus 6 requests ("write me an email"), which are neutral.
PLAN = {"positive": 10, "negative": 10, "neutral": 16}

CONSENT_QUESTION = "Do you agree that your answers can be published anonymously?"
CONSENT_YES = "Yes, I agree"
CONSENT_NO = "No, do not use my answers"
FORM_TITLE = "How do you type Urdu in English letters?"
FORM_DESCRIPTION = (
    "You will see {n} short sentences in Urdu script. Type each one in Roman Urdu, "
    "the way you would text a friend. Some sentences have English words in them; write those "
    "however you normally would. Please keep the same words as the sentence and only choose "
    "how to spell them. There is no correct spelling: do not look anything up or copy anyone else.\n\n"
    "Your answers will be published as part of a public dataset for a student project. "
    "The form does not ask for your name or email. Each person is stored as a number only."
)

# Every sentence question starts with its number: "12. <Urdu sentence>".
_QUESTION_NUMBER = re.compile(r"^\s*(\d+)\.\s")


def load_sentences(path: str | Path) -> pd.DataFrame:
    """Read data/sentences.csv. Raises DataError listing everything wrong with it."""
    df = read_raw(path)
    missing = [c for c in SENTENCE_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"{path}: missing column(s): {', '.join(missing)}")

    problems = []
    for column in ("en", "ur"):
        df[column] = df[column].map(clean_text)
    for line, row in enumerate(df.itertuples(index=False), start=2):
        if not row.sentence_id.isdigit():
            problems.append(f"line {line}: sentence_id is not a whole number")
        if row.label not in LABELS:
            problems.append(f"line {line}: label '{row.label}' is not one of {LABELS}")
        if not row.en:
            problems.append(f"line {line}: English sentence is empty")
        elif has_urdu_letters(row.en):
            problems.append(f"line {line}: English sentence has Urdu letters")
        if not row.ur:
            problems.append(f"line {line}: Urdu sentence is empty")
        elif not has_urdu_letters(row.ur):
            problems.append(f"line {line}: Urdu sentence has no Urdu letters")
    for sentence_id in df.loc[df["sentence_id"].duplicated(), "sentence_id"].unique():
        problems.append(f"sentence_id {sentence_id} is used more than once")
    if problems:
        raise DataError(f"{path}: {len(problems)} problem(s)\n" + "\n".join(problems))

    df["sentence_id"] = df["sentence_id"].astype(int)
    return df[SENTENCE_COLUMNS]


def sentence_advice(sentences: pd.DataFrame) -> list[str]:
    """Differences from the plan. Worth a look, but not errors."""
    advice = []
    if len(sentences) != sum(PLAN.values()):
        advice.append(f"there are {len(sentences)} sentences, the plan is {sum(PLAN.values())}")
    for label in LABELS:
        count = (sentences["label"] == label).sum()
        if count != PLAN[label]:
            advice.append(f"{count} sentences are {label}, the plan is {PLAN[label]}")
    for row in sentences.itertuples():
        words = len(row.ur.split())
        if not 6 <= words <= 12:
            advice.append(f"sentence {row.sentence_id} has {words} Urdu words, the plan is 6 to 12")
    return advice


def form_script(sentences: pd.DataFrame) -> str:
    """The Apps Script program that creates the form."""
    def quoted(value) -> str:
        return json.dumps(value, ensure_ascii=False)

    questions = [f"{row.sentence_id}. {row.ur}" for row in sentences.itertuples()]
    return f"""function createForm() {{
  var form = FormApp.create({quoted(FORM_TITLE)});
  form.setDescription({quoted(FORM_DESCRIPTION.format(n=len(sentences)))});
  form.setCollectEmail(false);

  var consent = form.addMultipleChoiceItem();
  consent.setTitle({quoted(CONSENT_QUESTION)});
  consent.setChoiceValues([{quoted(CONSENT_YES)}, {quoted(CONSENT_NO)}]);
  consent.setRequired(true);

  var questions = {json.dumps(questions, ensure_ascii=False, indent=4)};
  questions.forEach(function (question) {{
    form.addTextItem().setTitle(question).setRequired(true);
  }});

  form.setConfirmationMessage("Thank you! Your answers have been saved.");
  if (form.supportsAdvancedResponderPermissions()) {{
    form.setPublished(true);
  }}
  Logger.log("Edit the form here:   " + form.getEditUrl());
  Logger.log("Send people this link: " + form.getPublishedUrl());
}}
"""


def read_export(path: str | Path) -> pd.DataFrame:
    """Read the Google Forms export: a .csv, or a .zip with one .csv inside."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return read_raw(path)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise DataError(f"{path}: expected one .csv inside the zip, found {len(names)}")
        return read_raw(io.BytesIO(z.read(names[0])))


def convert_responses(export: pd.DataFrame, sentences: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (rows for parallel.csv, notes about anything left out).

    Only two kinds of column are ever read: the consent question and the
    numbered sentence questions. Timestamps, emails or anything else in the
    export are ignored, so they cannot end up in the published file.

    Writers are numbered 1, 2, 3... in the order they appear in the export.
    """
    consent = [c for c in export.columns if c.strip() == CONSENT_QUESTION]
    if len(consent) != 1:
        raise DataError(f"the export needs exactly one column titled '{CONSENT_QUESTION}'")

    questions: dict[int, str] = {}
    for column in export.columns:
        match = _QUESTION_NUMBER.match(column)
        if match:
            sentence_id = int(match.group(1))
            if sentence_id in questions:
                raise DataError(f"two columns in the export are numbered {sentence_id}")
            questions[sentence_id] = column

    wanted = sentences.set_index("sentence_id")
    if set(questions) != set(wanted.index):
        raise DataError(
            "the export and sentences.csv do not have the same questions: "
            f"only in export {sorted(set(questions) - set(wanted.index))}, "
            f"only in sentences.csv {sorted(set(wanted.index) - set(questions))}"
        )
    for sentence_id, column in questions.items():
        asked = clean_text(_QUESTION_NUMBER.sub("", column))
        if asked != wanted.loc[sentence_id, "ur"]:
            raise DataError(
                f"sentence {sentence_id} in sentences.csv is not the sentence people were shown. "
                "It must match the form exactly."
            )

    notes: list[str] = []
    rows = []
    for row in sentences.itertuples():
        rows.append((row.sentence_id, "en", 0, row.en, row.label))
        rows.append((row.sentence_id, "ur", 0, row.ur, row.label))

    seen: set[tuple] = set()
    writer_id = 0
    for number, (_, response) in enumerate(export.iterrows(), start=1):
        if response[consent[0]].strip() != CONSENT_YES:
            notes.append(f"response {number}: left out, did not agree to publication")
            continue
        answers = {sid: clean_text(response[column]) for sid, column in questions.items()}
        fingerprint = tuple(sorted(answers.items()))
        if fingerprint in seen:
            notes.append(f"response {number}: left out, exact copy of an earlier response")
            continue
        seen.add(fingerprint)

        usable = {}
        for sid, text in answers.items():
            if not text:
                notes.append(f"response {number}, sentence {sid}: empty answer left out")
            elif has_urdu_letters(text):
                notes.append(f"response {number}, sentence {sid}: typed in Urdu script, left out")
            else:
                usable[sid] = text
        if not usable:
            continue

        # An answer with under half or over twice the words shown is odd. One or two
        # are kept and reported. If most are odd, the person was doing something
        # else, such as replying to the sentences, and the whole response goes.
        lengths = {sid: (len(t.split()), len(wanted.loc[sid, "ur"].split())) for sid, t in usable.items()}
        odd = {sid: pair for sid, pair in lengths.items() if pair[0] < pair[1] / 2 or pair[0] > pair[1] * 2}
        if len(odd) > len(usable) / 2:
            notes.append(f"response {number}: left out, {len(odd)} of {len(usable)} answers are far too short or long")
            continue
        for sid, (typed, shown) in odd.items():
            notes.append(f"response {number}, sentence {sid}: kept, but check it ({typed} words typed, {shown} shown)")

        writer_id += 1
        for sid, text in usable.items():
            rows.append((sid, "roman", writer_id, text, wanted.loc[sid, "label"]))

    table = pd.DataFrame(rows, columns=COLUMNS)
    return table.sort_values(["sentence_id", "script", "writer_id"]).reset_index(drop=True), notes
