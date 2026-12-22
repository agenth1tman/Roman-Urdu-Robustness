"""Load and validate the parallel dataset (data/parallel.csv).

One row is one sentence as typed by one writer in one script:

    sentence_id, script, writer_id, text, label

Every experiment starts from `load_parallel`, so a mistake in the CSV is
reported here, once, instead of showing up later as a strange number.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

COLUMNS = ["sentence_id", "script", "writer_id", "text", "label"]
SCRIPTS = ("en", "ur", "roman")
LABELS = ("positive", "negative", "neutral")

# Urdu is written with letters from the Unicode "Arabic" block.
_URDU_LETTER = re.compile(r"[\u0600-\u06FF]")


class DataError(ValueError):
    """Raised when the CSV breaks one or more of the rules in `validate`."""


def has_urdu_letters(text: str) -> bool:
    return bool(_URDU_LETTER.search(text))


def clean_text(text: str) -> str:
    """Tidy a text without touching its spelling.

    - NFC makes characters that look the same also be stored the same.
    - Runs of spaces, tabs or line breaks become one space.
    Case and spelling are left alone: they are the thing being measured.
    """
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read the CSV with every cell kept as text.

    `keep_default_na=False` matters: without it pandas turns cells such as
    "NA" or "null" into missing values, and those could be real spellings.
    `utf-8-sig` accepts files saved by Excel or Google Sheets, which may
    start with an invisible marker character.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def validate(df: pd.DataFrame) -> list[str]:
    """Return every problem found, as plain sentences. Empty list means valid."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing column(s): {', '.join(missing)}"]

    problems: list[str] = []
    ids_ok = True

    # Checks on single rows. Line numbers match the CSV file (header is line 1).
    for line, row in enumerate(df.itertuples(index=False), start=2):
        for col in ("sentence_id", "writer_id"):
            if not str(getattr(row, col)).isdigit():
                problems.append(f"line {line}: {col} is not a whole number")
                ids_ok = False
        if row.script not in SCRIPTS:
            problems.append(f"line {line}: script '{row.script}' is not one of {SCRIPTS}")
        if row.label not in LABELS:
            problems.append(f"line {line}: label '{row.label}' is not one of {LABELS}")
        text = str(row.text)
        if not text.strip():
            problems.append(f"line {line}: text is empty")
        elif row.script == "ur" and not has_urdu_letters(text):
            problems.append(f"line {line}: script is 'ur' but the text has no Urdu letters")
        elif row.script in ("en", "roman") and has_urdu_letters(text):
            problems.append(f"line {line}: script is '{row.script}' but the text has Urdu letters")

    if not ids_ok:
        return problems  # the grouped checks below need usable ids

    ids = df.assign(
        sentence_id=df["sentence_id"].astype(int),
        writer_id=df["writer_id"].astype(int),
    )

    # The same writer must not appear twice for one sentence and script.
    dupes = ids[ids.duplicated(["sentence_id", "script", "writer_id"], keep=False)]
    for sid, script, wid in sorted(set(zip(dupes.sentence_id, dupes.script, dupes.writer_id))):
        problems.append(f"sentence {sid}: writer {wid} has more than one '{script}' row")

    # Checks on whole sentences.
    for sid, group in ids.groupby("sentence_id"):
        if group["label"].nunique() > 1:
            problems.append(f"sentence {sid}: rows disagree on the label")
        counts = group["script"].value_counts()
        if counts.get("en", 0) != 1:
            problems.append(f"sentence {sid}: needs exactly one 'en' row, has {counts.get('en', 0)}")
        if counts.get("ur", 0) > 1:
            problems.append(f"sentence {sid}: has more than one 'ur' row")
        if counts.get("roman", 0) == 0:
            problems.append(f"sentence {sid}: has no 'roman' rows")

    return problems


def load_parallel(path: str | Path) -> pd.DataFrame:
    """Read, clean and validate the dataset. Raises DataError listing all problems."""
    df = read_raw(path)
    if "text" in df.columns:
        df["text"] = df["text"].map(clean_text)

    problems = validate(df)
    if problems:
        raise DataError(f"{path}: {len(problems)} problem(s)\n" + "\n".join(problems))

    df = df[COLUMNS].copy()
    df["sentence_id"] = df["sentence_id"].astype(int)
    df["writer_id"] = df["writer_id"].astype(int)
    return df.sort_values(["sentence_id", "script", "writer_id"]).reset_index(drop=True)


def writers_per_sentence(df: pd.DataFrame) -> pd.Series:
    """Number of Roman Urdu writers for each sentence (the brief asks for 15 or more)."""
    roman = df[df["script"] == "roman"]
    return roman.groupby("sentence_id")["writer_id"].nunique()
