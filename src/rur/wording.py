"""Find answers where a writer changed a word, not only its spelling.

The form let people mix in English, so one person may type "exam" where the
sentence says "paper". That is a different word, and a model reacting to it is
not reacting to spelling.

`suggest` compares each answer with the Urdu sentence the writer was shown.
Both are reduced to their consonants, because vowels are what people spell
most freely:

    کتاب -> ktb      kitaab, kitab, ktab -> ktb      book -> bk (no match)

It is only a suggestion: a person reads data/wording.csv and corrects the
`same_words` column. The experiments are then reported twice, on all answers
and on the "yes" ones.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from rur.data import DataError, read_raw
from rur.tokenise import bare_words

COLUMNS = ["sentence_id", "writer_id", "text", "unusual_words", "missing_words", "same_words"]
MIN_CONSONANTS = 2  # shorter words (hai, ki, aya) leave too little to compare
SIMILAR = 0.66  # 1 means the same consonants, 0 means none in common
SIMILAR_JOINED = 0.85  # stricter when two words are joined, or "paper bohat" would match "paper"

# Letters that sound alike share one code. Vowels, h, v/w and y are dropped.
_URDU_CODES = {
    "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ط": "t", "ث": "s", "س": "s", "ص": "s", "ش": "s",
    "ز": "s", "ذ": "s", "ض": "s", "ظ": "s", "ج": "j", "چ": "c", "خ": "k", "ک": "k", "ق": "k",
    "گ": "g", "غ": "g", "د": "d", "ڈ": "d", "ر": "r", "ڑ": "r", "ف": "p", "ل": "l", "م": "m",
    "ن": "n", "ں": "n",
}
_ROMAN_CODES = {"f": "p", "q": "k", "x": "ks", "z": "s"}
_NUMBERS = {"5": "panch", "7": "saat", "10": "das"}  # the numbers that occur in the sentences


def _no_doubles(code: str) -> str:
    return re.sub(r"(.)\1+", r"\1", code)


def urdu_consonants(word: str) -> str:
    return _no_doubles("".join(_URDU_CODES.get(letter, "") for letter in word))


def roman_consonants(word: str) -> str:
    word = _NUMBERS.get(word, word).replace("ch", "1")  # keep "ch" apart from "c" as in class
    word = word.replace("c", "k").replace("1", "c")
    word = "".join(_ROMAN_CODES.get(letter, letter) for letter in word)
    return _no_doubles(re.sub(r"[^bcdgjklmnprst]", "", word))


def _unmatched(words: list[str], codes: list[str], other_codes: list[str]) -> list[str]:
    """Words whose consonants resemble nothing on the other side.

    Neighbouring words are also tried joined together, on both sides, because
    people write "kis ne" as "kisne" and "kar do" as "krdo".
    """
    def joined(items):
        return [_no_doubles(a + b) for a, b in zip(items, items[1:])]

    def close(code, candidates, limit):
        for c in candidates:
            if len(c) >= MIN_CONSONANTS and SequenceMatcher(None, code, c).ratio() >= limit:
                return True
            if len(c) == 1 and code == c + "n":  # nasal n, often not typed: main / mai, kahan / kaha
                return True
        return False

    result = []
    for i, (word, code) in enumerate(zip(words, codes)):
        if len(code) < MIN_CONSONANTS:
            continue
        with_neighbours = joined(codes[max(0, i - 1): i + 2])
        found = (
            close(code, other_codes, SIMILAR)
            or close(code, joined(other_codes), SIMILAR_JOINED)
            or any(close(c, other_codes, SIMILAR_JOINED) for c in with_neighbours)
        )
        if not found:
            result.append(word)
    return result


def suggest(df: pd.DataFrame) -> pd.DataFrame:
    """One row per Roman Urdu answer, with a suggested yes/no in `same_words`.

    unusual_words  typed words that match nothing in the Urdu sentence
    missing_words  words of the Urdu sentence that match nothing typed
    """
    shown = df[df["script"] == "ur"].set_index("sentence_id")["text"]
    rows = []
    for row in df[df["script"] == "roman"].itertuples():
        typed, urdu = bare_words(row.text), bare_words(shown[row.sentence_id])
        typed_codes = [roman_consonants(w) for w in typed]
        urdu_codes = [urdu_consonants(w) for w in urdu]
        unusual = _unmatched(typed, typed_codes, urdu_codes)
        missing = _unmatched(urdu, urdu_codes, typed_codes)
        same = "no" if unusual or missing else "yes"
        rows.append((row.sentence_id, row.writer_id, row.text, " ".join(unusual), " ".join(missing), same))
    return pd.DataFrame(rows, columns=COLUMNS)


def keep_decisions(new: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Carry over `same_words` from an earlier file for answers that are still there.

    Matched by sentence and exact text, so importing again after more responses
    arrive does not throw away corrections made by hand.
    """
    if not Path(path).exists():
        return new
    old = read_raw(path)
    decided = {(int(r.sentence_id), r.text): r.same_words for r in old.itertuples()}
    new = new.copy()
    new["same_words"] = [
        decided.get((r.sentence_id, r.text), r.same_words) for r in new.itertuples()
    ]
    return new


def same_words_mask(df: pd.DataFrame, path: str | Path) -> pd.Series:
    """True for every row of `df` to keep: English, Urdu script, and "yes" answers."""
    table = read_raw(path)
    bad = sorted(set(table["same_words"]) - {"yes", "no"})
    if bad:
        raise DataError(f"{path}: same_words must be yes or no, found {bad}")
    decided = {(int(r.sentence_id), int(r.writer_id)): (r.text, r.same_words) for r in table.itertuples()}
    keep = []
    for row in df.itertuples():
        if row.script != "roman":
            keep.append(True)
            continue
        text, same = decided.get((row.sentence_id, row.writer_id), (None, None))
        if text != row.text:
            raise DataError(f"{path} does not match the data (sentence {row.sentence_id}, writer {row.writer_id}); import again")
        keep.append(same == "yes")
    return pd.Series(keep, index=df.index)
