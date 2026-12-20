"""E4: a simple spelling normaliser, to test whether fixing spelling first helps.

The idea: give every word a "sound key" by applying a few spelling rules, so
that spellings that sound alike get the same key. All words sharing a key are
then rewritten as the most common spelling among them.

    nahin -> key "nahi"          hai, hy  -> key "he"
    nahi  -> key "nahi"          kya, kia -> key "kia"

The rules below were written from general knowledge of how Roman Urdu is
typed, not tuned on this project's sentences. They are a baseline in the
spirit of the phonetic encodings in Khan et al. (2020), and much simpler.
They make mistakes; `tests/test_normalise.py` shows some they do not fix.

Two things are deliberately NOT a phonetic key:
- the model still receives a real, readable spelling, never the key itself;
- English and Urdu-script rows are never touched.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from rur.tokenise import bare_words

_VOWELS = set("aeiou")
# Letter pairs that stand for one sound, so the "h" is not a separate consonant.
_DIGRAPHS = ("kh", "gh", "sh", "ch", "th", "ph", "bh", "dh", "jh")

# Applied in this order. Each line: (what people type, what the key uses).
_REPLACEMENTS = [
    ("ee", "i"),  # theek / thik
    ("oo", "u"),  # khoobsurat / khubsurat
    ("ph", "f"),  # phir / fir
    ("q", "k"),  # waqt / wakt
    ("w", "v"),  # wo / vo
    ("ai", "e"),  # hai / he, dair / der
    ("ei", "e"),  # mein / men
    ("ay", "e"),  # rahay / rahe
    ("ey", "e"),
]


def plain(text: str) -> str:
    """Lower case and no punctuation, spelling untouched.

    This is the control for E4. The normaliser also lower-cases and removes
    punctuation, so comparing against `plain` shows what the spelling rules
    add on top of that.
    """
    return " ".join(bare_words(text))


def sound_key(word: str) -> str:
    """Apply the spelling rules to one lower-case word."""
    w = re.sub(r"[^a-z]", "", word.lower())
    for typed, key in _REPLACEMENTS:
        w = w.replace(typed, key)
    w = re.sub(r"(.)\1+", r"\1", w)  # doubled letters: achha -> acha
    if len(w) > 1 and w.endswith("y"):
        w = w[:-1] + "e"  # final y: mujhy -> mujhe, hy -> he
    w = w.replace("y", "i")  # other y: kya -> kia
    w = re.sub(r"(.)\1+", r"\1", w)  # kiya -> kiia -> kia
    if len(w) > 2 and w[-1] == "h" and w[-2] in _VOWELS:
        w = w[:-1]  # silent final h: woh -> wo, yeh -> ye
    if len(w) > 3 and w[-1] == "n" and w[-2] in _VOWELS:
        w = w[:-1]  # nasal final n: nahin -> nahi, kyun -> kyu
    return w


def _skeleton(key: str) -> str:
    """The key with its vowels removed: bohat -> bht."""
    return "".join(c for c in key if c not in _VOWELS)


def _looks_abbreviated(key: str) -> bool:
    """True when the word starts with two consonant sounds and no vowel: nhi, bht, kr.

    A digraph such as "th" counts as one sound, so "tha" is not abbreviated.
    """
    rest = key[2:] if key.startswith(_DIGRAPHS) else key[1:]
    return bool(key) and key[0] not in _VOWELS and bool(rest) and rest[0] not in _VOWELS


def _is_subsequence(short: str, long: str) -> bool:
    """Can `short` be made by deleting letters from `long`? nhi from nahi: yes."""
    letters = iter(long)
    return all(c in letters for c in short)


def load_variant_lookup(path: str | Path) -> dict[str, str]:
    """Optional: read the RUWV-NSR word list as {variant: most common spelling}.

    Expects the columns its description names: "Var-1" ... "Var-5" and "common".
    The file has to be downloaded by hand from
    https://data.mendeley.com/datasets/v5jfhsvtmd (CC BY 4.0).
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    columns = {c.strip().lower(): c for c in table.columns}
    variant_columns = [original for name, original in columns.items() if name.startswith("var")]
    if "common" not in columns or not variant_columns:
        raise ValueError(f"{path}: expected columns 'Var-1'...'Var-5' and 'common', found {list(table.columns)}")

    lookup: dict[str, str] = {}
    for _, row in table.iterrows():
        common = row[columns["common"]].strip().lower()
        for column in variant_columns:
            variant = row[column].strip().lower()
            if variant and common and variant != common:
                lookup.setdefault(variant, common)
    return lookup


class Normaliser:
    """Learns which spelling is most common for each sound key, then rewrites text.

    `fit` only counts words; it never sees sentiment labels or which sentence a
    word came from.
    """

    def __init__(self, lookup: dict[str, str] | None = None):
        self.lookup = lookup or {}
        self.canonical: dict[str, str] = {}  # sound key -> most common spelling
        self.redirect: dict[str, str] = {}  # abbreviated key -> fuller key

    def _key(self, word: str) -> str:
        return sound_key(self.lookup.get(word, word))

    def fit(self, texts: Iterable[str]) -> "Normaliser":
        spellings: dict[str, Counter] = defaultdict(Counter)
        for text in texts:
            for word in bare_words(text):
                key = self._key(word)
                if key:
                    spellings[key][self.lookup.get(word, word)] += 1

        # Most common spelling per key; ties go to the alphabetically first.
        self.canonical = {
            key: min(counts, key=lambda s: (-counts[s], s)) for key, counts in spellings.items()
        }
        totals = {key: sum(counts.values()) for key, counts in spellings.items()}

        # Abbreviations (nhi, bht, kr) join the most common fuller word that has
        # the same consonants and contains all their letters in order.
        by_skeleton: dict[str, list[str]] = defaultdict(list)
        for key in spellings:
            by_skeleton[_skeleton(key)].append(key)
        self.redirect = {}
        for key in spellings:
            skeleton = _skeleton(key)
            if len(skeleton) < 2 or not _looks_abbreviated(key):
                continue
            fuller = [
                other
                for other in by_skeleton[skeleton]
                if other != key
                and other[0] == key[0]
                and not _looks_abbreviated(other)
                and _is_subsequence(key, other)
            ]
            if fuller:
                self.redirect[key] = min(fuller, key=lambda k: (-totals[k], k))

        # A merged group is written the way its most common member is written.
        # So a common word such as "drama" is never rewritten as a rare "darama";
        # the rare one is rewritten as "drama" instead.
        members: dict[str, list[str]] = defaultdict(list)
        for key, target in self.redirect.items():
            members[target].append(key)
        for target, keys in members.items():
            # on a tie the fuller spelling (the target) wins
            most_common = min([target, *keys], key=lambda k: (-totals[k], k != target, k))
            self.canonical[target] = self.canonical[most_common]
        return self

    def word(self, word: str) -> str:
        """Rewrite one lower-case word. Unknown words come back unchanged."""
        key = self._key(word)
        key = self.redirect.get(key, key)
        return self.canonical.get(key, self.lookup.get(word, word))

    def transform(self, text: str) -> str:
        return " ".join(self.word(w) for w in bare_words(text))
