"""E1: how does each model's tokeniser cut up Roman Urdu?

A model never sees words. Its tokeniser first cuts the text into pieces from a
fixed list ("tokens"). A common English word is usually one piece; a spelling
the tokeniser has rarely seen gets cut into several small ones.

Two measurements, both returned per sentence so stats.py can bootstrap them:

1. tokens per word, for each script
2. for two spellings of the same word, how often they share no token at all
"""

from __future__ import annotations

import string
from itertools import combinations
from typing import Callable

import pandas as pd

Tokenise = Callable[[str], list[str]]

# ASCII punctuation plus the Urdu question mark, full stop, comma and semicolon.
_PUNCTUATION = string.punctuation + "\u061F\u06D4\u060C\u061B"


def load_tokeniser(hf_id: str) -> Tokenise:
    """Return the model's own text -> tokens function (downloads a small file once)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(hf_id).tokenize


def bare_words(text: str) -> list[str]:
    """Words in lower case with punctuation removed from their edges."""
    words = (w.strip(_PUNCTUATION).lower() for w in text.split())
    return [w for w in words if w]


def tokens_per_word(df: pd.DataFrame, tokenise: Tokenise) -> pd.DataFrame:
    """Token and word counts for each sentence and script, added up over writers.

    A word is whatever sits between spaces. Columns: sentence_id, script, tokens, words.
    """
    counts = pd.DataFrame(
        {
            "sentence_id": df["sentence_id"],
            "script": df["script"],
            "tokens": [len(tokenise(t)) for t in df["text"]],
            "words": [len(t.split()) for t in df["text"]],
        }
    )
    return counts.groupby(["sentence_id", "script"], as_index=False)[["tokens", "words"]].sum()


def spelling_pairs(df: pd.DataFrame, tokenise: Tokenise) -> pd.DataFrame:
    """Compare two writers' spellings of the same word, token by token.

    Which words are "the same word"? We take two writers of one sentence. If
    they typed the same number of words, word 1 is matched with word 1, word 2
    with word 2, and so on. If the counts differ (someone joined or split a
    word) the pair of writers is skipped, and `aligned_pairs` shows how often
    that did not happen.

    Columns, one row per sentence:
      writer_pairs    pairs of writers
      aligned_pairs   pairs with equal word counts (the ones we can compare)
      word_pairs      matched words that are spelled differently
      disjoint_pairs  of those, how many have no token in common
    """
    token_sets: dict[str, frozenset[str]] = {}

    def tokens_of(word: str) -> frozenset[str]:
        if word not in token_sets:
            token_sets[word] = frozenset(tokenise(word))
        return token_sets[word]

    rows = []
    roman = df[df["script"] == "roman"]
    for sentence_id, group in roman.groupby("sentence_id"):
        versions = [bare_words(t) for t in group["text"]]
        writer_pairs = aligned = word_pairs = disjoint = 0
        for a, b in combinations(versions, 2):
            writer_pairs += 1
            if len(a) != len(b):
                continue
            aligned += 1
            for word_a, word_b in zip(a, b):
                if word_a == word_b:
                    continue
                word_pairs += 1
                if not tokens_of(word_a) & tokens_of(word_b):
                    disjoint += 1
        rows.append((sentence_id, writer_pairs, aligned, word_pairs, disjoint))

    return pd.DataFrame(
        rows, columns=["sentence_id", "writer_pairs", "aligned_pairs", "word_pairs", "disjoint_pairs"]
    )
