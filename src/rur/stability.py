"""E2: do different spellings of one sentence land close together?

Input everywhere: the dataset table and a matrix with one unit-length vector
per row of that table, in the same order. Because the vectors have length 1,
the cosine similarity of two rows is their dot product.

Two measurements, both returned per sentence so stats.py can bootstrap them:

1. similarity gap: are two spellings of the same sentence more alike than
   spellings of different sentences?
2. retrieval: starting from one Roman Urdu spelling, is the nearest English
   (or Urdu-script) sentence the right one?
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def similarity_gap(df: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    """Per sentence: mean similarity among its own Roman spellings, and to all others.

    Columns: sentence_id, same, different.
      same       mean cosine over every pair of writers of this sentence
      different  mean cosine between this sentence's spellings and the Roman
                 spellings of every other sentence
    The gap is same - different. Near 0 means the model cannot tell a respelling
    from a different sentence; larger is better.
    """
    is_roman = (df["script"] == "roman").to_numpy()
    sentence = df["sentence_id"].to_numpy()[is_roman]
    sims = vectors[is_roman] @ vectors[is_roman].T

    rows = []
    for sentence_id in np.unique(sentence):
        mine = sentence == sentence_id
        if mine.sum() < 2:
            continue  # one writer only: no pair to compare
        block = sims[np.ix_(mine, mine)]
        pairs = block[np.triu_indices(mine.sum(), k=1)]  # each pair once, no self-pairs
        rows.append((sentence_id, pairs.mean(), sims[np.ix_(mine, ~mine)].mean()))
    return pd.DataFrame(rows, columns=["sentence_id", "same", "different"])


def retrieval(df: pd.DataFrame, vectors: np.ndarray, query: str = "roman", target: str = "en") -> pd.DataFrame:
    """For each `query` row, pick the most similar `target` row; count correct picks.

    Columns: sentence_id, correct, queries. Accuracy = sum(correct) / sum(queries).
    With N target sentences, guessing at random would score 1/N.
    """
    script = df["script"].to_numpy()
    sentence = df["sentence_id"].to_numpy()
    is_query, is_target = script == query, script == target

    sims = vectors[is_query] @ vectors[is_target].T
    picked = sentence[is_target][sims.argmax(axis=1)]
    result = pd.DataFrame({"sentence_id": sentence[is_query], "correct": picked == sentence[is_query]})
    return result.groupby("sentence_id", as_index=False).agg(correct=("correct", "sum"), queries=("correct", "size"))
