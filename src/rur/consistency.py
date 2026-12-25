"""E3: does the predicted sentiment change when only the spelling changes?

The embedding models are frozen: we never change them. On top of their
vectors we fit the simplest classifier there is (logistic regression) using
RUSAD, a public set of 11,000 Roman Urdu reviews marked positive or negative.
Then we ask it about our own sentences, once per writer.

If two writers' spellings of the same sentence get different answers, that is
a "flip". The writers were shown the same sentence, so its sentiment should not
depend on who typed it. A flip can come from spelling, but some writers also
changed a word, so run_all.py counts flips a second time without those answers
(see wording.py).

RUSAD has no neutral class, so the classifier can only say positive or
negative. Flips are counted on all sentences; accuracy only on the sentences
we labelled positive or negative.
"""

from __future__ import annotations

import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from rur import SEED

# Mehmood, Essam & Malik (2018), UCI Machine Learning Repository, CC BY 4.0.
# https://doi.org/10.24432/C59046
RUSAD_URL = "https://archive.ics.uci.edu/static/public/854/roman+urdu+sentiment+analysis+dataset+(rusad).zip"
RUSAD_DIR = Path("data") / "external" / "rusad"
_RUSAD_LABELS = {"pos": "positive", "neg": "negative"}


def load_rusad(directory: Path = RUSAD_DIR) -> pd.DataFrame:
    """Return RUSAD as columns text, label. Downloads the zip on first use.

    The file is not committed to this repo; it is fetched from UCI when needed.
    """
    archive = Path(directory) / "rusad.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(RUSAD_URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request) as response:
            archive.write_bytes(response.read())

    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith(".tsv"))
        with z.open(name) as f:
            # two columns, no header row: label <tab> review
            raw = pd.read_csv(
                f, sep="\t", header=None, names=["label", "text"], usecols=[0, 1],
                dtype=str, keep_default_na=False, encoding="utf-8-sig", quoting=3,
            )

    raw["label"] = raw["label"].str.strip().str.lower()
    raw = raw[raw["label"] != ""].copy()  # the file has one review with no label; it is left out
    unknown = set(raw["label"]) - set(_RUSAD_LABELS)
    if unknown:
        raise ValueError(f"unexpected RUSAD labels: {sorted(unknown)}")
    raw["label"] = raw["label"].map(_RUSAD_LABELS)
    raw["text"] = raw["text"].map(lambda t: " ".join(t.split()))
    return raw[raw["text"] != ""][["text", "label"]].reset_index(drop=True)


def holdout_split(n: int, labels) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers for fitting (80%) and for checking (20%), same every run."""
    return train_test_split(np.arange(n), test_size=0.2, random_state=SEED, stratify=labels)


def fit_classifier(vectors: np.ndarray, labels) -> LogisticRegression:
    """Logistic regression: one weight per vector dimension, nothing else."""
    return LogisticRegression(max_iter=1000, random_state=SEED).fit(vectors, labels)


def flip_counts(df: pd.DataFrame, predicted) -> pd.DataFrame:
    """Per sentence: writer pairs whose predicted labels differ, and all writer pairs.

    Columns: sentence_id, flips, pairs. Flip rate = sum(flips) / sum(pairs).
    """
    table = pd.DataFrame(
        {"sentence_id": df["sentence_id"].to_numpy(), "script": df["script"].to_numpy(), "predicted": predicted}
    )
    rows = []
    for sentence_id, group in table[table["script"] == "roman"].groupby("sentence_id"):
        n = len(group)
        pairs = n * (n - 1) // 2
        # pairs that agree: choose 2 from each group of writers given the same label
        agreeing = sum(c * (c - 1) // 2 for c in Counter(group["predicted"]).values())
        rows.append((sentence_id, pairs - agreeing, pairs))
    return pd.DataFrame(rows, columns=["sentence_id", "flips", "pairs"])


def accuracy_counts(df: pd.DataFrame, predicted, script: str = "roman") -> pd.DataFrame:
    """Per sentence labelled positive or negative: correct predictions and rows.

    Columns: sentence_id, correct, rows.
    """
    table = pd.DataFrame(
        {
            "sentence_id": df["sentence_id"].to_numpy(),
            "correct": np.asarray(predicted) == df["label"].to_numpy(),
        }
    )
    keep = ((df["script"] == script) & df["label"].isin(["positive", "negative"])).to_numpy()
    return table[keep].groupby("sentence_id", as_index=False).agg(correct=("correct", "sum"), rows=("correct", "size"))
