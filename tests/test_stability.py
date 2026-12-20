import numpy as np
import pandas as pd
import pytest

from rur.stability import retrieval, similarity_gap


def frame(rows):
    return pd.DataFrame(rows, columns=["sentence_id", "script", "writer_id"])


def unit(*rows):
    v = np.array(rows, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


DF = frame(
    [
        (1, "en", 0),
        (1, "roman", 1),
        (1, "roman", 2),
        (2, "en", 0),
        (2, "roman", 1),
        (2, "roman", 2),
    ]
)


def test_gap_is_one_when_spelling_does_not_matter():
    # sentence 1 always points along x, sentence 2 along y
    vectors = unit([1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1])
    out = similarity_gap(DF, vectors)
    assert out["same"].tolist() == pytest.approx([1, 1])
    assert out["different"].tolist() == pytest.approx([0, 0])


def test_gap_is_zero_when_every_vector_is_the_same():
    vectors = unit(*[[1, 1]] * 6)
    out = similarity_gap(DF, vectors)
    assert (out["same"] - out["different"]).tolist() == pytest.approx([0, 0])


def test_same_uses_writer_pairs_not_self_similarity():
    # the two spellings of sentence 1 are at right angles: same must be 0, not 1
    vectors = unit([1, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [-1, 0])
    out = similarity_gap(DF, vectors).set_index("sentence_id")
    assert out.loc[1, "same"] == pytest.approx(0)
    assert out.loc[2, "same"] == pytest.approx(1)


def test_retrieval_counts_correct_picks_per_sentence():
    vectors = unit(
        [1, 0],  # en 1
        [1, 0.1],  # roman 1, writer 1 -> nearest is en 1 (correct)
        [0.1, 1],  # roman 1, writer 2 -> nearest is en 2 (wrong)
        [0, 1],  # en 2
        [0, 1],  # roman 2 -> correct
        [0.2, 1],  # roman 2 -> correct
    )
    out = retrieval(DF, vectors).set_index("sentence_id")
    assert out.loc[1].tolist() == [1, 2]
    assert out.loc[2].tolist() == [2, 2]
