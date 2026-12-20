import pandas as pd

from rur.tokenise import bare_words, spelling_pairs, tokens_per_word


def letters(text: str) -> list[str]:
    """A stand-in tokeniser: every letter is a token. No model download needed."""
    return [c for c in text if not c.isspace()]


def frame(rows):
    return pd.DataFrame(rows, columns=["sentence_id", "script", "writer_id", "text", "label"])


def test_bare_words_strips_case_and_edge_punctuation():
    assert bare_words("Kya haal hai?") == ["kya", "haal", "hai"]
    assert bare_words("acha ... theek!") == ["acha", "theek"]


def test_tokens_per_word_adds_up_over_writers():
    df = frame(
        [
            (1, "en", 0, "to be", "neutral"),
            (1, "roman", 1, "ab cd", "neutral"),
            (1, "roman", 2, "abc d", "neutral"),
        ]
    )
    out = tokens_per_word(df, letters).set_index("script")
    assert out.loc["en", ["tokens", "words"]].tolist() == [4, 2]
    assert out.loc["roman", ["tokens", "words"]].tolist() == [8, 4]


def test_spelling_pairs_counts_only_words_spelled_differently():
    df = frame(
        [
            (1, "roman", 1, "nahi xyz", "neutral"),
            (1, "roman", 2, "nhi xyz", "neutral"),  # shares n, h, i with writer 1
            (1, "roman", 3, "bbb xyz", "neutral"),  # shares nothing with either
        ]
    )
    row = spelling_pairs(df, letters).iloc[0]
    assert row.writer_pairs == 3
    assert row.aligned_pairs == 3
    assert row.word_pairs == 3  # nahi-nhi, nahi-bbb, nhi-bbb; "xyz" is identical
    assert row.disjoint_pairs == 2


def test_writers_with_different_word_counts_are_skipped():
    df = frame(
        [
            (1, "roman", 1, "kya kar rahe ho", "neutral"),
            (1, "roman", 2, "kya karrahe ho", "neutral"),
        ]
    )
    row = spelling_pairs(df, letters).iloc[0]
    assert row.writer_pairs == 1
    assert row.aligned_pairs == 0
    assert row.word_pairs == 0
