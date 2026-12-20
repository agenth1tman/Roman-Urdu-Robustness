import zipfile

import numpy as np
import pandas as pd

from rur.consistency import accuracy_counts, fit_classifier, flip_counts, holdout_split, load_rusad

DF = pd.DataFrame(
    [
        (1, "en", 0, "positive"),
        (1, "roman", 1, "positive"),
        (1, "roman", 2, "positive"),
        (1, "roman", 3, "positive"),
        (1, "roman", 4, "positive"),
        (2, "en", 0, "neutral"),
        (2, "roman", 1, "neutral"),
        (2, "roman", 2, "neutral"),
    ],
    columns=["sentence_id", "script", "writer_id", "label"],
)


def test_flip_counts_match_counting_by_hand():
    #                en    | sentence 1: 3 positive, 1 negative       | en   | sentence 2 agrees
    predicted = ["positive", "positive", "positive", "positive", "negative", "positive", "negative", "negative"]
    out = flip_counts(DF, predicted).set_index("sentence_id")
    # sentence 1: 4 writers = 6 pairs; the odd one out disagrees with 3 others
    assert out.loc[1].tolist() == [3, 6]
    assert out.loc[2].tolist() == [0, 1]


def test_no_flips_when_every_writer_gets_the_same_label():
    out = flip_counts(DF, ["negative"] * len(DF))
    assert out["flips"].sum() == 0


def test_accuracy_ignores_neutral_sentences():
    predicted = ["positive", "positive", "positive", "negative", "negative", "positive", "positive", "positive"]
    out = accuracy_counts(DF, predicted)
    assert out["sentence_id"].tolist() == [1]
    assert out.loc[0, ["correct", "rows"]].tolist() == [2, 4]


def test_classifier_learns_an_easy_split():
    rng = np.random.default_rng(0)
    vectors = np.vstack([rng.normal(1, 0.1, (20, 3)), rng.normal(-1, 0.1, (20, 3))])
    labels = ["positive"] * 20 + ["negative"] * 20
    model = fit_classifier(vectors, labels)
    assert model.predict([[1, 1, 1], [-1, -1, -1]]).tolist() == ["positive", "negative"]


def test_holdout_split_is_the_same_every_time():
    labels = ["positive", "negative"] * 50
    first, second = holdout_split(100, labels), holdout_split(100, labels)
    assert first[0].tolist() == second[0].tolist()
    assert len(first[1]) == 20
    assert set(first[0]).isdisjoint(first[1])


def test_load_rusad_reads_the_zip_without_downloading(tmp_path):
    content = "\ufeffneg\t bohat bura   tha\r\npos\tacha hai\r\n"
    with zipfile.ZipFile(tmp_path / "rusad.zip", "w") as z:
        z.writestr("Dataset 11000 Reviews.tsv", content.encode("utf-8"))
    out = load_rusad(tmp_path)
    assert out["label"].tolist() == ["negative", "positive"]
    assert out["text"].tolist() == ["bohat bura tha", "acha hai"]
