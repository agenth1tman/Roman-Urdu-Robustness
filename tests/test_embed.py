import numpy as np
import pytest

from rur.embed import ModelSpec, embed, text_key


class FakeModel:
    """Stands in for a real model: vector = (length of text, 1). Counts what it is asked."""

    def __init__(self):
        self.seen: list[str] = []

    def __call__(self, texts):
        self.seen.extend(texts)
        return np.array([[len(t), 1.0] for t in texts])


SPEC = ModelSpec("fake", "nobody/fake")


def test_vectors_come_back_in_order_and_unit_length(tmp_path):
    out = embed(["a", "abc", "a"], SPEC, cache_dir=tmp_path, encoder=FakeModel())
    assert out.shape == (3, 2)
    assert np.linalg.norm(out, axis=1) == pytest.approx([1, 1, 1])
    assert np.allclose(out[0], out[2])
    assert not np.allclose(out[0], out[1])


def test_repeated_text_is_sent_to_the_model_once(tmp_path):
    model = FakeModel()
    embed(["a", "a", "b"], SPEC, cache_dir=tmp_path, encoder=model)
    assert model.seen == ["a", "b"]


def test_second_call_uses_the_cache_not_the_model(tmp_path):
    first = embed(["nahi", "nhi"], SPEC, cache_dir=tmp_path, encoder=FakeModel())
    model = FakeModel()
    second = embed(["nhi", "nahi", "nai"], SPEC, cache_dir=tmp_path, encoder=model)
    assert model.seen == ["nai"]
    assert np.allclose(second[0], first[1])
    assert np.allclose(second[1], first[0])


def test_prefix_is_given_to_the_model_and_changes_the_key(tmp_path):
    spec = ModelSpec("fake-prefixed", "nobody/fake", prefix="query: ")
    model = FakeModel()
    embed(["nahi"], spec, cache_dir=tmp_path, encoder=model)
    assert model.seen == ["query: nahi"]
    assert text_key(spec, "nahi") != text_key(SPEC, "nahi")
