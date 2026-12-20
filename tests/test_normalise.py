import pytest

from rur.normalise import Normaliser, load_variant_lookup, plain, sound_key


@pytest.mark.parametrize(
    "spellings",
    [
        ["nahi", "nahin"],
        ["hai", "hy", "hay"],
        ["kya", "kia", "kiya"],
        ["mujhe", "mujhy", "mujhay"],
        ["acha", "achha", "achaa"],
        ["khubsurat", "khoobsurat", "khubsoorat"],
        ["wo", "woh"],
        ["kyun", "kyu"],
        ["dair", "der"],
    ],
)
def test_spellings_that_sound_alike_share_a_key(spellings):
    assert len({sound_key(s) for s in spellings}) == 1


@pytest.mark.parametrize("a, b", [("ka", "ki"), ("khana", "kehna"), ("din", "dil"), ("tha", "thi")])
def test_different_words_keep_different_keys(a, b):
    assert sound_key(a) != sound_key(b)


def test_plain_only_lowercases_and_strips_punctuation():
    assert plain("Kya Haal hai?") == "kya haal hai"


def test_words_are_rewritten_as_the_most_common_spelling():
    n = Normaliser().fit(["nahi nahi nahin", "kya kia kia"])
    assert n.transform("Nahin, kya?") == "nahi kia"


def test_abbreviations_join_the_fuller_word():
    n = Normaliser().fit(["nahi nahi nhi", "bohat bohat bht", "kar kar kr", "tum tm"])
    assert n.transform("nhi bht kr tm") == "nahi bohat kar tum"


def test_abbreviation_does_not_join_a_word_with_other_letters():
    # "nhi" has an i; "nahe" does not contain n-h-i in order
    n = Normaliser().fit(["nahe nahe nhi"])
    assert n.word("nhi") == "nhi"


def test_a_common_word_is_not_rewritten_as_a_rare_one():
    n = Normaliser().fit(["drama drama drama darama"])
    assert n.transform("drama darama") == "drama drama"


def test_abbreviation_needs_the_same_first_letter():
    n = Normaliser().fit(["option option pti"])
    assert n.word("pti") == "pti"


def test_short_words_are_never_merged_by_consonants_alone():
    n = Normaliser().fit(["ka ka ka ki ko kya"])
    assert n.transform("ka ki ko") == "ka ki ko"


def test_unknown_words_and_numbers_pass_through():
    n = Normaliser().fit(["nahi"])
    assert n.transform("xyzzy 10 nahi") == "xyzzy 10 nahi"


def test_known_limits_are_not_fixed():
    # Documented weaknesses of these rules, kept as a test so they stay visible:
    # a/o/u swaps and dropped vowels inside a word are not matched.
    assert sound_key("bohat") != sound_key("bohot")
    assert sound_key("zindagi") != sound_key("zindgi")


def test_variant_lookup_is_applied_before_the_rules(tmp_path):
    path = tmp_path / "words.csv"
    path.write_text("Var-1,Var-2,Var-3,Var-4,Var-5,common\nzindgi,zindagi,,,,zindagi\n", encoding="utf-8")
    lookup = load_variant_lookup(path)
    assert lookup == {"zindgi": "zindagi"}
    n = Normaliser(lookup).fit(["zindagi zindgi"])
    assert n.transform("zindgi") == "zindagi"
