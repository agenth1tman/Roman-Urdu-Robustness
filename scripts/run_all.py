"""Rebuild everything in results/ from data/, then refresh the README.

    python scripts/run_all.py

To try the pipeline on the small test fixture without touching results/ or
the README:

    python scripts/run_all.py --data tests/fixtures/parallel_small.csv --out .cache/fixture_results

How it is organised: each experiment returns counts per sentence. They are all
stacked into one long table (model, condition, metric, sentence_id, num, den),
and every reported number is sum(num) / sum(den) with a bootstrap interval.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from rur import SEED
from rur import consistency, plots, report, stability, tokenise, wording
from rur.data import load_parallel, writers_per_sentence
from rur.embed import MODELS, ModelSpec, embed
from rur.normalise import Normaliser, load_variant_lookup, plain
from rur.stats import N_BOOT, difference_ci, ratio_ci

DEFAULT_DATA = Path("data") / "parallel.csv"
DEFAULT_OUT = Path("results")
LOOKUP_FILE = Path("data") / "external" / "ruwv" / "words.csv"
TARGET_WRITERS = 15

# The numbers compared between models and before/after normalising.
HEADLINE = ["tokens_per_word_roman", "disjoint_spelling_pairs", "similarity_gap", "retrieval_roman_to_en", "flip_rate"]


def counts(model: str, condition: str, metric: str, table: pd.DataFrame, num, den=None) -> pd.DataFrame:
    """Put one experiment's per-sentence counts into the shared long format."""
    return pd.DataFrame(
        {
            "model": model,
            "condition": condition,
            "metric": metric,
            "sentence_id": table["sentence_id"].to_numpy(),
            "num": table[num].to_numpy() if isinstance(num, str) else num,
            "den": table[den].to_numpy() if den else 1,
        }
    )


def run_model(spec: ModelSpec, df: pd.DataFrame, rusad: pd.DataFrame, conditions: dict, same_words=None) -> tuple[list, list]:
    """Run E1 to E4 for one model. Returns per-sentence counts and RUSAD hold-out scores.

    `same_words` marks the answers that kept the sentence's words (see wording.py).
    If given, E2 and E3 are also counted on those answers alone.
    """
    name, parts, holdout = spec.name, [], []
    scripts = set(df["script"])
    has_urdu = df.loc[df["script"] == "ur", "sentence_id"].nunique() == df["sentence_id"].nunique()
    is_roman = (df["script"] == "roman").to_numpy()

    # E1: the tokeniser alone, on the text as typed.
    tokeniser = tokenise.load_tokeniser(spec.hf_id)
    per_word = tokenise.tokens_per_word(df, tokeniser)
    for script in sorted(scripts):
        rows = per_word[per_word["script"] == script]
        parts.append(counts(name, "raw", f"tokens_per_word_{script}", rows, "tokens", "words"))
    pairs = tokenise.spelling_pairs(df, tokeniser)
    parts.append(counts(name, "raw", "disjoint_spelling_pairs", pairs, "disjoint_pairs", "word_pairs"))
    parts.append(counts(name, "raw", "aligned_writer_pairs", pairs, "aligned_pairs", "writer_pairs"))

    train, test = consistency.holdout_split(len(rusad), rusad["label"])
    for condition, rewrite in conditions.items():
        # Only Roman Urdu text is rewritten; English and Urdu script stay as they are.
        texts = [rewrite(t) if roman else t for t, roman in zip(df["text"], is_roman)]
        vectors = embed(texts, spec)

        # E2
        gap = stability.similarity_gap(df, vectors)
        parts.append(counts(name, condition, "similarity_same", gap, "same"))
        parts.append(counts(name, condition, "similarity_different", gap, "different"))
        parts.append(counts(name, condition, "similarity_gap", gap, (gap["same"] - gap["different"]).to_numpy()))
        found = stability.retrieval(df, vectors, "roman", "en")
        parts.append(counts(name, condition, "retrieval_roman_to_en", found, "correct", "queries"))
        if has_urdu:
            found = stability.retrieval(df, vectors, "roman", "ur")
            parts.append(counts(name, condition, "retrieval_roman_to_ur", found, "correct", "queries"))
            if condition == "raw":
                found = stability.retrieval(df, vectors, "ur", "en")
                parts.append(counts(name, condition, "retrieval_ur_to_en", found, "correct", "queries"))

        # E3: fit on RUSAD (rewritten the same way), predict our sentences.
        reviews = embed([rewrite(t) for t in rusad["text"]], spec)
        classifier = consistency.fit_classifier(reviews[train], rusad["label"].to_numpy()[train])
        holdout.append(
            {
                "model": name,
                "condition": condition,
                "accuracy": classifier.score(reviews[test], rusad["label"].to_numpy()[test]),
                "n_train": len(train),
                "n_test": len(test),
            }
        )
        predicted = classifier.predict(vectors)
        flips = consistency.flip_counts(df, predicted)
        parts.append(counts(name, condition, "flip_rate", flips, "flips", "pairs"))
        for script in sorted(scripts) if condition == "raw" else ["roman"]:
            right = consistency.accuracy_counts(df, predicted, script)
            parts.append(counts(name, condition, f"accuracy_{script}", right, "correct", "rows"))

        if condition == "raw" and same_words is not None:
            kept, mask = df[same_words], same_words.to_numpy()
            gap = stability.similarity_gap(kept, vectors[mask])
            parts.append(counts(name, "same_words", "similarity_gap", gap, (gap["same"] - gap["different"]).to_numpy()))
            found = stability.retrieval(kept, vectors[mask], "roman", "en")
            parts.append(counts(name, "same_words", "retrieval_roman_to_en", found, "correct", "queries"))
            flips = consistency.flip_counts(kept, predicted[mask])
            parts.append(counts(name, "same_words", "flip_rate", flips, "flips", "pairs"))

    return parts, holdout


def summarise(per_sentence: pd.DataFrame) -> pd.DataFrame:
    """One row per model, condition and metric: estimate with its interval."""
    rows = []
    for (model, condition, metric), group in per_sentence.groupby(["model", "condition", "metric"], sort=False):
        ci = ratio_ci(group["num"], group["den"])
        rows.append((model, condition, metric, ci.estimate, ci.low, ci.high, len(group)))
    return pd.DataFrame(rows, columns=["model", "condition", "metric", "estimate", "low", "high", "sentences"])


def _paired(per_sentence: pd.DataFrame, metric: str, a: tuple[str, str], b: tuple[str, str]):
    """Interval for (model, condition) A minus B on one metric, matched by sentence."""
    def pick(model, condition):
        rows = per_sentence[
            (per_sentence.model == model) & (per_sentence.condition == condition) & (per_sentence.metric == metric)
        ]
        return rows.set_index("sentence_id")[["num", "den"]]

    both = pick(*a).merge(pick(*b), left_index=True, right_index=True, suffixes=("_a", "_b"))
    return difference_ci(both["num_a"], both["den_a"], both["num_b"], both["den_b"])


def compare_models(per_sentence: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for metric in HEADLINE:
        for a, b in combinations(models, 2):
            ci = _paired(per_sentence, metric, (a, "raw"), (b, "raw"))
            rows.append((metric, a, b, ci.estimate, ci.low, ci.high))
    return pd.DataFrame(rows, columns=["metric", "model_a", "model_b", "estimate", "low", "high"])


def compare_conditions(per_sentence: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for metric in ("similarity_gap", "retrieval_roman_to_en", "flip_rate"):
        for model in models:
            for after, before in (("normalised", "raw"), ("plain", "raw"), ("normalised", "plain")):
                ci = _paired(per_sentence, metric, (model, after), (model, before))
                rows.append((model, metric, f"{after} minus {before}", ci.estimate, ci.low, ci.high))
    return pd.DataFrame(rows, columns=["model", "metric", "comparison", "estimate", "low", "high"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()

    df = load_parallel(args.data)
    writers = writers_per_sentence(df)
    print(f"{args.data}: {df['sentence_id'].nunique()} sentences, {len(df)} rows")
    if writers.min() < TARGET_WRITERS:
        print(f"note: some sentences have fewer than {TARGET_WRITERS} writers (minimum {writers.min()})")

    wording_file = args.data.with_name("wording.csv")
    same_words = wording.same_words_mask(df, wording_file) if wording_file.exists() else None

    rusad = consistency.load_rusad()
    lookup = load_variant_lookup(LOOKUP_FILE) if LOOKUP_FILE.exists() else {}
    roman_texts = df.loc[df["script"] == "roman", "text"]
    normaliser = Normaliser(lookup).fit(list(rusad["text"]) + list(roman_texts))
    conditions = {"raw": lambda text: text, "plain": plain, "normalised": normaliser.transform}

    parts, holdout = [], []
    for model in args.models:
        print(f"running {model} ...")
        model_parts, model_holdout = run_model(MODELS[model], df, rusad, conditions, same_words)
        parts += model_parts
        holdout += model_holdout

    per_sentence = pd.concat(parts, ignore_index=True)
    summary = summarise(per_sentence)
    run_info = pd.Series(
        {
            "data_file": args.data.as_posix(),
            "sentences": df["sentence_id"].nunique(),
            "writers": df.loc[df["script"] == "roman", "writer_id"].nunique(),
            "min_writers_per_sentence": writers.min(),
            "max_writers_per_sentence": writers.max(),
            "models": " ".join(args.models),
            "seed": SEED,
            "bootstrap_resamples": N_BOOT,
            "rusad_reviews": len(rusad),
            "answers": int((df["script"] == "roman").sum()),
            "answers_with_changed_words": "not checked" if same_words is None else int((~same_words).sum()),
            "variant_lookup_used": "yes" if lookup else "no",
            "abbreviations_redirected": len(normaliser.redirect),
        },
        name="value",
    ).rename_axis("key")

    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    per_sentence.to_csv(tables / "per_sentence.csv", index=False)
    summary.to_csv(tables / "summary.csv", index=False)
    compare_models(per_sentence, args.models).to_csv(tables / "model_differences.csv", index=False)
    compare_conditions(per_sentence, args.models).to_csv(tables / "e4_changes.csv", index=False)
    pd.DataFrame(holdout).to_csv(tables / "e3_rusad_holdout.csv", index=False)
    run_info.to_csv(tables / "run_info.csv")

    plots.make_all(summary, int(run_info["sentences"]), int(run_info["writers"]), args.out / "figures")

    (args.out / "results.md").write_text(report.render(tables) + "\n", encoding="utf-8", newline="\n")
    if args.data == DEFAULT_DATA and args.out == DEFAULT_OUT:
        report.update_readme(Path("README.md"), report.highlights(tables))
        print("README.md updated")
    else:
        print(f"README.md not touched (not the real data). Preview: {args.out / 'results.md'}")


if __name__ == "__main__":
    main()
