"""Write results/results.md and the results section of README.md from results/tables/.

`render` makes the full report (every table). `highlights` makes the short
version shown in the README.

Nothing here contains a result. Every number is read from a table and
formatted, so the README can never disagree with the data.

Only the part of README.md between the two marker lines is replaced; the
rest of the file is written by hand and left alone.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

START, END = "<!-- results:start -->", "<!-- results:end -->"

MODEL_ORDER = ["minilm", "labse", "e5-small"]
MODEL_NAMES = {"minilm": "MiniLM", "labse": "LaBSE", "e5-small": "e5-small"}
SCRIPT_NAMES = {"en": "English", "ur": "Urdu script", "roman": "Roman Urdu"}
CONDITION_NAMES = {"raw": "as typed", "plain": "lower case, no punctuation", "normalised": "normalised spelling"}
METRIC_NAMES = {
    "tokens_per_word_roman": "Tokens per word (Roman Urdu)",
    "disjoint_spelling_pairs": "Spelling pairs with no shared token",
    "similarity_gap": "Similarity gap",
    "retrieval_roman_to_en": "Retrieval accuracy (Roman Urdu to English)",
    "flip_rate": "Flip rate",
}
PERCENT_METRICS = {"disjoint_spelling_pairs", "retrieval_roman_to_en", "retrieval_roman_to_ur",
                   "retrieval_ur_to_en", "flip_rate", "accuracy_roman", "accuracy_en", "accuracy_ur",
                   "aligned_writer_pairs"}


def _number(value: float, metric: str, signed: bool = False) -> str:
    sign = "+" if signed else ""
    if metric in PERCENT_METRICS:
        return f"{value * 100:{sign}.1f}%"
    return f"{value:{sign}.2f}"


def _cell(row, metric: str, signed: bool = False) -> str:
    """'estimate (low to high)', e.g. '71.2% (60.0% to 81.5%)'."""
    return f"{_number(row.estimate, metric, signed)} ({_number(row.low, metric, signed)} to {_number(row.high, metric, signed)})"


def intervals_overlap(a, b) -> bool:
    return a.low <= b.high and b.low <= a.high


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _models(summary: pd.DataFrame) -> list[str]:
    present = set(summary["model"])
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


def _get(summary: pd.DataFrame, model: str, metric: str, condition: str = "raw"):
    rows = summary[(summary.model == model) & (summary.metric == metric) & (summary.condition == condition)]
    return None if rows.empty else rows.iloc[0]


def _metric_table(summary, models, metrics: dict[str, str], condition: str = "raw") -> str:
    rows = []
    for metric, name in metrics.items():
        cells = [_get(summary, m, metric, condition) for m in models]
        if all(c is not None for c in cells):
            rows.append([name] + [_cell(c, metric) for c in cells])
    return _table(["", *models], rows)


def _spread(summary, models, metric: str) -> str:
    """'34.7% to 67.5%', or one number when every model scores the same."""
    values = [_get(summary, m, metric).estimate for m in models]
    low, high = _number(min(values), metric), _number(max(values), metric)
    return low if low == high else f"{low} to {high}"


def highlights(tables: Path, figures: str = "results/figures") -> str:
    """The short results block for the README, between its markers."""
    tables = Path(tables)
    summary = pd.read_csv(tables / "summary.csv")
    info = pd.read_csv(tables / "run_info.csv", dtype=str).set_index("key")["value"]
    models = _models(summary)

    def cell(model: str, metric: str, condition: str) -> str:
        r = _get(summary, model, metric, condition)
        return f"**{_number(r.estimate, metric)}**<br><sub>{_number(r.low, metric)} to {_number(r.high, metric)}</sub>"

    wanted = [
        ("Finds the right English sentence, from **Urdu script**", "retrieval_ur_to_en", "raw"),
        ("Finds the right English sentence, from **Roman Urdu**", "retrieval_roman_to_en", "raw"),
        ("Two writers of one sentence get different sentiment", "flip_rate", "raw"),
        ("The same, after normalising the spelling", "flip_rate", "normalised"),
        ("Tokens per word, Urdu script", "tokens_per_word_ur", "raw"),
        ("Tokens per word, Roman Urdu", "tokens_per_word_roman", "raw"),
    ]
    rows = [[name] + [cell(m, metric, condition) for m in models]
            for name, metric, condition in wanted if _get(summary, models[0], metric, condition) is not None]

    out = [START, "", "## Results", ""]
    if _get(summary, models[0], "retrieval_ur_to_en") is not None:
        out += [f"> Given a sentence in **Urdu script**, the models picked its English match "
                f"**{_spread(summary, models, 'retrieval_ur_to_en')}** of the time. Given the same sentence as people "
                f"typed it in **Roman Urdu**, they managed **{_spread(summary, models, 'retrieval_roman_to_en')}**, "
                "depending on the model.", ""]
    out += [f'<p align="center"><img src="{figures}/e2_retrieval.png" width="720" '
            'alt="How often each model finds the right English sentence"></p>', "",
            _table(["", *(MODEL_NAMES.get(m, m) for m in models)], rows), "",
            f"{info['sentences']} sentences, {info['writers']} writers, {info['answers']} typed answers. The smaller numbers are 95% "
            f"bootstrap intervals. Guessing would find the right sentence {100 / int(info['sentences']):.1f}% of the time.", "",
            "**[All tables, charts and model comparisons](results/results.md)**", "", END]
    return "\n".join(out)


def render(tables: Path, figures: str = "figures") -> str:
    """The full report, saved as results/results.md."""
    tables = Path(tables)
    summary = pd.read_csv(tables / "summary.csv")
    info = pd.read_csv(tables / "run_info.csv", dtype=str).set_index("key")["value"]
    differences = pd.read_csv(tables / "model_differences.csv")
    changes = pd.read_csv(tables / "e4_changes.csv")
    holdout = pd.read_csv(tables / "e3_rusad_holdout.csv")
    models = _models(summary)

    def spread(metric: str) -> str:
        return _spread(summary, models, metric)

    has_urdu = _get(summary, models[0], "retrieval_ur_to_en") is not None
    urdu = f" (from Urdu script: {spread('retrieval_ur_to_en')})" if has_urdu else ""
    fewest, most = info["min_writers_per_sentence"], info["max_writers_per_sentence"]
    writers = fewest if fewest == most else f"{fewest} to {most}"

    out = ["# Full results", "", "Generated by `scripts/run_all.py`. Do not edit by hand.", ""]
    out.append(
        f"**Main result.** Over {info['sentences']} sentences typed by {info['writers']} writers, "
        f"{'the model' if len(models) == 1 else f'{len(models)} models'} matched a Roman Urdu spelling to the correct English sentence "
        f"{spread('retrieval_roman_to_en')} of the time{urdu}, and gave two writers' spellings of the same "
        f"sentence different sentiment labels in {spread('flip_rate')} of writer pairs."
    )
    out += ["", f"Data file: `{info['data_file']}`. Each sentence has {writers} writers. "
            f"Every number below is an estimate followed by its 95% "
            f"bootstrap interval ({info['bootstrap_resamples']} resamples of sentences, seed {info['seed']}).", ""]

    out += ["## E1 Tokenisation", "", f"![Tokens per word by script]({figures}/e1_tokens_per_word.png)", ""]
    e1 = {f"tokens_per_word_{s}": f"Tokens per word, {name}" for s, name in SCRIPT_NAMES.items()}
    e1["disjoint_spelling_pairs"] = "Different spellings of a word that share no token"
    e1["aligned_writer_pairs"] = "Writer pairs with equal word counts (the ones compared)"
    out += [_metric_table(summary, models, e1), ""]

    out += ["## E2 Embedding stability", "", f"![Retrieval accuracy]({figures}/e2_retrieval.png)", ""]
    e2 = {
        "similarity_same": "Cosine similarity, same sentence, different writers",
        "similarity_different": "Cosine similarity, different sentences",
        "similarity_gap": "Gap (same minus different)",
        "retrieval_roman_to_en": "Retrieval accuracy, Roman Urdu to English",
        "retrieval_roman_to_ur": "Retrieval accuracy, Roman Urdu to Urdu script",
        "retrieval_ur_to_en": "Retrieval accuracy, Urdu script to English",
    }
    out += [_metric_table(summary, models, e2), "",
            f"Guessing at random would give {100 / int(info['sentences']):.1f}% retrieval accuracy.", ""]

    out += ["## E3 Task consistency", "", f"![Flip rate]({figures}/e3_flip_rate.png)", ""]
    e3 = {
        "flip_rate": "Flip rate",
        "accuracy_roman": "Accuracy, Roman Urdu (positive and negative sentences only)",
        "accuracy_ur": "Accuracy, Urdu script",
        "accuracy_en": "Accuracy, English",
    }
    out += [_metric_table(summary, models, e3), ""]
    raw_holdout = holdout[holdout.condition == "raw"].set_index("model")
    held = ", ".join(f"{m} {raw_holdout.loc[m, 'accuracy'] * 100:.1f}%" for m in models)
    out += [f"The classifier is logistic regression on frozen embeddings, fitted on {raw_holdout['n_train'].iloc[0]} "
            f"RUSAD reviews. Accuracy on {raw_holdout['n_test'].iloc[0]} held-out RUSAD reviews: {held}.", ""]

    if info["answers_with_changed_words"] != "not checked":
        out += ["## Did people change words, or only spelling?", "",
                f"Writers could mix in English, so some changed a word and not only its spelling. "
                f"{info['answers_with_changed_words']} of {info['answers']} answers were marked this way. "
                "The table repeats the main numbers without them.", ""]
        rows = []
        for metric in ("similarity_gap", "retrieval_roman_to_en", "flip_rate"):
            for condition, label in (("raw", "all answers"), ("same_words", "same words only")):
                rows.append([f"{METRIC_NAMES[metric]}, {label}"]
                            + [_cell(_get(summary, m, metric, condition), metric) for m in models])
        out += [_table(["", *models], rows), ""]

    if len(models) > 1:
        out += ["## Are the models distinguishable?", "",
                "Each row is model A minus model B on the same resampled sentences. "
                "Two models are called distinguishable only if that interval excludes 0 and their separate intervals "
                "in the tables above do not overlap.", ""]
        rows = []
        for d in differences.itertuples():
            overlap = intervals_overlap(_get(summary, d.model_a, d.metric), _get(summary, d.model_b, d.metric))
            excludes_zero = d.low > 0 or d.high < 0
            verdict = "yes" if excludes_zero and not overlap else "no"
            rows.append([METRIC_NAMES.get(d.metric, d.metric), f"{d.model_a} minus {d.model_b}", _cell(d, d.metric, signed=True),
                         "yes" if excludes_zero else "no", "yes" if overlap else "no", verdict])
        out += [_table(["Metric", "Comparison", "Difference", "Excludes 0", "Separate intervals overlap", "Distinguishable"], rows), ""]

    out += ["## E4 Does normalising spelling help?", "", f"![Effect of normalisation]({figures}/e4_normalisation.png)", ""]
    out += [f"The normaliser merged spellings using sound rules"
            f"{' and the RUWV-NSR variant list' if info['variant_lookup_used'] == 'yes' else ' only (the RUWV-NSR variant list was not used)'}. "
            "\"Lower case, no punctuation\" is the control: it shows how much of any change comes from that alone.", ""]
    for metric in ("retrieval_roman_to_en", "flip_rate"):
        rows = []
        for model in models:
            cells = [_get(summary, model, metric, c) for c in CONDITION_NAMES]
            change = changes[(changes.model == model) & (changes.metric == metric) & (changes.comparison == "normalised minus raw")]
            rows.append([model] + [_cell(c, metric) for c in cells] + [_cell(change.iloc[0], metric, signed=True)])
        out += [f"**{METRIC_NAMES[metric]}**", "",
                _table(["Model", *CONDITION_NAMES.values(), "Change (normalised minus as typed)"], rows), ""]

    return "\n".join(out).rstrip("\n")


def update_readme(readme: Path, block: str) -> None:
    """Replace the text between the markers, or add the block at the end."""
    readme = Path(readme)
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    if START in text and END in text:
        before, rest = text.split(START, 1)
        after = rest.split(END, 1)[1]
        text = before + block + after
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    readme.write_text(text, encoding="utf-8", newline="\n")
