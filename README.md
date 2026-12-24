# Roman Urdu spelling robustness

Roman Urdu has no standard spelling. "nahi", "nahin", "nhi" and "nai" are one word to a reader and four different inputs to a language model. This project measures how much a pretrained multilingual sentence-embedding model's reading of a Roman Urdu sentence changes when only the spelling changes.

The same sentences were typed by many people. Their spellings are run through three freely available models, and four things are measured:

| # | Experiment | Question |
| --- | --- | --- |
| E1 | Tokenisation | Does the tokeniser break Roman Urdu into more pieces than English or Urdu script? |
| E2 | Embedding stability | Do different spellings of one sentence land close together? |
| E3 | Task consistency | Does the predicted sentiment change when only the spelling changes? |
| E4 | Fix | Does normalising spelling first close the gap? |

Inference only: no model is trained or fine-tuned, and everything runs on a CPU.

<!-- results:start -->

## Results

No results yet. This section is written by `scripts/run_all.py` once `data/parallel.csv` exists.

<!-- results:end -->

## Reproduce

Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts/run_all.py
```

`run_all.py` rebuilds every table in `results/tables/`, every chart in `results/figures/` and the Results section above. On the first run it downloads the three models from Hugging Face and the RUSAD dataset from UCI, so it needs an internet connection; later runs read embeddings from `.cache/`.

Every number in the Results section is read from `results/tables/`. Each is a ratio of counts added up over sentences, with a 95% bootstrap interval from resampling sentences (fixed seed).

## Data

`data/parallel.csv` holds each sentence in English, in Urdu script and in every writer's Roman Urdu spelling. See [data/DATASHEET.md](data/DATASHEET.md) for how it was collected.

`data/sentences.csv` holds the sentences themselves. `scripts/make_form.py` turns it into a Google Form, and `scripts/import_responses.py` turns the form's export into `data/parallel.csv`, dropping timestamps, anything personal, and anyone who did not agree to publication.

## Models and datasets used

| Name | Used for | Licence |
| --- | --- | --- |
| [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | embedding model | Apache 2.0 |
| [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | embedding model | Apache 2.0 |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | embedding model | MIT |
| [RUSAD](https://doi.org/10.24432/C59046): Mehmood, Essam & Malik (2018), UCI Machine Learning Repository | fitting the sentiment classifier in E3 | CC BY 4.0 |

RUSAD is downloaded when the code runs and is not stored in this repository. One of its 11,000 reviews has no label and is left out.

## Limits

- The sample is small, so the intervals are wide. Where two intervals overlap, the two models are not distinguishable on this data.
- RUSAD has only positive and negative labels, so the E3 classifier cannot answer "neutral". Flip rate uses all sentences; accuracy uses only the positive and negative ones.
- E1 compares two spellings of "the same word" only when two writers typed the same number of words for a sentence, matching words by position.
- Writers were asked to keep the words of each sentence but were allowed to mix in English, so some differences come from word choice as well as spelling. `data/wording.csv` marks those answers, and the main numbers are reported with and without them.
- The form's own instructions contained a few Roman Urdu words, including "nahi", which some writers may have copied.
- The E4 normaliser is a short list of sound rules written from general knowledge of Roman Urdu typing, not tuned on these sentences. It is a simple baseline next to methods such as the phonetic clustering of [Khan et al. (2020)](https://arxiv.org/abs/2004.00088), and it merges some words wrongly.
- Spelling variation in Roman Urdu is an established research topic. This is a small measurement on school-collected data.
