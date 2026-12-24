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

**Main result.** Over 36 sentences typed by 16 writers, 3 models matched a Roman Urdu spelling to the correct English sentence between 34.7% and 67.5% of the time (from Urdu script: 100.0%), and gave two writers' spellings of the same sentence different sentiment labels in between 23.0% and 29.4% of writer pairs.

Data file: `data/parallel.csv`. Each sentence has 16 writers. Every number below is an estimate followed by its 95% bootstrap interval (10000 resamples of sentences, seed 0).

### E1 Tokenisation

![Tokens per word by script](results/figures/e1_tokens_per_word.png)

|  | minilm | labse | e5-small |
| --- | --- | --- | --- |
| Tokens per word, English | 1.24 (1.19 to 1.29) | 1.20 (1.16 to 1.25) | 1.24 (1.19 to 1.29) |
| Tokens per word, Urdu script | 1.21 (1.16 to 1.26) | 1.21 (1.19 to 1.24) | 1.21 (1.16 to 1.26) |
| Tokens per word, Roman Urdu | 1.49 (1.45 to 1.54) | 1.53 (1.48 to 1.58) | 1.49 (1.45 to 1.54) |
| Different spellings of a word that share no token | 83.2% (80.3% to 86.1%) | 77.5% (74.2% to 80.7%) | 83.2% (80.3% to 86.1%) |
| Writer pairs with equal word counts (the ones compared) | 52.5% (46.6% to 58.9%) | 52.5% (46.6% to 58.9%) | 52.5% (46.6% to 58.9%) |

### E2 Embedding stability

![Retrieval accuracy](results/figures/e2_retrieval.png)

|  | minilm | labse | e5-small |
| --- | --- | --- | --- |
| Cosine similarity, same sentence, different writers | 0.79 (0.76 to 0.81) | 0.75 (0.72 to 0.77) | 0.94 (0.94 to 0.95) |
| Cosine similarity, different sentences | 0.51 (0.48 to 0.54) | 0.28 (0.27 to 0.30) | 0.87 (0.86 to 0.87) |
| Gap (same minus different) | 0.27 (0.24 to 0.30) | 0.47 (0.44 to 0.49) | 0.08 (0.07 to 0.08) |
| Retrieval accuracy, Roman Urdu to English | 34.7% (22.4% to 47.4%) | 67.5% (55.0% to 79.9%) | 48.6% (36.6% to 60.8%) |
| Retrieval accuracy, Roman Urdu to Urdu script | 39.6% (27.1% to 52.6%) | 71.0% (59.4% to 81.9%) | 58.5% (46.2% to 70.7%) |
| Retrieval accuracy, Urdu script to English | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) |

Guessing at random would give 2.8% retrieval accuracy.

### E3 Task consistency

![Flip rate](results/figures/e3_flip_rate.png)

|  | minilm | labse | e5-small |
| --- | --- | --- | --- |
| Flip rate | 28.4% (21.6% to 35.3%) | 23.0% (16.0% to 29.8%) | 29.4% (22.4% to 36.4%) |
| Accuracy, Roman Urdu (positive and negative sentences only) | 68.1% (55.3% to 79.7%) | 65.6% (50.6% to 80.3%) | 61.9% (49.4% to 74.4%) |
| Accuracy, Urdu script | 85.0% (70.0% to 100.0%) | 90.0% (75.0% to 100.0%) | 90.0% (75.0% to 100.0%) |
| Accuracy, English | 90.0% (75.0% to 100.0%) | 90.0% (75.0% to 100.0%) | 100.0% (100.0% to 100.0%) |

The classifier is logistic regression on frozen embeddings, fitted on 8799 RUSAD reviews. Accuracy on 2200 held-out RUSAD reviews: minilm 71.2%, labse 74.3%, e5-small 76.3%.

### Did people change words, or only spelling?

Writers could mix in English, so some changed a word and not only its spelling. 165 of 576 answers were marked this way. The table repeats the main numbers without them.

|  | minilm | labse | e5-small |
| --- | --- | --- | --- |
| Similarity gap, all answers | 0.27 (0.24 to 0.30) | 0.47 (0.44 to 0.49) | 0.08 (0.07 to 0.08) |
| Similarity gap, same words only | 0.28 (0.25 to 0.32) | 0.51 (0.48 to 0.53) | 0.08 (0.08 to 0.09) |
| Retrieval accuracy (Roman Urdu to English), all answers | 34.7% (22.4% to 47.4%) | 67.5% (55.0% to 79.9%) | 48.6% (36.6% to 60.8%) |
| Retrieval accuracy (Roman Urdu to English), same words only | 28.2% (15.6% to 41.6%) | 64.2% (50.2% to 78.2%) | 43.3% (30.1% to 57.1%) |
| Flip rate, all answers | 28.4% (21.6% to 35.3%) | 23.0% (16.0% to 29.8%) | 29.4% (22.4% to 36.4%) |
| Flip rate, same words only | 26.4% (19.1% to 34.0%) | 21.8% (14.2% to 29.6%) | 28.0% (20.6% to 35.3%) |

### Are the models distinguishable?

Each row is model A minus model B on the same resampled sentences. Two models are called distinguishable only if that interval excludes 0 and their separate intervals in the tables above do not overlap.

| Metric | Comparison | Difference | Excludes 0 | Separate intervals overlap | Distinguishable |
| --- | --- | --- | --- | --- | --- |
| Tokens per word (Roman Urdu) | minilm minus labse | -0.03 (-0.07 to -0.00) | yes | yes | no |
| Tokens per word (Roman Urdu) | minilm minus e5-small | +0.00 (+0.00 to +0.00) | no | yes | no |
| Tokens per word (Roman Urdu) | labse minus e5-small | +0.03 (+0.00 to +0.07) | yes | yes | no |
| Spelling pairs with no shared token | minilm minus labse | +5.7% (+2.3% to +9.2%) | yes | yes | no |
| Spelling pairs with no shared token | minilm minus e5-small | +0.0% (+0.0% to +0.0%) | no | yes | no |
| Spelling pairs with no shared token | labse minus e5-small | -5.7% (-9.2% to -2.3%) | yes | yes | no |
| Similarity gap | minilm minus labse | -0.20 (-0.22 to -0.18) | yes | no | yes |
| Similarity gap | minilm minus e5-small | +0.19 (+0.17 to +0.22) | yes | no | yes |
| Similarity gap | labse minus e5-small | +0.39 (+0.37 to +0.41) | yes | no | yes |
| Retrieval accuracy (Roman Urdu to English) | minilm minus labse | -32.8% (-45.0% to -21.2%) | yes | no | yes |
| Retrieval accuracy (Roman Urdu to English) | minilm minus e5-small | -13.9% (-22.6% to -6.1%) | yes | yes | no |
| Retrieval accuracy (Roman Urdu to English) | labse minus e5-small | +18.9% (+10.6% to +28.1%) | yes | yes | no |
| Flip rate | minilm minus labse | +5.5% (-4.9% to +15.9%) | no | yes | no |
| Flip rate | minilm minus e5-small | -1.0% (-9.2% to +7.2%) | no | yes | no |
| Flip rate | labse minus e5-small | -6.4% (-15.3% to +2.1%) | no | yes | no |

### E4 Does normalising spelling help?

![Effect of normalisation](results/figures/e4_normalisation.png)

The normaliser merged spellings using sound rules only (the RUWV-NSR variant list was not used). "Lower case, no punctuation" is the control: it shows how much of any change comes from that alone.

**Retrieval accuracy (Roman Urdu to English)**

| Model | as typed | lower case, no punctuation | normalised spelling | Change (normalised minus as typed) |
| --- | --- | --- | --- | --- |
| minilm | 34.7% (22.4% to 47.4%) | 33.3% (21.5% to 45.7%) | 30.9% (18.9% to 43.4%) | -3.8% (-8.2% to +0.0%) |
| labse | 67.5% (55.0% to 79.9%) | 65.3% (52.8% to 77.4%) | 63.9% (50.9% to 76.9%) | -3.6% (-7.6% to -0.2%) |
| e5-small | 48.6% (36.6% to 60.8%) | 44.4% (31.6% to 57.3%) | 47.6% (34.5% to 60.6%) | -1.0% (-5.2% to +3.3%) |

**Flip rate**

| Model | as typed | lower case, no punctuation | normalised spelling | Change (normalised minus as typed) |
| --- | --- | --- | --- | --- |
| minilm | 28.4% (21.6% to 35.3%) | 27.6% (21.5% to 33.8%) | 20.2% (14.1% to 26.6%) | -8.2% (-14.1% to -2.3%) |
| labse | 23.0% (16.0% to 29.8%) | 25.3% (18.7% to 31.8%) | 19.7% (13.9% to 25.7%) | -3.2% (-10.6% to +4.2%) |
| e5-small | 29.4% (22.4% to 36.4%) | 24.0% (17.8% to 30.4%) | 22.2% (15.7% to 28.9%) | -7.2% (-13.2% to -1.4%) |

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

- The sample is small, so the intervals are wide. Where two intervals overlap, the two models are not called distinguishable.
- The intervals come from resampling sentences, not writers, so they do not show how much a different group of writers would change the numbers. An interval of 100% to 100% only means there was no failure in this sample.
- Retrieval from Roman Urdu is compared with retrieval from Urdu script. That gap measures Roman Urdu as a whole, not only the variation between writers.
- RUSAD has only positive and negative labels, so the E3 classifier cannot answer "neutral". Flip rate uses all sentences; accuracy uses only the positive and negative ones.
- E1 compares two spellings of "the same word" only when two writers typed the same number of words for a sentence, matching words by position.
- Writers were asked to keep the words of each sentence but were allowed to mix in English, so some differences come from word choice as well as spelling. `data/wording.csv` marks those answers, and the main numbers are reported with and without them.
- The form's own instructions contained a few Roman Urdu words, including "nahi", which some writers may have copied.
- The E4 normaliser is a short list of sound rules written from general knowledge of Roman Urdu typing, not tuned on these sentences. It is a simple baseline next to methods such as the phonetic clustering of [Khan et al. (2020)](https://arxiv.org/abs/2004.00088), and it merges some words wrongly.
- Spelling variation in Roman Urdu is an established research topic. This is a small measurement on school-collected data.
