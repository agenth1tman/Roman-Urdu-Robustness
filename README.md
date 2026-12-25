<div align="center">

# Roman Urdu Robustness

**Can a language model still read a sentence when everyone spells it differently?**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-257de0?style=flat-square)
![Runs on a CPU](https://img.shields.io/badge/runs%20on-CPU-00b894?style=flat-square)
![Models compared: 3](https://img.shields.io/badge/models%20compared-3-f47230?style=flat-square)

[Results](#results) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself) · [Data](#data) · [Limits](#limits)

</div>

---

Many people type Urdu in English letters, and there is no standard way to spell it. Here is one sentence from this dataset, as three people typed it:

| Urdu script | اس نے مجھ سے جھوٹ کیوں بولا، بہت دکھ ہوا۔ |
| --- | --- |
| **English** | Why did he lie to me, it really hurt. |
| **Writer 5** | us ne mujh sai jhoot kiun bola, bohat dukh hua. |
| **Writer 9** | Usny mujhsy jhoot kyu bola, boht dukh huwa |
| **Writer 12** | es nai mujh sai jhoot kuin bola, bohat dukh huwa. |

A reader sees the same sentence three times. A model sees three different inputs. This project measures how much that matters, using three free multilingual models and spellings typed by real people.

<!-- results:start -->

## Results

> Given a sentence in **Urdu script**, the models picked its English match **100.0%** of the time. Given the same sentence as people typed it in **Roman Urdu**, they managed **34.7% to 67.5%**, depending on the model.

<p align="center"><img src="results/figures/e2_retrieval.png" width="720" alt="How often each model finds the right English sentence"></p>

|  | MiniLM | LaBSE | e5-small |
| --- | --- | --- | --- |
| Finds the right English sentence, from **Urdu script** | **100.0%**<br><sub>100.0% to 100.0%</sub> | **100.0%**<br><sub>100.0% to 100.0%</sub> | **100.0%**<br><sub>100.0% to 100.0%</sub> |
| Finds the right English sentence, from **Roman Urdu** | **34.7%**<br><sub>22.4% to 47.4%</sub> | **67.5%**<br><sub>55.0% to 79.9%</sub> | **48.6%**<br><sub>36.6% to 60.8%</sub> |
| Two writers of one sentence get different sentiment | **28.4%**<br><sub>21.6% to 35.3%</sub> | **23.0%**<br><sub>16.0% to 29.8%</sub> | **29.4%**<br><sub>22.4% to 36.4%</sub> |
| The same, after normalising the spelling | **20.2%**<br><sub>14.1% to 26.6%</sub> | **19.7%**<br><sub>13.9% to 25.7%</sub> | **22.2%**<br><sub>15.7% to 28.9%</sub> |
| Tokens per word, Urdu script | **1.21**<br><sub>1.16 to 1.26</sub> | **1.21**<br><sub>1.19 to 1.24</sub> | **1.21**<br><sub>1.16 to 1.26</sub> |
| Tokens per word, Roman Urdu | **1.49**<br><sub>1.45 to 1.54</sub> | **1.53**<br><sub>1.48 to 1.58</sub> | **1.49**<br><sub>1.45 to 1.54</sub> |

36 sentences, 16 writers, 576 typed answers. The smaller numbers are 95% bootstrap intervals. Guessing would find the right sentence 2.8% of the time.

**[All tables, charts and model comparisons](results/results.md)**

<!-- results:end -->

### What to take from this

- **Roman Urdu is much harder for these models than Urdu script**, even though the sentences are the same.
- **The predicted sentiment often depends on who typed the sentence.** The three models cannot be told apart on this.
- **Normalising the spelling is not a clear fix.** Sentiment flips went down for every model, but the before and after intervals overlap, and finding the right sentence did not improve.

The gap between the two scripts measures Roman Urdu as a whole, not only the differences between writers.

## How it works

1. People see a sentence in Urdu script and type it in Roman Urdu, the way they would text a friend.
2. Three pretrained models read every spelling, plus the English and Urdu-script versions.
3. Four experiments compare what the models make of them:

| | Question | How it is measured |
| --- | --- | --- |
| **E1** Tokenisation | Is Roman Urdu cut into more pieces than English or Urdu script? | Tokens per word in each script |
| **E2** Meaning | Do different spellings of a sentence stay close to its meaning? | From one typed answer, pick the nearest English sentence. Is it the right one? |
| **E3** Sentiment | Does the predicted sentiment change with the spelling? | How often two writers of one sentence get different labels (a "flip") |
| **E4** Fix | Does tidying the spelling first help? | Rewrite sound-alike words one way, then repeat E2 and E3 |

No language model is trained or fine-tuned. The only thing fitted is a small sentiment classifier (logistic regression) for E3.

## Run it yourself

You need Python 3.11 or newer. These commands are for Windows; on macOS or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.

```
git clone https://github.com/agenth1tman/Roman-Urdu-Robustness.git
cd Roman-Urdu-Robustness
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python scripts/run_all.py
```

The last command rebuilds every table, every chart and the results above. The first run downloads the three models and a public review dataset; later runs reuse what is saved in `.cache/`. To run the tests, use `.venv\Scripts\python -m pytest`.

<details>
<summary><b>What is in each folder</b></summary>

```
data/
  parallel.csv      every sentence in English, Urdu script and each writer's Roman Urdu
  sentences.csv     the sentences people were shown
  wording.csv       answers where a writer changed a word, not only its spelling
  DATASHEET.md      how the data was collected and cleaned
src/rur/
  tokenise.py       E1
  embed.py          runs the models and saves their output
  stability.py      E2
  consistency.py    E3
  normalise.py      E4
  stats.py          95% bootstrap intervals
  collect.py        builds the Google Form and imports the answers
  wording.py        finds changed words
  data.py           loads and checks the dataset
  plots.py          draws the charts
  report.py         writes the results from the tables
scripts/            run_all.py, make_form.py, import_responses.py
results/            full report, tables and charts
tests/
```

</details>

## Data

Writers saw each sentence in Urdu script and typed it in Roman Urdu. Everyone included agreed to anonymous publication, and no names or email addresses were collected. The [data sheet](data/DATASHEET.md) has the details.

<details>
<summary><b>Models and outside data used</b></summary>

| Name | Used for | Licence |
| --- | --- | --- |
| [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | embedding model ("MiniLM") | Apache 2.0 |
| [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | embedding model | Apache 2.0 |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | embedding model ("e5-small") | MIT |
| [RUSAD](https://doi.org/10.24432/C59046): Mehmood, Essam & Malik (2018), UCI Machine Learning Repository | fitting the sentiment classifier in E3 | CC BY 4.0 |

RUSAD is downloaded when the code runs and is not stored here. One of its 11,000 reviews has no label and is left out.

</details>

## Limits

- **The sample is small**, so the intervals are wide. Two models are only called different when their intervals do not overlap.
- **The intervals cover sentences, not writers.** They do not show how much a different group of writers would change the numbers. An interval of 100% to 100% only means there was no failure in this sample.
- **Some writers changed words, not only spelling.** The [full results](results/results.md) repeat the main numbers without those answers.

<details>
<summary><b>More limits</b></summary>

- RUSAD has only positive and negative reviews, so the E3 classifier cannot answer "neutral". Flips are counted on all sentences, accuracy only on positive and negative ones.
- E1 compares two spellings of "the same word" only when both writers typed the same number of words, matching words by position.
- The form's own instructions contained a few Roman Urdu words, including "nahi", which some writers may have copied.
- The normaliser is a short list of sound rules written from general knowledge, not tuned on these sentences. It merges some words wrongly, and is much simpler than published methods such as the phonetic clustering of [Khan et al. (2020)](https://arxiv.org/abs/2004.00088).
- Spelling variation in Roman Urdu is an established research topic. This is one small measurement of it.

</details>

## Licence

The code is under the [MIT licence](LICENSE). Everything in `data/` is under [CC BY 4.0](data/LICENSE.md): use it freely, with credit. The models and RUSAD keep their own licences, listed above.
