# Data sheet for `parallel.csv`

> Draft. Every line marked TODO must be filled in by the person who collected the data. Nothing here may be guessed.

## What it is

One row per sentence, per script, per writer.

| Column | Meaning |
| --- | --- |
| `sentence_id` | Which sentence (whole number) |
| `script` | `en` (English), `ur` (Urdu script) or `roman` (Roman Urdu) |
| `writer_id` | A number standing for one writer. No names are stored. 0 is not a person: it marks the English and Urdu-script versions of each sentence. |
| `text` | The sentence as typed |
| `label` | `positive`, `negative` or `neutral`, set when the sentence was drafted, before any responses were collected |

## How it was collected

- Who wrote the sentences, English and Urdu-script versions: TODO
- Who typed the Roman Urdu versions (how many people, from where): TODO
- Dates of collection: TODO
- What writers were shown and the exact instruction they were given: TODO
- Tool used to collect responses: TODO

## Consent and privacy

- What writers were told about publication: TODO
- Whether any names, emails or timestamps were collected, and what was removed before publishing: TODO

## Cleaning

- 19 responses were received by 2026-12-25. Three were left out: one person did not agree to publication, one typed everything in Urdu script, and one replied to the sentences instead of typing them. 16 writers remain.
- `wording.csv` marks answers where a writer changed a word and not only its spelling. The marks were suggested by `src/rur/wording.py` and then corrected in one pass over all 576 answers, before any experiment was run on this data. The rule: a main word that was swapped, added or dropped counts as changed; a typo does not. The corrected marks have not been checked by an Urdu speaker.
- The loader (`src/rur/data.py`) only tidies spacing. Spelling and letter case are left as typed.

## Known limits

- Number of sentences and writers per sentence: see the Results section of the README, which is generated from this file.
- Other limits (who the writers are, how representative they are): TODO
