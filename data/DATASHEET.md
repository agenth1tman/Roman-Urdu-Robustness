# Data sheet for `parallel.csv`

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

- Origin of the 36 sentences (English and Urdu script): not recorded here yet.
- Roman Urdu versions: typed by 16 people. Their ages, home cities and first languages were not asked.
- Date: all responses arrived on 24 December 2026.
- What writers saw: each sentence in Urdu script only, never a Roman version. They were asked to type it the way they would text a friend, and were told they could mix in English and need not go word for word.
- Tool: Google Forms.

## Consent and privacy

- Every writer was asked "Do you agree that your answers can be published anonymously?" Only answers from people who agreed are included.
- The form did not collect names or email addresses. Google Forms recorded a timestamp for each response; timestamps were removed and are not published.

## Cleaning

- 19 responses were received by 2026-12-25. Three were left out: one person did not agree to publication, one typed everything in Urdu script, and one replied to the sentences instead of typing them. 16 writers remain.
- `wording.csv` marks answers where a writer changed a word and not only its spelling. The marks were suggested by `src/rur/wording.py` and then corrected in one pass over all 576 answers, before any experiment was run on this data. The rule: a main word that was swapped, added or dropped counts as changed; a typo does not. The corrected marks have not been checked by an Urdu speaker.
- The loader (`src/rur/data.py`) only tidies spacing. Spelling and letter case are left as typed.

## Known limits

- 16 writers is a small group, and nothing was recorded about who they are. They should not be taken as representative of everyone who types Roman Urdu.
- Writers could reword a sentence, so not every difference is a spelling difference. See `wording.csv`.
