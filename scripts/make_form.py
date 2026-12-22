"""Check data/sentences.csv and write the script that creates the Google Form.

    python scripts/make_form.py

Then open https://script.google.com, start a new project, paste in the contents
of data/raw/create_form.gs and run createForm.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rur.collect import form_script, load_sentences, sentence_advice
from rur.data import DataError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sentences", type=Path, default=Path("data") / "sentences.csv")
    parser.add_argument("--out", type=Path, default=Path("data") / "raw" / "create_form.gs")
    args = parser.parse_args()

    try:
        sentences = load_sentences(args.sentences)
    except DataError as error:
        sys.exit(str(error))
    for line in sentence_advice(sentences):
        print(f"check: {line}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(form_script(sentences), encoding="utf-8", newline="\n")
    print(f"{len(sentences)} sentences are ready. Form script written to {args.out}")


if __name__ == "__main__":
    main()
