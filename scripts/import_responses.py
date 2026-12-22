"""Turn the Google Forms export into data/parallel.csv.

    python scripts/import_responses.py data/raw/responses.csv

The export can be the .csv or .zip that Google gives you. Keep it in data/raw/,
which git ignores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rur.collect import convert_responses, load_sentences, read_export
from rur.data import DataError, load_parallel, writers_per_sentence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("export", type=Path)
    parser.add_argument("--sentences", type=Path, default=Path("data") / "sentences.csv")
    parser.add_argument("--out", type=Path, default=Path("data") / "parallel.csv")
    args = parser.parse_args()

    try:
        table, notes = convert_responses(read_export(args.export), load_sentences(args.sentences))
        for note in notes:
            print(f"note: {note}")
        if not (table["script"] == "roman").any():
            sys.exit("no usable responses, nothing written")
        # Write to a side file and check it with the real loader before replacing anything.
        draft = args.out.with_suffix(".draft.csv")
        draft.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(draft, index=False, encoding="utf-8", lineterminator="\n")
        try:
            writers = writers_per_sentence(load_parallel(draft))
            draft.replace(args.out)
        finally:
            draft.unlink(missing_ok=True)
    except (DataError, FileNotFoundError) as error:
        sys.exit(str(error))

    total = table.loc[table["script"] == "roman", "writer_id"].nunique()
    print(f"{args.out}: {len(writers)} sentences, {total} writers, "
          f"{writers.min()} to {writers.max()} writers per sentence")


if __name__ == "__main__":
    main()
