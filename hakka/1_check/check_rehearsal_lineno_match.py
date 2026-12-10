"""Verify that the number of <rehearsal> marks in each song's mxl matches the
number of distinct Line_No values in its xlsx.

Rehearsal marks drive the segmentation in xml_sentence.py (one segment per
mark), so their count should equal the number of lyric lines (Line_No) the
expert annotated in the spreadsheet. Any mismatch means a song would be split
into a different number of segments than it has lyric lines.

Reports per-song counts, lists the offending songs, and exits non-zero when
anything doesn't line up so the caller can abort.
"""
import sys
from pathlib import Path

import music21
import pandas as pd

MXL_DIR = Path("../data/expert_real_mxl")
XLSX_DIR = Path("../data/expert_real_xlsx")


def count_rehearsal_marks(mxl_path: Path) -> int:
    score = music21.converter.parse(str(mxl_path))
    return len(list(score.recurse().getElementsByClass(music21.expressions.RehearsalMark)))


def count_lines(xlsx_path: Path) -> int:
    df = pd.read_excel(xlsx_path)
    if "Line_No" not in df.columns:
        raise ValueError(f"no 'Line_No' column in {xlsx_path.name}")
    return int(df["Line_No"].nunique())


def main() -> int:
    print(f"Checking rehearsal-mark count in {MXL_DIR} vs Line_No count in {XLSX_DIR}...")

    # Pair mxl and xlsx by their (whitespace-stripped) stem.
    xlsx_by_stem = {p.stem.strip(): p for p in XLSX_DIR.glob("*.xlsx")}

    mismatches = []
    errors = []

    for mxl_path in sorted(MXL_DIR.glob("*.mxl")):
        stem = mxl_path.stem.strip()
        xlsx_path = xlsx_by_stem.get(stem)
        if xlsx_path is None:
            errors.append((stem, "no matching xlsx"))
            print(f"  [SKIP] {stem}: no matching xlsx")
            continue

        try:
            n_marks = count_rehearsal_marks(mxl_path)
            n_lines = count_lines(xlsx_path)
        except Exception as e:
            errors.append((stem, str(e)))
            print(f"  [ERROR] {stem}: {e}")
            continue

        status = "OK" if n_marks == n_lines else "MISMATCH"
        print(f"  [{status}] {stem}: rehearsal marks={n_marks}, Line_No={n_lines}")
        if n_marks != n_lines:
            mismatches.append((stem, n_marks, n_lines))

    if mismatches or errors:
        print("\nERROR: rehearsal-mark / Line_No check failed.")
        for stem, n_marks, n_lines in mismatches:
            print(f"  - {stem}: {n_marks} rehearsal marks != {n_lines} Line_No")
        for stem, msg in errors:
            print(f"  - {stem}: {msg}")
        return 1

    print("\nAll songs: rehearsal marks match Line_No. Proceeding...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
