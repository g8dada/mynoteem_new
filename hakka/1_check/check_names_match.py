"""Verify that file names (ignoring extension) in expert_real_mxl and
expert_real_xlsx line up before any inspection. If they don't, report the
offending names and exit non-zero so the caller aborts before anything is
deleted/regenerated.
"""
import sys
from pathlib import Path

MXL_DIR = Path("../data/expert_real_mxl")
XLSX_DIR = Path("../data/expert_real_xlsx")


def main() -> int:
    print(f"Checking that file names in {MXL_DIR} and {XLSX_DIR} match...")

    mxl_names = {p.stem for p in MXL_DIR.glob("*.mxl")}
    xlsx_names = {p.stem for p in XLSX_DIR.glob("*.xlsx")}

    only_mxl = sorted(mxl_names - xlsx_names)
    only_xlsx = sorted(xlsx_names - mxl_names)

    if only_mxl or only_xlsx:
        print(f"ERROR: file names in {MXL_DIR} and {XLSX_DIR} do not match. Aborting.")
        if only_mxl:
            print(f"  In {MXL_DIR} (.mxl) but missing from {XLSX_DIR} (.xlsx):")
            for name in only_mxl:
                print(f"    - {name}")
        if only_xlsx:
            print(f"  In {XLSX_DIR} (.xlsx) but missing from {MXL_DIR} (.mxl):")
            for name in only_xlsx:
                print(f"    - {name}")
        return 1

    print("File names match. Proceeding...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
