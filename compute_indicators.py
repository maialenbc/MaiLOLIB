#!/usr/bin/env python3
"""Structural indicators of LOP instances.

  python compute_indicators.py instance.txt                 # prints the indicators
  python compute_indicators.py folder/ --out indicators.csv  # every file in the folder (except .csv)

Files that are not valid instance files with n >= 3 are skipped with a warning.

Columns: instance_id, n, tie_prop, density_3cycles, np_weight, reversed_prop, reversed_ratio.
"""
import argparse
import glob
import os
import sys

import pandas as pd

import lop


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("paths", nargs="+", help="instance files or folders")
    parser.add_argument("--out", help="CSV file to write (default: print)")
    args = parser.parse_args()

    files = []
    for path in args.paths:
        if os.path.isdir(path):
            files += sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                            if os.path.isfile(f) and not f.endswith(".csv"))
        else:
            files.append(path)

    rows = []
    for path in files:
        try:
            a = lop.read_instance(path)
        except OSError as error:                          # missing or unreadable file
            print(f"skipped {path}: {error.strerror}", file=sys.stderr)
            continue
        except (ValueError, IndexError):                  # not n followed by n x n numbers
            print(f"skipped {path}: not a valid instance file", file=sys.stderr)
            continue
        if a.shape[0] < 3:
            print(f"skipped {path}: n < 3", file=sys.stderr)
            continue
        name = os.path.basename(path).removesuffix(".txt")
        rows.append({"instance_id": name, "n": a.shape[0], **lop.indicators(a)})
    if not rows:
        parser.error("no instance could be read")
    table = pd.DataFrame(rows)

    if args.out:
        table.to_csv(args.out, index=False)
        print(f"{len(table)} instances -> {args.out}")
    else:
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
