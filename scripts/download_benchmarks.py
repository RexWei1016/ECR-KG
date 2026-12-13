"""Thin wrapper: `python scripts/download_benchmarks.py ...` == `ecrkg download-benchmarks ...`."""

import sys

from ecrkg.cli import main

if __name__ == "__main__":
    sys.exit(main(["download-benchmarks"] + sys.argv[1:]))
