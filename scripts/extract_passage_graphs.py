"""Thin wrapper: `python scripts/extract_passage_graphs.py ...` == `ecrkg extract-graphs ...`."""

import sys

from ecrkg.cli import main

if __name__ == "__main__":
    sys.exit(main(["extract-graphs"] + sys.argv[1:]))
