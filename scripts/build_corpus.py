"""Thin wrapper: `python scripts/build_corpus.py ...` == `ecrkg build-corpus ...`."""

import sys

from ecrkg.cli import main

if __name__ == "__main__":
    sys.exit(main(["build-corpus"] + sys.argv[1:]))
