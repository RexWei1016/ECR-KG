"""Thin wrapper: `python scripts/build_index.py ...` == `ecrkg build-index ...`."""

import sys

from ecrkg.cli import main

if __name__ == "__main__":
    sys.exit(main(["build-index"] + sys.argv[1:]))
