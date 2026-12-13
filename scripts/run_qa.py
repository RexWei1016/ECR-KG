"""Thin wrapper: `python scripts/run_qa.py ...` == `ecrkg run-qa ...`."""

import sys

from ecrkg.cli import main

if __name__ == "__main__":
    sys.exit(main(["run-qa"] + sys.argv[1:]))
