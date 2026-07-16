"""Entry point for ``python -m evalharness``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
