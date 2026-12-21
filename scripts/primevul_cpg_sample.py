"""Compatibility entry point for the original PrimeVul sampling command."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "backend")]

from research.experiments.primevul_cpg_sample import LIMITS, OUT, SOURCE, describe, main, sample, sizes

__all__ = ["LIMITS", "OUT", "SOURCE", "describe", "main", "sample", "sizes"]

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
