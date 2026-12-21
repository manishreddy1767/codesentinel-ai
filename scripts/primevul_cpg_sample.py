"""Compatibility entry point for the original PrimeVul sampling command."""

from research.experiments.primevul_cpg_sample import LIMITS, OUT, SOURCE, describe, main, sample, sizes

__all__ = ["LIMITS", "OUT", "SOURCE", "describe", "main", "sample", "sizes"]

if __name__ == "__main__":
    main()
