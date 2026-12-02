"""
Optional - NEGATIVE UNDERSAMPLING OF AN ALREADY-CHUNKED TRAINING FILE.

    python -m backend.ml.preprocessing.undersample_chunked --ratio 10
    python -m backend.ml.preprocessing.undersample_chunked --ratio 10 --dry-run

Keeps EVERY positive and a seeded random sample of negatives at the requested
negative:positive ratio. Writes a new file; the input is never modified.

TRAIN ONLY. Validation and test must keep the real class balance, or the
metrics stop describing the deployment distribution.

Why operate on the chunked file
-------------------------------
Chunking is a deterministic per-record transform, so undersampling before or
after it selects the same functions. Doing it afterwards reuses the tokenisation
that has already been paid for - re-chunking 61k functions costs minutes of GPU
-idle CPU time for no change in output.

Why undersample at all
----------------------
This is a **compute-budget** decision, not a modelling one, and it should be
declared as such. At 30:1 a full epoch over PrimeVul costs ~5.2 h on a 4 GB
laptop GPU, so a 3-epoch run is ~16 h. At 10:1 the same wall-clock buys three
passes over every positive instead of one. When positives are the scarce signal,
seeing all 5,550 of them three times is worth more than seeing 113,000 extra
negatives once.

What it costs, and how that is paid for
---------------------------------------
The training distribution no longer matches validation/test, so the model's
raw probabilities come out systematically too high. That is a **calibration**
error, not a ranking error: PR-AUC and ROC-AUC are unaffected because they
depend only on the ordering of scores. The shift is corrected downstream by
Stage N (threshold chosen on validation, which keeps the true base rate) and
Stage O (calibration fitted on validation). Both already exist, and both operate
on data with the real class balance.

`pos_weight` must be recomputed from the undersampled file - the trainer does
this automatically from whichever dataset it is handed.
"""

import argparse
import bisect
import json
import random
from collections import defaultdict
from pathlib import Path

from backend.ml import config


def undersample(
    input_path: Path,
    output_path: Path,
    ratio: float,
    seed: int,
    dry_run: bool,
    length_boundaries: tuple[int, ...] | None = None,
) -> dict:
    """Two passes: count and choose, then write. Never loads the file into RAM."""

    if ratio <= 0:
        raise ValueError("ratio must be positive")
    if length_boundaries and (
        any(boundary <= 0 for boundary in length_boundaries)
        or tuple(sorted(set(length_boundaries))) != length_boundaries
    ):
        raise ValueError("length boundaries must be positive, unique and increasing")

    positives_by_stratum = defaultdict(list)
    negatives_by_stratum = defaultdict(list)

    with input_path.open("r", encoding="utf-8") as handle:
        for offset, line in enumerate(handle):
            stripped = line.strip()
            if stripped:
                record = json.loads(stripped)
                target = int(record.get("target", 0))
                stratum = None
                if length_boundaries:
                    try:
                        char_length = int(record["char_length"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(
                            "length-stratified sampling requires char_length "
                            "in every chunked record"
                        ) from exc
                    stratum = bisect.bisect_right(length_boundaries, char_length)
                destination = positives_by_stratum if target == 1 else negatives_by_stratum
                destination[stratum].append(offset)

    strata = sorted(
        set(positives_by_stratum) | set(negatives_by_stratum),
        key=lambda value: -1 if value is None else value,
    )
    positives = [
        offset
        for stratum in strata
        for offset in positives_by_stratum[stratum]
    ]
    negatives = [
        offset
        for stratum in strata
        for offset in negatives_by_stratum[stratum]
    ]

    rng = random.Random(seed)
    chosen_negatives = set()
    stratum_stats = {}
    for stratum in strata:
        positive_offsets = positives_by_stratum[stratum]
        negative_offsets = negatives_by_stratum[stratum]
        wanted = min(len(negative_offsets), round(len(positive_offsets) * ratio))
        chosen_negatives.update(rng.sample(negative_offsets, wanted))

        if stratum is None:
            name = "all"
        elif stratum == 0:
            name = f"<{length_boundaries[0]}"
        elif stratum == len(length_boundaries):
            name = f"{length_boundaries[-1]}+"
        else:
            name = f"{length_boundaries[stratum - 1]}-{length_boundaries[stratum]}"
        stratum_stats[name] = {
            "input_positive": len(positive_offsets),
            "input_negative": len(negative_offsets),
            "kept_positive": len(positive_offsets),
            "kept_negative": wanted,
        }

    positive_count = len(positives)
    negative_count = len(negatives)
    wanted_negative = len(chosen_negatives)
    keep = set(positives) | chosen_negatives

    stats = {
        "input_records": positive_count + negative_count,
        "input_positive": positive_count,
        "input_negative": negative_count,
        "kept_positive": positive_count,
        "kept_negative": wanted_negative,
        "kept_total": positive_count + wanted_negative,
        "requested_ratio": ratio,
        "achieved_ratio": wanted_negative / max(1, positive_count),
        "seed": seed,
        "length_boundaries": list(length_boundaries or ()),
        "strata": stratum_stats,
    }

    if dry_run:
        return stats

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with input_path.open("r", encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as destination:
        for index, line in enumerate(source):
            if line.strip() and index in keep:
                destination.write(line if line.endswith("\n") else line + "\n")
                written += 1

    stats["written"] = written

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=config.CHUNKED_DIR / "primevul_train_chunked.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.CHUNKED_DIR / "primevul_train_chunked_under10.jsonl",
    )
    parser.add_argument("--ratio", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--length-boundaries",
        type=int,
        nargs="+",
        help="Also undersample negatives separately within each character-length bin",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("=" * 74)
    print("CODESENTINEL - NEGATIVE UNDERSAMPLING (TRAIN ONLY)")
    print("=" * 74)
    print(f"  in    : {args.input}")
    print(f"  out   : {args.output}{'  (DRY RUN)' if args.dry_run else ''}")
    print(f"  ratio : {args.ratio}:1 negative:positive")
    print(f"  seed  : {args.seed}")

    if not args.input.exists():
        print(f"\nERROR: {args.input} not found.")
        raise SystemExit(1)

    if not args.dry_run and args.output.resolve() == args.input.resolve():
        print("\nERROR: refusing to overwrite the input file.")
        raise SystemExit(2)

    if "train" not in args.input.name:
        print(
            f"\nERROR: {args.input.name} does not look like a training file. "
            f"Undersampling validation or test would invalidate every metric."
        )
        raise SystemExit(2)

    stats = undersample(
        args.input,
        args.output,
        args.ratio,
        args.seed,
        args.dry_run,
        tuple(args.length_boundaries) if args.length_boundaries else None,
    )

    print("\n" + "-" * 74)
    print(f"  input      : {stats['input_records']:>8} "
          f"({stats['input_positive']} pos / {stats['input_negative']} neg, "
          f"{stats['input_negative'] / max(1, stats['input_positive']):.1f}:1)")
    print(f"  kept       : {stats['kept_total']:>8} "
          f"({stats['kept_positive']} pos / {stats['kept_negative']} neg, "
          f"{stats['achieved_ratio']:.1f}:1)")
    print(f"  dropped    : {stats['input_records'] - stats['kept_total']:>8} negatives")
    print(f"  ALL {stats['kept_positive']} positives retained")
    print(f"\n  implied pos_weight for the new file: {stats['achieved_ratio']:.4f}")
    if args.length_boundaries:
        print("  length strata:")
        for name, counts in stats["strata"].items():
            print(
                f"    {name:<12} {counts['kept_positive']} positive / "
                f"{counts['kept_negative']} negative"
            )

    if args.dry_run:
        print("\nDRY RUN: nothing written.")
        return

    print(f"  written    : {stats['written']} records -> {args.output}")
    print(
        "\n  Remember: this file is for TRAINING only. Validation and test keep "
        "the real\n  class balance, so threshold selection and calibration still "
        "see the true base rate."
    )


if __name__ == "__main__":
    main()
