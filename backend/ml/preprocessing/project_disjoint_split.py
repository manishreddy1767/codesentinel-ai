"""Create a leakage-clean, project-disjoint split from processed CrossVul data.

    python -m backend.ml.preprocessing.project_disjoint_split

The source train/valid/test records are merged, then assigned by project using
a deterministic, label- and language-aware greedy split. Normalized-code
duplicates are kept in only one split; conflicting labels are dropped.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from backend.ml import config
from backend.ml.preprocessing.audit_splits import _normalized_hash
from backend.ml.utils.io import read_jsonl, write_jsonl

SPLITS = ("train", "valid", "test")
DEFAULT_FRACTIONS = {"train": 0.70, "valid": 0.15, "test": 0.15}
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}


def assign_projects(
    project_counts: dict[str, Counter],
    fractions: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, str]:
    """Assign each project to one split while balancing language/label counts."""

    fractions = fractions or DEFAULT_FRACTIONS
    if set(fractions) != set(SPLITS):
        raise ValueError(f"fractions must define exactly {SPLITS}")
    if any(value <= 0 for value in fractions.values()):
        raise ValueError("all split fractions must be positive")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    if not project_counts:
        raise ValueError("at least one project is required")

    categories = sorted({key for counts in project_counts.values() for key in counts})
    totals = Counter()
    for counts in project_counts.values():
        totals.update(counts)
    categories.append(("__all__", -1))
    totals["__all__", -1] = sum(totals.values())

    targets = {
        split: {category: totals[category] * fractions[split] for category in categories}
        for split in SPLITS
    }
    assigned = {split: Counter() for split in SPLITS}

    rng = random.Random(seed)
    tie_breakers = {project: rng.random() for project in sorted(project_counts)}
    ordered_projects = sorted(
        project_counts,
        key=lambda project: (-sum(project_counts[project].values()), tie_breakers[project]),
    )
    result: dict[str, str] = {}

    def cost(candidate_split: str, project: str) -> float:
        score = 0.0
        for split in SPLITS:
            for category in categories:
                observed = assigned[split][category]
                if split == candidate_split:
                    observed += project_counts[project][category]
                target = targets[split][category]
                score += (observed - target) ** 2 / max(target, 1.0)
        return score

    for project in ordered_projects:
        candidates = sorted(SPLITS, key=lambda split: (cost(split, project), rng.random()))
        selected = candidates[0]
        result[project] = selected
        assigned[selected].update(project_counts[project])
        assigned[selected]["__all__", -1] += sum(project_counts[project].values())

    if len(project_counts) >= len(SPLITS):
        for split in SPLITS:
            if split in result.values():
                continue
            donor = max(SPLITS, key=lambda candidate: sum(value == candidate for value in result.values()))
            movable = [project for project, value in result.items() if value == donor]
            if len(movable) <= 1:
                raise RuntimeError(f"cannot populate empty split {split}")
            smallest = min(movable, key=lambda project: (sum(project_counts[project].values()), project))
            result[smallest] = split

    return result


def _read_sources(in_dir: Path) -> list[dict]:
    records = []
    for split in SPLITS:
        path = in_dir / f"primevul_{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing processed split: {path}")
        records.extend(record for _, record in read_jsonl(path, skip_invalid=False))
    if not records:
        raise ValueError(f"No records found under {in_dir}")
    return records


def build_project_split(in_dir: Path, out_dir: Path, seed: int = 42) -> dict:
    """Write a fresh project-held-out dataset without altering source splits."""

    if in_dir.resolve() == out_dir.resolve():
        raise ValueError("output directory must differ from input directory")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {out_dir}")

    records = _read_sources(in_dir)
    input_count = len(records)
    project_counts: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        project = record.get("project")
        if not isinstance(project, str) or not project.strip() or project == "unknown":
            raise ValueError(f"record {record.get('idx')} has no usable project")
        try:
            target = int(record["target"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"record {record.get('idx')} has an invalid target") from exc
        if target not in (0, 1):
            raise ValueError(f"record {record.get('idx')} has an invalid target: {target}")
        language = record.get("language")
        if not isinstance(language, str) or not language:
            raise ValueError(f"record {record.get('idx')} has no language")
        if not isinstance(record.get("func"), str) or not record["func"].strip():
            raise ValueError(f"record {record.get('idx')} has no function text")
        project_counts[project][(language, target)] += 1

    assignment = assign_projects(project_counts, seed=seed)
    candidates = []
    for record in records:
        item = dict(record)
        item["_split"] = assignment[item["project"]]
        item["_normalized_code"] = _normalized_hash(item.get("func", ""))
        candidates.append(item)

    records_by_code: dict[str, list[dict]] = defaultdict(list)
    for record in candidates:
        records_by_code[record["_normalized_code"]].append(record)

    kept = {split: [] for split in SPLITS}
    conflicting_code_groups = 0
    duplicate_records_removed = 0
    for group in records_by_code.values():
        labels = {int(record["target"]) for record in group}
        if len(labels) != 1:
            conflicting_code_groups += 1
            duplicate_records_removed += len(group)
            continue
        group.sort(
            key=lambda record: (
                SPLIT_PRIORITY[record["_split"]],
                record["project"],
                str(record.get("commit_id", "")),
                str(record.get("idx", "")),
            )
        )
        winner = group[0]
        kept[winner["_split"]].append(
            {key: value for key, value in winner.items() if not key.startswith("_")}
        )
        duplicate_records_removed += len(group) - 1

    for split in SPLITS:
        kept[split].sort(key=lambda record: (str(record.get("idx", "")), record["project"]))
        write_jsonl(out_dir / f"primevul_{split}.jsonl", kept[split])

    summary = {
        "protocol": "project-disjoint-v1",
        "seed": seed,
        "fractions": DEFAULT_FRACTIONS,
        "projects": {split: sum(value == split for value in assignment.values()) for split in SPLITS},
        "records": {
            split: {
                "total": len(rows),
                "positive": sum(int(row["target"]) == 1 for row in rows),
                "negative": sum(int(row["target"]) == 0 for row in rows),
                "by_language": {
                    language: {
                        "positive": sum(
                            row["language"] == language and int(row["target"]) == 1
                            for row in rows
                        ),
                        "negative": sum(
                            row["language"] == language and int(row["target"]) == 0
                            for row in rows
                        ),
                    }
                    for language in sorted({row["language"] for row in rows})
                },
            }
            for split, rows in kept.items()
        },
        "conflicting_code_groups_dropped": conflicting_code_groups,
        "duplicate_records_removed": duplicate_records_removed,
        "dropped_records": input_count - sum(len(rows) for rows in kept.values()),
    }
    (out_dir / "project_split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=config.DATA_DIR / "multilang" / "processed_clean",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.DATA_DIR / "multilang" / "project_split" / "processed",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_project_split(args.in_dir, args.out_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))
    print(f"\nProject-disjoint splits written to {args.out_dir}")


if __name__ == "__main__":
    main()
