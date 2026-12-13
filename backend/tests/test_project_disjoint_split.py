import json
from collections import Counter

import pytest

from backend.ml.preprocessing.project_disjoint_split import (
    SPLITS,
    assign_projects,
    build_project_split,
)


def test_assign_projects_is_deterministic_and_disjoint():
    counts = {
        f"project-{index}": Counter({("python", index % 2): index + 1})
        for index in range(12)
    }

    first = assign_projects(counts, seed=17)
    second = assign_projects(dict(reversed(list(counts.items()))), seed=17)

    assert first == second
    assert set(first.values()) == set(SPLITS)


def test_build_project_split_drops_conflicting_and_normalized_duplicates(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    rows = [
        {
            "idx": 1,
            "project": "owner/a",
            "language": "python",
            "target": 1,
            "func": "def vulnerable():\n    return input()\n",
        },
        {
            "idx": 2,
            "project": "owner/b",
            "language": "python",
            "target": 1,
            "func": "def vulnerable():   \n    return input()\n",
        },
        {
            "idx": 3,
            "project": "owner/c",
            "language": "python",
            "target": 0,
            "func": "def conflict():\n    return 3\n",
        },
        {
            "idx": 4,
            "project": "owner/d",
            "language": "python",
            "target": 1,
            "func": "def conflict(): return 3",
        },
        {
            "idx": 5,
            "project": "owner/e",
            "language": "go",
            "target": 0,
            "func": "func safe() {\n return 1\n}",
        },
        {
            "idx": 6,
            "project": "owner/f",
            "language": "ruby",
            "target": 1,
            "func": "def other()\n  system(cmd)\nend",
        },
    ]
    for split in SPLITS:
        path = source / f"primevul_{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows if row["idx"] % 3 == SPLITS.index(split)),
            encoding="utf-8",
        )

    summary = build_project_split(source, output, seed=4)
    assigned_projects = {}
    seen_code = {}
    output_count = 0
    for split in SPLITS:
        path = output / f"primevul_{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            output_count += 1
            assert record["project"] not in assigned_projects or assigned_projects[record["project"]] == split
            assigned_projects[record["project"]] = split
            normalized = " ".join(record["func"].split())
            assert normalized not in seen_code
            seen_code[normalized] = split

    assert summary["conflicting_code_groups_dropped"] == 1
    assert summary["duplicate_records_removed"] >= 2
    assert output_count < len(rows)
    assert sum(summary["records"][split]["total"] for split in SPLITS) == output_count


def test_primevul_project_split(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    rows = [
        {"project": f"p{i}", "commit_id": f"commit{i}", "target": label, "func": f"code {i} {label}"}
        for i in range(30) for label in (0, 1)
    ]
    rows[2]["commit_id"] = "commit0"
    rows[4]["commit_id"] = "commit1"
    rows.extend([dict(rows[6], func="code   3 0"), dict(rows[7], target=0)])
    for i, split in enumerate(SPLITS):
        (source / f"primevul_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[i::3]))
    first, second = tmp_path / "a", tmp_path / "b"
    summary = build_project_split(source, first, primevul=True)
    assert summary == build_project_split(source, second, primevul=True)
    assert summary["dropped_records"] == 3
    assert summary["conflicting_code_groups_dropped"] == 1
    owners = {}
    codes = set()
    for split, expected in zip(SPLITS, (24, 3, 3), strict=True):
        name = f"primevul_{split}.jsonl"
        assert (first / name).read_bytes() == (second / name).read_bytes()
        counts = Counter()
        for line in (first / name).read_text().splitlines():
            row = json.loads(line)
            counts[row["target"]] += 1
            for field in ("project", "commit_id"):
                assert owners.setdefault((field, row[field]), split) == split
            code = " ".join(row["func"].split())
            assert code not in codes
            codes.add(code)
        for label in (0, 1):
            assert abs(counts[label] - expected) <= 1


def test_build_refuses_to_overwrite_nonempty_output(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (output / "keep.txt").write_text("do not overwrite", encoding="utf-8")
    for split in SPLITS:
        (source / f"primevul_{split}.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(FileExistsError):
        build_project_split(source, output)
