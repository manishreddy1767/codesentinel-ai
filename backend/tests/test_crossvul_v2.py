from collections import defaultdict

import pytest

from backend.ml.preprocessing.crossvul_v2 import (
    add_role,
    build,
    canonical,
    identity,
    partition,
    split3,
)


def sample(text="return x", label=0, commit=1, project="Owner/Repo"):
    row = dict(func=text, target=label, commit_id=commit, project=project,
               cve="CVE-1", file_name="a", start_line=1)
    return {**row, **identity(row)}


def test_alias_and_original_preservation(tmp_path):
    assert canonical("https://github.com/OWNER/Repo/commit/a") == canonical("git@github.com:owner/repo.git")
    with pytest.raises(ValueError):
        canonical("unknown")
    with pytest.raises(FileExistsError):
        build(tmp_path)


@pytest.mark.parametrize("text", ["return x", " return   x\n"])
def test_quarantine_every_conflicting_copy(text):
    rows = [sample(), sample(text, 1), sample()]
    results = list(partition(rows, defaultdict(set)))
    assert len(results) == 3
    for key, row in results:
        assert key == "quarantine" and "conflicting_normalized_hash" in row["reasons"]
        assert "func" not in row


def test_historical_identity_pinning():
    roles = defaultdict(set)
    other = "test" if split3(1) == "train" else "train"
    add_role(roles, sample(), other)
    rows = [sample("different", project="OWNER/repo.git"), sample("return   x", project="new/name")]
    reasons = [row["reasons"] for key, row in partition(rows, roles) if key == "quarantine"]
    assert len(reasons) == 2
    assert any("mixed_project" in r for r in reasons)
    assert any("mixed_normalized_hash" in r for r in reasons)


def test_stable_dedup_and_project_isolation():
    rows = [sample(), sample("return   x")]
    results = list(partition(rows, defaultdict(set)))
    assert results == list(partition(rows[::-1], defaultdict(set)))
    assert [key for key, _ in results] == [split3(1), "quarantine"]
    commit = next(i for i in range(2, 200) if split3(i) != split3(1))
    mixed = list(partition([sample(), sample("y", commit=commit)], defaultdict(set)))
    assert all(key == "quarantine" and "mixed_project" in row["reasons"] for key, row in mixed)
