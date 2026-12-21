"""Rebuild CrossVul function splits without changing any historical output.

From the repository root use python -m backend.ml.preprocessing.crossvul_v2.
"""
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict

from .build_crossvul_functions import (
    DEFAULT_LANGUAGES,
    EXTENSION_LANGUAGE,
    MAX_BYTES,
    NAME,
    REPO_ROOT,
    changed_lines,
    extract_functions,
    split3,
)

BASE = REPO_ROOT / "data"
ARCHIVE = BASE / "crossvul/raw/dataset.zip"
OUT = BASE / "crossvul/v2"
LEGACY = ("processed", "processed_clean", "project_split/processed")
SPLITS = ("train", "valid", "test")
LANGUAGES = (*DEFAULT_LANGUAGES, "typescript", "csharp", "rust")
FIELDS = ("project", "commit_id", "cve", "hash", "normalized_hash")


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(value):
    value = value.strip().casefold()
    value = re.sub(r"^(?:https?://(?:www\.)?github\.com/|git@github\.com:)", "", value)
    parts = value.split("/")
    if len(parts) < 2 or not all(re.fullmatch(r"[a-z0-9_.-]+", p) for p in parts[:2]):
        raise ValueError("missing or invalid repository identity")
    repo = parts[1].removesuffix(".git")
    if not repo or repo in {".", ".."} or parts[0] in {".", ".."}:
        raise ValueError("invalid repository identity")
    return f"{parts[0]}/{repo}"


def identity(row):
    exact = digest(row["func"])
    if exact != row.get("hash", exact) or row["target"] not in (0, 1) or not row["func"].strip():
        raise ValueError("invalid text hash, label or empty function")
    return dict(project=canonical(row["project"]), commit_id=int(row["commit_id"]),
                cve=(row["cve"] or "").strip().upper(), hash=exact,
                normalized_hash=digest(" ".join(row["func"].split())))


def load(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def write(path, rows):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def candidates(stats):
    with zipfile.ZipFile(ARCHIVE) as archive:
        by_commit = {}
        for item in json.loads(archive.read("dataset_final_sorted/metadata.json")):
            for file in item.get("files", []):
                parts = file.get("database_name", "").split("_")
                if len(parts) > 1:
                    key = int(parts[1])
                    if by_commit.setdefault(key, item) != item:
                        raise ValueError("ambiguous commit metadata")
        members = {m.groups(): x for x in archive.infolist() if (m := NAME.match(x.filename))}
        for (cwe, ext, kind, commit, idx), bad in sorted(members.items()):
            lang = EXTENSION_LANGUAGE.get(ext)
            if kind != "bad" or lang not in LANGUAGES:
                continue
            good = members.get((cwe, ext, "good", commit, idx))
            if not good or max(good.file_size, bad.file_size) > MAX_BYTES:
                stats["pairs_skipped"] += 1
                continue
            entry = by_commit[int(commit)]
            stats["pairs"] += 1
            before, after = (archive.read(f).decode("utf8", "replace") for f in (bad, good))
            changed = changed_lines(before, after)
            for label, code in ((1, before), (0, after)):
                for name, start, end, text in extract_functions(code, lang):
                    if label and not any(start <= n <= end for n in changed):
                        continue
                    row = dict(project=entry["url"], commit_id=int(commit), cve=entry.get("cve"),
                               cwe=cwe, file_name=f"{cwe}/{ext}/{idx}", language=lang, func_name=name,
                               start_line=start, end_line=end, func=text, target=label)
                    row.update(identity(row))
                    yield row


def add_role(roles, keys, split):
    for field in FIELDS:
        if keys[field] != "":
            roles[field, keys[field]].add(split)


def history():
    roles = defaultdict(set)
    sources = {}
    for variant in LEGACY:
        for split in SPLITS:
            path = BASE / "multilang" / variant / f"primevul_{split}.jsonl"
            sources[path.relative_to(BASE).as_posix()] = sha(path)
            for row in load(path):
                add_role(roles, identity(row), split)
    return roles, sources


def partition(rows, roles):
    """Pin historic roles. Never move a mixed-role identity into a new partition."""
    labels = defaultdict(set)
    for r in rows:
        add_role(roles, r, split3(r["commit_id"]))
        for key in ("hash", "normalized_hash"):
            labels[key, r[key]].add(r["target"])
    seen = set()
    for r in sorted(rows, key=lambda x: (x["normalized_hash"], x["hash"], x["project"], x["commit_id"],
                                         x["file_name"], x["start_line"])):
        reasons = [f"conflicting_{k}" for k in ("hash", "normalized_hash") if len(labels[k, r[k]]) > 1]
        reasons.extend(f"mixed_{k}" for k in FIELDS if len(roles[k, r[k]]) > 1)
        if "\ufffd" in r["func"]:
            reasons.append("encoding_loss")
        if not reasons and r["normalized_hash"] in seen:
            reasons.append("duplicate")
        if reasons:
            yield "quarantine", {**{k: v for k, v in r.items() if k != "func"}, "reasons": reasons}
        else:
            seen.add(r["normalized_hash"])
            split = split3(r["commit_id"])
            # Stable positive signed-64-bit IDs, separate from historical sequential IDs.
            idx = int(digest("crossvul-v2:" + r["normalized_hash"])[:15], 16)
            yield split, {**r, "idx": idx, "split": split, "dataset_version": "crossvul-v2"}


def build(out=OUT):
    if out.exists():
        raise FileExistsError(out)
    roles, sources = history()
    sources["crossvul/raw/dataset.zip"] = sha(ARCHIVE)
    stats = Counter()
    rows = list(candidates(stats))
    stats["candidates"] = len(rows)
    groups = defaultdict(list)
    for key, row in partition(rows, roles):
        groups[key].append(row)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for key in (*SPLITS, "quarantine"):
        path = out / f"{key}.jsonl"
        write(path, groups[key])
        hashes[key] = sha(path)
        stats[key] = len(groups[key])
    info = dict(version="crossvul-v2", inputs=sources, output_sha256=hashes, counts=stats,
                reasons=Counter(k for r in groups["quarantine"] for k in r["reasons"]))
    write(out / "manifest.json", [info])
    print(stats, info["reasons"], flush=True)


if __name__ == "__main__":
    build()
