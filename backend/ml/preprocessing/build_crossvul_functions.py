"""
Build a function-level, multi-language vulnerability dataset from CrossVul.

    python -m backend.ml.preprocessing.build_crossvul_functions
    python -m backend.ml.preprocessing.build_crossvul_functions --languages php,python

Each CrossVul pair is one source file before and after a CVE fix. Functions
are extracted with the analyzer's tree-sitter grammars and labelled the way
CVEfixes-style datasets are:

    target 1   a function in the pre-fix file that the fix changed
    target 0   every function in the post-fix file (the fixed versions of the
               changed functions, and all functions the fix did not touch)

Taking benign functions from the post-fix file only means an unchanged
function is recorded once, not twice. Functions whose exact text appears with
both labels are dropped; exact duplicates are kept once.

Splits follow the fix commit (the same held-out test commits as
`crossvul_eval.split_of`): test = crc32(commit) % 4 == 0, valid = 1, train =
2 or 3, so every function of one fix lands in one split.

Output (the PrimeVul file layout, so the existing chunking, audit and
training steps run unchanged):

    data/multilang/processed/primevul_{train,valid,test}.jsonl
    fields: func, target, idx, hash, commit_id, project, cwe, language,
            file_name, func_name

Kotlin and Swift have no files in CrossVul; C and C++ are covered by the
PrimeVul model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from backend.ml.evaluation.crossvul_eval import (  # noqa: E402
    DEFAULT_ZIP,
    EXTENSION_LANGUAGE,
    NAME,
    changed_lines,
)

# The six languages CodeBERT was pretrained on (CodeSearchNet).
DEFAULT_LANGUAGES = ("php", "javascript", "python", "java", "ruby", "go")

# Named function-like nodes per grammar. Anonymous closures are left out:
# they are usually a few tokens inside a named function, which is extracted.
FUNCTION_NODES = {
    "php": {"function_definition", "method_declaration"},
    "javascript": {"function_declaration", "method_definition", "generator_function_declaration"},
    "python": {"function_definition"},
    "java": {"method_declaration", "constructor_declaration"},
    "ruby": {"method", "singleton_method"},
    "go": {"function_declaration", "method_declaration"},
}

MIN_LINES = 2          # one-liners carry almost no signal
MAX_BYTES = 1_000_000  # the API's own per-file limit


def split3(commit: int) -> str:
    bucket = zlib.crc32(str(commit).encode()) % 4
    return "test" if bucket == 0 else "valid" if bucket == 1 else "train"


def extract_functions(code: str, language: str):
    """(name, start_line, end_line, text) for each named function, outermost first."""

    from app.services.parser_service import get_parser

    source = code.encode("utf-8", errors="replace")
    tree = get_parser(language, code).parse(source)
    wanted = FUNCTION_NODES[language]
    found, stack = [], [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in wanted:
            name_node = node.child_by_field_name("name")
            name = name_node.text.decode("utf-8", "replace") if name_node is not None else None
            start, end = node.start_point[0] + 1, node.end_point[0] + 1
            if end - start + 1 >= MIN_LINES:
                found.append((name, start, end, source[node.start_byte:node.end_byte].decode("utf-8", "replace")))
        stack.extend(reversed(node.children))
    return found


def _project(metadata_entry) -> str:
    url = (metadata_entry or {}).get("url", "")
    parts = url.split("github.com/")[-1].split("/")
    return "/".join(parts[:2]) if len(parts) >= 2 else "unknown"


def build(zip_path: Path, languages: set[str], out_dir: Path) -> dict:
    archive = zipfile.ZipFile(zip_path)
    metadata = json.loads(archive.read("dataset_final_sorted/metadata.json"))
    by_commit = {}
    for index, entry in enumerate(metadata):
        for file in entry.get("files", []):
            name = file.get("database_name", "")
            if "_" in name:
                by_commit.setdefault(int(name.split("_")[1]), entry)
        by_commit.setdefault(index, entry)

    members = {}
    for info in archive.infolist():
        match = NAME.match(info.filename)
        if match:
            members[match.groups()] = info

    records: dict[str, list[dict]] = defaultdict(list)
    stats = Counter()
    for (cwe, extension, kind, commit, index), bad_info in sorted(members.items()):
        language = EXTENSION_LANGUAGE.get(extension)
        if kind != "bad" or language not in languages:
            continue
        good_info = members.get((cwe, extension, "good", commit, index))
        if good_info is None or bad_info.file_size > MAX_BYTES or good_info.file_size > MAX_BYTES:
            stats["pairs_skipped"] += 1
            continue

        bad = archive.read(bad_info).decode("utf-8", "replace")
        good = archive.read(good_info).decode("utf-8", "replace")
        changed = changed_lines(bad, good)
        split = split3(int(commit))
        entry = by_commit.get(int(commit), {})
        base = {"commit_id": int(commit), "project": _project(entry), "cwe": cwe,
                "cve": entry.get("cve"), "language": language, "file_name": f"{cwe}/{extension}/{index}"}
        stats["pairs"] += 1

        for name, start, end, text in extract_functions(bad, language):
            if any(start <= line <= end for line in changed):
                records[split].append({**base, "func": text, "target": 1, "func_name": name})
        for name, _start, _end, text in extract_functions(good, language):
            records[split].append({**base, "func": text, "target": 0, "func_name": name})

    # Exact duplicates: keep one; drop texts seen with both labels.
    labels_by_text = defaultdict(set)
    for split_records in records.values():
        for record in split_records:
            labels_by_text[record["func"]].add(record["target"])

    out_dir.mkdir(parents=True, exist_ok=True)
    seen, idx, summary = set(), 0, {}
    for split in ("train", "valid", "test"):
        kept = Counter()
        path = out_dir / f"primevul_{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records[split]:
                text = record["func"]
                if len(labels_by_text[text]) > 1:
                    stats["dropped_conflicting_label"] += 1
                    continue
                if text in seen:
                    stats["dropped_exact_duplicate"] += 1
                    continue
                seen.add(text)
                record["idx"] = idx
                record["hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
                idx += 1
                handle.write(json.dumps(record) + "\n")
                kept[(record["language"], record["target"])] += 1
        summary[split] = {
            language: {"vulnerable": kept[(language, 1)], "benign": kept[(language, 0)]}
            for language in sorted(languages)
        }
    return {"stats": dict(stats), "splits": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "multilang" / "processed")
    parser.add_argument("--languages", default=",".join(DEFAULT_LANGUAGES))
    args = parser.parse_args()

    languages = {x.strip() for x in args.languages.split(",") if x.strip()}
    unknown = languages - set(FUNCTION_NODES)
    if unknown:
        parser.error(f"no function extraction for: {sorted(unknown)}")

    result = build(args.zip, languages, args.out_dir)
    print(json.dumps(result["stats"], indent=2))
    print(f"\n{'split':6} {'language':11} {'vulnerable':>10} {'benign':>8} {'ratio':>7}")
    for split, per_language in result["splits"].items():
        for language, counts in per_language.items():
            ratio = counts["benign"] / counts["vulnerable"] if counts["vulnerable"] else float("inf")
            print(f"{split:6} {language:11} {counts['vulnerable']:>10} {counts['benign']:>8} {ratio:>7.1f}")
    (args.out_dir / "build_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwritten to {args.out_dir}")


if __name__ == "__main__":
    main()
