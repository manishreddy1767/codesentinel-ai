"""
Real-data evaluation of the rule and taint detectors on CrossVul.

    python -m backend.ml.evaluation.crossvul_eval
    python -m backend.ml.evaluation.crossvul_eval --limit-per-language 100   # quick run

CrossVul (Nikitopoulos et al., 2021; Zenodo record 4734050, CC-BY-4.0) holds
source files changed by CVE fix commits in 40+ languages: for each changed
file, the version before the fix (`bad_<commit>_<n>`, labelled vulnerable)
and the version after it (`good_<commit>_<n>`, labelled not vulnerable),
grouped by CWE and by file extension.

The archive is read in place (no extraction) and nothing in it is executed.

Two kinds of measurement
------------------------
File level   every bad and good file is one sample; "any finding" is the
             alarm. Because each bad file has a good twin, half the files are
             positive, so chance precision is 0.50.

Pair level   the stricter question a fix-labelled dataset can answer: does
             the detector tell the two versions apart? Per pair:
               bad_only   flags the vulnerable version but not the fixed one
               good_only  the reverse
               both / neither
             and `fix_removed_finding`: the fixed version has fewer findings
             than the vulnerable one; `fix_removed_same_cwe`: a finding with
             the pair's CWE disappears with the fix - the closest this data
             gets to "found the actual bug".

Label caveat: a file touched by a security fix is labelled vulnerable even
when the vulnerability is elsewhere, and the fixed version can still contain
other weaknesses. Numbers here are a lower-noise floor, not ground truth.

Kotlin and Swift have no files in CrossVul, so they are not measured.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

DEFAULT_ZIP = REPO_ROOT / "data" / "crossvul" / "raw" / "dataset.zip"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "reports" / "crossvul_eval.json"
EXPECTED_MD5 = "aa95465e9dc98ce222ab2f3aa7af5997"

# CrossVul extension directory -> analyzer language. `.h` is used by both C
# and C++ projects; it is analysed as C, as PrimeVul functions were.
from app.language_registry import EXTENSION_TO_LANGUAGE  # noqa: E402

# Keep the measured dataset's extension scope independent of future parser additions.
EXTENSION_LANGUAGE = {
    ext: EXTENSION_TO_LANGUAGE["." + ext]
    for ext in "c h cpp cc cxx hh java js ts py go rs cs php rb".split()
}

MAX_BYTES = 1_000_000  # the API's own per-file limit

SEVERITY_WEIGHT = {"CRITICAL": 1.0, "HIGH": 0.7, "MEDIUM": 0.4, "LOW": 0.2, "INFO": 0.05}


def _score(findings) -> float:
    mass = sum(SEVERITY_WEIGHT.get(str(f.get("severity", "MEDIUM")).upper(), 0.4) for f in findings)
    return min(1.0, mass)


# ----------------------------------------------------------------------
# Worker: one file -> findings summary per detector
# ----------------------------------------------------------------------


def _analyze(task):
    """(name, language, text) -> per-detector findings summary."""

    name, language, text = task
    from app.services.taint_service import detect_taint_flows
    from app.services.vulnerability_service import detect_vulnerabilities

    out = {"name": name}
    started = time.perf_counter()
    try:
        rules = detect_vulnerabilities(text, language)
        taint = detect_taint_flows(text, language)
    except Exception as error:  # noqa: BLE001
        out["error"] = f"{type(error).__name__}: {error}"
        return out

    for key, findings in (("rules", rules), ("taint", taint), ("rules_taint", rules + taint)):
        out[key] = {
            "count": len(findings),
            "score": _score(findings),
            "cwes": sorted({f.get("cwe") for f in findings if f.get("cwe")}),
            # (line, cwe) per finding, for line-level scoring against the fix.
            "lines": [(f.get("line"), f.get("cwe")) for f in findings if f.get("line")],
        }
    out["seconds"] = time.perf_counter() - started
    return out


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


NAME = re.compile(r"^dataset_final_sorted/(CWE-[^/]+|None)/([^/]+)/(bad|good)_(\d+)_(\d+)$")


def split_of(commit: int) -> str:
    """'test' for about a quarter of CVE-fix commits, 'dev' for the rest.

    Split by commit, so every file of one fix lands on the same side, and by a
    fixed hash, so the split never changes. Detector rules are tuned on 'dev';
    'test' is scored only to report the result.
    """

    import zlib

    return "test" if zlib.crc32(str(commit).encode()) % 4 == 0 else "dev"


def load_tasks(zip_path: Path, limit_per_language: int | None,
               split: str = "all", languages: set[str] | None = None):
    """Pairs whose both halves exist, mapped to an analyzer language."""

    archive = zipfile.ZipFile(zip_path)
    files = {}
    for info in archive.infolist():
        match = NAME.match(info.filename)
        if not match:
            continue
        cwe, extension, kind, commit, index = match.groups()
        language = EXTENSION_LANGUAGE.get(extension)
        if language is None:
            continue
        files[(cwe, extension, kind, commit, index)] = info

    pairs, skipped = [], Counter()
    seen_per_language = Counter()
    for (cwe, extension, kind, commit, index), info in sorted(files.items()):
        if kind != "bad":
            continue
        good = files.get((cwe, extension, "good", commit, index))
        language = EXTENSION_LANGUAGE[extension]
        if good is None:
            skipped["unpaired"] += 1
            continue
        if info.file_size > MAX_BYTES or good.file_size > MAX_BYTES:
            skipped["over 1 MB"] += 1
            continue
        if split != "all" and split_of(int(commit)) != split:
            continue
        if languages and language not in languages:
            continue
        if limit_per_language and seen_per_language[language] >= limit_per_language:
            continue
        seen_per_language[language] += 1
        pairs.append({"cwe": cwe, "extension": extension, "language": language,
                      "commit": int(commit), "bad": info, "good": good})

    def text(info):
        return archive.read(info).decode("utf-8", errors="replace")

    tasks = []
    for pair in pairs:
        bad_text, good_text = text(pair["bad"]), text(pair["good"])
        pair["changed"] = changed_lines(bad_text, good_text)
        pair["bad_lines"] = bad_text.count("\n") + 1
        tasks.append((pair["bad"].filename, pair["language"], bad_text))
        tasks.append((pair["good"].filename, pair["language"], good_text))
    return pairs, tasks, skipped


def changed_lines(before: str, after: str) -> set[int]:
    """1-based lines of `before` that the fix deleted or replaced.

    Pure insertions change no line of the old file; the line just before an
    insertion is counted instead, since a missing check is usually reported
    on the statement it should have guarded.
    """

    import difflib

    old, new = before.splitlines(), after.splitlines()
    changed: set[int] = set()
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            changed.update(range(i1 + 1, i2 + 1))
        elif tag == "insert":
            changed.add(max(1, i1))
    return changed


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


def _ranking(scores, labels):
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(set(labels)) < 2:
        return float("nan"), float("nan")
    return float(average_precision_score(labels, scores)), float(roc_auc_score(labels, scores))


def summarize(pairs, results, detector):
    """File-level and pair-level metrics for one detector over some pairs."""

    tp = fp = fn = tn = 0
    scores, labels = [], []
    paired = Counter()
    line = Counter()
    for pair in pairs:
        bad = results[pair["bad"].filename][detector]
        good = results[pair["good"].filename][detector]

        # Line level: is a finding in the vulnerable file on a line the fix
        # changed? Chance = the share of the file's lines the fix touched.
        changed = pair.get("changed", set())
        on_changed = [(n, c) for n, c in bad.get("lines", []) if n in changed]
        line["findings_in_bad"] += len(bad.get("lines", []))
        line["findings_on_changed_lines"] += len(on_changed)
        line["pairs_located"] += bool(on_changed)
        line["pairs_located_same_cwe"] += any(c == pair["cwe"] for _, c in on_changed)
        line["changed_lines"] += len(changed)
        line["bad_lines"] += pair.get("bad_lines", 0)
        bad_flag, good_flag = bad["count"] > 0, good["count"] > 0
        tp += bad_flag
        fn += not bad_flag
        fp += good_flag
        tn += not good_flag
        scores += [bad["score"], good["score"]]
        labels += [1, 0]
        paired["bad_only" if bad_flag and not good_flag else
               "good_only" if good_flag and not bad_flag else
               "both" if bad_flag else "neither"] += 1
        paired["fix_removed_finding"] += bad["count"] > good["count"]
        paired["fix_added_finding"] += good["count"] > bad["count"]
        same_bad = pair["cwe"] in bad["cwes"]
        same_good = pair["cwe"] in good["cwes"]
        paired["bad_has_same_cwe"] += same_bad
        paired["fix_removed_same_cwe"] += same_bad and not same_good

    n = len(pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pr_auc, roc_auc = _ranking(scores, labels)
    return {
        "pairs": n,
        "file_level": {
            "precision": precision, "recall": recall, "f1": f1,
            "pr_auc": pr_auc, "roc_auc": roc_auc,
            "flagged_bad": tp, "flagged_good": fp,
            "chance_precision": 0.5,
        },
        "pair_level": {
            **{k: paired[k] for k in ("bad_only", "good_only", "both", "neither")},
            # > 0 means the detector prefers the vulnerable version.
            "net_discrimination": (paired["bad_only"] - paired["good_only"]) / n if n else 0.0,
            "fix_removed_finding": paired["fix_removed_finding"],
            "fix_added_finding": paired["fix_added_finding"],
            "bad_has_same_cwe": paired["bad_has_same_cwe"],
            "fix_removed_same_cwe": paired["fix_removed_same_cwe"],
            "fix_removed_same_cwe_rate": paired["fix_removed_same_cwe"] / n if n else 0.0,
        },
        "line_level": {
            # Share of pairs where a finding sits on a line the fix changed.
            "located_rate": line["pairs_located"] / n if n else 0.0,
            "pairs_located": line["pairs_located"],
            "pairs_located_same_cwe": line["pairs_located_same_cwe"],
            # Of all findings in vulnerable files, the share on changed lines,
            # against the share of all lines that changed (what random
            # placement of the same findings would score).
            "line_precision": (line["findings_on_changed_lines"] / line["findings_in_bad"]
                               if line["findings_in_bad"] else 0.0),
            "chance_line_precision": line["changed_lines"] / line["bad_lines"] if line["bad_lines"] else 0.0,
            "findings_in_bad": line["findings_in_bad"],
            "findings_on_changed_lines": line["findings_on_changed_lines"],
        },
    }


# ----------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit-per-language", type=int, default=None)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all",
                        help="dev: tune on these; test: held out, report only (split by commit)")
    parser.add_argument("--languages", default="", help="comma-separated analyzer languages (default: all)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    import hashlib

    digest = hashlib.md5(args.zip.read_bytes()).hexdigest()
    print(f"CrossVul archive: {args.zip}  md5 {digest}"
          f"{'  (matches Zenodo)' if digest == EXPECTED_MD5 else '  (DOES NOT MATCH Zenodo)'}")

    from app.services.language_rules import LANGUAGE_RULES  # noqa: F401  (import check)

    started = time.time()
    languages = {x.strip() for x in args.languages.split(",") if x.strip()} or None
    pairs, tasks, skipped = load_tasks(args.zip, args.limit_per_language, args.split, languages)
    print(f"split: {args.split}  languages: {sorted(languages) if languages else 'all'}")
    print(f"pairs: {len(pairs)}  files: {len(tasks)}  skipped: {dict(skipped)}")

    results, errors, slowest = {}, [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, out in enumerate(pool.map(_analyze, tasks, chunksize=8), start=1):
            if "error" in out:
                errors.append(out)
                continue
            results[out["name"]] = out
            slowest.append((out["seconds"], out["name"]))
            if index % 2000 == 0:
                print(f"  ...{index}/{len(tasks)} files ({time.time() - started:.0f}s)", flush=True)

    ok_pairs = [p for p in pairs if p["bad"].filename in results and p["good"].filename in results]
    by_language = defaultdict(list)
    for pair in ok_pairs:
        by_language[pair["language"]].append(pair)

    report = {
        "dataset": "CrossVul v2.0 (Zenodo 4734050, CC-BY-4.0)",
        "split": args.split,
        "languages_filter": sorted(languages) if languages else None,
        "archive_md5": digest,
        "pairs_evaluated": len(ok_pairs),
        "skipped": dict(skipped),
        "analyzer_errors": len(errors),
        "error_examples": errors[:10],
        "runtime_seconds": round(time.time() - started, 1),
        "slowest_files": [{"seconds": round(s, 2), "file": n} for s, n in sorted(slowest)[-5:]],
        "not_measured": {"kotlin": "no files in CrossVul", "swift": "no files in CrossVul"},
        "languages": {},
    }
    detectors = ("rules", "taint", "rules_taint")
    for language in sorted(by_language, key=lambda lang: -len(by_language[lang])):
        group = by_language[language]
        report["languages"][language] = {
            "pairs": len(group),
            "top_cwes": Counter(p["cwe"] for p in group).most_common(5),
            **{d: summarize(group, results, d) for d in detectors},
        }
    report["all"] = {d: summarize(ok_pairs, results, d) for d in detectors}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- console table ----------------------------------------------------
    print(f"\n{len(ok_pairs)} pairs, {len(errors)} analyzer errors, {report['runtime_seconds']}s")
    header = (f"{'language':11}{'pairs':>6}  {'detector':12}{'P':>6}{'R':>6}{'F1':>6}"
              f"{'PR-AUC':>8}{'bad>good':>9}{'good>bad':>9}{'net':>7}{'fixCWE':>8}")
    print(header)
    print("-" * len(header))
    for language, row in list(report["languages"].items()) + [("ALL", {"pairs": len(ok_pairs), **report["all"]})]:
        for d in detectors:
            fl, pl = row[d]["file_level"], row[d]["pair_level"]
            print(f"{language if d == 'rules' else '':11}{row['pairs'] if d == 'rules' else '':>6}  {d:12}"
                  f"{fl['precision']:6.3f}{fl['recall']:6.3f}{fl['f1']:6.3f}{fl['pr_auc']:8.3f}"
                  f"{pl['bad_only']:9}{pl['good_only']:9}{pl['net_discrimination']:7.3f}"
                  f"{pl['fix_removed_same_cwe']:8}")
    print("\nline level (rules_taint): findings on lines the fix changed")
    print(f"{'language':11}{'pairs':>6}{'located':>9}{'same CWE':>10}{'line P':>8}{'chance':>8}{'lift':>7}")
    for language, row in list(report["languages"].items()) + [("ALL", {"pairs": len(ok_pairs), **report["all"]})]:
        ll = row["rules_taint"]["line_level"]
        lift = ll["line_precision"] / ll["chance_line_precision"] if ll["chance_line_precision"] else 0.0
        print(f"{language:11}{row['pairs']:>6}{ll['pairs_located']:>9}{ll['pairs_located_same_cwe']:>10}"
              f"{ll['line_precision']:8.3f}{ll['chance_line_precision']:8.3f}{lift:7.2f}")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
