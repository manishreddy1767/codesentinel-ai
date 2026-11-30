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
EXTENSION_LANGUAGE = {
    "c": "c", "h": "c",
    "cpp": "cpp", "cc": "cpp", "cxx": "cpp", "hh": "cpp",
    "java": "java", "js": "javascript", "ts": "typescript", "py": "python",
    "go": "go", "rs": "rust", "cs": "csharp", "php": "php", "rb": "ruby",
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
        }
    out["seconds"] = time.perf_counter() - started
    return out


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


NAME = re.compile(r"^dataset_final_sorted/(CWE-[^/]+|None)/([^/]+)/(bad|good)_(\d+)_(\d+)$")


def load_tasks(zip_path: Path, limit_per_language: int | None):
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
        if limit_per_language and seen_per_language[language] >= limit_per_language:
            continue
        seen_per_language[language] += 1
        pairs.append({"cwe": cwe, "extension": extension, "language": language,
                      "commit": int(commit), "bad": info, "good": good})

    def text(info):
        return archive.read(info).decode("utf-8", errors="replace")

    tasks = []
    for pair in pairs:
        tasks.append((pair["bad"].filename, pair["language"], text(pair["bad"])))
        tasks.append((pair["good"].filename, pair["language"], text(pair["good"])))
    return pairs, tasks, skipped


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
    for pair in pairs:
        bad = results[pair["bad"].filename][detector]
        good = results[pair["good"].filename][detector]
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
    }


# ----------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit-per-language", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    import hashlib

    digest = hashlib.md5(args.zip.read_bytes()).hexdigest()
    print(f"CrossVul archive: {args.zip}  md5 {digest}"
          f"{'  (matches Zenodo)' if digest == EXPECTED_MD5 else '  (DOES NOT MATCH Zenodo)'}")

    from app.services.language_rules import LANGUAGE_RULES  # noqa: F401  (import check)

    started = time.time()
    pairs, tasks, skipped = load_tasks(args.zip, args.limit_per_language)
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
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
