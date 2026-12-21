"""Offline function extraction using the application's Tree-sitter CPG.

    python -m backend.ml.graphs.extraction INPUT.jsonl artifacts/cpg/run1
    python -m backend.ml.graphs.extraction TRAIN.jsonl artifacts/cpg/train --split train
    python -m backend.ml.graphs.extraction TRAIN.jsonl artifacts/shards/train --split train --shard-size 512 --resume
    python -m backend.ml.graphs.extraction INPUT.jsonl artifacts/cpg/statements --coarsen --prune

Use --language multilingual for rows with explicit language tags. The
default auto mode retains C/C++ grammar fallback for PrimeVul.
Input rows contain func, target and optionally idx and language. Results in
graphs.jsonl and failures.jsonl retain the one-based input line for joining
back to source. Supply split per row or via --split to write GraphRecord
objects. Their function_id comes from function_id, idx or "line:<number>"
within this input file. No source code is copied into failure records.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .coarsening import coarsen_cpg
from .pruning import GraphLimits, PruningReport, prune_cpg
from .schema import (
    FunctionGraph,
    FunctionId,
    GraphEdge,
    GraphNode,
    GraphRecord,
    LanguageMetadata,
    MaskedAnnotation,
    SourceSpan,
    Split,
)
from .shards import _ShardWriter

# The application uses the backend directory as its import root.
BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.language_registry import LANGUAGES, PRIMEVUL_LANGUAGES, grammar_for, normalize_language
from app.services.cpg_service import build_cpg
from app.services.parser_service import get_parser

_FUNCTION_ID = TypeAdapter(FunctionId)
_SPLIT = TypeAdapter(Split)


class ExtractionFailure(BaseModel):
    reason: str
    language: str | None = None
    detail: str | None = None


class ExtractedFunction(BaseModel):
    language: str
    graph: FunctionGraph
    pruning: PruningReport | None = None
    masked_annotations: tuple[MaskedAnnotation, ...] = ()
    language_metadata: LanguageMetadata | None = Field(default=None, exclude_if=lambda v: v is None)


# Only match known declaration positions. In particular, never strip an
# arbitrary capitalized identifier, a macro call or a preprocessor directive.
_ANNOTATIONS = (
    re.compile(rb"\A\s*(R_API|MONGO_EXPORT|DLLIMPORT)\s+(?=(?:const\s+)?\w+[\s*]+\w+\s*\()"),
    re.compile(rb"\A\s*static\s+(__init|__exit|av_cold)\s+(?=\w+\s+\w+\s*\()"),
    re.compile(rb"\A\s*static\s+\w+\s+(__init|__exit|av_cold|noinline)\s+(?=\w+\s*\()"),
    re.compile(rb"\b(?:void|char|int|long|short|size_t|u(?:8|16|32|64))\s+(__user)\s*\*\s*\w+"),
    re.compile(rb"\A\s*static\s+(noinline|av_always_inline)\s+void\s+\w+\s*\("),
    re.compile(rb"\A\s*(DLLEXPORT)\s+int\s+(DLLCALL)\s+\w+\s*\("),
    re.compile(rb"(?m)^[ \t]*unsigned[ \t]+int[ \t]+(av_unused)[ \t]+\w+[ \t]*;"),
    re.compile(rb"\bstruct[ \t]+\w+[ \t]+(__user)[ \t]*\*[ \t]*\w+"),
)


def _mask_annotations(source):
    edits = sorted(match.span(i) for pattern in _ANNOTATIONS for match in pattern.finditer(source)
                   for i in range(1, len(match.groups()) + 1))
    if not edits:
        return None
    masked = bytearray(source)
    for start, end in edits:
        masked[start:end] = b" " * (end - start)
    return bytes(masked), sorted(set(edits))


def _valid_recovery(root, edits):
    # Whitespace inside strings, comments, directives or expressions is not
    # a declaration annotation. Reject the entire retry in those cases.
    top = [n for n in root.named_children if n.type != "comment"]
    if len(top) != 1 or top[0].type != "function_definition":
        return False
    for start, end in edits:
        if end <= top[0].start_byte:  # leading DLLEXPORT
            continue
        owner = root.descendant_for_byte_range(start, end)
        if owner is None or owner.type not in {"function_definition", "parameter_declaration", "declaration"}:
            return False
    return True


def _syntax_error(root) -> str:
    """Locate the first parser recovery without copying source into the log."""
    pending = [root]
    while pending:
        node = pending.pop()
        if node.is_error or node.is_missing:
            row, column = node.start_point
            kind = "missing token" if node.is_missing else "syntax error"
            return f"{kind} at line {row + 1}, byte column {column + 1}"
        pending.extend(child for child in reversed(node.children) if child.has_error)
    return "syntax error or missing tokens"


def _single_function(root, spec):
    """Locate one named function, including methods within type declarations."""
    found = None
    stack = [root]
    while stack:
        node = stack.pop()
        if spec.is_graph_function(node):
            if found is not None:
                return None
            if spec.c_family:
                body = node.child_by_field_name("body")
                if body is None or body.is_missing:
                    return None
            found = node
            if not spec.c_family:
                continue  # Nested callbacks belong to the enclosing function.
        stack.extend(node.named_children)
    return found


def _to_graph(cpg, label):
    nodes = []
    for node in cpg["nodes"]:
        fields = {key: node[key] for key in ("start_byte", "end_byte", "start_line", "end_line")}
        span = None if all(value is None for value in fields.values()) else SourceSpan(**fields)
        nodes.append(GraphNode(id=node["id"], graph_type=node["graph_type"], type=node["type"], span=span))
    edges = [
        GraphEdge(source=edge["source"], target=edge["target"], type=edge["type"])
        for edge in cpg["edges"]
    ]
    return FunctionGraph(label=label, nodes=nodes, edges=edges)


def extract_function(
    code: str, language: str | None, label: int, *, coarsen: bool = False, limits: GraphLimits | None = None
) -> ExtractedFunction | ExtractionFailure:
    """Try all original grammars before a byte-preserving annotation retry."""
    if language is not None and not isinstance(language, str):
        return ExtractionFailure(reason="unsupported_language")
    language = normalize_language(language)
    if language not in (None, "auto") and language not in LANGUAGES:
        return ExtractionFailure(reason="unsupported_language", language=language)
    if not isinstance(code, str) or not code.strip():
        return ExtractionFailure(reason="empty_source", language=language)
    if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
        return ExtractionFailure(reason="invalid_label", language=language)

    grammars = PRIMEVUL_LANGUAGES if language in (None, "auto") else (language,)
    try:
        source = code.encode("utf-8")
    except UnicodeEncodeError:
        return ExtractionFailure(reason="invalid_encoding", language=language)

    failures = []
    # Enqueue retries only for grammars with syntax errors. Never repair a
    # failed graph validation or a clean parse with multiple definitions.
    attempts = [(grammar, source, ()) for grammar in grammars]
    for grammar, candidate, edits in attempts:
        spec = LANGUAGES[grammar]
        try:
            root = get_parser(grammar, code).parse(candidate).root_node
        except Exception as exc:
            failures.append(f"{grammar}: {type(exc).__name__}")
            continue
        if root.has_error:
            prefix = "annotation retry " if edits else ""
            failures.append(f"{prefix}{grammar}: {_syntax_error(root)}")
            if not edits and spec.c_family:
                retry = _mask_annotations(source)
                if retry:
                    attempts.append((grammar, *retry))
            continue
        if edits and not _valid_recovery(root, edits):
            failures.append(f"annotation retry {grammar}: unsafe declaration context")
            continue
        function = _single_function(root, spec)
        if function is None:
            failures.append(f"{grammar}: expected one complete function")
            continue
        try:
            metadata = None
            if not spec.c_family:
                metadata = LanguageMetadata(grammar=".".join(grammar_for(grammar, code)),
                                            function_type=function.type, data_flow=spec.data_flow)
            cpg = build_cpg(root) if spec.c_family else build_cpg(function, language=grammar)
            if not any(node["type"] == "FUNCTION_ENTRY" for node in cpg["nodes"]):
                return ExtractionFailure(reason="missing_cfg_entry", language=grammar)
            graph = _to_graph(cpg, label)
            if (edits or metadata) and (
                any(n.span and n.span.end_byte > len(source) for n in graph.nodes)
                or not any(n.type == "FUNCTION_EXIT" for n in graph.nodes)
            ):
                return ExtractionFailure(reason="invalid_graph", language=grammar,
                                         detail="invalid source spans or missing CFG exit")
            if coarsen:
                graph = coarsen_cpg(graph, preserve_cfg_anchors=metadata is not None)
            report = None
            if limits is not None:
                graph, report = prune_cpg(graph, limits)
            annotations = tuple(source[a:b].decode("ascii") for a, b in edits)
            return ExtractedFunction(language=grammar, graph=graph, pruning=report,
                                     masked_annotations=annotations, language_metadata=metadata)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False)[0]
            return ExtractionFailure(reason="invalid_graph", language=grammar, detail=error["msg"])
        except Exception as exc:
            return ExtractionFailure(reason="cpg_failure", language=grammar, detail=type(exc).__name__)
    return ExtractionFailure(reason="parse_failure", language=language, detail="; ".join(failures))


def _extract_row(row, identity, language, split, coarsen, limits):
    if not isinstance(row, dict):
        return ExtractionFailure(reason="invalid_record")
    if "function_id" in row or "idx" in row:
        try:
            function_id = _FUNCTION_ID.validate_python(row.get("function_id", row.get("idx")))
        except ValidationError:
            return ExtractionFailure(reason="invalid_function_id")
        if "idx" in row and "function_id" in row:
            return ExtractionFailure(reason="ambiguous_function_id")
        identity["idx"] = function_id

    if "split" in row:
        try:
            row_split = _SPLIT.validate_python(row["split"])
        except ValidationError:
            return ExtractionFailure(reason="invalid_split")
        if split is not None and split != row_split:
            return ExtractionFailure(reason="split_mismatch")
        split = row_split
    if split is not None:
        identity["split"] = split
        identity["function_id"] = identity.pop("idx", f"line:{identity['line']}")

    selected = row.get("language") if language in ("auto", "multilingual") else language
    # Preserve existing PrimeVul auto streams and their resumable membership.
    if (language == "auto" and isinstance(selected, str)
            and normalize_language(selected) not in ("auto", *PRIMEVUL_LANGUAGES)):
        return ExtractionFailure(reason="unsupported_language", language=normalize_language(selected))
    if language == "multilingual" and (not isinstance(selected, str) or normalize_language(selected) not in LANGUAGES):
        return ExtractionFailure(reason="unsupported_language")
    result = extract_function(row.get("func"), selected, row.get("target"), coarsen=coarsen, limits=limits)
    if split is None or isinstance(result, ExtractionFailure):
        return result
    return GraphRecord(**identity, language=result.language, graph=result.graph, pruning=result.pruning,
                       masked_annotations=result.masked_annotations, language_metadata=result.language_metadata)


def _decode_row(line):
    try:
        return json.loads(line)
    except (ValueError, RecursionError):
        return None


def extract_shards(
    source: Path, out_dir: Path, *, split: Split, shard_size: int = 1024,
    resume: bool = False, language: str = "auto", coarsen: bool = False,
    limits: GraphLimits | None = None,
) -> dict[str, int]:
    """Stream straight to indexed shards. Resume at the last full shard.

    Use sibling train/valid/test directories for cross-split ID checks.
    Without an explicit ID, hash the function bytes so different input files
    do not share an identity merely because their line numbers coincide.
    """
    with source.open("rb") as stream:
        options = {
            "mode": "extraction", "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            "language": language, "coarsen": coarsen, "limits": limits.model_dump() if limits else None,
        }
        if language not in ("auto", "c", "cpp"):
            options["multilingual_flow_version"] = 2
        writer = _ShardWriter(out_dir, split, shard_size, resume, options)
        saved = writer.state
        failed, truncated = saved.failed, saved.truncated
        line_number = saved.line
        stream.seek(saved.offset)
        writer.restore()
        if not writer.complete:
            with writer.files, (out_dir / "failures.jsonl").open("a+b") as log:
                if log.seek(0, 2) < saved.failure_bytes:
                    raise ValueError("truncated failure log")
                log.truncate(saved.failure_bytes)
                log.seek(saved.failure_bytes)

                def progress():
                    log.flush()
                    return dict(line=line_number, offset=stream.tell(), failure_bytes=log.tell(),
                                failed=failed, truncated=truncated)

                for line in stream:
                    line_number += 1
                    if not line.strip():
                        continue
                    row = _decode_row(line)
                    if (isinstance(row, dict) and "idx" not in row and "function_id" not in row
                            and isinstance(row.get("func"), str)):
                        code = row["func"].encode("utf-8", errors="surrogatepass")
                        row["function_id"] = "sha256:" + hashlib.sha256(code).hexdigest()
                    identity = {"line": line_number}
                    result = _extract_row(row, identity, language, split, coarsen, limits)
                    if isinstance(result, ExtractionFailure):
                        failed += 1
                        log.write((json.dumps({**identity, **result.model_dump()}) + "\n").encode())
                        continue
                    if result.pruning and result.pruning.truncated:
                        truncated += 1
                    if writer.add(result):
                        writer.commit(**progress())
                writer.finish(**progress())
        counts = {"extracted": writer.count, "failed": failed}
        if limits is not None:
            counts["truncated"] = truncated
        return counts


def extract_jsonl(
    source: Path, out_dir: Path, *, language: str = "auto", split: Split | None = None,
    coarsen: bool = False, limits: GraphLimits | None = None
) -> dict[str, int]:
    """Stream records into a fresh directory. Propagate I/O failures to the caller."""
    if split is not None:
        split = _SPLIT.validate_python(split)
    counts = {"extracted": 0, "failed": 0}
    if limits is not None:
        counts["truncated"] = 0
    with source.open("rb") as stream:
        out_dir.mkdir(parents=True, exist_ok=False)
        with (
            (out_dir / "graphs.jsonl").open("x", encoding="utf-8") as graphs,
            (out_dir / "failures.jsonl").open("x", encoding="utf-8") as failures,
        ):
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = _decode_row(line)
                identity = {"line": line_number}
                result = _extract_row(row, identity, language, split, coarsen, limits)
                if isinstance(result, ExtractionFailure):
                    output = failures
                    counts["failed"] += 1
                else:
                    output = graphs
                    counts["extracted"] += 1
                    if result.pruning and result.pruning.truncated:
                        counts["truncated"] += 1
                record = result.model_dump(mode="json", exclude={"pruning"} if limits is None else set())
                output.write(json.dumps({**identity, **record}) + "\n")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--language", type=normalize_language,
                        choices=("auto", "multilingual", *LANGUAGES), default="auto")
    parser.add_argument("--split", choices=("train", "valid", "test"))
    parser.add_argument("--shard-size", type=int, help="Write indexed shards of this many graphs per file")
    parser.add_argument("--resume", action="store_true", help="Resume a sharded run with the same options")
    parser.add_argument("--coarsen", action="store_true", help="Collapse AST detail to statement-level nodes")
    parser.add_argument("--prune", action="store_true", help="Limit each graph to 512 nodes and 2048 edges by default")
    parser.add_argument("--max-nodes", type=int, help="Override node budget and enable pruning")
    parser.add_argument("--max-edges", type=int, help="Override edge budget and enable pruning")
    args = parser.parse_args()
    overrides = {key: vars(args)[key] for key in ("max_nodes", "max_edges") if vars(args)[key] is not None}
    try:
        limits = GraphLimits(**overrides) if args.prune or overrides else None
    except ValidationError as exc:
        parser.error(str(exc))
    options = dict(language=args.language, split=args.split, coarsen=args.coarsen, limits=limits)
    if args.shard_size is not None or args.resume:
        if not args.split or args.shard_size is None or args.shard_size < 1:
            parser.error("sharded extraction requires --split and a positive --shard-size")
        counts = extract_shards(args.source, args.out_dir, shard_size=args.shard_size, resume=args.resume, **options)
    else:
        counts = extract_jsonl(args.source, args.out_dir, **options)
    print(json.dumps(counts))
