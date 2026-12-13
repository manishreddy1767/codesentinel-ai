"""Offline C/C++ function extraction using the application's Tree-sitter CPG.

    python -m backend.ml.graphs.extraction INPUT.jsonl artifacts/cpg/run1
    python -m backend.ml.graphs.extraction INPUT.jsonl artifacts/cpg/statements --coarsen --prune

Input rows contain func, target and optionally idx and language. Results in
graphs.jsonl and failures.jsonl retain the one-based input line for joining
back to source. No source code is copied into failure records.
"""

import argparse
import json
import sys
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .coarsening import coarsen_cpg
from .pruning import GraphLimits, PruningReport, prune_cpg
from .schema import FunctionGraph, GraphEdge, GraphNode, SourceSpan

# The application uses the backend directory as its import root.
BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.language_registry import normalize_language
from app.services.cpg_service import build_cpg
from app.services.parser_service import get_parser


class ExtractionFailure(BaseModel):
    reason: str
    language: str | None = None
    detail: str | None = None


class ExtractedFunction(BaseModel):
    language: str
    graph: FunctionGraph
    pruning: PruningReport | None = None


def _single_function(root) -> bool:
    """Allow C++ namespaces/templates but reject prototypes and multi-function inputs."""
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            body = node.child_by_field_name("body")
            if body is None or body.is_missing:
                return False
            count += 1
            if count > 1:
                return False
        stack.extend(node.named_children)
    return count == 1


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
    """Parse the original bytes without repairs. Auto mode prefers C for ambiguous syntax."""
    if language is not None and not isinstance(language, str):
        return ExtractionFailure(reason="unsupported_language")
    language = normalize_language(language)
    if language not in (None, "auto", "c", "cpp"):
        return ExtractionFailure(reason="unsupported_language", language=language)
    if not isinstance(code, str) or not code.strip():
        return ExtractionFailure(reason="empty_source", language=language)
    if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
        return ExtractionFailure(reason="invalid_label", language=language)

    grammars = ("c", "cpp") if language in (None, "auto") else (language,)
    try:
        source = code.encode("utf-8")
    except UnicodeEncodeError:
        return ExtractionFailure(reason="invalid_encoding", language=language)

    failures = []
    for grammar in grammars:
        try:
            root = get_parser(grammar, code).parse(source).root_node
        except Exception as exc:
            failures.append(f"{grammar}: {type(exc).__name__}")
            continue
        if root.has_error:
            failures.append(f"{grammar}: syntax error or missing tokens")
            continue
        if not _single_function(root):
            failures.append(f"{grammar}: expected one complete function")
            continue
        try:
            cpg = build_cpg(root)
            if not any(node["type"] == "FUNCTION_ENTRY" for node in cpg["nodes"]):
                return ExtractionFailure(reason="missing_cfg_entry", language=grammar)
            graph = _to_graph(cpg, label)
            if coarsen:
                graph = coarsen_cpg(graph)
            report = None
            if limits is not None:
                graph, report = prune_cpg(graph, limits)
            return ExtractedFunction(language=grammar, graph=graph, pruning=report)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False)[0]
            return ExtractionFailure(reason="invalid_graph", language=grammar, detail=error["msg"])
        except Exception as exc:
            return ExtractionFailure(reason="cpg_failure", language=grammar, detail=type(exc).__name__)
    return ExtractionFailure(reason="parse_failure", language=language, detail="; ".join(failures))


def extract_jsonl(
    source: Path, out_dir: Path, *, language: str = "auto", coarsen: bool = False, limits: GraphLimits | None = None
) -> dict[str, int]:
    """Stream records into a fresh directory. Propagate I/O failures to the caller."""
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
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    row = None
                identity = {"line": line_number}
                if isinstance(row, dict):
                    if type(row.get("idx")) in (int, str):
                        identity["idx"] = row["idx"]
                    selected = row.get("language") if language == "auto" else language
                    result = extract_function(
                        row.get("func"), selected, row.get("target"), coarsen=coarsen, limits=limits
                    )
                else:
                    result = ExtractionFailure(reason="invalid_record")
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
    parser.add_argument("--language", choices=("auto", "c", "cpp"), default="auto")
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
    print(json.dumps(extract_jsonl(
        args.source, args.out_dir, language=args.language, coarsen=args.coarsen, limits=limits
    )))
