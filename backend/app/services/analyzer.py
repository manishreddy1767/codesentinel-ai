import re

from app.language_registry import analysis_capabilities, detect_language, normalize_language
from app.services.confidence_service import assign_confidence
from app.services.cpg_service import build_cpg
from app.services.cpg_vulnerability_service import link_vulnerabilities_to_cpg
from app.services.deduplication_service import deduplicate_vulnerabilities
from app.services.parser_service import get_parser
from app.services.risk_service import calculate_security_risk
from app.services.taint_service import detect_taint_flows
from app.services.vulnerability_service import detect_vulnerabilities


def comments(cpg):
    for node in cpg["nodes"]:
        if node["graph_type"] == "AST" and node["type"] in {
            "comment", "line_comment", "block_comment", "multiline_comment",
        }:
            yield node


def _mask_nodes(code, nodes):
    # Preserve UTF-8 offsets and line numbers used by the original graph.
    source = bytearray(code, "utf-8")
    for node in nodes:
        start, end = node["start_byte"], node["end_byte"]
        source[start:end] = re.sub(rb"[^\r\n]", b" ", source[start:end])
    return source.decode("utf-8")


def _filter_literal_calls(code, cpg, findings):
    # Only validate the call site. Rules such as scanf and secret detection
    # still need the original string contents when evaluating arguments.
    literals = (
        node for node in cpg["nodes"]
        if node["graph_type"] == "AST" and node["type"] in {"string_literal", "raw_string_literal", "char_literal"}
    )
    lines = _mask_nodes(code, literals).splitlines()
    for finding in findings:
        if finding["type"] in {"RULE_BASED", "FORMAT_STRING", "TAINT_FLOW"}:
            name = finding.get("function") or finding.get("sink")
            if name and not re.search(rf"\b{re.escape(name)}\s*\(", lines[finding["line"] - 1]):
                continue
        yield finding


def analyze_code(code: str, language: str | None = None):
    """
    Main CodeSentinel AI analysis pipeline.

    Steps:
    1. Detect language
    2. Parse source code
    3. Build Code Property Graph
    4. Detect rule-based vulnerabilities
    5. Detect taint-flow vulnerabilities
    6. Remove duplicate findings
    7. Assign confidence scores
    8. Link vulnerabilities to CPG nodes
    9. Calculate security risk
    """

    if not code or not code.strip():
        raise ValueError("Code cannot be empty.")
    if "\x00" in code:
        raise ValueError("Source contains NUL bytes. Submit UTF-8 text.")

    # Detect language automatically if needed
    language = normalize_language(language)
    if language in (None, "auto"):
        language = detect_language(code)

    # Get Tree-sitter parser
    parser = get_parser(language, code)

    if parser is None:
        raise ValueError(
            f"Unsupported language: {language}"
        )

    # Parse source code
    tree = parser.parse(
        bytes(code, "utf-8")
    )

    # Build Code Property Graph
    try:
        cpg = build_cpg(tree.root_node, language=language)
    except RecursionError as error:
        raise ValueError("Source nesting exceeds the analyzer's supported depth.") from error

    capabilities = analysis_capabilities(language)
    if tree.root_node.has_error:
        capabilities["parse_warning"] = "Syntax errors detected. Findings and the static score may be incomplete."
    code = _mask_nodes(code, comments(cpg))

    # Rule-based vulnerability detection
    vulnerabilities = detect_vulnerabilities(
        code,
        language,
    )

    # Taint-flow vulnerability detection
    taint_vulnerabilities = detect_taint_flows(
        code,
        language,
    )

    vulnerabilities.extend(
        taint_vulnerabilities
    )
    if language in {"c", "cpp"} and vulnerabilities:
        vulnerabilities = list(_filter_literal_calls(code, cpg, vulnerabilities))

    # Remove duplicate findings
    vulnerabilities = deduplicate_vulnerabilities(
        vulnerabilities
    )

    # Assign confidence scores
    vulnerabilities = assign_confidence(
        vulnerabilities
    )

    # Link vulnerabilities to relevant CPG nodes
    vulnerabilities = link_vulnerabilities_to_cpg(
        vulnerabilities,
        cpg,
    )

    # Calculate overall security risk
    # A second finding on the same line can also quote the credential.
    secret_lines = {v["line"] for v in vulnerabilities if v["type"] == "HARDCODED_SECRET"}
    for finding in vulnerabilities:
        if finding.get("line") in secret_lines:
            finding["code"] = "[redacted credential line]"

    security_risk = calculate_security_risk(
        vulnerabilities
    )

    vulnerability_summary = {
        "total": len(vulnerabilities),
        "severity_counts": security_risk[
            "severity_counts"
        ],
    }

    return {
        "language": language,
        "capabilities": capabilities,
        "cpg": cpg,
        "vulnerabilities": vulnerabilities,
        "vulnerability_summary": vulnerability_summary,
        "security_risk": security_risk,
    }
