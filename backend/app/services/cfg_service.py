"""
Statement-level Control Flow Graph (CFG) construction.

Language-aware over the five tree-sitter grammars the analyzer supports:
C, C++, Java, JavaScript and Python. The previous implementation was written
against the C grammar only (`compound_statement`, `else_clause`,
`function_definition`); Java and JavaScript functions were never recognised
and produced an empty CFG, and Python bodies were emitted as opaque `block`
nodes with their `else`/`elif` branches dropped.

Output format (unchanged, consumed by `cpg_service`)
---------------------------------------------------
    {"nodes": [{id, type, start_line, end_line, start_byte, end_byte, text}],
     "edges": [{source, target, type}]}

Synthetic node types: FUNCTION_ENTRY, FUNCTION_EXIT, MODULE_ENTRY,
MODULE_EXIT, IF_CONDITION, IF_MERGE, WHILE_CONDITION, WHILE_EXIT,
DO_CONDITION, DO_EXIT, FOR_INITIALIZER, FOR_CONDITION, FOR_UPDATE, FOR_EXIT,
BREAK, CONTINUE, TRY, TRY_MERGE. Any other statement keeps its tree-sitter
type (e.g. `expression_statement`, `return_statement`).

Edge types: CFG (sequential), CFG_TRUE, CFG_FALSE, CFG_LOOP_BACK,
CFG_BREAK, CFG_CONTINUE, CFG_RETURN, CFG_THROW, CFG_EXCEPTION.

Supported constructs: sequences; if / else if / elif / else; while; do-while;
C-style for (including `for(;;)`); range-style for (Python `for`, Java
enhanced for, JavaScript for-in/of); break; continue; return; throw/raise;
try/catch/except/finally (handlers are modelled as alternative paths from the
TRY node, not as edges from every statement that could raise).

Known limitations: `switch` is a single opaque statement node; `goto`,
labelled break/continue and Python loop `else` clauses are not modelled.
"""

from __future__ import annotations

FUNCTION_TYPES = {
    "function_definition",          # C, C++, Python
    "method_declaration",           # Java
    "constructor_declaration",      # Java
    "function_declaration",         # JavaScript
    "generator_function_declaration",
    "function_expression",
    "function",                     # older tree-sitter-javascript
    "arrow_function",
    "method_definition",
    "lambda_expression",            # Java
}

# Roots whose top-level statements execute when the file runs. C, C++ and
# Java have no top-level executable statements.
SCRIPT_ROOTS = {"module", "program"}

BLOCK_TYPES = {"compound_statement", "block", "statement_block"}

NON_STATEMENTS = {
    "comment", "line_comment", "block_comment", "{", "}", ":", ";",
    # JavaScript reports empty for-clauses, e.g. `for(;;)`, as empty_statement.
    "empty_statement",
}

RETURN_TYPES = {"return_statement"}
THROW_TYPES = {"throw_statement", "raise_statement"}
FOR_RANGE_TYPES = {"for_in_statement", "enhanced_for_statement"}


def build_cfg(root_node):
    nodes: list[dict] = []
    edges: list[dict] = []

    # ------------------------------------------------------------------ #
    def create_node(ast_node=None, node_type=None, text=None):
        node_id = len(nodes)
        nodes.append(
            {
                "id": node_id,
                "type": node_type or (ast_node.type if ast_node is not None else "UNKNOWN"),
                "start_line": ast_node.start_point[0] + 1 if ast_node is not None else None,
                "end_line": ast_node.end_point[0] + 1 if ast_node is not None else None,
                "start_byte": ast_node.start_byte if ast_node is not None else None,
                "end_byte": ast_node.end_byte if ast_node is not None else None,
                "text": (
                    text
                    if text is not None
                    else ast_node.text.decode("utf-8", errors="ignore")
                    if ast_node is not None
                    else ""
                ),
            }
        )
        return node_id

    def add_edge(source, target, edge_type="CFG"):
        edges.append({"source": source, "target": target, "type": edge_type})

    def connect(preds, target):
        """`preds` is a list of (node_id, edge_type) pending exits."""
        for source, edge_type in preds:
            add_edge(source, target, edge_type)

    # ------------------------------------------------------------------ #
    def statements_of(node):
        """The statement list for a body, whatever shape it has."""

        if node is None:
            return []
        if node.type in BLOCK_TYPES:
            return [c for c in node.named_children if c.type not in NON_STATEMENTS]
        if node.type in NON_STATEMENTS:
            return []
        return [node]

    def clause_body(clause):
        """Body of an else/elif/except/catch/finally clause."""

        body = clause.child_by_field_name("body") or clause.child_by_field_name("consequence")
        if body is not None:
            return body
        named = [c for c in clause.named_children if c.type not in NON_STATEMENTS]
        # Python except_clause: `except E as e:` -> last named child is the block.
        blocks = [c for c in named if c.type in BLOCK_TYPES]
        if blocks:
            return blocks[-1]
        return named[-1] if named else None

    def field(node, *names):
        for name in names:
            child = node.child_by_field_name(name)
            # JavaScript reports an empty for-condition as a ';' node.
            if child is not None and child.type not in NON_STATEMENTS:
                return child
        return None

    # ------------------------------------------------------------------ #
    def process_statements(statements, preds, ctx):
        for statement in statements:
            if not preds:
                break  # unreachable code after return/break/throw
            preds = process_statement(statement, preds, ctx)
        return preds

    def process_statement(stmt, preds, ctx):
        kind = stmt.type

        if kind in BLOCK_TYPES:
            return process_statements(statements_of(stmt), preds, ctx)
        if kind == "if_statement":
            return process_if(stmt, preds, ctx)
        if kind == "while_statement":
            return process_while(stmt, preds, ctx)
        if kind == "do_statement":
            return process_do(stmt, preds, ctx)
        if kind == "for_statement" and stmt.child_by_field_name("right") is not None:
            return process_for_range(stmt, preds, ctx)   # Python for
        if kind == "for_statement":
            return process_for(stmt, preds, ctx)
        if kind in FOR_RANGE_TYPES:
            return process_for_range(stmt, preds, ctx)
        if kind == "try_statement":
            return process_try(stmt, preds, ctx)

        if kind == "break_statement":
            node = create_node(stmt, "BREAK")
            connect(preds, node)
            if ctx.get("break") is not None:
                ctx["break_sources"].append(node)
            return []
        if kind == "continue_statement":
            node = create_node(stmt, "CONTINUE")
            connect(preds, node)
            if ctx.get("continue") is not None:
                add_edge(node, ctx["continue"], "CFG_CONTINUE")
            return []

        node = create_node(stmt)
        connect(preds, node)

        if kind in RETURN_TYPES:
            add_edge(node, ctx["exit"], "CFG_RETURN")
            return []
        if kind in THROW_TYPES:
            target = ctx.get("handler", ctx["exit"])
            add_edge(node, target, "CFG_THROW")
            return []
        return [(node, "CFG")]

    # ------------------------------------------------------------------ #
    def process_if(stmt, preds, ctx):
        condition = create_node(field(stmt, "condition") or stmt, "IF_CONDITION")
        connect(preds, condition)

        exits = process_branch(field(stmt, "consequence"), condition, "CFG_TRUE", ctx)

        alternatives = stmt.children_by_field_name("alternative")
        false_from = condition

        if not alternatives:
            exits.append((condition, "CFG_FALSE"))

        for index, alternative in enumerate(alternatives):
            if alternative.type == "elif_clause":
                elif_condition = create_node(
                    alternative.child_by_field_name("condition") or alternative,
                    "IF_CONDITION",
                )
                add_edge(false_from, elif_condition, "CFG_FALSE")
                exits += process_branch(
                    alternative.child_by_field_name("consequence"),
                    elif_condition, "CFG_TRUE", ctx,
                )
                false_from = elif_condition
                if index == len(alternatives) - 1:
                    exits.append((elif_condition, "CFG_FALSE"))
                continue

            body = clause_body(alternative) if alternative.type == "else_clause" else alternative
            exits += process_branch(body, false_from, "CFG_FALSE", ctx)

        if not exits:
            return []
        merge = create_node(None, "IF_MERGE", "")
        connect(exits, merge)
        return [(merge, "CFG")]

    def process_branch(body, source, edge_type, ctx):
        statements = statements_of(body)
        if not statements:
            return [(source, edge_type)]
        return process_statements(statements, [(source, edge_type)], ctx)

    # ------------------------------------------------------------------ #
    def loop_ctx(ctx, continue_target):
        return {**ctx, "continue": continue_target, "break": True, "break_sources": []}

    def finish_loop(inner, exit_type, exit_preds):
        """Create the loop exit node and route break statements to it."""
        if not exit_preds and not inner["break_sources"]:
            return []  # infinite loop with no break: nothing falls through
        exit_node = create_node(None, exit_type, "")
        connect(exit_preds, exit_node)
        for source in inner["break_sources"]:
            add_edge(source, exit_node, "CFG_BREAK")
        return [(exit_node, "CFG")]

    def process_while(stmt, preds, ctx):
        condition = create_node(field(stmt, "condition") or stmt, "WHILE_CONDITION")
        connect(preds, condition)

        inner = loop_ctx(ctx, condition)
        body_exits = process_branch(field(stmt, "body"), condition, "CFG_TRUE", inner)
        for source, _ in body_exits:
            add_edge(source, condition, "CFG_LOOP_BACK")

        return finish_loop(inner, "WHILE_EXIT", [(condition, "CFG_FALSE")])

    def process_do(stmt, preds, ctx):
        condition_ast = field(stmt, "condition") or stmt
        # The condition node is created first so `continue` can target it.
        condition = create_node(condition_ast, "DO_CONDITION")
        inner = loop_ctx(ctx, condition)

        statements = statements_of(field(stmt, "body"))
        if statements:
            first_id = len(nodes)
            body_exits = process_statements(statements, preds, inner)
            connect(body_exits, condition)
            # Back edge to the first node the body created.
            add_edge(condition, first_id, "CFG_LOOP_BACK")
        else:
            connect(preds, condition)
            add_edge(condition, condition, "CFG_LOOP_BACK")

        return finish_loop(inner, "DO_EXIT", [(condition, "CFG_FALSE")])

    def process_for(stmt, preds, ctx):
        initializer = field(stmt, "initializer", "init")
        condition_ast = field(stmt, "condition")
        update_ast = field(stmt, "update", "increment")

        if initializer is not None:
            init = create_node(initializer, "FOR_INITIALIZER")
            connect(preds, init)
            preds = [(init, "CFG")]

        condition = create_node(condition_ast or stmt, "FOR_CONDITION",
                                None if condition_ast is not None else "")
        connect(preds, condition)

        update = create_node(update_ast, "FOR_UPDATE") if update_ast is not None else None
        inner = loop_ctx(ctx, update if update is not None else condition)

        body_exits = process_branch(field(stmt, "body"), condition, "CFG_TRUE", inner)
        if update is not None:
            connect(body_exits, update)
            add_edge(update, condition, "CFG_LOOP_BACK")
        else:
            for source, _ in body_exits:
                add_edge(source, condition, "CFG_LOOP_BACK")

        # `for(;;)` has no condition: the only way out is break.
        exit_preds = [(condition, "CFG_FALSE")] if condition_ast is not None else []
        return finish_loop(inner, "FOR_EXIT", exit_preds)

    def process_for_range(stmt, preds, ctx):
        iterable = field(stmt, "right", "value") or stmt
        condition = create_node(iterable, "FOR_CONDITION")
        connect(preds, condition)

        inner = loop_ctx(ctx, condition)
        body_exits = process_branch(field(stmt, "body"), condition, "CFG_TRUE", inner)
        for source, _ in body_exits:
            add_edge(source, condition, "CFG_LOOP_BACK")

        return finish_loop(inner, "FOR_EXIT", [(condition, "CFG_FALSE")])

    # ------------------------------------------------------------------ #
    def process_try(stmt, preds, ctx):
        try_node = create_node(stmt, "TRY", "try")
        connect(preds, try_node)

        handlers, finalizer = [], None
        for child in stmt.named_children:
            if child.type in {"catch_clause", "except_clause"}:
                handlers.append(child)
            elif child.type == "finally_clause":
                finalizer = child

        exits = process_branch(field(stmt, "body"), try_node, "CFG", ctx)
        for handler in handlers:
            exits += process_branch(clause_body(handler), try_node, "CFG_EXCEPTION", ctx)

        if finalizer is not None:
            # Every path, normal or exceptional, runs the finally block.
            merge = create_node(None, "TRY_MERGE", "")
            connect(exits or [(try_node, "CFG_EXCEPTION")], merge)
            return process_branch(clause_body(finalizer), merge, "CFG", ctx)

        if not exits:
            return []
        merge = create_node(None, "TRY_MERGE", "")
        connect(exits, merge)
        return [(merge, "CFG")]

    # ------------------------------------------------------------------ #
    def process_function(function_node):
        body = function_node.child_by_field_name("body")
        if body is None:
            return  # declaration without a body (C prototype, abstract method)

        entry = create_node(function_node, "FUNCTION_ENTRY")
        exit_node = create_node(None, "FUNCTION_EXIT", "")
        ctx = {"exit": exit_node}

        if body.type in BLOCK_TYPES:
            exits = process_statements(statements_of(body), [(entry, "CFG")], ctx)
        else:
            # Expression-bodied arrow function / lambda: the body is the result.
            node = create_node(body)
            add_edge(entry, node)
            exits = [(node, "CFG")]

        connect(exits, exit_node)

    def process_module(root):
        statements = [
            c for c in root.named_children
            if c.type not in NON_STATEMENTS
            and c.type not in FUNCTION_TYPES
            and c.type not in {"class_definition", "class_declaration",
                               "decorated_definition", "import_statement",
                               "import_from_statement", "future_import_statement"}
        ]
        if not statements:
            return

        entry = create_node(root, "MODULE_ENTRY", "<module>")
        exit_node = create_node(None, "MODULE_EXIT", "")
        exits = process_statements(statements, [(entry, "CFG")], {"exit": exit_node})
        connect(exits, exit_node)

    def traverse(node):
        if node.type in FUNCTION_TYPES:
            process_function(node)
        for child in node.children:
            traverse(child)

    if root_node.type in SCRIPT_ROOTS:
        process_module(root_node)
    traverse(root_node)

    return {"nodes": nodes, "edges": edges}
