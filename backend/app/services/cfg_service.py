"""
Statement-level Control Flow Graph (CFG) construction.

Language-aware over the thirteen tree-sitter grammars the analyzer supports:
C, C++, Java, JavaScript, TypeScript, Python, Go, Rust, C#, PHP, Ruby,
Kotlin and Swift.

The grammars disagree on names and structure, so every construct is
recognised by a set of node types and read through accessors that fall back
to the child's *position* when a grammar gives it no field name (Kotlin and
Swift expose few fields; PHP `foreach` and Ruby `begin` expose none for the
parts used here).

Output format (unchanged, consumed by `cpg_service`)
---------------------------------------------------
    {"nodes": [{id, type, start_line, end_line, start_byte, end_byte, text}],
     "edges": [{source, target, type}]}

Synthetic node types: FUNCTION_ENTRY, FUNCTION_EXIT, MODULE_ENTRY,
MODULE_EXIT, IF_CONDITION, IF_MERGE, WHILE_CONDITION, WHILE_EXIT,
DO_CONDITION, DO_EXIT, FOR_INITIALIZER, FOR_CONDITION, FOR_UPDATE, FOR_EXIT,
SWITCH_CONDITION, CASE, DEFAULT, SWITCH_EXIT, GOTO, LABEL, BREAK, CONTINUE, TRY, TRY_MERGE.
Any other statement keeps its tree-sitter
type (e.g. `expression_statement`, `return_statement`).

Edge types: CFG (sequential), CFG_TRUE, CFG_FALSE, CFG_LOOP_BACK,
CFG_BREAK, CFG_CONTINUE, CFG_RETURN, CFG_THROW, CFG_EXCEPTION,
CFG_CASE, CFG_DEFAULT, CFG_FALLTHROUGH, CFG_GOTO.

Supported constructs: sequences; if / else if / elif / elsif / else (and Ruby
`unless`, modifier `if`, Swift `guard`); while / until; do-while and
repeat-while; C-style for (including `for(;;)` and Go's three `for` forms);
range-style for (Python, Java, JS/TS, C#, PHP foreach, Rust, Ruby, Kotlin,
Swift, Go `range`); Rust `loop`; break; continue / Ruby `next`; return;
throw / raise; try / catch / except / rescue / finally / ensure, and Swift
`do`/`catch` (handlers are modelled as alternative paths from the TRY node,
not as edges from every statement that could raise).

Known limitations: outside C/C++, `switch` / `match` / `when` / `case` are single opaque
statement nodes. Only direct jumps to named labels in C/C++, Go, C# and PHP
are resolved. Labelled break/continue and Python loop `else`
clauses are not modelled; Go `panic` and Ruby `raise` without parentheses
are only recognised in their common call forms.
"""

from __future__ import annotations

from app.language_registry import FUNCTION_SCOPE_TYPES

FUNCTION_TYPES = set(FUNCTION_SCOPE_TYPES)

# Roots whose top-level statements execute when the file runs.
SCRIPT_ROOTS = {"module", "program", "source_file"}

# Top-level children of a script root that are declarations, not code that
# runs in order.
DECLARATION_TYPES = {
    "class_definition", "class_declaration", "decorated_definition",
    "import_statement", "import_from_statement", "future_import_statement",
    "package_clause", "import_declaration", "type_declaration",
    "const_declaration", "var_declaration",
    "use_declaration", "struct_item", "enum_item", "impl_item", "trait_item",
    "mod_item", "const_item", "static_item", "type_item", "attribute_item",
    "macro_definition", "extern_crate_declaration",
    "package_header", "import_list", "import_header", "object_declaration",
    "protocol_declaration", "typealias_declaration", "shebang_line",
    "php_tag", "text", "namespace_definition", "namespace_use_declaration",
    "interface_declaration", "trait_declaration", "enum_declaration",
    "class", "module",
}

BLOCK_TYPES = {
    "compound_statement", "block", "statement_block",
    "statement_list",                              # Go
    "statements", "function_body",                 # Swift, Kotlin
    "body_statement", "then", "do", "block_body",  # Ruby
    "ensure", "else",                              # Ruby: statements directly
}

NON_STATEMENTS = {
    "comment", "line_comment", "block_comment", "multiline_comment",
    "{", "}", ":", ";",
    # JavaScript reports empty for-clauses, e.g. `for(;;)`, as empty_statement.
    "empty_statement",
    "label",
}

IF_TYPES = {
    "if_statement", "if_expression", "if", "unless", "elsif",
    "if_modifier", "unless_modifier", "guard_statement",
}
WHILE_TYPES = {
    "while_statement", "while_expression", "while", "until",
    "while_modifier", "until_modifier",
}
INFINITE_LOOP_TYPES = {"loop_expression"}  # Rust `loop`
DO_TYPES = {"do_statement", "do_while_statement", "repeat_while_statement"}
FOR_RANGE_TYPES = {
    "for_in_statement", "enhanced_for_statement", "foreach_statement", "for_range_loop",
    "for_expression", "for",
}
TRY_TYPES = {"try_statement", "try_with_resources_statement", "try_expression", "begin"}
HANDLER_TYPES = {"catch_clause", "except_clause", "catch_block", "rescue"}
FINALLY_TYPES = {"finally_clause", "finally_block", "ensure"}

RETURN_TYPES = {"return_statement", "return_expression", "return"}
THROW_TYPES = {"throw_statement", "raise_statement", "throw_expression"}
BREAK_TYPES = {"break_statement", "break_expression", "break"}
CONTINUE_TYPES = {"continue_statement", "continue_expression", "next"}

# Rust wraps control flow in expression_statement.
CONTROL_TYPES = (
    IF_TYPES | WHILE_TYPES | INFINITE_LOOP_TYPES | DO_TYPES | FOR_RANGE_TYPES
    | TRY_TYPES | RETURN_TYPES | THROW_TYPES | BREAK_TYPES | CONTINUE_TYPES
    | {"for_statement"}
)

# Body-like children found by position when there is no `body` field.
# Swift's `else` is a keyword node between blocks, never a body.
BODY_LIKE = (BLOCK_TYPES | {"function_body"}) - {"else"}


def _text(node) -> str:
    return node.text.decode("utf-8", errors="ignore")


def _jump_kind(stmt) -> str | None:
    """'return' / 'throw' / 'break' / 'continue' for a statement, or None."""

    kind = stmt.type
    if kind in RETURN_TYPES:
        return "return"
    if kind in THROW_TYPES:
        return "throw"
    if kind in BREAK_TYPES:
        return "break"
    if kind in CONTINUE_TYPES:
        return "continue"
    if kind == "control_transfer_statement":  # Swift
        first = _text(stmt).split(None, 1)[0] if _text(stmt).strip() else ""
        return {"return": "return", "throw": "throw", "break": "break",
                "continue": "continue"}.get(first)
    if kind == "jump_expression":  # Kotlin (some grammar versions)
        first = _text(stmt).split("@", 1)[0].split(None, 1)[0]
        return {"return": "return", "throw": "throw", "break": "break",
                "continue": "continue"}.get(first)
    if kind == "identifier" and _text(stmt) in {"break", "continue"}:
        return _text(stmt)  # Kotlin grammar parses bare break/continue so
    if kind == "call":  # Ruby `raise ...`
        method = stmt.child_by_field_name("method")
        if method is not None and _text(method) == "raise" and stmt.child_by_field_name("receiver") is None:
            return "throw"
    if kind == "expression_statement":  # Go `panic(...)`
        call = stmt.named_children[0] if stmt.named_child_count == 1 else None
        if call is not None and call.type == "call_expression":
            callee = call.child_by_field_name("function")
            if callee is not None and callee.type == "identifier" and _text(callee) == "panic":
                return "throw"
    return None


def build_cfg(root_node, *, language: str | None = None):
    # Several grammars share program/source_file roots but use labels for
    # other constructs (e.g. JavaScript labelled loops).
    # Standalone function subtrees lack the file's package clause or PHP tag.
    is_php = language == "php" or (
        root_node.type == "program" and any(c.type == "php_tag" for c in root_node.named_children)
    )
    is_go = language == "go" or (
        root_node.type == "source_file" and any(c.type == "package_clause" for c in root_node.named_children)
    )
    supports_goto = (
        root_node.type in {"translation_unit", "compilation_unit"} or language == "csharp" or is_go or is_php
    )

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
                    else _text(ast_node)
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
    def named(node):
        return [c for c in node.named_children if c.type not in NON_STATEMENTS]

    def unnamed_field_children(node):
        """Named children that have no field name (positional parts)."""
        out = []
        for index, child in enumerate(node.children):
            if child.is_named and child.type not in NON_STATEMENTS and node.field_name_for_child(index) is None:
                out.append(child)
        return out

    def statements_of(node):
        """The statement list for a body, whatever shape it has."""

        if node is None:
            return []
        if node.type in BLOCK_TYPES:
            out = []
            for child in named(node):
                # Go block -> statement_list; Kotlin function_body -> block.
                if child.type in BLOCK_TYPES and node.type in {"block", "function_body"}:
                    out += statements_of(child)
                else:
                    out.append(child)
            return out
        if node.type in NON_STATEMENTS:
            return []
        return [node]

    def bodies(node):
        """Body-like children by position (grammars without a body field)."""
        return [c for c in named(node) if c.type in BODY_LIKE]

    def clause_body(clause):
        """Body of an else/elif/except/catch/rescue/finally clause."""

        if clause.type in BLOCK_TYPES or clause.type == "else":
            return clause  # Ruby `else` / `ensure`: statements directly
        body = clause.child_by_field_name("body") or clause.child_by_field_name("consequence")
        if body is not None:
            return body
        found = bodies(clause)
        if found:
            return found[-1]
        items = named(clause)
        return items[-1] if items else None

    def field(node, *names):
        for name in names:
            child = node.child_by_field_name(name)
            # JavaScript reports an empty for-condition as a ';' node.
            if child is not None and child.type not in NON_STATEMENTS:
                return child
        return None

    def loop_body(stmt):
        body = field(stmt, "body")
        if body is not None:
            return body
        found = bodies(stmt)
        return found[-1] if found else None

    # ------------------------------------------------------------------ #
    def process_statements(statements, preds, ctx):
        for statement in statements:
            if not preds and "labels" not in ctx:
                break  # unreachable code after return/break/throw
            preds = process_statement(statement, preds, ctx)
        return preds

    def process_statement(stmt, preds, ctx):
        kind = stmt.type
        if root_node.type == "translation_unit" and kind in {
            "preproc_if", "preproc_ifdef", "preproc_elif", "preproc_elifdef", "preproc_else",
        }:
            # Without a build configuration each compile-time arm is possible.
            condition = field(stmt, "condition", "name")
            alternative = field(stmt, "alternative")
            body = [n for n in named(stmt) if n != condition and n != alternative]
            if kind == "preproc_else":
                return process_statements(body, preds, ctx)
            branch = create_node(condition or stmt, "IF_CONDITION")
            connect(preds, branch)
            exits = process_statements(body, [(branch, "CFG_TRUE")], ctx)
            other = [(branch, "CFG_FALSE")]
            exits += process_statement(alternative, other, ctx) if alternative else other
            if not exits:
                return []
            merge = create_node(None, "IF_MERGE", "")
            connect(exits, merge)
            return [(merge, "CFG")]

        if kind == "attributed_statement" and root_node.type == "translation_unit":
            body = [child for child in named(stmt) if child.type != "attribute_declaration"]
            return process_statements(body, preds, ctx)

        if "labels" in ctx and kind in {"goto_statement", "labeled_statement", "named_label_statement"}:
            label = field(stmt, "label")
            # Go jumps, C# and PHP use positional identifiers. C# goto
            # case/default has no direct label target.
            if label is None and not any(c.type in {"case", "default"} for c in stmt.children):
                label = next((c for c in named(stmt) if c.type in {"identifier", "label_name", "name"}), None)
            if kind == "goto_statement":
                jump = create_node(stmt, "GOTO")
                connect(preds, jump)
                if label is not None:
                    ctx["gotos"].append((jump, _text(label)))
                return []
            if label is not None:
                marker = create_node(label, "LABEL")
                ctx["labels"][_text(label)] = marker
                connect(preds, marker)
                body = [child for child in named(stmt) if child != label]
                return process_statements(body, [(marker, "CFG")], ctx)

        if kind == "expression_statement" and stmt.named_child_count == 1:
            inner = stmt.named_children[0]
            if inner.type in CONTROL_TYPES:
                return process_statement(inner, preds, ctx)

        if kind in BLOCK_TYPES:
            return process_statements(statements_of(stmt), preds, ctx)
        if kind in IF_TYPES:
            return process_if(stmt, preds, ctx)
        if kind == "switch_statement" and root_node.type == "translation_unit":
            return process_switch(stmt, preds, ctx)
        if kind == "case_statement" and "switch" in ctx:
            return process_case(stmt, preds, ctx)
        if kind in WHILE_TYPES:
            return process_while(stmt, preds, ctx)
        if kind in INFINITE_LOOP_TYPES:
            return process_infinite(stmt, preds, ctx)
        if kind in DO_TYPES:
            if kind == "do_statement" and field(stmt, "condition") is None:
                return process_try(stmt, preds, ctx)  # Swift do { } catch { }
            return process_do(stmt, preds, ctx)
        if kind == "for_statement":
            return process_for_statement(stmt, preds, ctx)
        if kind in FOR_RANGE_TYPES:
            return process_for_range(stmt, preds, ctx)
        if kind in TRY_TYPES:
            return process_try(stmt, preds, ctx)

        jump = _jump_kind(stmt)

        node = create_node(stmt, jump.upper() if jump in {"break", "continue"} else None)
        connect(preds, node)

        if jump:
            transfer(node, jump, ctx)
            return []
        return [(node, "CFG")]

    def transfer(node, jump, ctx):
        if jump == "throw" and ctx.get("handlers"):
            for target in ctx["handlers"]:
                add_edge(node, target, "CFG_THROW")
        elif "pending" in ctx and (
            jump in {"throw", "return"} or ctx.get("break_sources") is ctx["outer_loop"]
        ):
            ctx["pending"].setdefault(jump, []).append((node, "CFG"))
        elif jump == "break":
            if ctx.get("break") is not None:
                ctx["break_sources"].append(node)
        elif jump == "continue":
            if ctx.get("continue") is not None:
                add_edge(node, ctx["continue"], "CFG_CONTINUE")
        else:
            add_edge(node, ctx["exit"], "CFG_RETURN" if jump == "return" else "CFG_THROW")

    # ------------------------------------------------------------------ #
    def if_parts(stmt):
        """(condition, consequence, [alternatives]) for any if-like node."""

        condition = field(stmt, "condition")
        consequence = field(stmt, "consequence", "body")
        alternatives = [
            a for a in stmt.children_by_field_name("alternative")
            if a.type not in NON_STATEMENTS
        ]
        if consequence is None:
            # Kotlin / Swift: then-block, then else-block or else-if, by position.
            positional = [
                c for c in unnamed_field_children(stmt)
                if c != condition and c.type != "else"
                and (c.type in BODY_LIKE or c.type in IF_TYPES)
            ]
            if positional:
                consequence = positional[0]
                if not alternatives:
                    alternatives = positional[1:]
        if condition is None:
            rest = [c for c in unnamed_field_children(stmt)
                    if c != consequence and c not in alternatives and c.type != "else"]
            condition = rest[0] if rest else None
        return condition, consequence, alternatives

    def process_if(stmt, preds, ctx):
        condition_ast, consequence, alternatives = if_parts(stmt)

        if stmt.type == "guard_statement":
            # Swift guard: the else block runs when the condition is false
            # and must leave the scope; true falls through.
            condition = create_node(condition_ast or stmt, "IF_CONDITION")
            connect(preds, condition)
            else_exits = process_branch(consequence, condition, "CFG_FALSE", ctx)
            merge = create_node(None, "IF_MERGE", "")
            connect([(condition, "CFG_TRUE")] + else_exits, merge)
            return [(merge, "CFG")]

        condition = create_node(condition_ast or stmt, "IF_CONDITION")
        connect(preds, condition)

        exits = process_branch(consequence, condition, "CFG_TRUE", ctx)
        false_from = condition

        if not alternatives:
            exits.append((condition, "CFG_FALSE"))

        for index, alternative in enumerate(alternatives):
            if alternative.type in {"elif_clause", "else_if_clause"}:
                elif_condition = create_node(
                    alternative.child_by_field_name("condition") or alternative,
                    "IF_CONDITION",
                )
                add_edge(false_from, elif_condition, "CFG_FALSE")
                exits += process_branch(
                    alternative.child_by_field_name("consequence")
                    or alternative.child_by_field_name("body"),
                    elif_condition, "CFG_TRUE", ctx,
                )
                false_from = elif_condition
                if index == len(alternatives) - 1:
                    exits.append((elif_condition, "CFG_FALSE"))
                continue

            body = clause_body(alternative) if alternative.type in {"else_clause", "else"} else alternative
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

    def finish_breakable(inner, exit_type, exit_preds):
        """Join normal exits and breaks from this loop or switch only."""
        if not exit_preds and not inner["break_sources"]:
            return []
        exit_node = create_node(None, exit_type, "")
        connect(exit_preds, exit_node)
        for source in inner["break_sources"]:
            add_edge(source, exit_node, "CFG_BREAK")
        return [(exit_node, "CFG")]

    def process_case(stmt, preds, ctx):
        switch = ctx["switch"]
        value = field(stmt, "value")
        if value is None:
            switch["has_default"] = True
            label = create_node(stmt.children[0], "DEFAULT")
            add_edge(switch["condition"], label, "CFG_DEFAULT")
        else:
            label = create_node(value, "CASE")
            add_edge(switch["condition"], label, "CFG_CASE")

        # Direct branch entries retain their predicate. Only sequential
        # paths into the label represent fallthrough.
        for source, edge_type in preds:
            add_edge(source, label, "CFG_FALLTHROUGH" if edge_type == "CFG" else edge_type)
        body = [child for child in named(stmt) if child != value]
        return process_statements(body, [(label, "CFG")], ctx)

    def process_switch(stmt, preds, ctx):
        condition = create_node(field(stmt, "condition") or stmt, "SWITCH_CONDITION")
        connect(preds, condition)
        # Loops inherit the enclosing dispatch but own their break targets.
        # Nested switches replace both and inherit any loop continue target.
        switch = {"condition": condition, "has_default": False}
        inner = {**ctx, "switch": switch, "break": True, "break_sources": []}
        exits = process_statements(statements_of(field(stmt, "body")), [], inner)

        if not switch["has_default"]:
            exits.append((condition, "CFG_FALSE"))
        return finish_breakable(inner, "SWITCH_EXIT", exits)

    def process_while(stmt, preds, ctx):
        condition_ast = field(stmt, "condition")
        if condition_ast is None:
            rest = [c for c in unnamed_field_children(stmt) if c.type not in BODY_LIKE]
            condition_ast = rest[0] if rest else None
        condition = create_node(condition_ast or stmt, "WHILE_CONDITION")
        connect(preds, condition)

        inner = loop_ctx(ctx, condition)
        body_exits = process_branch(loop_body(stmt), condition, "CFG_TRUE", inner)
        for source, _ in body_exits:
            add_edge(source, condition, "CFG_LOOP_BACK")

        return finish_breakable(inner, "WHILE_EXIT", [(condition, "CFG_FALSE")])

    def process_infinite(stmt, preds, ctx):
        """Rust `loop` / Go `for {}`: only break leaves."""
        head = create_node(stmt, "WHILE_CONDITION", "loop")
        connect(preds, head)
        inner = loop_ctx(ctx, head)
        body_exits = process_branch(loop_body(stmt), head, "CFG", inner)
        for source, _ in body_exits:
            add_edge(source, head, "CFG_LOOP_BACK")
        return finish_breakable(inner, "WHILE_EXIT", [])

    def process_do(stmt, preds, ctx):
        condition_ast = field(stmt, "condition") or stmt
        # The condition node is created first so `continue` can target it.
        condition = create_node(condition_ast, "DO_CONDITION")
        inner = loop_ctx(ctx, condition)

        statements = statements_of(loop_body(stmt))
        if statements:
            first_id = len(nodes)
            body_exits = process_statements(statements, preds, inner)
            connect(body_exits, condition)
            # Back edge to the first node the body created.
            add_edge(condition, first_id, "CFG_LOOP_BACK")
        else:
            connect(preds, condition)
            add_edge(condition, condition, "CFG_LOOP_BACK")

        return finish_breakable(inner, "DO_EXIT", [(condition, "CFG_FALSE")])

    def process_for_statement(stmt, preds, ctx):
        """`for_statement` means different loops in different grammars."""

        if field(stmt, "right", "collection") is not None:
            return process_for_range(stmt, preds, ctx)        # Python, Swift
        clause = next((c for c in stmt.named_children
                       if c.type in {"for_clause", "range_clause"}), None)
        if clause is not None and clause.type == "range_clause":
            return process_for_range(stmt, preds, ctx)        # Go range
        if clause is not None:
            return process_for(stmt, preds, ctx, clause)      # Go 3-part
        if any(c.type == "variable_declaration" for c in unnamed_field_children(stmt)):
            return process_for_range(stmt, preds, ctx)        # Kotlin (C# uses a field)
        if field(stmt, "initializer", "init", "initialize", "condition",
                 "update", "increment") is None:
            positional = [c for c in unnamed_field_children(stmt) if c.type not in BODY_LIKE]
            if positional:
                return process_while(stmt, preds, ctx)        # Go `for cond {}`
        return process_for(stmt, preds, ctx, stmt)

    def process_for(stmt, preds, ctx, parts):
        initializer = field(parts, "initializer", "init", "initialize")
        condition_ast = field(parts, "condition")
        update_ast = field(parts, "update", "increment")

        if initializer is not None:
            init = create_node(initializer, "FOR_INITIALIZER")
            connect(preds, init)
            preds = [(init, "CFG")]

        condition = create_node(condition_ast or stmt, "FOR_CONDITION",
                                None if condition_ast is not None else "")
        connect(preds, condition)

        update = create_node(update_ast, "FOR_UPDATE") if update_ast is not None else None
        inner = loop_ctx(ctx, update if update is not None else condition)

        body_exits = process_branch(loop_body(stmt), condition, "CFG_TRUE", inner)
        if update is not None:
            connect(body_exits, update)
            add_edge(update, condition, "CFG_LOOP_BACK")
        else:
            for source, _ in body_exits:
                add_edge(source, condition, "CFG_LOOP_BACK")

        # `for(;;)` has no condition: the only way out is break.
        exit_preds = [(condition, "CFG_FALSE")] if condition_ast is not None else []
        return finish_breakable(inner, "FOR_EXIT", exit_preds)

    def range_iterable(stmt):
        found = field(stmt, "right", "value", "collection")
        if found is not None:
            return found
        clause = next((c for c in stmt.named_children if c.type == "range_clause"), None)
        if clause is not None:
            return field(clause, "right") or clause
        # PHP foreach / Kotlin for: the first positional expression that is
        # not the loop variable or the body.
        positional = [c for c in unnamed_field_children(stmt)
                      if c.type not in BODY_LIKE and c.type != "variable_declaration"]
        return positional[0] if positional else stmt

    def process_for_range(stmt, preds, ctx):
        condition = create_node(range_iterable(stmt), "FOR_CONDITION")
        connect(preds, condition)

        inner = loop_ctx(ctx, condition)
        body_exits = process_branch(loop_body(stmt), condition, "CFG_TRUE", inner)
        for source, _ in body_exits:
            add_edge(source, condition, "CFG_LOOP_BACK")

        return finish_breakable(inner, "FOR_EXIT", [(condition, "CFG_FALSE")])

    # ------------------------------------------------------------------ #
    def try_body(stmt):
        body = field(stmt, "body")
        if body is not None:
            return body
        if stmt.type == "begin":
            # Ruby: the protected statements are direct children.
            return [c for c in named(stmt)
                    if c.type not in HANDLER_TYPES | FINALLY_TYPES | {"else"}]
        found = bodies(stmt)
        return found[0] if found else None

    def process_try(stmt, preds, ctx):
        try_node = create_node(stmt, "TRY", "try")
        connect(preds, try_node)

        handlers, finalizer = [], None
        for child in stmt.named_children:
            if child.type in HANDLER_TYPES:
                handlers.append(child)
            elif child.type in FINALLY_TYPES:
                finalizer = child

        if root_node.type != "translation_unit" and stmt.type in {"try_statement", "try_with_resources_statement"}:
            return protected_paths(stmt, try_node, handlers, finalizer, ctx)

        body = try_body(stmt)
        if isinstance(body, list):
            exits = (process_statements(body, [(try_node, "CFG")], ctx)
                     if body else [(try_node, "CFG")])
        else:
            exits = process_branch(body, try_node, "CFG", ctx)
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
    def protected_paths(stmt, entry, handlers, finalizer, ctx):
        # Keep distinct continuations for normal and abrupt completion of finally.
        # A handler cannot catch a throw in itself or a sibling handler.
        pending = {}
        protected = ctx
        if finalizer is not None:
            protected = {**ctx, "pending": pending, "outer_loop": ctx.get("break_sources"), "handlers": ()}
        targets = [create_node(h, "CATCH") for h in handlers]
        inner = {**protected, "handlers": targets} if targets else protected
        exits = process_branch(try_body(stmt), entry, "CFG", inner)
        otherwise = next((c for c in stmt.named_children if c.type == "else_clause"), None)
        if exits and otherwise is not None:
            exits = process_statements(statements_of(clause_body(otherwise)), exits, protected)
        for handler, target in zip(handlers, targets, strict=True):
            add_edge(entry, target, "CFG_EXCEPTION")
            exits += process_branch(clause_body(handler), target, "CFG", protected)

        normal = []
        if exits:
            merge = create_node(None, "TRY_MERGE", "")
            connect(exits, merge)
            normal = [(merge, "CFG")]
        if finalizer is None:
            return normal
        cleanup = statements_of(clause_body(finalizer))
        for jump, sources in pending.items():
            for end, _ in process_statements(cleanup, sources, ctx):
                transfer(end, jump, ctx)
        return process_statements(cleanup, normal, ctx) if normal else []

    def function_body(function_node):
        body = function_node.child_by_field_name("body")
        if body is None:
            found = [c for c in function_node.named_children
                     if c.type in {"function_body", "block", "statements", "body_statement"}]
            body = found[0] if found else None
        if body is None and function_node.type == "lambda_literal":
            return [c for c in named(function_node)
                    if c.type not in {"lambda_parameters", "lambda_function_type", "type_annotation"}]
        if body is not None and body.type == "function_body":
            inner = [c for c in named(body)]
            if len(inner) == 1 and inner[0].type in BLOCK_TYPES:
                return inner[0]
            if len(inner) == 1:
                return inner[0]  # Kotlin `fun f() = expr`
        return body

    def resolve_gotos(ctx, entry, edge_start):
        """Link function-local jumps, then discard disconnected statement runs."""
        for jump, name in ctx["gotos"]:
            target = ctx["labels"].get(name)
            if target is not None:
                add_edge(jump, target, "CFG_GOTO")

        # A later backward jump can reach an earlier label even if it had no
        # predecessors during the first pass. Only now is reachability final.
        successors = {}
        for edge in edges[edge_start:]:
            successors.setdefault(edge["source"], []).append(edge["target"])
        reachable = {entry}
        pending = [entry]
        while pending:
            for target in successors.get(pending.pop(), ()):
                if target not in reachable:
                    reachable.add(target)
                    pending.append(target)

        # Keep the exit sentinel even for non-returning functions. CPG offsets
        # require contiguous IDs, so compact only this function's graph.
        reachable.add(ctx["exit"])
        if len(reachable) == len(nodes) - entry:
            return
        kept = [node for node in nodes[entry:] if node["id"] in reachable]
        remap = {node["id"]: i for i, node in enumerate(kept, start=entry)}
        for node in kept:
            node["id"] = remap[node["id"]]
        nodes[entry:] = kept
        edges[edge_start:] = [
            {**edge, "source": remap[edge["source"]], "target": remap[edge["target"]]}
            for edge in edges[edge_start:] if edge["source"] in reachable
        ]

    def process_function(function_node):
        body = function_body(function_node)
        if body is None or body == []:
            return  # declaration without a body (C prototype, abstract method)

        entry = create_node(function_node, "FUNCTION_ENTRY")
        exit_node = create_node(None, "FUNCTION_EXIT", "")
        ctx = {"exit": exit_node}
        edge_start = len(edges)
        if supports_goto:
            ctx.update(labels={}, gotos=[])

        if isinstance(body, list):
            exits = process_statements(body, [(entry, "CFG")], ctx)
        elif body.type in BLOCK_TYPES:
            exits = process_statements(statements_of(body), [(entry, "CFG")], ctx)
        else:
            # Expression-bodied arrow function / lambda: the body is the result.
            node = create_node(body)
            add_edge(entry, node)
            exits = [(node, "CFG")]

        connect(exits, exit_node)
        if "labels" in ctx:
            resolve_gotos(ctx, entry, edge_start)

    def process_module(root):
        statements = [
            c for c in root.named_children
            if c.type not in NON_STATEMENTS
            and c.type not in FUNCTION_TYPES
            and c.type not in DECLARATION_TYPES
        ]
        if not statements:
            return

        entry = create_node(root, "MODULE_ENTRY", "<module>")
        exit_node = create_node(None, "MODULE_EXIT", "")
        ctx = {"exit": exit_node}
        edge_start = len(edges)
        if is_php:
            ctx.update(labels={}, gotos=[])
        exits = process_statements(statements, [(entry, "CFG")], ctx)
        connect(exits, exit_node)
        if is_php:
            resolve_gotos(ctx, entry, edge_start)

    def traverse(node):
        if node.type in FUNCTION_TYPES:
            process_function(node)
        for child in node.children:
            traverse(child)

    if root_node.type in SCRIPT_ROOTS:
        process_module(root_node)
    traverse(root_node)

    return {"nodes": nodes, "edges": edges}
