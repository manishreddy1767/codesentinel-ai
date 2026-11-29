"""
Data Flow Graph (DFG) construction: variable definitions, uses, and the
DEF -> USE edges between them.

Language-aware over C, C++, Java, JavaScript and Python. The previous
implementation recognised only C declarations and `assignment_expression`,
and recorded uses only inside declarations, assignments, updates and
returns. Variables passed to calls (`strcpy(buf, src)`, `eval(user)`) or
tested in conditions produced no USE node at all, Python assignments were
not recognised, parameters were never definitions, and one definition table
was shared across every function in a file.

Output format (unchanged, consumed by `cpg_service`)
---------------------------------------------------
    {"nodes": [{id, type: DEF|USE, variable, start_line, end_line,
                start_byte, end_byte, text}],
     "edges": [{source, target, type: "DEF_USE"}]}

Model and limitations
---------------------
* Definitions: declarations with or without initialiser, assignments
  (including tuple/pattern targets), compound assignments and ++/--
  (both USE and DEF), function parameters, and loop variables of range-style
  for loops.
* Each USE is linked to the most recent definition *in source order* within
  the same function. This is flow-insensitive across branches: after
  `if (c) x = 1; else x = 2; use(x)` only the `x = 2` definition reaches the
  use. A reaching-definitions analysis over the CFG would be needed to link
  both; this is a documented approximation.
* Function bodies get a fresh scope; nested functions see the enclosing
  scope's definitions (closures) but their own definitions do not leak out.
* Callee names, member/attribute names, keyword-argument names, type names
  and declared function/class names are not variable uses.
"""

from __future__ import annotations

FUNCTION_TYPES = {
    "function_definition", "method_declaration", "constructor_declaration",
    "function_declaration", "generator_function_declaration",
    "function_expression", "function", "arrow_function", "method_definition",
    "lambda", "lambda_expression",
}

# Nodes whose subtrees are never variable uses.
OPAQUE_TYPES = {
    "string", "string_literal", "raw_string_literal", "char_literal",
    "character_literal", "template_string", "comment", "line_comment",
    "block_comment", "import_statement", "import_from_statement",
    "import_declaration", "package_declaration", "preproc_include",
    "type_identifier", "primitive_type", "sized_type_specifier",
    "scoped_type_identifier", "generic_type",
}

ASSIGNMENT_TYPES = {
    "assignment_expression",              # C, C++, Java, JavaScript
    "assignment",                         # Python
    "augmented_assignment",               # Python  x += 1
    "augmented_assignment_expression",    # JavaScript  x += 1
}

UPDATE_TYPES = {"update_expression"}

DECLARATOR_TYPES = {
    "init_declarator",        # C/C++  int x = v
    "variable_declarator",    # Java / JavaScript
}

CALL_TYPES = {"call_expression", "call", "method_invocation"}


def build_dfg(root_node):
    nodes: list[dict] = []
    edges: list[dict] = []

    # Stack of scopes; each maps variable -> latest DEF node id.
    scopes: list[dict[str, int]] = [{}]

    # ------------------------------------------------------------------ #
    def text_of(node) -> str:
        return node.text.decode("utf-8", errors="ignore")

    def create_node(variable, node_type, ast_node):
        node_id = len(nodes)
        nodes.append(
            {
                "id": node_id,
                "type": node_type,
                "variable": variable,
                "start_line": ast_node.start_point[0] + 1,
                "end_line": ast_node.end_point[0] + 1,
                "start_byte": ast_node.start_byte,
                "end_byte": ast_node.end_byte,
                "text": text_of(ast_node),
            }
        )
        return node_id

    def lookup(variable):
        for scope in reversed(scopes):
            if variable in scope:
                return scope[variable]
        return None

    def use(identifier):
        variable = text_of(identifier)
        use_id = create_node(variable, "USE", identifier)
        definition = lookup(variable)
        if definition is not None:
            edges.append({"source": definition, "target": use_id, "type": "DEF_USE"})
        return use_id

    def define(identifier):
        variable = text_of(identifier)
        def_id = create_node(variable, "DEF", identifier)
        # Assignment to a name from an enclosing scope updates that binding;
        # otherwise it is a new local.
        for scope in reversed(scopes):
            if variable in scope:
                scope[variable] = def_id
                return def_id
        scopes[-1][variable] = def_id
        return def_id

    # ------------------------------------------------------------------ #
    def target_identifiers(node):
        """Identifiers *bound* by an assignment/declaration target.

        `x`, `*p`, `a[8]` (C declarator) and tuple/list patterns bind names;
        `obj.attr` and `arr[i]` do not bind a variable, they mutate one.
        """

        if node is None:
            return []
        if node.type in {"identifier", "shorthand_property_identifier_pattern"}:
            return [node]
        if node.type in {
            "pointer_declarator", "array_declarator", "reference_declarator",
            "parenthesized_declarator", "function_declarator",
        }:
            inner = node.child_by_field_name("declarator")
            if inner is None:
                # C++ `int &c`: reference_declarator has no `declarator` field.
                inner = next((c for c in node.named_children if c.type != "type_qualifier"), None)
            return target_identifiers(inner)
        if node.type in {
            "pattern_list", "tuple_pattern", "list_pattern", "array_pattern",
            "object_pattern", "list_splat_pattern", "parenthesized_expression",
            "expression_list", "rest_pattern",
        }:
            found = []
            for child in node.named_children:
                found += target_identifiers(child)
            return found
        if node.type in {"pair_pattern", "assignment_pattern", "object_assignment_pattern"}:
            return target_identifiers(node.child_by_field_name("value") or node.child_by_field_name("left"))
        return []

    def is_binding_target(node):
        return bool(target_identifiers(node)) and node.type not in {
            "subscript", "subscript_expression", "member_expression",
            "attribute", "field_expression", "field_access", "array_access",
        }

    def define_target(node):
        """Bind names in a target, or record uses for a mutated location."""
        if is_binding_target(node):
            for identifier in target_identifiers(node):
                define(identifier)
        else:
            visit(node)  # a[i] = v uses a and i

    # ------------------------------------------------------------------ #
    def parameters_of(function_node):
        params = (
            function_node.child_by_field_name("parameters")
            or function_node.child_by_field_name("parameter")
        )
        if params is not None:
            return params
        # C/C++: function_definition -> declarator (possibly pointer_declarator,
        # for `char *f(...)`) -> function_declarator -> parameters.
        declarator = function_node.child_by_field_name("declarator")
        while declarator is not None:
            if declarator.type == "function_declarator":
                return declarator.child_by_field_name("parameters")
            declarator = declarator.child_by_field_name("declarator")
        return None

    def define_parameters(function_node):
        params = parameters_of(function_node)
        if params is None:
            return
        if params.type == "identifier":  # JS `x => ...`
            define(params)
            return

        for param in params.named_children:
            kind = param.type
            if kind == "identifier":
                define(param)
            elif kind in {"parameter_declaration", "optional_parameter_declaration"}:
                for identifier in target_identifiers(param.child_by_field_name("declarator")):
                    define(identifier)
            elif kind in {"formal_parameter", "spread_parameter"}:  # Java
                name = param.child_by_field_name("name")
                if name is None:
                    declarator = next((c for c in param.named_children if c.type == "variable_declarator"), None)
                    name = declarator.child_by_field_name("name") if declarator else None
                if name is not None:
                    define(name)
            elif kind in {"default_parameter", "typed_default_parameter"}:  # Python
                value = param.child_by_field_name("value")
                if value is not None:
                    visit(value)
                name = param.child_by_field_name("name")
                if name is not None:
                    define(name)
            elif kind == "typed_parameter":  # Python  x: int
                identifier = next((c for c in param.named_children if c.type == "identifier"), None)
                if identifier is not None:
                    define(identifier)
            elif kind in {"list_splat_pattern", "dictionary_splat_pattern"}:
                for identifier in (c for c in param.named_children if c.type == "identifier"):
                    define(identifier)
            elif kind == "assignment_pattern":  # JS  (a = 1)
                right = param.child_by_field_name("right")
                if right is not None:
                    visit(right)
                for identifier in target_identifiers(param.child_by_field_name("left")):
                    define(identifier)
            elif kind in {"object_pattern", "array_pattern", "rest_pattern"}:
                for identifier in target_identifiers(param):
                    define(identifier)

    # ------------------------------------------------------------------ #
    def visit_function(node):
        scopes.append({})
        try:
            define_parameters(node)
            body = node.child_by_field_name("body")
            if body is not None:
                visit(body)
        finally:
            scopes.pop()

    def visit_declarator(node):
        """`name = value` inside a declaration: value is used before name is bound."""
        value = node.child_by_field_name("value")
        if value is not None:
            visit(value)
        target = node.child_by_field_name("declarator") or node.child_by_field_name("name")
        for identifier in target_identifiers(target):
            define(identifier)

    def visit_assignment(node):
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        operator = node.child_by_field_name("operator")
        compound = node.type in {"augmented_assignment", "augmented_assignment_expression"} or (
            operator is not None and text_of(operator) not in {"=", ""}
        )
        if operator is None and node.type == "assignment_expression":
            # Older grammars expose the operator only as an anonymous child.
            ops = [c for c in node.children if not c.is_named]
            compound = bool(ops) and text_of(ops[0]) != "="

        if compound and left is not None:
            visit(left)  # x += v reads x first
        if right is not None:
            visit(right)
        if left is not None:
            define_target(left)

    def visit_call(node):
        callee = node.child_by_field_name("function")
        if node.type == "method_invocation":  # Java obj.name(args)
            obj = node.child_by_field_name("object")
            if obj is not None:
                visit(obj)
        elif callee is not None and callee.type != "identifier":
            visit(callee)  # obj.method(...) uses obj; a plain callee name is not a variable
        arguments = node.child_by_field_name("arguments")
        if arguments is not None:
            visit(arguments)

    def visit_for_range(node):
        # Python `for x in xs`, JS `for (const x of xs)`, Java `for (T x : xs)`.
        iterable = node.child_by_field_name("right") or node.child_by_field_name("value")
        if iterable is not None:
            visit(iterable)
        target = node.child_by_field_name("left") or node.child_by_field_name("name")
        for identifier in target_identifiers(target):
            define(identifier)
        body = node.child_by_field_name("body")
        if body is not None:
            visit(body)

    def visit(node):
        kind = node.type

        if kind in OPAQUE_TYPES:
            return
        if kind == "identifier":
            use(node)
            return
        if kind in FUNCTION_TYPES:
            visit_function(node)
            return
        if kind in {"class_definition", "class_declaration", "class_specifier", "struct_specifier"}:
            body = node.child_by_field_name("body")
            if body is not None:
                visit(body)
            return
        if kind in DECLARATOR_TYPES:
            visit_declarator(node)
            return
        if kind == "declaration":
            # C `int x;` has a bare identifier declarator with no value.
            for child in node.named_children:
                if child.type == "identifier":
                    define(child)
                elif child.type in {"pointer_declarator", "array_declarator"}:
                    for identifier in target_identifiers(child):
                        define(identifier)
                    size = child.child_by_field_name("size")
                    if size is not None:
                        visit(size)
                else:
                    visit(child)
            return
        if kind in ASSIGNMENT_TYPES:
            visit_assignment(node)
            return
        if kind in UPDATE_TYPES:
            for identifier in target_identifiers(node.child_by_field_name("argument")) or [
                c for c in node.named_children if c.type == "identifier"
            ]:
                use(identifier)
                define(identifier)
            return
        if kind in CALL_TYPES:
            visit_call(node)
            return
        if kind == "for_statement" and node.child_by_field_name("right") is not None:
            visit_for_range(node)
            return
        if kind in {"for_in_statement", "enhanced_for_statement"}:
            visit_for_range(node)
            return
        if kind in {"attribute", "member_expression", "field_expression", "field_access"}:
            # Only the object is a variable use; the attribute/field name is not.
            obj = node.child_by_field_name("object") or node.child_by_field_name("argument")
            if obj is not None:
                visit(obj)
            return
        if kind == "keyword_argument":  # Python f(name=value)
            value = node.child_by_field_name("value")
            if value is not None:
                visit(value)
            return

        for child in node.named_children:
            visit(child)

    visit(root_node)
    return {"nodes": nodes, "edges": edges}
