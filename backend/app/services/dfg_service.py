"""
Data Flow Graph (DFG) construction: variable definitions, uses, and the
DEF -> USE edges between them.

Language-aware over C, C++, Java, JavaScript, TypeScript, Python, Go, Rust,
C#, PHP, Ruby, Kotlin and Swift. Where a grammar gives no field name for an
assignment target, a callee or a declared name (Kotlin, Swift, PHP foreach),
the part is taken by position.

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
* C/C++, Python, Java and JS/TS functions use may-reaching definitions over the statement
  CFG. Joins union definitions and assignments kill earlier definitions of
  the same binding. Conditional and short-circuit expressions split the
  flow within statements. Pointer aliasing and correlations between
  predicates are not modelled. Other languages retain source-order linking.
* Function bodies get a fresh scope; nested functions see the enclosing
  scope's definitions (closures) but their own definitions do not leak out.
* Bound callees are reads. Direct receiver properties use qualified names
  in Python, Java and JS/TS. Method selectors are not independent variables.
* Variables are `identifier` nodes, Swift `simple_identifier` and PHP
  `variable_name` (`$x`).
"""

from __future__ import annotations

from collections import defaultdict, deque

from app.language_registry import FUNCTION_SCOPE_TYPES, LANGUAGES
from app.services.cfg_service import build_cfg

FUNCTION_TYPES = set(FUNCTION_SCOPE_TYPES)

IDENTIFIER_TYPES = {"identifier", "simple_identifier", "variable_name"}

# The Kotlin grammar parses these keywords as plain identifiers.
KEYWORD_IDENTIFIERS = {"true", "false", "null", "break", "continue", "this", "super"}

# Nodes whose subtrees are never variable uses.
OPAQUE_TYPES = {
    "string", "string_literal", "raw_string_literal", "char_literal",
    "character_literal", "template_string", "comment", "line_comment",
    "block_comment", "multiline_comment", "import_statement", "import_from_statement",
    "import_declaration", "package_declaration", "preproc_include",
    "type_identifier", "primitive_type", "sized_type_specifier",
    "scoped_type_identifier", "generic_type", "predefined_type",
    "type_annotation", "user_type", "type_arguments", "type_argument_list",
    "interpreted_string_literal", "verbatim_string_literal",
    "package_clause", "use_declaration", "scoped_identifier",
    "using_directive", "namespace_use_declaration", "php_tag", "text",
    "package_header", "import_header", "import_list", "label",
}

# Fields that hold type names, never variable reads.
TYPE_FIELDS = {"type", "returns", "return_type"}

ASSIGNMENT_TYPES = {
    "assignment_expression",              # C, C++, Java, JS, TS, C#, PHP
    "assignment",                         # Python, Ruby, Kotlin, Swift
    "augmented_assignment",               # Python  x += 1
    "augmented_assignment_expression",    # JavaScript, PHP  x += 1
    "assignment_statement",               # Go
    "compound_assignment_expr",           # Rust
    "operator_assignment",                # Ruby  x += 1
}
COMPOUND_ASSIGNMENT_TYPES = {
    "augmented_assignment", "augmented_assignment_expression",
    "compound_assignment_expr", "operator_assignment",
}

UPDATE_TYPES = {
    "update_expression", "inc_statement", "dec_statement",
    "postfix_unary_expression", "prefix_unary_expression", "unary_expression",
}

DECLARATOR_TYPES = {
    "init_declarator",        # C/C++  int x = v
    "variable_declarator",    # Java / JavaScript / TypeScript / C#
    "var_spec",               # Go  var x = v
    "let_declaration",        # Rust
    "property_declaration",   # Kotlin, Swift
}

CALL_TYPES = {
    "call_expression", "call", "method_invocation",
    "invocation_expression",                                       # C#
    "function_call_expression", "member_call_expression",          # PHP
    "scoped_call_expression", "nullsafe_member_call_expression",
}

MEMBER_TYPES = {
    "attribute", "member_expression", "field_expression", "field_access",
    "selector_expression", "member_access_expression", "navigation_expression",
}

RANGE_FOR_TYPES = {"for_in_statement", "enhanced_for_statement", "foreach_statement",
                   "for_expression", "for"}


def _reaching_edges(entry, events, successors, nodes, first_local):
    """Solve one function using local bit positions for definition IDs."""
    definitions = []
    masks = defaultdict(int)
    bits = {}

    def register(node_id, binding):
        bit = 1 << len(definitions)
        definitions.append(node_id)
        bits[node_id] = bit
        masks[binding] |= bit

    initial = 0
    for block in events.values():
        for node_id, binding in block:
            # An enclosing declaration is available on entry, before any
            # assignment in this function. Unbound names have string keys.
            if isinstance(binding, int) and binding < first_local and binding not in bits:
                register(binding, binding)
                initial |= bits[binding]
            if node_id is not None and node_id not in bits and nodes[node_id]["type"] == "DEF":
                register(node_id, binding)

    # Replacing a receiver invalidates prior writes to its properties.
    kills = masks.copy()
    for binding, mask in masks.items():
        if isinstance(binding, tuple) and binding[0] == "property":
            kills[binding[1]] |= mask

    # Summarize each block once, then replay reads only after convergence.
    summaries = {}
    for block, block_events in events.items():
        kill = gen = 0
        for node_id, binding in block_events:
            if node_id is None or node_id in bits:
                # A declaration starts a fresh lifetime before its initializer.
                kill |= kills[binding]
                gen = (gen & ~kills[binding]) | bits.get(node_id, 0)
        summaries[block] = kill, gen

    incoming = {entry: initial}
    queue = deque([entry])
    queued = {entry}
    while queue:
        block = queue.popleft()
        queued.remove(block)
        kill, gen = summaries.get(block, (0, 0))
        outgoing = (incoming[block] & ~kill) | gen
        for target in successors[block]:
            merged = incoming.get(target, 0) | outgoing
            # Visit even empty states on first arrival: the next block may
            # generate the first definition in the function.
            if incoming.get(target) != merged:
                incoming[target] = merged
                if target not in queued:
                    queue.append(target)
                    queued.add(target)

    linked = set()
    for block, block_events in events.items():
        if block not in incoming:
            continue
        state = incoming[block]
        for node_id, binding in block_events:
            if node_id is None or node_id in bits:
                state = (state & ~kills[binding]) | bits.get(node_id, 0)
                continue
            reaching = state & masks[binding]
            while reaching:
                bit = reaching & -reaching
                source = definitions[bit.bit_length() - 1]
                if (source, node_id) not in linked:
                    linked.add((source, node_id))
                    yield {"source": source, "target": node_id, "type": "DEF_USE"}
                reaching ^= bit


def build_dfg(root_node, *, cfg=None, language=None):
    nodes: list[dict] = []
    edges: list[dict] = []

    # Flow-sensitive functions use stable binding IDs. Other scopes track the latest DEF.
    scopes: list[dict[str, int]] = [{}]
    is_c_family = root_node.type == "translation_unit"
    python = language == "python" or root_node.type == "module"
    spec = LANGUAGES.get(language)
    flow = spec.data_flow == "reaching_definitions" if spec else (
        is_c_family or python or root_node.type == "program"
    )
    class_fields = []
    function_scopes = []
    functions = []
    blocks = {}
    copies = defaultdict(list)
    tails = {}
    branch_targets = {}
    successors = defaultdict(list)
    if flow:
        if cfg is None:
            cfg = build_cfg(root_node)
        for block in cfg["nodes"]:
            if block["start_byte"] is not None and block["text"]:
                span = block["start_byte"], block["end_byte"]
                if not is_c_family and span in blocks and block["type"] == cfg["nodes"][blocks[span]]["type"]:
                    copies[blocks[span]].append(block["id"])
                else:
                    blocks[span] = block["id"]
        for edge in cfg["edges"]:
            successors[edge["source"]].append(edge["target"])
            if edge["type"] in {"CFG_TRUE", "CFG_FALSE", "CFG_LOOP_BACK"}:
                branch_targets[edge["source"], edge["type"] != "CFG_FALSE"] = edge["target"]

    def enclosing_block(current):
        body, _ = functions[-1]
        while current is not None:
            block = blocks.get((current.start_byte, current.end_byte))
            if block is not None:
                return block
            if current == body:
                return  # no enclosing CFG statement: unreachable code
            current = current.parent

    def record_event(identifier, node_id, binding):
        block = enclosing_block(identifier)
        if block is not None:
            _, events = functions[-1]
            events[tails.get(block, block)].append((node_id, binding))
            for other in copies.get(block, ()):
                events[other].append((node_id, binding))

    def visit_choice(node, condition, arms, skip_result=None):
        # Split only the private successor map. Original CFG IDs remain
        # entry points for loop back edges and callers see an unchanged CFG.
        block = enclosing_block(node)
        if block is None or condition is None:
            visit_children(node)
            return
        visit(condition)
        split = tails.get(block, block)
        join = object()
        successors[join] = successors[split]
        successors[split] = []
        for arm in arms:
            if arm is None:
                # When the whole predicate short-circuits, the skipped
                # operand can only lead to one of the statement's branches.
                predicate = node
                while predicate.parent and predicate.parent.type in {"parenthesized_expression", "condition_clause"}:
                    predicate = predicate.parent
                target = join
                if blocks.get((predicate.start_byte, predicate.end_byte)) == block:
                    target = branch_targets.get((block, skip_result), join)
                successors[split].append(target)
                continue
            tails[block] = object()
            successors[split].append(tails[block])
            visit(arm)
            successors[tails[block]].append(join)
        tails[block] = join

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

    def is_variable(node) -> bool:
        return node.type in IDENTIFIER_TYPES and text_of(node) not in KEYWORD_IDENTIFIERS

    def use(identifier, *, field=False):
        variable = text_of(identifier)
        use_id = create_node(variable, "USE", identifier)
        definition = lookup(variable)
        if field:
            definition = class_fields[-1].get(variable) if class_fields else None
            if definition is None:
                definition = ("this", variable)
        if functions:
            record_event(identifier, use_id, definition if definition is not None else variable)
        elif isinstance(definition, int):
            edges.append({"source": definition, "target": use_id, "type": "DEF_USE"})
        return use_id

    def define(identifier, *, assignment=False, field=False):
        variable = text_of(identifier)
        def_id = create_node(variable, "DEF", identifier)
        if functions:
            # Bind declarations lexically. Assignments refer to that binding
            # without changing it based on which branch was visited last.
            if field:
                binding = class_fields[-1].get(variable, ("this", variable)) if class_fields else ("this", variable)
            elif python and assignment:
                binding = function_scopes[-1].setdefault(variable, def_id)
            elif not assignment:
                scopes[-1][variable] = def_id
                binding = def_id
            else:
                binding = lookup(variable)
            record_event(identifier, def_id, binding if binding is not None else variable)
            return def_id
        # Assignment to a name from an enclosing scope updates that binding;
        # otherwise it is a new local.
        for scope in reversed(scopes if assignment else [scopes[-1]]):
            if variable in scope:
                scope[variable] = def_id
                return def_id
        scopes[-1][variable] = def_id
        return def_id

    def operator_text(node) -> str:
        operator = node.child_by_field_name("operator")
        if operator is not None:
            return text_of(operator)
        ops = [c for c in node.children if not c.is_named]
        return text_of(ops[0]) if ops else ""

    # ------------------------------------------------------------------ #
    def target_identifiers(node):
        """Identifiers *bound* by an assignment/declaration target.

        `x`, `*p`, `a[8]` (C declarator) and tuple/list patterns bind names;
        `obj.attr` and `arr[i]` do not bind a variable, they mutate one.
        """

        if node is None:
            return []
        if is_c_family and node.type == "parenthesized_expression" and node.named_child_count == 1:
            return target_identifiers(node.named_children[0])
        if is_variable(node) or node.type == "shorthand_property_identifier_pattern":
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
            "pattern", "directly_assignable_expression", "variable_declaration",
            "left_assignment_list", "destructured_left_assignment", "pair",
            "multiple_variable_declaration", "mut_pattern",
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
            "selector_expression", "index_expression", "element_access_expression",
            "member_access_expression", "navigation_expression", "element_reference",
        }

    def define_target(node):
        """Bind names in a target, or record uses for a mutated location."""
        if property_event(node, "DEF"):
            return
        if node.type == "field_access":
            obj = node.child_by_field_name("object")
            member = node.child_by_field_name("field")
            if obj is not None and obj.type == "this" and member is not None:
                define(member, assignment=True, field=True)
                return
        if is_binding_target(node):
            for identifier in target_identifiers(node):
                define(identifier, assignment=True)
        else:
            visit(node)  # a[i] = v uses a and i

    # ------------------------------------------------------------------ #
    def parameters_of(function_node):
        """The function's parameter nodes, as a list."""

        params = (
            function_node.child_by_field_name("parameters")
            or function_node.child_by_field_name("parameter")
        )
        if params is None:
            # C/C++: function_definition -> declarator (possibly pointer_declarator,
            # for `char *f(...)`) -> function_declarator -> parameters.
            declarator = function_node.child_by_field_name("declarator")
            while declarator is not None:
                if declarator.type == "function_declarator":
                    params = declarator.child_by_field_name("parameters")
                    break
                declarator = declarator.child_by_field_name("declarator")
        if params is None:
            # Kotlin / Swift / Ruby blocks: a parameter container by type, or
            # Swift's parameters directly under the function.
            container = next((c for c in function_node.named_children if c.type in {
                "function_value_parameters", "lambda_parameters", "block_parameters",
                "lambda_function_type",
            }), None)
            if container is not None and container.type == "lambda_function_type":
                container = next((c for c in container.named_children
                                  if c.type == "lambda_function_type_parameters"), None)
            if container is not None:
                return list(container.named_children)
            return [c for c in function_node.named_children if c.type == "parameter"]
        if is_variable(params) or params.type == "implicit_parameter":
            return [params]  # JS `x => ...`, C# `z => ...`
        # Go `func (s *S) M(...)`: the receiver is a parameter too.
        receiver = function_node.child_by_field_name("receiver")
        extra = list(receiver.named_children) if receiver is not None else []
        return extra + list(params.named_children)

    def define_parameters(function_node):
        for param in parameters_of(function_node):
            kind = param.type
            if is_variable(param) or kind == "implicit_parameter":
                define(param)
            elif kind in {"parameter_declaration", "optional_parameter_declaration",
                          "variadic_parameter_declaration"}:
                declarator = param.child_by_field_name("declarator")
                if declarator is not None:  # C / C++
                    for identifier in target_identifiers(declarator):
                        define(identifier)
                for name in param.children_by_field_name("name"):  # Go: a, b int
                    define(name)
            elif kind in {"formal_parameter", "spread_parameter"}:  # Java
                name = param.child_by_field_name("name")
                if name is None:
                    declarator = next((c for c in param.named_children if c.type == "variable_declarator"), None)
                    name = declarator.child_by_field_name("name") if declarator else None
                if name is not None:
                    define(name)
            elif kind in {"default_parameter", "typed_default_parameter",
                          "optional_parameter", "keyword_parameter"}:
                # Python / Ruby `name = value`; TypeScript `x?: T = v`.
                value = param.child_by_field_name("value")
                if value is not None:
                    visit(value)
                name = param.child_by_field_name("name") or param.child_by_field_name("pattern")
                for identifier in target_identifiers(name):
                    define(identifier)
            elif kind == "typed_parameter":  # Python  x: int
                identifier = next((c for c in param.named_children if c.type == "identifier"), None)
                if identifier is not None:
                    define(identifier)
            elif kind in {"list_splat_pattern", "dictionary_splat_pattern",
                          "splat_parameter", "hash_splat_parameter", "block_parameter"}:
                name = param.child_by_field_name("name")
                identifiers = [name] if name is not None else [
                    c for c in param.named_children if c.type == "identifier"]
                for identifier in identifiers:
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
            elif kind == "required_parameter":  # TypeScript
                value = param.child_by_field_name("value")
                if value is not None:
                    visit(value)
                for identifier in target_identifiers(param.child_by_field_name("pattern")):
                    define(identifier)
            elif kind == "parameter":
                # Rust (pattern), C# / Swift (name), Kotlin (first identifier).
                target = param.child_by_field_name("pattern") or param.child_by_field_name("name")
                if target is None:
                    target = next((c for c in param.named_children if is_variable(c)), None)
                for identifier in target_identifiers(target):
                    define(identifier)
                default = param.child_by_field_name("default_value")
                if default is not None:
                    visit(default)
            elif kind in {"simple_parameter", "variadic_parameter",
                          "property_promotion_parameter"}:  # PHP
                default = param.child_by_field_name("default_value")
                if default is not None:
                    visit(default)
                name = param.child_by_field_name("name")
                if name is not None:
                    define(name)
            elif kind in {"lambda_parameter", "variable_declaration"}:  # Swift / Kotlin lambdas
                target = param.child_by_field_name("name") or next(
                    (c for c in param.named_children if is_variable(c)), None)
                for identifier in target_identifiers(target):
                    define(identifier)

    # ------------------------------------------------------------------ #
    def function_body_nodes(node):
        body = node.child_by_field_name("body")
        if body is not None:
            return [body]
        if node.type in {"lambda_literal", "block", "do_block"}:
            return [c for c in node.named_children if c.type not in {
                "lambda_parameters", "lambda_function_type", "block_parameters"}]
        return [c for c in node.named_children
                if c.type in {"function_body", "block", "statements", "body_statement"}]

    def visit_function(node):
        scopes.append({})
        function_scopes.append(scopes[-1])
        entry = blocks.get((node.start_byte, node.end_byte))
        # A bare program root is shared by JS, Java, Ruby and PHP.
        if not spec and not is_c_family and not python and node.type in {
            "method", "singleton_method", "function_definition", "do_block", "block",
        }:
            entry = None
        if entry is not None:
            first_local = len(nodes)
            events = defaultdict(list)
            functions.append((node.child_by_field_name("body"), events))
        try:
            define_parameters(node)
            for body in function_body_nodes(node):
                visit(body)
        finally:
            function_scopes.pop()
            scopes.pop()
            if entry is not None:
                functions.pop()
        if entry is not None:
            edges.extend(_reaching_edges(entry, events, successors, nodes, first_local))

    def visit_declarator(node):
        """Evaluate the initializer before generating the initialized definition."""
        target = (node.child_by_field_name("declarator")
                  or node.child_by_field_name("name")
                  or node.child_by_field_name("pattern"))
        if target is None:
            # Kotlin property_declaration: variable_declaration, then the value.
            target = next((c for c in node.named_children
                           if c.type in {"variable_declaration", "multi_variable_declaration"}), None)

        values = node.children_by_field_name("value")
        if not values:
            # C# / Kotlin: the initialiser has no field name.
            values = [c for i, c in enumerate(node.children)
                      if c.is_named and c != target
                      and node.field_name_for_child(i) not in TYPE_FIELDS
                      and c.type not in {"value_binding_pattern", "type_annotation",
                                         "modifiers", "mutable_specifier"}]
        identifiers = target_identifiers(target)
        if functions and len(identifiers) == 1 and (is_c_family or node.type == "variable_declarator"):
            identifier = identifiers[0]
            variable = text_of(identifier)
            binding = create_node(variable, "DEF", identifier)
            declaration = node.parent
            scope = function_scopes[-1] if declaration.type == "variable_declaration" else scopes[-1]
            scope[variable] = binding
            record_event(identifier, None, binding)
            for value in values:
                visit(value)
            record_event(identifier, binding, binding)
            return
        for value in values:
            visit(value)
        for identifier in identifiers:
            define(identifier)

    def visit_assignment(node):
        left = node.child_by_field_name("left") or node.child_by_field_name("target")
        right = node.child_by_field_name("right") or node.child_by_field_name("result")
        if left is None or right is None:
            # Kotlin assignment without fields: target, operator, value.
            parts = [c for c in node.named_children]
            if len(parts) >= 2:
                left, right = left or parts[0], right or parts[-1]

        operator = operator_text(node)
        compound = node.type in COMPOUND_ASSIGNMENT_TYPES or (
            operator not in {"=", ":=", ""} and operator.endswith("=")
        )

        if compound and left is not None:
            visit(left)  # x += v reads x first
        if right is not None:
            visit(right)
        if left is not None and compound and left.type in {"member_expression", "attribute"}:
            property_event(left, "DEF", read_base=False)
        elif left is not None and not (compound and not is_binding_target(left) and left.type != "field_access"):
            define_target(left)

    def visit_call(node):
        if node.type == "method_invocation":  # Java obj.name(args)
            obj = node.child_by_field_name("object")
            if obj is not None:
                visit(obj)
            arguments = node.child_by_field_name("arguments")
            if arguments is not None:
                visit(arguments)
            return

        if node.child_by_field_name("method") is not None:
            # Ruby call / PHP member call: receiver.method(args) { block }.
            for name in ("receiver", "object", "arguments", "block"):
                part = node.child_by_field_name(name)
                if part is not None:
                    visit(part)
            return

        callee = node.child_by_field_name("function") or node.child_by_field_name("name")
        positional = callee is None
        if positional:
            # Kotlin / Swift: the callee is the first named child.
            callee = node.named_children[0] if node.named_child_count else None

        if callee is not None and is_variable(callee) and lookup(text_of(callee)) is not None:
            use(callee)  # a bound callback or callable object
        elif callee is not None and not is_variable(callee) and callee.type != "name":
            visit(callee)  # obj.method(...) uses obj; a plain callee name is not a variable

        if positional:
            for child in node.named_children[1:]:
                visit(child)
            return
        for name in ("arguments", "object", "scope"):
            part = node.child_by_field_name(name)
            if part is not None:
                visit(part)

    def property_event(node, event, *, read_base=True):
        # Track direct writes by lexical receiver identity. Computed keys and
        # method selectors remain reads of the receiver only.
        if not functions or is_c_family or node.type not in {"member_expression", "attribute", "field_access"}:
            return False
        receiver = node.child_by_field_name("object")
        key = (node.child_by_field_name("property") or node.child_by_field_name("attribute")
               or node.child_by_field_name("field"))
        if receiver is None or key is None or not is_variable(receiver):
            return False
        if event == "USE" and node.parent and node.parent.child_by_field_name("function") == node:
            return False
        if read_base:
            visit(receiver)
        name = text_of(receiver)
        identity = lookup(name)
        binding = ("property", identity if identity is not None else name, text_of(key))
        record_event(node, create_node(text_of(node), event, node), binding)
        return True

    def visit_member(node):
        """Only the object is a variable use; the member name is not."""
        if property_event(node, "USE"):
            return
        obj = None
        for name in ("object", "argument", "value", "operand", "expression", "target"):
            obj = node.child_by_field_name(name)
            if obj is not None:
                break
        if obj is None and node.named_child_count:
            obj = node.named_children[0]  # Kotlin navigation_expression
        if obj is not None:
            if obj.type == "this" and node.type == "field_access":
                member = node.child_by_field_name("field")
                if member is not None:
                    use(member, field=True)
            else:
                visit(obj)

    def visit_for_range(node):
        # Python `for x in xs`, JS `for (const x of xs)`, Java `for (T x : xs)`,
        # C# foreach, Rust/Ruby/Kotlin/Swift `for x in xs`, PHP foreach.
        iterable = (node.child_by_field_name("right") or node.child_by_field_name("value")
                    or node.child_by_field_name("collection"))
        target = (node.child_by_field_name("left") or node.child_by_field_name("name")
                  or node.child_by_field_name("pattern") or node.child_by_field_name("item"))
        body = node.child_by_field_name("body")

        if iterable is None or target is None:
            positional = [c for i, c in enumerate(node.children)
                          if c.is_named and node.field_name_for_child(i) is None
                          and c.type not in {"block", "compound_statement", "statements", "do"}]
            if node.type == "foreach_statement":   # PHP: iterable, then target
                iterable = iterable or (positional[0] if positional else None)
                target = target or (positional[1] if len(positional) > 1 else None)
            else:                                   # Kotlin: target, then iterable
                target = target or next((c for c in positional if c.type == "variable_declaration"), None)
                iterable = iterable or next((c for c in positional if c != target), None)
        if body is None:
            body = next((c for c in node.named_children
                         if c.type in {"block", "compound_statement", "statements", "do"}), None)

        if iterable is not None:
            visit(iterable)
        for identifier in target_identifiers(target):
            if functions and iterable is not None:
                header = blocks.get((iterable.start_byte, iterable.end_byte))
                if header is not None:
                    blocks[identifier.start_byte, identifier.end_byte] = header
            define(identifier, assignment=python)
        if body is not None:
            visit(body)

    def visit_update(node):
        if not any(not c.is_named and text_of(c) in {"++", "--"} for c in node.children) \
                and node.type not in {"inc_statement", "dec_statement"}:
            visit_children(node)  # -x, !x: a plain read
            return
        argument = node.child_by_field_name("argument") or node.child_by_field_name("operand")
        if is_c_family and argument is not None and not is_binding_target(argument):
            visit(argument)  # (*p)++, a[i]++, obj.field++ read their address operands once
            return
        for identifier in target_identifiers(argument) or [
            c for c in node.named_children if is_variable(c)
        ]:
            use(identifier)
            define(identifier, assignment=True)

    def visit_children(node):
        for index, child in enumerate(node.children):
            if child.is_named and node.field_name_for_child(index) not in TYPE_FIELDS:
                visit(child)

    def visit_import(node):
        # The module path and imported spelling are not reads of local variables.
        if node.type == "import_from_statement" or node.children_by_field_name("name"):
            for item in node.children_by_field_name("name"):
                alias = item.child_by_field_name("alias")
                if alias is not None:
                    define(alias)
                elif item.type == "dotted_name" and item.named_child_count:
                    define(item.named_children[0])
            return
        for clause in node.named_children:
            if clause.type != "import_clause":
                continue
            for item in clause.named_children:
                if is_variable(item):
                    define(item)
                elif item.type == "namespace_import" and item.named_child_count:
                    define(item.named_children[-1])
                elif item.type == "named_imports":
                    for symbol in item.named_children:
                        name = symbol.child_by_field_name("alias") or symbol.child_by_field_name("name")
                        if name is not None:
                            define(name)

    def visit_handler(node):
        parameter = node.child_by_field_name("parameter")
        for child in node.named_children:
            if child.type in {"catch_formal_parameter", "catch_declaration"}:
                parameter = child.child_by_field_name("name")
            if child.type == "as_pattern":
                parameter = child.child_by_field_name("alias")
                if parameter is not None and parameter.named_child_count:
                    parameter = parameter.named_children[0]
        scopes.append({})
        try:
            for name in target_identifiers(parameter):
                define(name)
            for child in node.named_children:
                if child.type in {"block", "statement_block", "compound_statement"}:
                    visit(child)
        finally:
            scopes.pop()

    def visit(node):
        kind = node.type
        if python and kind in {"list_comprehension", "dictionary_comprehension", "set_comprehension",
                               "generator_expression"}:
            scopes.append({})
            try:
                body = node.child_by_field_name("body")
                for clause in node.named_children:
                    if clause.type == "for_in_clause":
                        for source in clause.children_by_field_name("right"):
                            visit(source)
                        for target in target_identifiers(clause.child_by_field_name("left")):
                            define(target)
                    elif clause != body:
                        visit(clause)
                if body is not None:
                    visit(body)
            finally:
                scopes.pop()
            return
        if kind == "try_with_resources_statement":
            scopes.append({})
            try:
                for child in node.named_children:
                    if child.type in {"resource_specification", "block"}:
                        visit(child)
            finally:
                scopes.pop()
            for child in node.named_children:
                if child.type in {"catch_clause", "finally_clause"}:
                    visit(child)
            return
        if kind in {"import_statement", "import_from_statement"}:
            visit_import(node)
            return
        if kind in {"catch_clause", "except_clause"} and flow and not is_c_family:
            visit_handler(node)
            return
        if kind in {"string", "template_string"} and not is_c_family:
            for child in node.named_children:
                if child.type in {"interpolation", "template_substitution"}:
                    visit(child)
            return
        if kind == "shorthand_property_identifier":
            use(node)
            return
        if kind == "resource":
            value = node.child_by_field_name("value")
            name = node.child_by_field_name("name")
            if value is not None and name is not None:
                visit(value)
                define(name)
            else:
                visit_children(node)
            return
        if is_c_family and kind.startswith("preproc_"):
            if kind in {"preproc_if", "preproc_ifdef", "preproc_elif", "preproc_elifdef", "preproc_else"}:
                # Macro names and compile-time conditions are not variable reads.
                for i, child in enumerate(node.children):
                    if child.is_named and node.field_name_for_child(i) not in {"name", "condition"}:
                        visit(child)
            return

        if functions and kind in {"conditional_expression", "ternary_expression"}:
            visit_choice(node, node.child_by_field_name("condition"),
                         (node.child_by_field_name("consequence"), node.child_by_field_name("alternative")))
            return
        if functions and kind == "binary_expression":
            op = operator_text(node)
            if op in {"&&", "||", "and", "or"}:
                visit_choice(node, node.child_by_field_name("left"),
                             (node.child_by_field_name("right"), None), skip_result=op in {"||", "or"})
                return

        if functions and (is_c_family or not python) and kind in {
            "block", "statement_block", "enhanced_for_statement", "for_in_statement",
            "compound_statement", "for_statement", "if_statement", "switch_statement",
            "while_statement", "for_range_loop",
        }:
            scopes.append({})
            try:
                if kind == "for_range_loop":
                    # The CFG uses the iterable span for the range header.
                    # Read the iterable before introducing the iteration variable.
                    iterable = node.child_by_field_name("right")
                    if iterable is not None:
                        visit(iterable)
                        header = blocks.get((iterable.start_byte, iterable.end_byte))
                        for identifier in target_identifiers(node.child_by_field_name("declarator")):
                            if header is not None:
                                blocks[identifier.start_byte, identifier.end_byte] = header
                            define(identifier)
                    body = node.child_by_field_name("body")
                    if body is not None:
                        visit(body)
                elif kind in RANGE_FOR_TYPES:
                    visit_for_range(node)
                else:
                    visit_children(node)
            finally:
                scopes.pop()
            return
        if kind in OPAQUE_TYPES:
            return
        if kind in IDENTIFIER_TYPES:
            if is_variable(node):
                use(node)
            return
        if kind in FUNCTION_TYPES or (
            kind == "block" and any(c.type == "block_parameters" for c in node.named_children)
        ):
            visit_function(node)  # (a Ruby `{ |x| ... }` block is a closure)
            return
        if kind in {"class_definition", "class_declaration", "class_specifier", "struct_specifier",
                    "class", "impl_item", "object_declaration"}:
            body = node.child_by_field_name("body")
            if body is None:
                body = next((c for c in node.named_children
                             if c.type in {"class_body", "body_statement", "declaration_list"}), None)
            if body is not None:
                scopes.append({})
                class_fields.append(scopes[-1])
                try:
                    if body.type == "class_body" and (language == "java" or root_node.type == "program"):
                        # Java method bodies may reference later field declarations.
                        for child in sorted(body.named_children, key=lambda c: c.type != "field_declaration"):
                            visit(child)
                    else:
                        visit(body)
                finally:
                    class_fields.pop()
                    scopes.pop()
            return
        if kind in DECLARATOR_TYPES:
            visit_declarator(node)
            return
        if kind == "short_var_declaration":  # Go  x := v
            visit_assignment(node)
            return
        if kind == "declaration":
            # C `int x;` has a bare identifier declarator with no value.
            for child in node.named_children:
                if child.type == "identifier":
                    define(child)
                elif child.type in {"pointer_declarator", "array_declarator"} or (
                    is_c_family and child.type == "function_declarator"
                    and child.child_by_field_name("declarator") is not None
                    and child.child_by_field_name("declarator").type == "parenthesized_declarator"
                ):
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
            visit_update(node)
            return
        if kind in CALL_TYPES:
            visit_call(node)
            return
        if kind == "macro_invocation":  # Rust println!(x): only the tokens
            for child in node.named_children:
                if child.type == "token_tree":
                    visit(child)
            return
        if kind == "for_statement" and (
            node.child_by_field_name("right") is not None
            or node.child_by_field_name("collection") is not None
            or any(c.type == "variable_declaration" for i, c in enumerate(node.children)
                   if node.field_name_for_child(i) is None)
        ):
            visit_for_range(node)  # Python, Swift, Kotlin
            return
        if kind in RANGE_FOR_TYPES:
            visit_for_range(node)
            return
        if kind == "range_clause":  # Go  for k, v := range xs
            right = node.child_by_field_name("right")
            if right is not None:
                visit(right)
            for identifier in target_identifiers(node.child_by_field_name("left")):
                define(identifier)
            return
        if kind in MEMBER_TYPES:
            visit_member(node)
            return
        if kind in {"keyword_argument", "value_argument", "argument"}:
            # Python f(name=value); Kotlin/Swift/C# named arguments.
            value = node.child_by_field_name("value")
            if value is not None:
                visit(value)
                return
            if kind == "keyword_argument":
                return

        visit_children(node)

    visit(root_node)
    return {"nodes": nodes, "edges": edges}
