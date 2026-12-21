# Multilingual graph verification

The analyzer reuses Tree-sitter, the shared CFG and DFG builders, CPG source mapping and the existing rule and taint engines. Fixtures use synthetic source only.

| Language | Verified behavior and scope |
| --- | --- |
| Python | Import aliases, callable reads, function and comprehension scope, lambda captures, branch and loop definitions, exception aliases and cleanup before return |
| Java | Class fields including later declarations, parameter shadowing, direct receiver references, methods, resource scope and catch variables |
| JavaScript and TypeScript | Async arrow functions, imported functions, callback parameters, lexical captures, receiver-specific writes, branch joins and loops |
| PHP, Go, Rust, C# and Ruby | Existing grammars, graph extraction and language-specific rule suites plus paired certificate verification fixtures. DFG linking remains source ordered. |

Python, Java, JavaScript and TypeScript functions now use CFG reaching definitions. Existing metadata with source-order semantics remains readable. Explicit multilingual shard jobs record a new flow version to prevent resuming with different extraction semantics. Use a fresh output directory for older jobs. The default PrimeVul extraction path and trained relation IDs are unchanged.

## Evidence

- [New regression fixtures](../backend/tests/test_language_graph_semantics.py) include 21 parameterized cases. TLS diagnostics cover disabled peer or hostname checks with safe alternatives for all nine languages.
- 1,054 tests passed across graph, analyzer, API, CLI, language corpus, routing and compatibility suites. One opt-in real-model scoring test was skipped. One warning was reported.
- Ruff passed on changed Python files. Git whitespace checks passed with Windows line-ending notices.
- The release verifier matched Hybrid R-GCN V2 and GATv2 SHA-256 hashes. No training, dataset evaluation or test split access.

## Boundaries

These checks cover representative syntax. Graphs are intraprocedural. Direct property tracking does not resolve aliases, dynamic keys or virtual dispatch. Closure captures approximate runtime bindings. Await and callbacks have no event-loop scheduling model. Exception routing conservatively represents handlers without resolving thrown types or all implicit exceptions. The offline single-function graph excludes surrounding imports and fields outside its AST subtree. Use whole-file analysis for enclosing context.

Static alerts remain heuristic. The TLS checks recognize selected API spellings and literal settings and may miss aliases or computed values. The taint engine is separate from CFG reaching definitions. No multilingual model accuracy claim follows from parser or graph support.
