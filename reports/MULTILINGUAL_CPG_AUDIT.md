# CodeSentinel multilingual implementation audit

## Scope and result

All 13 registered Tree-sitter parsers loaded locally. Each produced a typed CPG with AST, CFG, DEF_USE, AST_CFG and AST_DFG relations on a synthetic single-function example, both with and without coarsening. The same relation vocabulary works across languages. This establishes the structural representation, not equal analysis fidelity or trained model accuracy.

| Language | Registered extensions | Named units | Static rule profile | CrossVul function builder default | Frozen graph models |
|---|---|---|---|---|---|
| C | .c .h | Function | C/C++ | No | Yes |
| C++ | .cpp .cc .cxx .hpp .hh | Function | C/C++ | No | Yes |
| Python | .py | Function | Python | Yes | No |
| JavaScript | .js .mjs .cjs | Function, generator, method | JavaScript | Yes | No |
| Java | .java | Method, constructor | Java | Yes | No |
| TypeScript | .ts .tsx .mts .cts | Function, generator, method | JavaScript | No | No |
| Go | .go | Function, method | Go | Yes | No |
| Rust | .rs | Function item | Rust | No | No |
| C# | .cs | Method, constructor, local function | C# | No | No |
| PHP | .php | Function, method | PHP | Yes | No |
| Ruby | .rb | Method, singleton method | Ruby | Yes | No |
| Kotlin | .kt .kts | Function | Kotlin | No | No |
| Swift | .swift | Function, initializer | Swift | No | No |

## Reuse and routing

- [Language registry](../backend/app/language_registry.py) owns aliases, suffixes, snippet heuristics, grammar variants, function kinds, scope boundaries, analysis profiles and model eligibility. Legacy language-service imports and HTTP response shapes remain available. Use explicit language tags when possible. Snippet inference is heuristic, particularly for related languages and fragments. Headers ending in .h still map to C. TSX and tagless PHP use content-sensitive grammar selection.
- [Parser](../backend/app/services/parser_service.py), [analyzer](../backend/app/services/analyzer.py), [static rules](../backend/app/services/vulnerability_service.py), [language profiles](../backend/app/services/language_rules.py) and [taint analysis](../backend/app/services/taint_service.py) retain the existing implementations. Rule and taint coverage varies by language and relies on patterns and source order.
- [AST](../backend/app/services/ast_service.py), [CFG](../backend/app/services/cfg_service.py), [DFG](../backend/app/services/dfg_service.py) and [CPG](../backend/app/services/cpg_service.py) remain shared. PHP variable_name and Swift simple_identifier now participate in exact AST-to-DFG linking. Function subtrees retain Go, PHP and C# jump context. Multilingual coarsening retains CFG anchors for expression bodies.
- [ML service](../backend/app/services/ml_service.py) resolves text eligibility from checkpoint declarations or established PrimeVul provenance. It rejects incompatible graph-input architectures in the text predictor. The frozen Hybrid R-GCN and GATv2 models remain C/C++ only. Their 773-feature input, training vocabulary and 34 directed relation IDs have not changed. Grammar availability alone does not authorize model scoring. The API text predictor does not supply graph inputs.
- [CrossVul evaluator](../backend/ml/evaluation/crossvul_eval.py) retains its historical extension subset and resolves it through the registry. The [function builder](../backend/ml/preprocessing/build_crossvul_functions.py) reuses registered function types and retains its six-language default.

## CrossVul and multilingual development partitions

The raw ZIP MD5 matched the recorded aa95465e9dc98ce222ab2f3aa7af5997. The [existing static evaluation](CROSSVUL_EVALUATION.md) reports 9,923 pairs across 11 languages and no Kotlin or Swift examples. It was not rerun. Fix-pair labels can include unrelated edits. See the [dataset card](MULTILANG_DATASET_CARD.md) for the historical commit split. The following counts use the separate local project split under data/multilang/project_split/processed.

| Language | Train | Validation | One named unit / 100 | Syntax errors / 100 | Other / 100 |
|---|---:|---:|---:|---:|---:|
| PHP | 14,971 | 3,246 | 29 | 71 | 0 |
| Python | 9,435 | 2,024 | 98 | 0 | 2 |
| Java | 8,557 | 1,862 | 79 | 20 | 1 |
| JavaScript | 4,267 | 940 | 73 | 22 | 5 |
| Ruby | 4,080 | 878 | 100 | 0 | 0 |
| Go | 1,996 | 433 | 100 | 0 | 0 |
| Total | 43,306 | 9,383 | 479 / 600 | 113 / 600 | 8 / 600 |

Train and validation contained 573 and 129 distinct project names with zero overlap. The syntax check took the first 100 validation snippets per language in file order. It parsed each original snippet and counted clean trees with exactly one registered named unit. Other means zero or multiple named units in a clean tree. This is a diagnostic sample without scoring or a complete graph coverage measurement. Standalone snippets may lose their class context. Investigate PHP, Java and JavaScript before expanding extraction. No synthetic wrapping or silent syntax recovery was applied.

## Schema and compatibility

[GraphRecord](../backend/ml/graphs/schema.py) retains function ID, label, split, language and source spans. Optional language_metadata records the selected grammar entry point, function syntax type and data-flow mode. Inconsistent metadata is rejected. Omitted metadata stays absent in serialized legacy records. The tensor-independent FunctionGraph and [edge encoder](../backend/ml/graphs/relations.py) keep original IDs 0–16 and reverse IDs 17–33. Spans use half-open UTF-8 bytes and one-based lines. Non-C/C++ extraction selects the named subtree while preserving original offsets. Use one complete named function per input row.

For [offline extraction](../backend/ml/graphs/extraction.py), call extract_function with a language ID or alias. For mixed JSONL use `--language multilingual` and provide language, func, target and a unique idx per row. Untagged and unknown mixed rows produce failures. Existing auto mode keeps C/C++ fallback and resume behavior. C/C++ annotation recovery remains restricted to those grammars. No new training, embedding generation, checkpoint writes or test split access occurred.

**Original audit limitations.** See [subsequent verification](LANGUAGE_GRAPH_VERIFICATION.md) for changes to Python, Java, JavaScript and TypeScript. At audit time non-C/C++ DFGs retained source-order linking. C/C++ use CFG reaching definitions with incomplete alias and predicate modeling. Non-C/C++ switch-like constructs can remain opaque, and labelled loop jumps, exception paths and Python loop else semantics are incomplete. Anonymous closures are not standalone named records. Untested syntax and missing graph inputs should be treated as coverage gaps. Prioritize source-mapped fragment handling and language-specific CFG/DFG fixtures before considering new model capabilities.

## Verification

[Registry regression tests](../backend/tests/test_multilingual_registry.py) cover aliases, synthetic graph integrity, mixed shards, malformed input, Unicode, variants, jump context and the exact relation table. The combined offline run passed 1,033 tests. The opt-in API test for a real text checkpoint was skipped. Both frozen checkpoint fingerprints matched and both classifiers rebuilt with strict state loading on CPU. Twenty existing train and twenty validation records from the v2 shards round-tripped byte-for-byte. Ruff and Git whitespace checks passed.
