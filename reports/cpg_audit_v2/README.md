# PrimeVul C/C++ extraction audit

The revised extractor recovered 7,643 functions including 378 positives. No prior successes were lost. All 203,230 training and validation rows were replayed with the original split source hashes, automatic grammar choice, statement coarsening and 512-node / 2,048-edge limits. No test inputs, training or changes to archived datasets or model artifacts.

## Class coverage

Split | Label | Total | Original graphs | Revised graphs | Recovered | Failure rate before | Failure rate after | Remaining
---|---|---:|---:|---:|---:|---:|---:|---:
train | negative | 175285 | 146887 | 153490 | 6603 | 16.20% | 12.43% | 21795
train | positive | 5564 | 4166 | 4515 | 349 | 25.13% | 18.85% | 1049
train | all | 180849 | 151053 | 158005 | 6952 | 16.48% | 12.63% | 22844
valid | negative | 21664 | 14431 | 15093 | 662 | 33.39% | 30.33% | 6571
valid | positive | 717 | 445 | 474 | 29 | 37.94% | 33.89% | 243
valid | all | 22381 | 14876 | 15567 | 691 | 33.53% | 30.45% | 6814

## Failure audit

Original failure counts and recoveries below use the first applicable diagnostic category. A single-function mismatch in either grammar takes precedence over missing tokens, then other syntax errors. These diagnostic labels do not establish that the source is malformed. A clean parse with a complete definition is still required.

Category | Train original | Train recovered | Valid original | Valid recovered
---|---:|---:|---:|---:
Blank AST type | 3255 | 3255 | 440 | 440
Function count or completeness | 1229 | 0 | 99 | 0
Missing token | 8937 | 270 | 3349 | 24
Other syntax | 16375 | 3427 | 3617 | 227

Tree-sitter emits a literal newline terminal for preprocessor directives. Naming it preproc_newline retained text, offsets and AST connectivity. The original graph validator rejected all 3,695 affected graphs. Narrow declaration retries account for the other 3,948 recoveries. Observed annotation occurrences are in the split JSON files. Retries mask exact byte ranges with spaces, preserve the source, reject invalid owners, and record annotation names. Known annotation spellings can still be redefined by a build system.

All remaining failures are parser rejections. A separate first-match textual screen of remaining train / valid failures found directives in 5,003 / 1,358, macro-like headers in 6,981 / 723, macro-like body calls in 4,619 / 515, C++ markers in 233 / 1,276 and other patterns in 6,008 / 2,942. These are clues only. Do not erase arbitrary macros, fabricate tokens or assume a build configuration. Validation still has materially lower coverage. Positive training functions still fail more often than negatives.

## Graph integrity and semantics

Conditional compilation now follows both possible arms, including returns and joins, without runtime reads of condition macros. Indirect stores preserve address reads, compound writes avoid double counting, indirect increments read their operands, and bound callback calls read the callee. The analysis remains intraprocedural. It does not expand arbitrary macros, track heap aliases, resolve build-dependent declarations or model library side effects. A memcpy argument read does not establish a definition of the pointed-to memory.

Split | Graphs | Nodes | Edges | DEF_USE | Pruned | Missing entry or exit | Unknown nodes
---|---:|---:|---:|---:|---:|---:|---:
train | 151053 → 158005 | 11767650 → 12680052 | 17859685 → 19269786 | 3652621 → 3950816 | 2229 → 2642 | 0 | 0
valid | 14876 → 15567 | 1441658 → 1548796 | 2127419 → 2283763 | 568354 → 611842 | 685 → 760 | 0 | 0

All emitted graphs passed typed construction, relation membership and source byte bounds checks. Counts are aggregate over different cohorts. They do not directly measure semantic accuracy. Pruning still affects 536 of 4,515 training positives and 187 of 474 validation positives.

## Runtime and reproducibility

Six workers. Full revised runs took 735.56 s on training and 39.82 s on validation including source verification and audit overhead. Training included an anomalously long initial interval of 511 s through 10,240 rows. No original full-run timing was assumed. A separate back-to-back wall-clock replay selecting every 40th row starting at line 1 took 5.40 → 5.69 s on 4,522 train rows and 1.88 → 1.60 s on 560 validation rows. These short measurements include startup and I/O. No reliable speedup claim. All 4,133 successful sampled baseline graph hashes matched archived graphs. Revised decisions and graph digests repeated exactly on all 5,082 sampled rows.

## Cache and checkpoint migration

Split | Identical graph | Changed graph | Newly recovered | Fresh graph features
---|---:|---:|---:|---:
Train | 131421 | 19632 | 6952 | 26584
Valid | 12892 | 1984 | 691 | 2675

Graph content hashes cover labels, node order, types, spans and edges. Rebuild separate manifests, shard indices, graph-guided tokenization, structural features and FP16 embedding records for the 29,259 changed or new inputs. Unchanged records remain candidates for reuse only after source, graph, tokenizer, model, configuration and checksum checks. Join by function ID and split because positional indices shift. Plain source tokenization for unchanged source may be reused by identity. Add missing plain tokens for newly aligned inputs. The existing training vocabulary had zero unknowns and all 34 forward/reverse relation IDs matched. No dimension changes are required.

Verified existing cached FP16 payloads for one unchanged record per split. Fresh in-memory GraphCodeBERT features for one changed, one annotation and one newline recovery per split plus those two cached records yielded eight 773-wide PyG graphs. Strict CPU loading and inference yielded eight finite logits per model. Checkpoint SHA-256 matched prior fingerprints.

- GATv2 `9b6df9e587e53c10d821db28cf9effdfdabaeb51a471bad31a2a4e76263053ea`
- Hybrid R-GCN `675d0e85272484707a822008b11f5b85985ae5e8e32e2612d2ffbeb410609254`

Inference compatibility does not establish accuracy. Keep prior results tied to the original pipeline. Re-evaluate on matched validation IDs and separately on recovered cases before adopting new thresholds. Retrain for a revised-cohort training comparison. No production graph shards or feature caches were replaced or generated.

## Evidence

[Train audit](train.csv) and [validation audit](valid.csv) list function IDs, labels, original diagnostic categories, outcomes and revised digests. [Train totals](train.json) and [validation totals](valid.json) include per-class statistics and summed worker times on the original sample pass. Separate wall times above come from the dedicated paired replay. Audit scripts and the pre-edit snapshot are local under artifacts/cpg_audit_v2. 487 targeted tests passed, including the new [regressions](../../backend/tests/test_cpg_recovery_flow.py). Git whitespace checks passed.
