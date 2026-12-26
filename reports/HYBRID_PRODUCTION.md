# Production scanner migration to Hybrid R-GCN V2

21 December 2026 · v1.0 primary release, epoch 2

## Dependency audit and resolution

The old scanner defaulted to two absent files under data/checkpoints, best_codebert.pt and decision_policy.json. The available CrossVul classifier has different training data. The old text loader explicitly rejected HybridClassifier. Replacing only the filename would still omit graph inputs, graph-guided attention and the matching decision rule.

| Area | Production behavior |
| --- | --- |
| [Configuration](../backend/app/config.py) | Hybrid is the default. Checkpoint and policy paths resolve from the repository root. CodeBERT is an explicit legacy option with its own paths. |
| [Scoring](../backend/app/services/ml_service.py) | Checks C/C++ eligibility before loading. The process-wide scorer verifies the pinned manifest, exact policy, checkpoint stream and sibling vocabulary. Health checks avoid loading a cold model. |
| [Inference](../backend/ml/hybrid_inference.py) | Reuses v2 function extraction, GraphCodeBERT alignment, the frozen semantic encoder, PyG features, text collation and strict checkpoint reconstruction. One function at a time, serialized access, inference mode and a CPU retry on CUDA failure. |
| Scanner outputs | Snippets, uploads, ZIP scans and CLI use the same scorer. Results expose model identity, device, threshold, function positions, truncation and skipped counts. The web UI and Markdown use the model name supplied by the backend. Static findings, CI gates and risk scores remain independent. |
| Deployment | The Docker build includes the two tracked production JSON files. Weights, vocabulary and offline encoder cache must be provided separately. The default image remains static-only without the optional ML dependencies. |

Unusable graphs stay unscored. A graph failure does not prevent later functions or ZIP members from being evaluated. A missing or incompatible release leaves static analysis available. GATv2 is not substituted. The remaining 11 registered languages stay static-only.

## Release checks

- [Production manifest](../releases/v1.0/production.json) SHA-256 (LF) `191752ed331d1e8ba55f68ebf4e28ab63dc8d70e0b566a8ceec6a4c228d8b852`
- Hybrid checkpoint SHA-256 `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0`
- Node vocabulary SHA-256 `659c81a019c7b6636ce6ef37865a64568f798385aed4ccc2b1362dcdaa934943`
- Frozen FP16 GraphCodeBERT encoder fingerprint `1beaa426b34af2845cd158337293c61d33f99b48f244d04c9ef20f06a0300573`
- Tokenizer fingerprint `b9aad4c0f8fe7c33026ec03c76c8570ddf61ef1f9d93f77dedd49466239701e7`
- Training feature configuration fingerprint `4a12b51301bdc17416de1f2a39c5fb18f740a02b0b8d171efd4ce51433366194`

The release checkpoint and source hashes matched. The zero-based checkpoint epoch is 1 and the selected epoch is 2. The architecture matched the release snapshot, and strict state loading succeeded. The file contains a NumPy RNG array. The verified stream uses weights-only loading with the requisite NumPy types scoped to that load.

The encoder, tokenizer and training configuration hashes were recomputed against the v2 validation feature specification. The historical cache builder script hash matched the recorded pipeline fingerprint. Its configuration includes CUDA, batch 16 and group 64. The historical cache grouping is provenance. Live requests never write to the training cache or require a dataset.

## Input contract

1. Extract C/C++ functions and use the training grammar fallback, safe annotation recovery, statement coarsening and deterministic limits of 512 nodes and 2,048 forward edges.
2. Align original UTF-8 source with the retained graph DFG. Reuse the same guided chunks in both branches, with 512 positions, 128 overlap and at most eight chunks.
3. Pool visible semantic tokens with FP32 segmented means, retain zeros for unmatched nodes and round through FP16 as in the feature cache. Concatenate 768 semantic columns and five structural columns. Preserve the 17 forward and 17 reverse relation IDs. Placeholder labels are discarded before inference.
4. Run the fine-tuned hierarchical GraphCodeBERT and R-GCN branches through the restored fusion head. Apply sigmoid in FP32. CUDA uses BF16 autocast for the classifier when supported. CPU promotes verified FP16 encoder weights to FP32 and uses smaller chunk batches.

## Decision policy

The [generator](../releases/v1.0/build_production.py) checks release files, joins epoch-2 validation predictions by function ID and label, and evaluates complete score ties. It maximizes recall subject to a 5% validation false-positive budget, keeping the highest threshold at equal recall. [The policy](../releases/v1.0/hybrid_policy.json) pins the validation manifest, prediction file and checkpoint hashes.

The scanner flags a score **greater than or equal to 0.642432451248169**. The saved F2 threshold of 0.63 remains untouched. On the 15,567 historical validation functions, the selected point produced 259 TP, 750 FP, 14,343 TN and 215 FN. Recall was 54.64%, precision 25.67% and FPR 4.97%. Counting excluded positives as misses gives 36.12% full-source recall. These results describe the stored validation predictions. They do not guarantee future FPR.

## Verification and limitations

The first 128 validation rows reproduced the saved graph hashes and guided token chunks. On the first 16, all structural columns and token counts matched. Mean per-function absolute embedding difference was 0.000204. CUDA matched all 16 saved decisions with mean absolute score difference 0.000382 and maximum 0.003014. Peak CUDA allocation in that check was 820.4 MiB. A CPU replay of the final function scored 0.860744 versus 0.860604 saved. Different batching, padding and precision can change near-threshold decisions. This small ordered sample checks compatibility and cannot establish an accuracy estimate.

The [production tests](../backend/tests/test_hybrid_production.py) exercise actual CPU and automatic CUDA inference through synthetic API, history, ZIP and CLI fixtures. Additional cases cover partial graph coverage, tampering, threshold equality, nonfinite values and simulated CUDA memory exhaustion. The deployment still depends on compatible PyTorch, PyG, Transformers and tokenizer versions. The default static Docker smoke later passed in CI. Containerized ML remains unverified. See [deployment verification](DEPLOYMENT_VERIFICATION.md), the [production inventory](STORAGE_AUDIT.md#minimum-production-handoff) and the [open Transformers advisory](SECURITY_AUDIT.md).

The final 42-module run passed 1,138 tests in 29.74 seconds. The only skip was the opt-in standalone legacy CodeBERT test. All 47 warnings came from PyTorch and PyG compatibility notices. Ruff, JavaScript syntax, release verification and git diff --check passed.

### Repeat the production smoke tests

From the repository root in PowerShell with the local frozen assets and development dependencies installed, run

```powershell
$env:CODESENTINEL_HYBRID_E2E='1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='3'
.venv\Scripts\python.exe -B releases/v1.0/verify.py
.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider backend/tests/test_hybrid_production.py
```

The metadata builder requires the local validation evidence and writes only the two production JSON documents. It is unnecessary at scanner startup. No training, test-split access, deletion or modification of existing datasets, caches or checkpoints was performed.
