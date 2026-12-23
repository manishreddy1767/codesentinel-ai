# Application audit, 23 December 2026

## Scope

Reviewed scanner input, multilingual routing, static findings, production ML display, storage, history, downloads, CLI output, API behavior and the nine frontend pages. Tests used fixtures and isolated storage. No training or held-out dataset evaluation ran.

## Confirmed defects and changes

| Area | Finding and correction |
|---|---|
| Static analysis | Comment text triggered rules and taint checks. Mask parser-recognized comments while retaining byte positions and line breaks. Check C/C++ call findings against source with literals masked. Keep the original graph and model input. |
| Secret reporting | Detected credential lines appeared in excerpts, including adjacent findings. Redact those lines and omit raw linked graph text in CLI output. Test API storage and both export formats. |
| Repository scans | Failures counted as analyzed files. Total failure could produce a perfect score. Return file diagnostics, no aggregate score and no history entry when all analyses fail. Show partial failures in results and Markdown. |
| Model reporting | Report skipped scoring reasons including time limits and graph failures. Show the exact Hybrid threshold and include equality in review wording. Model review stays separate from static severity. |
| CLI | Recognize suppression directives in parsed comments only and recompute file risk after suppression. Total failure exits with code 2. SARIF includes failure notifications. |
| Analyze page | Wire the visible filename to requests. Use a plain text editor and explicit example, copy and clear actions. Default uploads to extension detection. Remove inert configuration controls, the fake threshold, fixed line numbers and redundant profile links. |
| History and reports | Route deletion through the authenticated client and clear matching session results on success. Support mixed-language history filtering. Share the pager so older JSON and Markdown reports are reachable. Ignore stale filter responses. |
| Redundancy | Reuse the existing persistence helper and API request path. Preserve compatibility exports, historical scripts and frozen model implementations. |

## Verification

- 925 application and static-analysis checks passed, including the frozen Hybrid CPU and automatic-device integration tests. One optional legacy CodeBERT integration check was skipped. Its checkpoint and decision policy are absent.
- 11 Chrome checks passed across the browser suite and added pagination and failure-display check. An earlier Settings navigation was interrupted by a browser network suspension and passed on rerun. The browser harness blocks external assets, so CDN-dependent visual styling remains unverified.
- Ruff, git diff --check and the release fingerprint verifier passed. Hybrid R-GCN V2 and GATv2 remain frozen.

## Limits

The changes apply to new scans. Existing stored results and downloaded reports were preserved and may still contain sensitive excerpts or old scores. Review historical exports before sharing. Redaction covers detected credential lines only. Static rules remain heuristic, especially for malformed input, macros and indirect calls. This audit did not run a production deployment or remote CI.
