# Verification matrix

The portable tier runs the application against deterministic fixtures. The native tier uses separately prepared, trusted runtimes and locally available weights. The public CI job has read-only repository permissions and runs on a hosted Linux CPU runner.

| Surface | Observed result | Scope |
| --- | --- | --- |
| Agent and packaging | Source distribution and wheel build. Installed wheel serves its bundled UI. | CPython 3.12, arm64 macOS 27.3 build 26C5047e. |
| CLI, API and browser | Ticket exchange, CSRF, state persistence, event cursors, idempotent jobs, experiment screening and confirmation, report downloads and bounded research tested. | Portable Python integration suite and Chromium against an installed wheel. |
| MLX-LM | Repeated physical greedy generation and paired screening on synthetic weights. Fresh-process SmolLM2-135M-Instruct smoke run completed with 16 tokens, timing and allocator memory. | Apple M5, 24 GiB. MLX-LM 0.32.0 and MLX 0.32.2. The pretrained test covers a baseline. |
| MLXL3 | Native protocol and runtime revision verified. Completed Qwen3.8 Flash Next EXL3 text generation with native throughput and allocator data. | Apple M5, separate single cold run. Qwen3.6-35B-A3B EXL3 reached the macOS memory-pressure guard, including a zero-cache attempt. |
| Proposal verification | Replayed the archived Inkling 2 Mini R8 control on MLXL3 2.0.39 and matched the primary output hash. Imported five archived AC pairs per workload via the report endpoint and downloaded the immutable evidence. | Pretrained Inkling EXL3 on Apple M5. Matching ordered hashes passed the output check. The verdict was `incomplete` because confirmation requires eight pairs per workload. [Paired evidence](../examples/native/mlxl3-inkling-external.json) |
| Profiling | Native CPU sample captured and hash verified. XML import and private file download exercised. | Sample reports and Instruments imports are associated with a run. An on-device Metal Instruments capture remains unverified. |
| Allocator operation trace | A replay of a native Inkling 2 Mini text baseline matched the 16 ordered output tokens and recorded zero completed calls to `mlxl3_clear_cache` between its first and last output tokens. | Apple M5, MLXL3 2.0.39 with the registered trace patch on revision `21768f7d`. WebKit displayed the count and retrieved the saved capture. [Trace protocol](operation-traces.md) |
| Source research | Committed MLXL3 sources and negative historical outcomes resolved to stable anchors. | Index coverage and historical scope are recorded per snapshot. |
| Worker execution | Disabled on the acceptance Mac. Reviewed worktree, digest, denial and cleanup tests use portable controls. | No administrator-enrolled native worker was available for a live source experiment. |

Published native samples and run-specific limitations are in [the evidence directory](../examples/native/) and the [adapter guide](adapters.md). The first-run commands and policy boundaries are in the [operations guide](operations.md). The release acceptance gate for a provisioned native source worker remains open.

The native review-only acceptance run used MLX-LM baseline `aac6becdb231479c9eb5fa0258005b46`. Session `4cfdc70f08844352b1f91a43324704e6` reserved one attempt and produced proposal `1f2ddeb5c9914efd81aaccb4320d3dfa` from the pinned decode loop. The exported patch matched the reviewed SHA-256 `a01ae57c2f6d9ab10e49d671fa67114d1aae6ae1d81ea94654a7987d32caca34`. The live API reported an unavailable native worker on approval. The cleanup preview resolved the registered candidate worktree.

The primary adapter also completed a clean CLI-to-export replay at MLXL3 `21768f7d`. This tree contains six tracked symbolic links. Git materialized them as inert text in MetalLab's detached snapshot. The 16 generated tokens had the same native output hash as the earlier direct adapter measurement. The live evidence index classified DFlash as implemented but inactive and left MTP activation unverified for this query. The runs are independent baselines with uncontrolled OS cache state. [Shareable CLI replay](../examples/native/mlxl3-cli-replay.json)
