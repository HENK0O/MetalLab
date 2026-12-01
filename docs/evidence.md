# Revision evidence and paired decisions

## Benchmarked optimization candidates

The research agent consults a versioned registry of completed A/B experiments when it reviews an engine. Entries identify the intervention, source revisions, model, chip and workload. Each includes paired results, quality checks, artifact digests and the conditions for a new comparison. [Optimization registry](../src/metallab/science/optimization_registry.json)

The JSON and Markdown reports include trials for the selected adapter and model architecture. Each trial lists known differences and missing observations for the current run. A matching source symbol links the proposed experiment to earlier work on that function. Two changes in the same function can have different effects.

When local model research is enabled, the model also receives a bounded selection of trial results, prioritizing the current optimization objective and matching conditions. These records describe the tested intervention and how to validate it on another model. They contain no excerpts from the selected local checkout.

A `validated` outcome records a gain under the tested conditions. A `rejected` outcome records a decision against adopting the measured intervention. An `inconclusive` outcome preserves a signal whose sign or magnitude needs confirmation. The registry supplies historical evidence for review. Adoption requires a new paired comparison on the intended model and runtime, including output, latency and memory checks.

## What a search result identifies

Registration resolves a local branch, tag or commit to one SHA. MetalLab copies the selected commit and its complete tree into a private Git object store, makes a detached baseline and retains up to 120 ancestor commit subjects. The selection can come from a linked worktree. The original index, refs and uncommitted files stay in place. A shallow source may have fewer history records. The owned repository configures Git to materialize every tracked symbolic link as a regular file containing its target text. The evidence index skips these entries, and patch review rejects edits to their Git link mode. Missing submodule content, LFS pointers and oversized trees produce explicit preflight errors. The owned copy is offline and shallow at the selected commit. Its baseline source files are read-only. [Git worktrees](https://git-scm.com/docs/git-worktree)

Search covers UTF-8 Rust, Python, C-family and Metal code, supported build metadata, optimization notes, benchmark sources and selected measurement manifests. Interpretation uses line-bounded symbol and text extraction. A SQLite FTS5 index combines path, symbol and body matches. Unchanged Git blobs share extractor results. Each snapshot has independent coverage, evidence rows and commit anchors. An extractor version change rebuilds that snapshot's index atomically.

Results carry the commit, Git blob ID, relative path, symbol, line span, evidence kind and a confidence explanation. Recognized public upstreams receive pinned URLs. Private excerpts stay local. Static guards, macro definitions and embedded shaders establish places to investigate. An active-path finding needs an independent run-scoped observation. A journal can support a historical negative finding while a newer implementation remains eligible for a different workload. Review a passage in its original context before generalizing. A search without matches leaves coverage uncertain.

Deep reports compare up to three pinned definitions for each mechanism. The report explains which callers, tests and operations motivated the ranking, and proposes measurements that can distinguish the paths. Use a matched runtime trace to establish where the measured work ran. Apple documents dependency inspection and Metal system tracing in its [Metal developer tools guide](https://developer.apple.com/metal/tools/).

The saved workload records its input kind. For a text-only MLXL3 request, the research agent excludes the Inkling and LFM3 image encoders before choosing source candidates. Positive execution counters give the matching verifier priority. When the evidence does not establish that the specific operation ran, the report asks for an invocation count on the saved request before comparing a change. Older reports retain their original export and show an updated recommendation when the original target falls outside the text workload.

Use **Reanalyze saved measurement** on a superseded report to generate a new analysis from the same completed baseline and registered source. The new report links back to the original. **Comparisons for the original proposal** lists comparisons recorded under the original proposal signature.

For allocator cache-clear proposals, a compatible native runtime records exact completed calls and cumulative host time during a matched replay. The report links to the request-scoped capture. [Measure allocator cache clears](operation-traces.md)

## A reproducible MLXL3 query

The source inspection used MLXL3 commit `ede7f3b8d8cbdc995726d48ffff50b276338c039` with Git 2.54.0 on arm64 macOS. Extractor `symbols-v2` indexed 134 of 1,898 tracked files, representing 3,017,980 source bytes and 120 history subjects. The other 1,764 files fell outside its configured paths, types, encoding or size limits. The 4 MiB per-file cap includes the optimization journal at this revision. The aggregate indexed input cap is 64 MiB.

- Searching for `rejected prefill` retrieved historical discussion at lines 229–258 of the optimization notes. The blob is `9c34cbb029993215405c2bef012ee455a84ceb6d`. The source describes past measurements under their own conditions. [Pinned journal passage](https://github.com/HENK0O/mlxl3/blob/ede7f3b8d8cbdc995726d48ffff50b276338c039/docs/metal-quantization-optimization.md#L229-L258)
- Searching for `prefill` retrieved `prefill_capture_start` at lines 28–32 of `native/src/dflash.rs`. The blob is `ab576e9164621863305468a0464220a12510a0f2`. This query established the presence of a source symbol. Its activation and timing remain unverified by code search. [Pinned Rust symbol](https://github.com/HENK0O/mlxl3/blob/ede7f3b8d8cbdc995726d48ffff50b276338c039/native/src/dflash.rs#L28-L32)

Register that revision, wait for the indexing job and enter the queries in Evidence. To corroborate a result in the original checkout, run the following read-only commands.

```sh
git rev-parse ede7f3b8d8cbdc995726d48ffff50b276338c039:native/src/dflash.rs
git show ede7f3b8d8cbdc995726d48ffff50b276338c039:native/src/dflash.rs
```

## Comparing configurations

An experiment freezes the objective, direction, practical effect, memory and TTFT guardrails, required cases, held-out cases, measurement identity and random seed. Each sample records its own raw artifact reference. The scheduler warms both conditions, interleaves fresh control and candidate trials and screens using two pairs. Confirmation uses eight new pairs for each primary and held-out case. Repeating the run keeps test inputs and termination rules stable. Process and model loads restart on each trial. Filesystem caches may remain warm.

The objective summary gives separate baseline and candidate medians, the median paired absolute difference, and the median of paired percentage effects. For throughput an increase is beneficial. For a lower-is-better objective the percentage sign changes so a positive effect still means improvement. With four or more valid pairs, MetalLab resamples whole pairs 1,000 times with a fixed seed and reports the 2.5th and 97.5th percentiles of the median effect. These intervals describe this finite protocol and cannot remove systematic drift.

A validated improvement requires the lower objective bound to exceed the practical floor on every required case, the upper guardrail bounds to fit the limits, exact greedy output and stopping parity, distinct measurement IDs, and comparable frozen inputs. A two-pair screen can only produce a provisional result. The absolute memory ceiling applies to every measured pair. Invalidated blocks retain their indices and reasons. Missing metrics, missing replay references and unavailable quality evidence prevent a validated result. Independent trials and held-out inputs are required for confirmation.

The offline planner varies one supported prefill step at a time. It ranks nearby values first, records the configuration already in force, suppresses prior effective attempts and can prioritize neighbors of a promising result. An evidence link explains where to investigate a mechanism. Licensed external papers or provider suggestions remain hypotheses until tested.

## Reviewing a source change

Register an exact base revision, select a short list of approved engine paths and submit a unified diff. MetalLab checks the allowed paths against tracked regular files and applies the patch only in a detached candidate under its owned repository. Changing dependencies, build hooks, tests, harnesses or metadata requires separate review outside this path. The patch record names the base and the SHA-256 of the normalized Git diff. A developer can export the patch, inspect it locally and run `git apply --check` in a checkout of that base before deciding whether to apply it.

The cleanup preview enumerates one candidate's generated directory and its retained patch digest. Removal requires its exact experiment ID, an explicit confirmation, a matching inode and owned Git repository, a free lease, and an unchanged reviewed diff. Untracked or additional edits block removal. Recovery inspection only lists registered, incomplete or changed records. Each retained registry permits subsequent review of the decision even after the candidate worktree is removed.

## A scoped source hypothesis

For the measured greedy MLX-LM path, the offline planner recognizes an exact committed blob at version 0.32.0. After yielding the first token, `generate_step` resumes with its counter at zero and clears cached allocations. When a baseline records subsequent tokens, MetalLab can propose omitting this one initial eviction while retaining the periodic clears. The source recipe scopes the edit to one guard. It records the source anchor and the run that motivated the proposal. The physical control run `b45ce58769554215884ad22755a0ec85` supplied the baseline scope. A detached candidate accepted the generated patch at the pinned revision. Its normalized diff has SHA-256 `a01ae57c2f6d9ab10e49d671fa67114d1aae6ae1d81ea94654a7987d32caca34`. This review produced no source performance verdict. [Pinned decode guard](https://github.com/ml-explore/mlx-lm/blob/44b42cc137763309b0662284ce12d7a95b8c5d99/mlx_lm/generate.py#L454-L470)

Retaining cached allocations could increase memory pressure. Validation must cover exact token and stopping parity, allocator and host memory, TTFT, fresh paired decode timings, and a sustained case crossing the next eviction boundary. The scoped local provider option requires explicit approval to send the five-line excerpt to a loopback model. Its reply must preserve the evidence identity and express one approved semantically equivalent guard change. A separate digest approval and verified worker are required to run the resulting source.
