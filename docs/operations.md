# Running an investigation

## Agent lifecycle

Start a foreground agent with `metallab serve --open`. For an explicit background process, use `metallab start`, `metallab browser`, and `metallab stop`. Set `--workspace PATH` before the command or set `METALLAB_WORKSPACE`. Use the same selection in each terminal. The parent directory must be accessible and the workspace itself must be owned by the current user with mode 0700. Select a directory outside your source and model checkouts.

`metallab doctor` reports the native architecture, operating system, available instrumentation and worker enrollment. `metallab status` requires an active agent and returns registered objects, active jobs and capability state. If the address is busy, choose another port with `serve --port PORT`. Launch another browser session with `metallab browser`. For manual entry, `metallab browser --print-token` prints a one-time code valid for 90 seconds. The browser exchanges it for an HttpOnly session. The local runtime credential and agent log belong in the private workspace.

## Find optimizations on a local model

Select **Find local models** under **Setup**. MetalLab checks known model stores, including MLXL3 Desktop and supported local MLX weights. **Search a specific folder** lets you point it at downloaded files elsewhere. This scan reads model metadata. Full verification happens when you start a check. GGUF requires a different inference engine.

Select a model and open **Quick benchmark**. The guided check measures a fixed text workload. For MLXL3, it surfaces features and their observed or requested state. For MLX-LM, it also screens a smaller prefill chunk when the measured prompt spans more than one chunk. A promising screen requires a separate confirmation before a gain is established. You can cancel the check and inspect its baseline or comparison as soon as each becomes available.

MetalLab uses a compatible registered engine first. MLXL3 Desktop can provide measurements on its own. A matching local checkout adds source evidence. When the executable is detected automatically, a blank revision uses its reported commit. With an explicit executable, a blank revision uses the checkout's `HEAD`. The registration verifies that the runtime matches the selected source.

## Run the optimization agent

On **Setup**, choose a model to see its runtime and **Engine source**. MetalLab looks for a local Git checkout containing the revision reported by the runtime. If a checkout is missing or you want to use a custom build, open **Configuration** and choose the source manually. You can remove a manual override from the same section. Select **Find optimizations** to use saved MLXL3 Desktop settings when available or the controlled benchmark otherwise. **Configuration** also shows the checkout and commit and lets you change the benchmark profile, prompt and token budget.

The job measures the baseline, then compares several plausible definitions per mechanism using callers, tests and the operations in each body. It links negative historical evidence to the site it names and proposes a capture to distinguish competing paths. When prior baselines match the engine, hardware, model, workload and settings, the agent checks output token IDs or the native token hash before including their observed range and median.

Enable **Search public papers and upstream code** for up to eight public requests. The agent uses early results to choose follow-up searches, groups duplicate versions and compares retained primary sources against the local operation, hardware and objective. The report shows the search purpose and distinguishes platform references, transfer leads and background. Public requests use generic inference topics. A compatible loopback model can propose additional evidence-linked experiments. Sharing bounded source excerpts with that local model requires a separate selection.

The progress view shows model loading, baseline measurement and research progress. **Stop and save report** stops a running benchmark or finishes at the next bounded research checkpoint. It saves a partial Markdown and JSON report describing the last completed work and any missing measurements. A baseline failure still allows source analysis if the engine and workload were registered successfully. The result shows the leading proposed experiment, why it was selected and how to test it, with the measured observations below it. Download Markdown directly or open **Evidence and report details** for the structured JSON and underlying measurement.

## Fixture walkthrough

1. Run `metallab --workspace ~/.metallab-demo serve --fixture --open`. The agent queues a synthetic baseline. The Runs view shows its job, metric units, quality and raw samples.
2. Open **Experiments**, select the completed run and change the prefill step to 512. Inspect the screening verdict, held-out confirmation and raw pairs.
3. Open **Research** and start a session with two candidates and a five-minute deadline. The agent ranks eligible parameter changes, accounts for each attempt and records an explicit finish reason.
4. Open the report preview, inspect its shareable fields and export the bundle. Select **Evidence** and search for `prefill` to inspect the fixture attribution.

## Native and scripted use

Start an empty workspace and register a trusted engine checkout, its immutable revision and a compatible local checkpoint. The MLXL3 executable must match the registered bridge revision. Supply the interpreter from the pinned environment for MLX-LM. See the [native guide](adapters.md).

```sh
metallab engine add --adapter mlxl3 --path "$CHECKOUT" --revision "$COMMIT" --executable "$MLXL3_BINARY"
metallab model add --path "$LOCAL_MODEL"
metallab workload add --name "Short greedy decode" --prompt-file prompt.txt --held-out-file held-out.txt --max-tokens 32 --seed 0
metallab baseline run --engine "$ENGINE_ID" --model "$MODEL_ID" --workload "$WORKLOAD_ID"
metallab job status "$JOB_ID"
metallab baseline status "$RUN_ID"
metallab evidence search prefill --engine "$ENGINE_ID"
metallab profile cpu --run "$RUN_ID"
```

The JSON output of a registration includes its `id`. Baseline submission includes both the job `id` and `run_id`. For MLX-LM substitute `--adapter mlx-lm --executable "$MLX_PYTHON"`. A guided configuration experiment uses a completed MLX-LM or fixture baseline.

```sh
metallab experiment run --run "$RUN_ID" --prefill-step-size 512 --objective prefill_tps
metallab research start --run "$RUN_ID" --max-candidates 3 --wall-seconds 1800
metallab research status "$SESSION_ID"
metallab research pause "$SESSION_ID"
metallab research resume "$SESSION_ID"
metallab research stop "$SESSION_ID"
metallab export "$SESSION_ID" --format zip --output investigation.zip
```

Pause allows the current bounded measurement to reach a checkpoint. A partially measured candidate consumes its attempt and remains in history. Resume considers the next eligible change. Stop requests cancellation of active dispatch. An unexpected restart interrupts in-flight jobs and leaves research paused. The original UTC deadline remains in force during a pause or shutdown. A completed or stopped session requires a fresh start. Input registration and dependency provisioning take place before a session is authorized.

## Optional evidence and research

Import a note with `metallab evidence import --engine "$ENGINE_ID" --title "Allocator notes" --file notes.txt`. Notes are local, unverified claims. Import supplementary captures with `metallab profile import --run "$RUN_ID" --phase prefill --path "$TRACE"`. CPU captures use a fresh, unscored process. A private trace download requires an authenticated browser session.

Research defaults to one worker, three candidates, 30 minutes, a per-job limit, a finite artifact allowance and zero external calls. Set `--public-url` on a particular session to allow one bounded request to a pinned upstream document or versioned arXiv abstract. Set both `--provider-endpoint` and `--provider-model` to allow one recipe suggestion from an explicitly configured loopback endpoint. The connector sends a metric name, adapter name, allowed values and opaque evidence IDs. Response size, permitted parameter values and references are checked. Calls are reserved before use, including failures. The local provider shares the measurement lock. Billed remote providers are unavailable.

## HTTP and export contracts

The API lives under `/api/v1`. Read the workspace with `GET /state`, or inspect an individual run, job, session or experiment by ID. Submit to `POST /baselines`, `/experiments` or `/sessions`. Supply the same `Idempotency-Key` to recover a previous submission. Reusing a key with different inputs returns HTTP 409. CLI scripts can supply `--idempotency-key KEY` before the command. The progress stream at `GET /events` supports `Last-Event-ID` and `?after=N`. Each ordered event has an integer `id`, a UTC timestamp, a target ID, a state and a message. Use the status endpoint after reconnecting. Requests exceeding 1 MiB are rejected. CLI exit codes are 0 for success, 1 for a local or transport failure, 2 for invalid CLI syntax, and 3 for an API error. Error JSON contains `error.code` and `error.message`.

Use `GET /exports/ID?format=json` to preview the shareable projection. A ZIP contains `report.json`, `report.md` and `SHA256SUMS`. From the extracted directory run `shasum -a 256 -c SHA256SUMS`. To replay, supply the private prompt and held-out files and registered weights, verify their digests, substitute local paths and compare fresh runs under the same policy. Raw measurement downloads, trace downloads and source patches are separate explicit actions. Review a patch with `metallab experiment patch "$EXPERIMENT_ID"`. Export before removing a worktree.

## Storage, recovery and maintenance

Open **Settings → Benchmark storage** to inspect approximate allocated bytes for source copies, reports and samples, and CPU profiles. Open an engine build and select **Preview build archive** to see how much of its managed source copy you can reclaim. **Archive build** removes it from new benchmark selections and preserves its measurements, reports, and indexed evidence. Finish any work using that build first.

After archiving, **Preview source cleanup** appears for an intact copy that no active registration uses. Confirm the preview to release those local source files. Review and remove any pending candidate worktrees before reclaiming the source copy. Register a build again to use it for new work.

Stop the agent, copy the entire private workspace to protected storage and preserve permissions. The directory contains SQLite records, immutable artifact files, owned Git copies and optional profiles. Restore to the same canonical path to retain absolute source ownership records. A fresh empty directory starts a new investigation. Retention is manual. Use `metallab maintenance recovery` for a metadata-only inspection, then `metallab maintenance cleanup "$EXPERIMENT_ID"` for a candidate-specific preview. Add `--confirm` to remove that registered, inactive worktree. The original checkout and historical measurements live separately.

If a measurement trips a resource guard, inspect the recorded reason and current host conditions. Close other heavy processes or choose a compatible smaller checkpoint, then explicitly resume or submit a fresh run. A mismatch in runtime revision, tokenizer or shard identity requires a new registration. Missing quality or dispatch evidence produces an incomplete result.

## Optional small pretrained checkpoint

A separate operator can provision a data-only Llama-family checkpoint for a local MLX-LM trial. The upstream SmolLM2-135M-Instruct model card declares Apache-2.0. The example below pins revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. This specific pretrained combination remains unverified in the native matrix. Run the following only when you choose to download its weights using an already installed Hugging Face CLI. MetalLab never runs this command during an investigation. [Upstream model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

```sh
hf download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --include '*.safetensors' '*.json' '*.txt' --local-dir "$LOCAL_MODEL"
metallab model add --path "$LOCAL_MODEL"
```

An operator can enable one source-review candidate with `research start --review-source`. The calibrated MLX-LM rule inspects the pinned decode loop and stages an applicable diff with an anchor and validation plan. A staged draft consumes an attempt and awaits separate approval. To use a local provider for that draft, additionally select its endpoint and model and pass `--share-source-excerpt`. This grants one bounded request containing the calibrated five-line excerpt. Export the result as a patch or inspect the exact digest in the experiment view. The [evidence guide](evidence.md) documents its applicability.

The shareable report contains checksums and metadata by default. To include sensitive raw samples or source diffs, pass `--include-raw` or `--include-patch` explicitly to `metallab export`. Preview the additional filenames with JSON before using `--format zip`. Optional files are covered by the ZIP digest manifest. A private trace remains a separate authenticated download.

Use `metallab workload presets` to inspect the versioned small, medium, long, stress, sustained decode and repeated-prefix prompt pairs. Add `--model MODEL_ID` to use a registered context limit. Create a case with `metallab workload add --name "Sustained decode" --preset sustained --model MODEL_ID`. The actual tokenizer and effective output count determine the measured workload. The repeated-prefix pair uses a shared prompt prefix in fresh processes. Persistent prefix-cache reuse requires an adapter that can measure the same live cache.
