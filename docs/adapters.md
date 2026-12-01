# Native adapters

MetalLab measures a single, fresh text-generation process on an ARM64 Mac. Engine registration selects a trusted executable. It runs with the permissions of the local agent, in an empty temporary directory with a private home and registry. The supervisor supplies a fixed argument vector, clears inherited provider and Git credentials, caps output at 4 MiB, and terminates its process group on timeout, cancellation or agent death. MetalLab postpones a native launch when macOS already reports critical memory pressure. During model loading and generation, it samples pressure about four times per second and stops the process after three continuously observed seconds at the critical level. Warning-level pressure resets the countdown. Observed CPU throttling and less than 256 MiB of free disk can still stop the process. Pressure observations depend on the host exposing those counters. Detached processes and external filesystem access need OS-level isolation for untrusted code.

## MLXL3

Use a clean native MLX and chat release plus the checkout containing its compiled commit. A desktop app may bundle the executable beside its libraries and Metal library. Preserve that directory structure. MetalLab checks the engine's own runtime identity, protocol, features and revision and hashes the executable, sibling dynamic libraries, Metal libraries, and packaging manifest. Source linkage relies on the trusted builder's embedded Git revision. Registration hashes local model files, validates EXL3 metadata and checks that indexed shards exist. Symlinked checkpoint files must be materialized first.

The inspected native builds were MLXL3 1.4.2 at `8c08c4c45c1f7795f476ca514e7c7d3b8cebce7b` and 2.0.39 at `21768f7dabfb7cd1cf751ef6f7c60f5ae322349a`. The 2.0.39 release manifest specifies ARM64 and a minimum of macOS 26.2. Use **Measure model** with an installed Desktop runtime for a checkout-free baseline. Connect the matching checkout for source investigation. The source build uses Rust, the pinned Cargo.lock, MLX and the chat feature. Follow the instructions at the exact engine revision to provision the required compiler, SDK and libraries. The engine command below checks the actual resulting build.

```sh
"$MLXL3_BIN" runtime-info
metallab engine add --adapter mlxl3 --path "$MLXL3_CHECKOUT" \
  --revision "$MLXL3_COMMIT" --executable "$MLXL3_BIN"
metallab model add --path "$EXL3_MODEL"
metallab workload add --name "Short greedy EXL3" --prompt "What is two plus two?" --max-tokens 16
metallab baseline run --engine ENGINE_ID --model MODEL_ID --workload WORKLOAD_ID
metallab baseline status RUN_ID
```

Replace IDs with the values from the preceding commands. The MLXL3 adapter uses the native bridge with one user message, greedy selection and a bounded context. It disables cache reuse, tools, MTP and DFlash. When the pinned source exposes the documented allocator cache override, MetalLab requests zero MiB of cached allocations and records the setting. The bridge supplies actual post-template prompt counts, fresh-process load time, internal TTFT, prefill and decode durations, and native memory counters. Decode throughput uses tokens after the first divided by native decode seconds. Zero or one delivered token yields an unavailable decode throughput. Whole-process footprints, allocator peaks, cache bytes and active allocations have separate meanings. The ordered native token hash permits a replay consistency check. An exact token-ID gate needs independent token IDs.

A native Qwen3.6-35B-A3B EXL3 2.49 bpw preflight on an Apple M5 with 24 GiB, macOS 27.3 build 26C5047e, stopped during execution on versions 1.4.2 and 2.0.39 when macOS reported memory pressure. A third attempt on 2.0.39 with a zero allocator cache recorded level 2 and stopped under the earlier immediate warning policy. These attempts yielded no completed timing sample. The model's EXL3 storage is specific to MLXL3.

A separate 2.0.39 run completed on the installed Qwen3.8 Flash Next EXL3 2.05 bpw model using its native expert-streaming path. The M5 processed 58 templated prompt tokens and produced 16 output tokens. The bridge reported MTP and DFlash support, both disabled in the request, with zero speculative blocks observed. Its ordered output hash was `943099654cc38c02`. This single cold-process baseline has no paired uncertainty estimate. Read the [native measurement and counters](../examples/native/mlxl3-flash.json) and [redacted bridge parser fixture](../tests/fixtures/mlxl3-2.0.39.jsonl).

Read the engine's [native implementation](https://github.com/HENK0O/mlxl3/blob/21768f7dabfb7cd1cf751ef6f7c60f5ae322349a/native/src/main.rs) and [allocator settings](https://github.com/HENK0O/mlxl3/blob/21768f7dabfb7cd1cf751ef6f7c60f5ae322349a/native/src/array.rs).

## MLX-LM

Use a separate native Python environment. The tested combination was Python 3.12.14, MLX 0.32.2, MLX-LM 0.32.0 at the revision below, and Transformers 5.16.1. MetalLab checks the package's recorded Git commit, compares the installed MLX-LM Python modules to Git blob identities, and records the environment's installed distribution metadata digest. Registration rejects editable or published distributions without matching Git provenance. Re-register after changing an engine, a dependency, the harness or a model. Full model digests are cached by device, inode, byte count, modification time and change time.

Prepare the checkout and runtime once, outside research. These explicit provisioning commands require network access the first time.

```sh
export MLX_LM_COMMIT=44b42cc137763309b0662284ce12d7a95b8c5d99
git clone https://github.com/ml-explore/mlx-lm.git "$MLX_LM_CHECKOUT"
uv venv --python 3.12 "$MLX_LM_ENV"
uv pip install --python "$MLX_LM_ENV/bin/python" mlx==0.32.2 transformers==5.16.1 \
  "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@$MLX_LM_COMMIT"
```

Supply a flat, local safetensors checkpoint with a built-in model architecture and tokenizer. To reproduce the tested physical smoke case from a source checkout, choose a new empty destination and generate the tiny synthetic checkpoint locally.

```sh
"$MLX_LM_ENV/bin/python" examples/native/make_tiny_checkpoint.py "$MLX_LM_MODEL"
metallab engine add --adapter mlx-lm --path "$MLX_LM_CHECKOUT" \
  --revision "$MLX_LM_COMMIT" --executable "$MLX_LM_ENV/bin/python"
metallab model add --path "$MLX_LM_MODEL"
metallab workload add --name "Tiny greedy decode" --prompt "What is two plus two?" --max-tokens 16
metallab baseline run --engine ENGINE_ID --model MODEL_ID --workload WORKLOAD_ID
metallab experiment run --run RUN_ID --prefill-step-size 128 --objective prefill_tps
```

For a pretrained checkpoint, the Llama-family SmolLM2-135M-Instruct uses Apache-2.0 and safetensors. A physical M5 smoke run measured its fresh-process baseline and delivered 16 ordered tokens using its chat prompt format. See the [measured settings and output trace](../examples/native/mlx-lm-smollm2.json). The following optional command downloads the named model and tokenizer files before a research session.

```sh
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir "$MLX_LM_MODEL" \
  --include model.safetensors config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json generation_config.json vocab.json merges.txt
```

For a snapshot already present in Hugging Face's cache, prepare a flat checkpoint using files from that cache. The destination folder must be new and its parent must exist. MetalLab copies model data locally and checks the result before registration.

```sh
metallab model prepare-cache "$CACHED_SNAPSHOT" --output "$MLX_LM_MODEL"
```

The adapter uses raw text and the model's local tokenizer, a single greedy request and no prompt cache. It resets the allocator peak before loading, synchronizes after load, then records monotonic delivery timestamps at the native streaming API. Decode uses the first-to-last event interval and excludes the first event from its numerator. EOS counts as a terminal token event, including an empty visible-text segment. The native prompt rate includes first-token computation. The harness records per-token IDs and timestamps; it adds no per-token GPU barriers. New processes provide cold model and prompt-cache conditions. OS file caching, Metal compilation caches and other applications can affect results.

See [MLX-LM's streaming implementation](https://github.com/ml-explore/mlx-lm/blob/44b42cc137763309b0662284ce12d7a95b8c5d99/mlx_lm/generate.py) and the [pinned SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).

## Paired screening on the M5

Two independent physical screenings compared 2048-token and 128-token prefill steps on the seeded random Llama checkpoint. A 192-token prompt and a separate 288-token prompt each crossed the candidate chunk boundary. Each screening warmed both settings before two fresh, balanced pairs. All paired runs matched 16 greedy token IDs and the stopping reason. The smaller chunk reduced allocator peak and increased TTFT. The controller returned `trade-off` at screening and stopped before confirmation. The pretrained SmolLM2 smoke run covers baseline compatibility. Each screening file includes its recorded decision, inputs, raw streaming data and per-block artifact digests. The second prompt was evaluated as an independent screening.

- [192-token screening](../examples/native/mlx-lm-guided.json)
- [288-token screening](../examples/native/mlx-lm-heldout.json)
- [Synthetic checkpoint generator](../examples/native/make_tiny_checkpoint.py)

The workload section in each result gives the repeated text, exact repetition count, seed and output limit. Supply the recreated text through `workload add --prompt-file`, using the other text for `--held-out-file`. Preserve trailing spaces in the files. Use the recorded prefill objective and thresholds. Verify the model and tokenizer fingerprints during registration. Each raw sample key is the SHA-256 of canonical JSON with sorted keys, compact separators and no trailing newline. Verify token equality, stop behavior, memory and the recorded case-level values before interpreting changes. Compile state and scheduling can change numerical results on replay.

## Profiling and traces

CPU profiling launches a fresh trusted child with the workload frozen to its selected run and attaches macOS `sample` for up to two seconds at 10 ms intervals. This includes startup and loading. Captures are stored privately, linked by digest to the selected run and excluded from scoring. An actual M5 CPU capture of the synthetic MLX-LM baseline produced a readable call graph.

Import a completed Instruments `.trace` directory, a UTF-8 `xctrace export` XML document, or a macOS `sample` report. Imported bundles preserve original file names and bytes in a content-addressed, uncompressed archive. The reader rejects symbolic links, limits individual files to 32 MiB and archives to 256 MiB, and stores artifact bytes in the protected workspace. XML entries reference source rows, including start time and duration when present as numeric values. Imported phase labels are manual annotations; clock alignment requires separate calibration. CPU stacks and trace paths may contain private information. Keep raw files outside shared bundles.

The test Mac had command line tools only. `xctrace list templates` reported that full Xcode was required. Metal counters, dispatch timings, thermal attribution and named kernel activation remain unverified.
