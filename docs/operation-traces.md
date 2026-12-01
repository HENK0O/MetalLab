# Measure allocator cache clears

A cache-clear proposal in an optimization report offers **Measure cache clears** when the saved native MLXL3 baseline has a compatible trace build. MetalLab replays the saved text request once and requires matching effective settings, ordered token hash, token count and stop reason. Download the capture from the report to inspect the scope and the recorded counters.

The trace counts completed calls to `mlxl3_clear_cache` between the first and last accepted output tokens. It sums host wall time inside the calls. Prompt processing, setup and work after the last output token are outside this window. A successful trace can report zero calls. A missing event, incomplete output or incompatible replay leaves the trace unavailable. Use the result for activation and attribution. An A/B run is required to measure the performance of a change.

## Prepare a trace build

The [cache trace patch](../src/metallab/mlxl3_cache_trace.patch) adds the tracing capability to MLXL3 revision `21768f7dabfb7cd1cf751ef6f7c60f5ae322349a`. Apply it in a separate clean checkout at that revision, commit the two modified files, and build the release executable with the native `mlx,chat` features and the same MLX libraries as the reference. The expected Git tree is `da8381204e4388c019a7031ad49d4235d18203de`. The built executable should report `operation_trace_protocol: 1` from `runtime-info`.

Register the executable and its exact Git revision in **Setup → Advanced setup → Engine**. MetalLab matches an existing report against the exact instrumented tree and the reference dependency fingerprints. A report measured with a registered trace-enabled runtime can also replay on that runtime directly.
