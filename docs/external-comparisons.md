# Verify a proposed experiment with external measurements

Open **Verify this proposal** in the completed optimization report. With two compatible MLXL3 builds already registered, select a candidate and run a paired comparison on the saved primary and held-out workloads. MetalLab alternates the order, captures raw samples, and scores both prompts using the report objective. Review the candidate revision before starting. The comparison measures the combined effect of that build against the reference.

Choose **Advanced · import external comparison** for captures from an external benchmark. Download its template. The template includes the saved prompts, effective baseline settings and exact investigation identity. Share it only where you want those prompts and settings used.

## Record the comparison

1. Reproduce the baseline checkpoint, engine revision, settings and workloads in the template. Keep the existing behavior as arm A and run the proposed change as arm B. Identify B by its full revision and runtime digest. If both builds are identical, supply the specific `configuration_change` being tested.
2. Record the power source, whether the model loaded in a fresh process or stayed resident, and a short description of the measurement protocol. Use the same declared conditions for every arm in the file. Measure more than one condition in separate files.
3. Use `primary` and `held-out` from the saved workloads. Add a row for each pair, in measurement order. Use `AB` or `BA` to record which arm ran first. For confirmation, collect at least eight fresh pairs per case and balance the two arm orders.
4. Give each measured arm its own `run_id` and the SHA-256 of its raw sample as `artifact_sha256`. Keep the original raw samples for traceability. Record the objective metric, `ttft_ms`, and `peak_memory_bytes`. Decode and prefill rates are in tokens per second. Memory is the peak allocator measurement in bytes.
5. In each arm’s `quality`, record `generated_tokens`, the reported `stop_reason`, and the ordered `token_ids`. When MLXL3 only reports its ordered-token hash, use `mlxl3_token_hash` for both arms of the pair. This captures matching engine-reported hashes, output length and stopping behavior. Set `fallback` to `true` for an unexpected execution fallback.

Keep `context` exactly as downloaded. The `workloads` and `baseline_settings` fields are optional at import so prompts and settings can stay out of an upload. Each pair uses this structure, with values filled from the two recorded arm measurements.

```text
case                    primary or held-out
order                   AB or BA
baseline                run_id, artifact_sha256, metrics, quality
candidate               run_id, artifact_sha256, metrics, quality
metrics                 objective metric, ttft_ms, peak_memory_bytes
quality                 token_ids or mlxl3_token_hash, generated_tokens, stop_reason
```

## Read the decision

Upload the completed JSON in the same report. MetalLab computes a paired decision using the existing objective threshold, latency and memory guardrails, and token evidence. Short captures give an incomplete decision. Different token output, stopping behavior or unexpected fallback produces a failed validation. The app preserves the imported result and its content-addressed evidence alongside earlier experiments.

Imported conditions and raw sample digests describe the source of the measurements. The app evaluates the supplied metrics and token evidence locally. The saved evidence file omits the template prompts and baseline settings. Download it from the report to inspect the paired rows and their raw sample references.

To attach original captures, add the optional `raw_samples` object to the top-level document. Each key is a referenced `artifact_sha256` and each value is the exact UTF-8 sample JSON text, including any original whitespace. Each sample must include `metrics` and `quality` objects. For MLXL3, the capture may use `token_hash` for the same value it declares as `mlxl3_token_hash` in the paired row. The total request limit is 1 MiB. You can attach a subset of the samples.

MetalLab verifies each attached digest and checks that its metrics and output evidence match the paired row. The verdict shows which hashes were checked against attached bytes and how many were supplied without their captures. **Download raw captures** saves the private attachment object. Recompute a digest over the UTF-8 value for its key. Imported conditions and the origin of the captures are supplied by the importer.

## Physical MLXL3 example

The [Inkling import acceptance record](../examples/native/mlxl3-inkling-external.json) contains a freshly replayed primary control and the first timed sample per arm from five archived AC pairs on each of the two prompts. The app retained the evidence and evaluated the ordered MLXL3 token hashes. The output check passed and the decision was incomplete under the eight-pair confirmation rule. The acceptance record is evidence for the import flow. New imports use the template from the report being verified.

To reproduce the candidate, apply the [archived R8 patch](../examples/native/mlxl3-inkling-affine8-r8.patch) in an MLXL3 checkout at `21768f7dabfb7cd1cf751ef6f7c60f5ae322349a`. Build both runtime variants with the release MLX and chat features. The candidate activates through `MLXL3_INKLING_AFFINE_R8=1`. Use the saved lookup-only profile, the checkpoint fingerprint in the acceptance record and the two recorded prompts. Keep one model resident per arm, warm both prompts before timing and hold the power source constant. Record the original metrics and token hashes for each paired request.
