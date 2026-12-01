# Compare two MLXL3 builds

A guided comparison reruns the model and both saved prompts from a completed investigation. Arm A uses the registered build that produced the report. Arm B uses the registered build you choose. Register a build that contains the change you want to measure.

## Set up the builds once

1. Prepare two trusted native MLXL3 builds with bridge protocol 1. Keep the Cargo lockfile, dynamic libraries and Metal libraries identical. Build B with the change active under the report's settings.
2. Register each build under **Setup → Advanced setup → Engine**. Enter the local checkout, the build's Git revision and the full path to its executable. You can also register the builds with the CLI.

   ```sh
   metallab engine add --adapter mlxl3 --path "$CONTROL_CHECKOUT" \
     --revision "$CONTROL_REVISION" --executable "$CONTROL_RUNTIME"
   metallab engine add --adapter mlxl3 --path "$CANDIDATE_CHECKOUT" \
     --revision "$CANDIDATE_REVISION" --executable "$CANDIDATE_RUNTIME"
   ```

3. Use arm A for **Investigate performance**. In the completed report, open **Verify this proposal**, select arm B and start the guided comparison. Keep the Mac on the same power source throughout. Reopen the same report to rerun the comparison.

The supervisor runs trusted registered binaries with a controlled environment. If the experiment depends on a custom environment toggle or a resident model, capture it independently with the [external comparison protocol](external-comparisons.md).

## Inspect the evidence

The app runs one untimed request per build and prompt, then eight measured pairs per prompt. Each request loads a fresh process. Order alternates AB and BA within each prompt. The comparison uses the saved model, effective settings, seed and token budget. The holdout has different prompt text. MetalLab records whether the Mac starts on AC or battery and checks that source before and after each request. A change to effective settings, the Mac's OS build or the power source stops the run.

MLXL3 saves speculative tuning against a specific runtime identity. Each capture records whether the calibration matched that build. Both builds must use the same explicit settings and draft.

The downloaded captures contain both runtime identities, the raw timings and output evidence, and the digest verified for each capture. Compute SHA-256 over the UTF-8 bytes of each `raw_capture` string to reproduce its `sha256`. For larger captures you can download the recorded sample through `/api/v1/artifacts/{artifact_id}` in the same workspace. Captures omit the prompt text.

Read the objective alongside uncertainty, latency, memory and ordered token hash parity. A validated improvement must clear the practical-effect threshold and guardrails on both prompts. The result measures the difference between the registered builds under these conditions. It cannot attribute a result to an individual source change when the builds include other changes.

Use **Cancel** to stop a run. Completed samples remain available as partial evidence. A partial capture marks each sample whose power source was verified both before and after the request. Finished comparisons also appear in later investigations of the same model.
