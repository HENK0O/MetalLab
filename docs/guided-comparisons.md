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

3. Use arm A for **Investigate performance**. In the completed report, open **Verify this proposal** to check registered builds against the reference. MetalLab shows missing runtime files, bridge or adapter versions, dependency lock and library mismatches, and the allocator support required by controlled baselines. It lists changed paths from the two pinned source trees and checks whether the proposed file changed. A matching filename does not establish that the specific operation changed.

The supervisor runs trusted registered binaries with a controlled environment. If the experiment depends on a custom environment toggle or a resident model, capture it independently with the [external comparison protocol](external-comparisons.md).

## Check the cost and start

The report shows how many times it will load the model. The time estimate uses the saved baseline's elapsed time when available, or its measured load and request time. Candidate startup and the held-out prompt can take a different amount of time.

**Build readiness** records the quick check for the selected candidate. **Link to proposal** describes what the pinned diff establishes. A candidate with an unchanged target file can still run a revision benchmark. Review the exact implementation before attributing a result to the proposal.

- **Run quick check** loads each of the two arms once on each saved prompt, for four loads. It checks startup, effective settings, prompt length, and ordered output tokens. It saves the captures and displays the readiness result without issuing a performance verdict.
- **Run full comparison** uses four warm-ups and 32 measured requests in fresh processes, for 36 loads. The four quick-check samples stay separate from the eight confirmation pairs per prompt. Keep the Mac on the same power source throughout each job. Reopen the report to rerun either stage.

If the saved profile and native output confirm active MTP at the same depth, **Advanced** can compare a different MTP depth using the reference build. The experiment keeps the same model, draft, workload and other settings. MetalLab checks the observed depth on both arms before using their measurements. When the saved request explicitly enabled MTP and native telemetry confirms it, you can also compare with MTP disabled. That arm releases the speculative draft and requires explicit disabled-mode telemetry.

## Inspect the evidence

The app runs one untimed request per build and prompt, then eight measured pairs per prompt. Each request loads a fresh process. Order alternates AB and BA within each prompt. The comparison uses the saved model, effective settings, seed and token budget. The holdout has different prompt text. MetalLab records whether the Mac starts on AC or battery and checks that source before and after each request. A change to effective settings, the Mac's OS build or the power source stops the run.

MLXL3 saves speculative tuning against a specific runtime identity. Each capture records whether the calibration matched that build. A comparison between two builds uses identical explicit settings and the same draft.

The downloaded captures contain both runtime identities, the raw timings and output evidence, and the digest verified for each capture. Compute SHA-256 over the UTF-8 bytes of each `raw_capture` string to reproduce its `sha256`. For larger captures you can download the recorded sample through `/api/v1/artifacts/{artifact_id}` in the same workspace. Captures omit the prompt text.

Read the objective alongside uncertainty, latency, memory and ordered token hash parity. A validated improvement must clear the practical-effect threshold and guardrails on both prompts. The result measures the difference between the registered builds under these conditions. It cannot attribute a result to an individual source change when the builds include other changes.

Use **Cancel** to stop a run. Completed samples remain available as partial evidence. A partial capture marks each sample whose power source was verified both before and after the request. Finished comparisons also appear in later investigations of the same model.
