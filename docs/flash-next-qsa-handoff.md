# MLXL3 handoff for GPU-resident Flash Next QSA selection

Implement the tested selector for draft-free Flash Next decode. Use the [selector patch](patches/flash-next-qsa-gpu.patch) and the [verification patch](patches/flash-next-qsa-verification.patch) with this handoff. The [MetalLab optimization registry](../src/metallab/science/optimization_registry.json) holds the benchmark evidence and decisions, including any later trials.

## Apply in the Flash Next engine checkout

Read `AGENTS.md` and `opti.md` in the target MLXL3 checkout. Check its `HEAD` for `Qsa::forward` in `native/src/qwen4.rs`. In the measured environment, this file came from the engine checkout under `mlxl3-post-smallm/build/flashnext-prefill-profile`. The outer checkout at `ede7f3b8d8cbdc995726d48ffff50b276338c039` lacked this Flash Next source path.

The measured baseline is MLXL3 2.0.39 at `21768f7dabfb7cd1cf751ef6f7c60f5ae322349a`. The selector comes from candidate `4b81452a7d72e457861f3c43b1979039e1f7710b`. Both patches apply to the baseline and reproduce the native tree of the 32K replay. Both also pass apply checks against the newer engine checkout at `25a4aca7fd6a0973efd7821d189f706ccc4f5ba1`. The throughput results apply to the measured baseline. Recheck parity and performance against the target revision before integrating.

Set `handoff_dir` to the absolute directory containing the patches. Run these commands in a dedicated MLXL3 development checkout and review the staged diff. If a check fails, find the current selector and port only the scoped change, then repeat validation against that revision.

```sh
handoff_dir="/absolute/path/to/MetalLab/docs/patches"
git apply --check "$handoff_dir/flash-next-qsa-gpu.patch"
git apply --index "$handoff_dir/flash-next-qsa-gpu.patch"
git apply --check "$handoff_dir/flash-next-qsa-verification.patch"
git apply --index "$handoff_dir/flash-next-qsa-verification.patch"
git diff --cached --check
```

### Selector contract

- Preserve FP32 score arithmetic, the existing MLX stable ranking, the 512 winning blocks and cutoff ties. Keep the dense route through 2,051 tokens.
- Keep winning block IDs on the GPU. Use a second argsort to restore chronological order, expand each block to its four positions, and append the zero to three causal tail positions. Return one ordered `UInt32` vector for the existing K/V gathers and attention.
- Keep the experimental flag `MLXL3_FLASH_QSA_GPU_POSITIONS` disabled by default on the target branch. The benchmark arms are `0` for the host selector and `1` for the GPU selector. Limit the change to this Flash Next path and evaluate any broader activation separately.

## Verify before integrating

Preregister the target revision, model fingerprint, pinned MLX build, settings and acceptance conditions in `opti.md`. Use the existing MLX packaging and build instructions. The audited runtime used MLX 0.32.2 and an Apple M5 with 24 GB unified memory.

```sh
cargo kani --lib --no-default-features \
  --harness qsa_gpu_positions_geometry_covers_winners_and_causal_tail
cargo test --locked --release --no-default-features --features mlx,chat --lib \
  qwen4::direct_gdn_oracle::sparse_qsa_gpu_positions_match_host_kv_and_attention \
  -- --exact --ignored --nocapture --test-threads=1
```

The geometry proof covers the valid sparse range and each possible tail size. The physical selector test compares the exact ordered positions against an independent CPU ranking, checks finite and byte-identical gathered K/V and attention, and verifies zero index readbacks in the GPU arm. It includes cutoff ties and contexts at the dense/sparse boundary and native context limit.

Set `flash_model` to the absolute path to the installed Qwen3.8 Flash Next EXL3 2.05 bpw checkpoint. Run the physical test from the engine root with the appropriate pinned `MLXL3_MLX_ROOT`.

```sh
flash_model="/absolute/path/to/Flash-Next-EXL3-model"
MLXL3_FLASH_MODEL="$flash_model" \
  MLXL3_FLASH_QSA_GPU_POSITIONS=0 \
  MLXL3_SSD_CACHE_GIB=5 MLXL3_SSD_GPU_HOT=1 \
  MLXL3_FLASH_PREFILL_EXPERT4=1 MLXL3_FLASH_PREFILL_SERIAL_TAIL=1 \
  cargo test --locked --release --no-default-features --features mlx,chat --lib \
  qwen4::qsa_replay::flash_qsa_replay_at_long_context \
  -- --exact --ignored --nocapture --test-threads=1
```

The verification patch pins the resident replay to 32,768 prefix tokens. To reproduce another recorded depth, change the test's `PREFIX` and its description to that depth. Use the model's chat template and the archived prompt fixture in the engine repository. The replay switches the two selectors in one resident model and restores the same prefix for every arm. Require exact full position vectors in all 12 QSA layers and byte-identical finite logits over eight audit steps. Check exact greedy IDs and stopping behavior in the timed windows. Run one warmup per arm and eight balanced pairs of 24 steps on continuously monitored AC power. Report the paired median, pair order, SSD reads and peak memory. Keep prefill, prefix restoration and startup outside decode timing. Also check a real long bridge request above the sparse threshold and a held-out prompt before broad activation.

## Evidence and further candidates

Search the registry for `METALLAB-FLASH-QSA-GPU`. The recorded AC median paired decode gains were +41.44% at 4K, +18.50% at 16K, +14.30% at 32K, and +2.78% at 64K. At 64K the GPU selector won all eight pairs, all 196,752 ordered positions and the audit logits matched, and the timed arms produced the same 24 tokens. The 64K nominal rank interval overlaps the 32K interval. These were draft-free, single-prompt-family resident tests with a shared continuation at 16K, 32K and 64K. Use the registry and its recorded hashes when comparing a new run.

For another optimization, send its registry entry, the applicable patch or source revision, and any available raw evidence. Use a `validated` entry as an implementation candidate within its recorded scope. Treat `inconclusive` entries as follow-up experiments. Keep `rejected` entries as prior evidence and revisit them only with a new hypothesis or materially different conditions.
