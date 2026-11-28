# MetalLab

MetalLab is a local investigation workspace for maintainers of Apple Silicon inference engines. Register a trusted revision of MLXL3 or MLX-LM, measure a text workload and compare one change against fresh controls. Each decision links to the samples, quality checks and conditions that produced it.

![A completed synthetic baseline in MetalLab showing prefill, decode, first-token latency, allocator memory and phase timing](docs/screenshot.png)

## Start the application

From a clean checkout, use Python 3.11 or later, uv, Git and Node 22.12 or later. The development build was verified with Python 3.12, Node 24 and npm 11. Initial dependency installation requires network access.

```sh
git clone https://github.com/HENK0O/metallab.git
cd metallab
uv sync --locked
npm --prefix web ci
npm --prefix web run build
uv run metallab serve --open
```

Open **Setup** and choose a checkpoint under **Model configuration**. Use **Find local models** to discover one. MetalLab looks for a local checkout matching the runtime's Git revision. Once **Engine source** is connected, select **Find optimizations**. MetalLab uses saved MLXL3 Desktop settings when available. The progress view offers **Stop and save report**, and the result explains the first experiment to try.

Research compares concrete implementation paths, tests and historical outcomes against the measured workload. Enable **Search public papers and upstream code** for a bounded search that adapts to the evidence found. The report identifies which references apply to the selected operation and what to measure next.

Select **Load fixture workspace** in a separate workspace to try a synthetic baseline. After installation, start with the last command above. An installed, prebuilt wheel starts with `metallab serve --open` and needs only Python at runtime.

```sh
uv run metallab --workspace ~/.metallab-demo serve --fixture --open
```

MetalLab binds to loopback. The default private data directory on macOS is `~/Library/Application Support/MetalLab`. Closing the browser leaves the agent running. Ctrl-C stops a foreground agent. Research starts only when an operator chooses a baseline, objective and finite policy.

## Read a decision

The [native measurements](examples/native/) include a guided MLX-LM prefill experiment on Apple M5 using a deliberately tiny synthetic-weight Llama model. With a 192-token input, the smaller prefill step reduced peak allocation and increased first-token latency. Greedy output matched across the two paired screening trials. The latency guard produced a **trade-off** verdict. This test exercises a real MLX runtime with a synthetic model. It has no predictive value for Qwen throughput or application quality.

## Guides

- [Native engine setup, compatibility and physical observations](docs/adapters.md)
- [CLI walkthrough, agent lifecycle, backups and report replay](docs/operations.md)
- [Benchmark protocol, quality gates and uncertainty](docs/methodology.md)
- [Source evidence, coverage and anchored references](docs/evidence.md)
- [Worker provisioning and verification](docs/worker.md)
- [Architecture decisions](docs/architecture.md) and [development workflow](CONTRIBUTING.md)

The repository is an alpha implementation. The tested hardware and outstanding acceptance gates are recorded in the [verification matrix](docs/verification.md). MetalLab is independently maintained. Engine code and model weights remain under their respective upstream licenses.
