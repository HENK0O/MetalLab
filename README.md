# MetalLab

MetalLab is a local investigation workspace for maintainers of Apple Silicon inference engines. Register a trusted revision of MLXL3 or MLX-LM, measure a text workload and compare one change against fresh controls. Each decision links to the samples, quality checks and conditions that produced it.

![A completed synthetic baseline in MetalLab showing prefill, decode, first-token latency, allocator memory and phase timing](docs/screenshot.png)

## Install MetalLab

**[Download MetalLab v0.1.0a4 (.whl)](https://github.com/HENK0O/MetalLab/releases/download/v0.1.0a4/metallab-0.1.0a4-py3-none-any.whl)**

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv tool install ./metallab-0.1.0a4-py3-none-any.whl
metallab serve --open
```

MetalLab opens the local workspace in your browser. **Setup** looks for compatible models on your Apple Silicon Mac. Choose one and select **Measure model**. If your model is in a custom folder, use **Search a specific folder**. **Try the demo** works before you have a model or engine installed.

## Build from source

From a clean checkout, use Python 3.11 or later, uv, Git and Node 22.12 or later. The development build was verified with Python 3.12, Node 24 and npm 11. Initial dependency installation requires network access.

```sh
git clone https://github.com/HENK0O/MetalLab.git
cd MetalLab
uv sync --locked
npm --prefix web ci
npm --prefix web run build
uv run metallab serve --open
```

Open **Setup**. MetalLab scans common model folders when the workspace has no registered models and remembers your model choice. Use **Measure model** for a fresh-process baseline. Use **Investigate performance** with a matching engine checkout to review the code alongside the baseline. The launch screen shows the profile, objective and workload. **Advanced options** contains the overrides.

Select **Analyze this measurement** when your saved run already has the engine source and settings needed for a report. **Start a new investigation** measures the workload and profile displayed in its setup.

The progress view offers **Stop and save report**. The report shows the measured baseline, the evidence to collect for the proposed operation and prior benchmark conditions. **Copy experiment brief** hands the proposal to a coding agent. From **Verify this proposal**, run a paired comparison between two registered compatible MLXL3 builds. **Advanced · import external comparison** accepts measurements captured elsewhere. Enable **Search public papers and upstream code** in **Advanced options** to use public references alongside local evidence.

For developer fixture runs, use a separate workspace.

```sh
uv run metallab --workspace ~/.metallab-demo serve --fixture --open
```

MetalLab binds to loopback. The default private data directory on macOS is `~/Library/Application Support/MetalLab`. Closing the browser leaves the agent running. Ctrl-C stops a foreground agent. Research starts only when an operator chooses a baseline, objective and finite policy.

## Read a decision

The [native measurements](examples/native/) include a guided MLX-LM prefill experiment on Apple M5 using a deliberately tiny synthetic-weight Llama model. With a 192-token input, the smaller prefill step reduced peak allocation and increased first-token latency. Greedy output matched across the two paired screening trials. The latency guard produced a **trade-off** verdict. This test exercises a real MLX runtime with a synthetic model. It has no predictive value for Qwen throughput or application quality.

## Guides

- [Native engine setup, compatibility and physical observations](docs/adapters.md)
- [Compare two registered MLXL3 builds](docs/guided-comparisons.md)
- [Import paired evidence from a report](docs/external-comparisons.md)
- [CLI walkthrough, agent lifecycle, backups and report replay](docs/operations.md)
- [Benchmark protocol, quality gates and uncertainty](docs/methodology.md)
- [Source evidence, coverage and anchored references](docs/evidence.md)
- [Worker provisioning and verification](docs/worker.md)
- [Architecture decisions](docs/architecture.md) and [development workflow](CONTRIBUTING.md)

The repository is an alpha implementation. The tested hardware and outstanding acceptance gates are recorded in the [verification matrix](docs/verification.md). MetalLab is independently maintained. Engine code and model weights remain under their respective upstream licenses.
