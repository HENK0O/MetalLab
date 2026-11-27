# MetalLab

MetalLab helps inference engine maintainers investigate a particular local workload on Apple Silicon. It records the revision, model, settings and evidence behind a measurement and pairs a proposed change with a fresh control.

Development targets are the native MLXL3 text runtime and MLX-LM. The fixture adapter uses deterministic, synthetic data for exercising the workflow without weights. See [the architecture notes](docs/architecture.md) for implementation decisions.
