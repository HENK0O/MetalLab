import { ResearchAgentLaunch, ResearchResult } from "./research-agent";
import { useEffect, useRef, useState } from "react";
import { ArrowRight, ChevronRight, Cpu, ScanSearch } from "lucide-react";
import {
  ActionForm,
  Details,
  Empty,
  Section,
  Tag,
  displayDate,
} from "./components";
import { link, list, number, object, string, submit, title } from "./api";
import type { Entry, Refresh, Workspace } from "./api";

interface DiscoveredModel {
  path: string;
  name: string;
  kind: "mlx-lm" | "mlxl3" | "unsupported";
  source: string;
  architecture: string | null;
  size_bytes: number | null;
  ready: boolean;
  reason: string;
  engine_ready: boolean;
  engine_reason: string | null;
}
interface SearchResult {
  items: DiscoveredModel[];
  searched: string[];
  truncated: boolean;
}
const activeStatuses = [
  "queued",
  "preparing",
  "benchmarking",
  "analyzing",
  "experimenting",
];
const phases: Record<string, string> = {
  queued: "Waiting for the agent.",
  preparing: "Checking the model and resolving the local engine.",
  benchmarking: "Waiting for the baseline job to report its progress.",
  analyzing: "Checking revision-specific evidence.",
  experimenting: "Testing eligible changes against the measured baseline.",
};
function kindLabel(kind: DiscoveredModel["kind"]) {
  return kind === "mlxl3"
    ? "MLXL3"
    : kind === "mlx-lm"
      ? "MLX-LM"
      : "Unsupported format";
}
function modelSize(bytes: number | null) {
  if (bytes === null || bytes <= 0) return "";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  const scale = Math.min(
    units.length - 1,
    Math.floor(Math.log(bytes) / Math.log(1024)),
  );
  return (
    (bytes / 1024 ** scale).toLocaleString("en-US", {
      maximumFractionDigits: 1,
    }) +
    " " +
    units[scale]
  );
}
function ModelSearch({
  workspace,
  refresh,
  openAdvanced,
}: {
  workspace: Workspace;
  refresh: Refresh;
  openAdvanced: () => void;
}) {
  const [search, setSearch] = useState<SearchResult>(),
    [path, setPath] = useState(""),
    [engine, setEngine] = useState("");
  const model = search?.items.find((m) => m.path === path);
  const engines = workspace.engines.filter(
    (e) => model && (e.kind === model.kind || e.adapter === model.kind),
  );
  const inProgress = workspace.investigations.some((i) =>
    activeStatuses.includes(string(i.status)),
  );
  const usable =
    !inProgress &&
    model?.ready &&
    (model.engine_ready || engines.some((e) => e.id === engine));
  async function discover(data: FormData, key: string) {
    const folder = String(data.get("folder") ?? "").trim();
    const response = await submit<SearchResult>(
      "/local-models/search",
      folder ? { folder } : {},
      key,
    );
    setSearch(response);
    setPath("");
    setEngine("");
  }
  return (
    <div className="local-models">
      <Section
        title="Local models"
        detail="Search your Mac for downloaded model weights, then choose a model to investigate."
      >
        <ActionForm
          button="Find local models"
          pendingLabel="Searching model folders…"
          onRun={discover}
        >
          <details className="plan-options">
            <summary>Search a specific folder</summary>
            <label>
              Model search folder
              <input
                name="folder"
                placeholder="/path/to/your/models"
                maxLength={4096}
              />
            </label>
          </details>
        </ActionForm>
        {search && (
          <div className="model-results">
            <p className="padded note" role="status">
              {search.items.length}{" "}
              {search.items.length === 1 ? "model" : "models"} found
              {search.truncated ? " · Search limit reached" : ""}
            </p>
            {search.items.length ? (
              <>
                <div className="action-form">
                  <fieldset className="model-options">
                    <legend>Choose a model</legend>
                    {search.items.map((item) => (
                      <label className="model-option" key={item.path}>
                        <input
                          type="radio"
                          name="model_path"
                          value={item.path}
                          checked={item.path === path}
                          onChange={() => {
                            setPath(item.path);
                            setEngine("");
                          }}
                        />
                        <span className="model-option-copy">
                          <strong>{item.name}</strong>
                          <span>
                            {[
                              kindLabel(item.kind),
                              item.architecture,
                              modelSize(item.size_bytes),
                            ]
                              .filter(Boolean)
                              .join(" · ")}
                          </span>
                          <code>{item.path}</code>
                        </span>
                      </label>
                    ))}
                  </fieldset>
                  {model && (
                    <div className="model-readiness">
                      {!model.ready || !model.engine_ready ? (
                        <p className="note">
                          {!model.ready ? model.reason : model.engine_reason}
                        </p>
                      ) : (
                        <p className="note">
                          <Cpu size={15} aria-hidden />
                          {string(
                            model.engine_reason,
                            "A compatible local engine is available.",
                          )}
                        </p>
                      )}
                      {!model.engine_ready && model.ready && (
                        <button
                          type="button"
                          className="text-action secondary"
                          onClick={openAdvanced}
                        >
                          Open advanced setup
                        </button>
                      )}
                    </div>
                  )}
                </div>
                {model?.ready && (
                  <ResearchAgentLaunch
                    key={model.path}
                    workspace={workspace}
                    modelPath={model.path}
                    adapter={model.kind}
                    disabled={inProgress}
                    refresh={refresh}
                    onStarted={() => {
                      setPath("");
                      setEngine("");
                    }}
                  />
                )}
                <ActionForm
                  secondary
                  button="Quick benchmark"
                  pendingLabel="Starting investigation…"
                  disabled={!usable}
                  onRun={async (_, key) => {
                    if (!model || !usable) return;
                    const result = await submit<Entry>(
                      "/investigations",
                      {
                        model_path: model.path,
                        ...(engine ? { engine_id: engine } : {}),
                      },
                      key,
                    );
                    await refresh();
                    setPath("");
                    setEngine("");
                    location.hash = link("Setup", result.id);
                  }}
                >
                  {engines.length > 0 && (
                    <details className="plan-options">
                      <summary>Quick benchmark engine</summary>
                      <label>
                        Registered benchmark engine
                        <select
                          className="runtime-choice"
                          name="engine_id"
                          value={engine}
                          onChange={(e) => setEngine(e.target.value)}
                        >
                          <option value="">Select automatically</option>
                          {engines.map((e) => (
                            <option key={e.id} value={e.id}>
                              {title(e)}
                            </option>
                          ))}
                        </select>
                      </label>
                    </details>
                  )}
                  <p className="note">
                    <ScanSearch size={15} aria-hidden />
                    {inProgress
                      ? "An investigation is already in progress."
                      : "Measure the controlled baseline and screen an eligible configuration change."}
                  </p>
                </ActionForm>
              </>
            ) : (
              <Empty title="No models found">
                Enter the folder containing your downloaded model weights and
                search again.
              </Empty>
            )}
            <Details label="Folders searched" value={search.searched} />
          </div>
        )}
      </Section>
    </div>
  );
}
function BaselineMetrics({ run }: { run: Entry }) {
  const values = object(run.metrics);
  const metrics = [
    { label: "Prefill throughput", key: "prefill_tps", unit: "tok/s" },
    { label: "Decode throughput", key: "decode_tps", unit: "tok/s" },
    { label: "First token", key: "ttft_ms", unit: "ms" },
    { label: "Peak allocator", key: "peak_memory_bytes", unit: "MiB" },
  ];
  return (
    <section
      className="padded investigation-baseline"
      aria-label="Baseline measurements"
    >
      <h3>Baseline measurements</h3>
      <dl className="phase-legend">
        {metrics.map((metric) => {
          const raw = number(values[metric.key]);
          const value =
            raw === undefined
              ? undefined
              : metric.key === "peak_memory_bytes"
                ? raw / 1048576
                : raw;
          return (
            <div key={metric.key}>
              <dt>{metric.label}</dt>
              <dd>
                {value === undefined
                  ? "Unavailable"
                  : value.toLocaleString("en-US", {
                      maximumFractionDigits: 2,
                    }) +
                    " " +
                    metric.unit}
              </dd>
            </div>
          );
        })}
      </dl>
    </section>
  );
}
function ExperimentResult({ experiment }: { experiment: Entry }) {
  const decision = object(experiment.decision);
  const cases = list(decision.cases).map(object);
  const primary = cases.find((c) => c.case === "primary") ?? cases[0];
  const effect = number(object(primary?.objective).effect_pct),
    pairs = number(primary?.valid_pairs);
  const metric = string(
    decision.metric,
    string(object(experiment.plan).objective),
  );
  const label =
    metric === "prefill_tps"
      ? "prefill throughput"
      : metric === "decode_tps"
        ? "decode throughput"
        : "the selected metric";
  return (
    <article className="evidence-row investigation-results">
      <div className="row-between">
        <h3>Screening</h3>
        <Tag value={decision.verdict ?? experiment.status} />
      </div>
      {effect !== undefined && (
        <p>
          {Math.abs(effect).toLocaleString("en-US", {
            maximumFractionDigits: 2,
          })}
          % {effect === 0 ? "change in" : effect > 0 ? "higher" : "lower"}{" "}
          {label}
          {pairs !== undefined ? " · " + pairs + " valid pairs" : ""}.
        </p>
      )}
      <a className="text-action" href={link("Experiments", experiment.id)}>
        Review paired screening <ArrowRight size={13} />
      </a>
    </article>
  );
}
const measurementPhases: Record<string, { label: string; message: string }> = {
  launching_runtime: {
    label: "Launching runtime",
    message:
      "Starting the registered runtime. Waiting for it to report a model load.",
  },
  loading_model: {
    label: "Loading model",
    message:
      "The runtime reported that loading started. Waiting for its readiness confirmation.",
  },
  model_ready: {
    label: "Model ready",
    message:
      "The runtime confirmed that the selected model is loaded and ready.",
  },
  generating: {
    label: "Generating tokens",
    message:
      "The model is ready and the runtime has delivered output for this request.",
  },
  saving_measurement: {
    label: "Saving measurement",
    message:
      "The runtime returned a valid measurement. Saving its samples and artifacts.",
  },
};

function investigationProgress(
  investigation: Entry,
  workspace: Workspace,
): { label: string; message: string; load?: string } {
  const status = string(investigation.status, "queued");
  const job = workspace.jobs.find(
    (j) => j.id === investigation.baseline_job_id,
  );
  const run = workspace.runs.find((r) => r.id === investigation.run_id);
  const jobStatus = string(job?.status, string(run?.status));
  const phase = string(job?.measurement_phase);
  const ready =
    !!string(job?.model_loaded_at) ||
    ["model_ready", "generating", "saving_measurement"].includes(phase) ||
    list(run?.samples).some((sample) => {
      const sampleMetrics = object(object(sample).metrics);
      return (
        number(sampleMetrics.load_ms) !== undefined ||
        number(sampleMetrics.prefill_tps) !== undefined
      );
    });
  const endedEarly = (state: string) =>
    ["failed", "cancelled", "interrupted"].includes(state);
  if (
    endedEarly(status) ||
    (status === "benchmarking" && endedEarly(jobStatus))
  ) {
    const label = endedEarly(status) ? status : "Baseline " + jobStatus;
    const message = string(
      investigation.reason,
      string(job?.reason, "This investigation ended before completion."),
    );
    const load = ready
      ? "The model loaded during the baseline before the investigation stopped."
      : phase === "loading_model"
        ? "The runtime started loading the model. No model-load confirmation was recorded."
        : "No model-load confirmation was recorded for this baseline.";
    return { label, message, load };
  }
  if (status === "benchmarking") {
    if (jobStatus === "queued") {
      const indexing = workspace.jobs.some(
        (j) =>
          j.kind === "index" &&
          j.target_id === investigation.engine_id &&
          ["preparing", "running", "validating"].includes(string(j.status)),
      );
      return {
        label: "Baseline queued",
        message: indexing
          ? "The agent is indexing the engine source. The baseline is waiting for the measurement worker."
          : "The baseline is waiting for the measurement worker.",
      };
    }
    if (jobStatus === "completed")
      return {
        label: "Baseline complete",
        message:
          "The baseline finished. Waiting for the agent to review its results.",
      };
    if (measurementPhases[phase]) return measurementPhases[phase];
    if (ready) return measurementPhases.model_ready;
    if (jobStatus === "preparing")
      return {
        label: "Preparing baseline",
        message:
          "The scheduler claimed the baseline job and is preparing the measurement.",
      };
    if (jobStatus === "running" || jobStatus === "validating")
      return {
        label: "Baseline active",
        message:
          "The baseline job is active. No model-load confirmation has been recorded yet.",
      };
    return {
      label: "Awaiting baseline",
      message: "Waiting for the agent to report the baseline job state.",
    };
  }
  return {
    label: status,
    message: string(investigation.reason, phases[status] ?? ""),
  };
}
function Investigation({
  investigation,
  workspace,
  refresh,
}: {
  investigation: Entry;
  workspace: Workspace;
  refresh: Refresh;
}) {
  const state = string(investigation.status, "queued"),
    active = activeStatuses.includes(state),
    findings = list(investigation.findings).map(object);
  const progress = investigationProgress(investigation, workspace);
  const run = workspace.runs.find((r) => r.id === investigation.run_id);
  const research = !!investigation.research;
  const agentBusy = workspace.investigations.some((i) =>
    activeStatuses.includes(string(i.status)),
  );
  const adapter = string(
    investigation.adapter,
    string(
      workspace.engines.find((e) => e.id === investigation.engine_id)?.kind,
    ),
  );
  const stages: Record<string, string> = {
    source_review:
      "Reviewing pinned engine code, optimization history, and local evidence.",
    public_research:
      "Retrieving authorized primary sources and checking their relevance.",
    local_provider: "Requesting hypotheses from the authorized local model.",
    writing_report:
      "Writing the optimization report and its evidence references.",
  };
  const stage =
    state === "analyzing" && research
      ? stages[string(investigation.research_stage)]
      : null;
  const experiment = workspace.experiments.find(
    (e) => e.id === investigation.experiment_id,
  );
  return (
    <div className="optimization-progress">
      <Section
        title={active ? "Investigation progress" : "Investigation results"}
        action={<Tag value={progress.label} />}
      >
        <div className="padded">
          <h3>{title(investigation)}</h3>
          <p className="note">{displayDate(investigation.created_at)}</p>
          <div role="status">
            <p>{stage ?? progress.message}</p>
            {progress.load && <p>{progress.load}</p>}
          </div>
          {active && (
            <ActionForm
              secondary
              button="Cancel investigation"
              onRun={async (_, key) => {
                await submit(
                  "/investigations/" +
                    encodeURIComponent(investigation.id) +
                    "/cancel",
                  {},
                  key,
                );
                await refresh();
              }}
            />
          )}
          <div className="button-row">
            {typeof investigation.run_id === "string" && (
              <a
                className="secondary"
                href={link("Runs", investigation.run_id)}
              >
                View baseline <ArrowRight size={13} />
              </a>
            )}
            {typeof investigation.engine_id === "string" && (
              <a
                className="secondary"
                href={link("Evidence", investigation.engine_id)}
              >
                Inspect evidence <ArrowRight size={13} />
              </a>
            )}
          </div>
        </div>
        {run?.status === "completed" && <BaselineMetrics run={run} />}
        {research && <ResearchResult item={investigation} baseline={run} />}
        {!active &&
          !research &&
          typeof investigation.model_path === "string" && (
            <ResearchAgentLaunch
              key={investigation.id}
              workspace={workspace}
              modelPath={investigation.model_path}
              adapter={adapter}
              previous={investigation}
              disabled={agentBusy}
              refresh={refresh}
            />
          )}
        {!active &&
          research &&
          typeof investigation.model_path === "string" && (
            <details className="disclosure">
              <summary>Investigate another engine configuration</summary>
              <ResearchAgentLaunch
                key={investigation.id}
                workspace={workspace}
                modelPath={investigation.model_path}
                adapter={adapter}
                previous={investigation}
                disabled={agentBusy}
                refresh={refresh}
              />
            </details>
          )}

        {findings.map((finding, i) => (
          <article
            className="evidence-row"
            key={string(finding.evidence_id, String(i))}
          >
            <div className="row-between">
              <strong>{string(finding.title, "Finding")}</strong>
              {typeof finding.status === "string" && (
                <Tag value={finding.status} />
              )}
            </div>
            <p>{string(finding.summary)}</p>
          </article>
        ))}
        {experiment && <ExperimentResult experiment={experiment} />}
        {!active &&
          state === "completed" &&
          !research &&
          !experiment &&
          !findings.length && (
            <Empty title="No optimization findings recorded">
              Inspect the baseline and engine evidence for this investigation.
            </Empty>
          )}
      </Section>
    </div>
  );
}

export function LocalModels({
  workspace,
  refresh,
  selected,
  openAdvanced,
}: {
  workspace: Workspace;
  refresh: Refresh;
  selected: string;
  openAdvanced: () => void;
}) {
  const investigations = workspace.investigations ?? [];
  const current = selected
    ? investigations.find((i) => i.id === selected)
    : investigations[0];
  const region = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected && current?.id === selected) region.current?.focus();
  }, [selected, current?.id]);
  const showProgressFirst = Boolean(
    selected || activeStatuses.includes(string(current?.status)),
  );
  const result = current && (
    <div
      ref={region}
      key="result"
      className="investigation-region"
      tabIndex={-1}
      aria-label="Selected investigation"
    >
      <Investigation
        investigation={current}
        workspace={workspace}
        refresh={refresh}
      />
    </div>
  );
  const search = !workspace.fixture && (
    <ModelSearch
      key="search"
      workspace={workspace}
      refresh={refresh}
      openAdvanced={openAdvanced}
    />
  );
  return (
    <>
      {showProgressFirst ? [result, search] : [search, result]}
      {selected && !current && (
        <Empty title="Investigation unavailable">
          <a href={link("Setup")}>Return to workspace setup</a>
        </Empty>
      )}
      {investigations.length > 1 && (
        <Section title="Recent investigations">
          {investigations.map((item) => (
            <div className="list-row" key={item.id}>
              <a href={link("Setup", item.id)}>
                {title(item)} <ChevronRight size={13} />
              </a>
              <span>{displayDate(item.created_at)}</span>
              <Tag value={investigationProgress(item, workspace).label} />
            </div>
          ))}
        </Section>
      )}
    </>
  );
}
