import { ResearchAgentLaunch } from "./research-agent";
import { ResearchResult } from "./research-result";
import { useEngineConnection } from "./engine-connection";
import { useEffect, useRef, useState } from "react";
import { ArrowRight, ChevronRight } from "lucide-react";
import { ActionForm, Empty, Section, Tag, displayDate } from "./components";
import {
  link,
  list,
  number,
  errorText,
  object,
  readable,
  string,
  submit,
  title,
} from "./api";
import type { Entry, Refresh, Workspace } from "./api";
import "./agent-progress.css";

interface DiscoveredModel {
  path: string;
  name: string;
  kind: "mlx-lm" | "mlxl3" | "unsupported";
  source: string;
  architecture: string | null;
  size_bytes: number | null;
  context_limit?: number | null;
  ready: boolean;
  reason: string;
  preparation_command?: string;
  engine_ready: boolean | null;
  engine_reason: string | null;
}
interface SearchResult {
  items: DiscoveredModel[];
  searched: string[];
  truncated: boolean;
}
const initialModelScans = new Map<string, Promise<SearchResult>>();

function scanDefaultFolders(workspaceKey: string) {
  const scan = initialModelScans.get(workspaceKey);
  if (scan) return scan;
  const pending = submit<SearchResult>("/local-models/search", {});
  initialModelScans.set(workspaceKey, pending);
  return pending;
}

function rememberedModel(key: string) {
  try {
    return localStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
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
function registeredModels(workspace: Workspace): DiscoveredModel[] {
  const seen = new Set<string>();
  return workspace.models.flatMap((entry) => {
    const path = string(entry.path);
    const kind = entry.kind;
    if (!path || seen.has(path) || (kind !== "mlxl3" && kind !== "mlx-lm"))
      return [];
    if (entry.ready === false) return [];
    seen.add(path);
    return [
      {
        path,
        kind,
        name: title(entry),
        source: "Registered model",
        architecture: string(entry.architecture),
        size_bytes: null,
        context_limit: number(entry.context_limit) ?? null,
        ready: true,
        reason: "",
        engine_ready: null,
        engine_reason: null,
      },
    ];
  });
}
function ModelSearch({
  workspace,
  refresh,
}: {
  workspace: Workspace;
  refresh: Refresh;
}) {
  const [search, setSearch] = useState<SearchResult>();
  const [initial, setInitial] = useState<{
    result?: SearchResult;
    error?: string;
  }>();
  const [selectedPath, setPath] = useState<string>();
  const [scanning, setScanning] = useState(false);
  const workspaceKey = string(workspace.settings.workspace, "local");
  const preferenceKey = "metallab.last-model.v1." + workspaceKey;
  const [preferredModel, setPreferredModel] = useState(() =>
    rememberedModel(preferenceKey),
  );
  const registered = registeredModels(workspace);
  const { resolveEngine } = useEngineConnection();
  function usable(model: DiscoveredModel) {
    return (
      model.ready &&
      model.kind !== "unsupported" &&
      (model.engine_ready !== false || !!resolveEngine(model.kind))
    );
  }
  const shouldDiscover = !workspace.fixture && registered.length === 0;
  useEffect(() => {
    if (!shouldDiscover) return;
    let current = true;
    scanDefaultFolders(workspaceKey).then(
      (result) => {
        if (current) setInitial({ result });
      },
      (error) => {
        if (current) setInitial({ error: errorText(error) });
      },
    );
    return () => {
      current = false;
    };
  }, [shouldDiscover, workspaceKey]);
  const findingModels = shouldDiscover && !initial;
  const discovery = search ?? initial?.result;
  const models = discovery?.items ?? registered;
  const readyModels = models.filter(usable);
  const previousPath = workspace.investigations.find((item) =>
    readyModels.some((candidate) => candidate.path === item.model_path),
  )?.model_path;
  const model =
    models.find((m) => m.path === selectedPath) ??
    readyModels.find((m) => m.path === preferredModel) ??
    readyModels.find((m) => m.path === previousPath) ??
    readyModels[0];
  const inProgress = workspace.investigations.some((i) =>
    activeStatuses.includes(string(i.status)),
  );
  const summary =
    model &&
    [kindLabel(model.kind), model.architecture, modelSize(model.size_bytes)]
      .filter(Boolean)
      .join(" · ");
  const searchBusy = findingModels || scanning;
  const noModel = !model && !searchBusy;
  const directFolder = !model?.ready && !findingModels;
  function select(path: string) {
    setPath(path);
    const selected = models.find((item) => item.path === path);
    if (!selected || !usable(selected)) return;
    setPreferredModel(path);
    try {
      localStorage.setItem(preferenceKey, path);
    } catch {
      // The choice still applies during this visit.
    }
  }
  async function discover(data: FormData, key: string) {
    const folder = String(data.get("folder") ?? "").trim();
    setScanning(true);
    try {
      const pending = submit<SearchResult>(
        "/local-models/search",
        folder ? { folder } : {},
        key,
      );
      if (!folder) initialModelScans.set(workspaceKey, pending);
      setSearch(await pending);
    } finally {
      setScanning(false);
    }
  }
  const modelFolder = (
    <details className="plan-options model-search-options">
      <summary>Search a specific folder</summary>
      <ActionForm
        button="Search folder"
        pendingLabel="Searching…"
        secondary
        disabled={searchBusy}
        onRun={discover}
      >
        <label>
          Model search folder
          <input
            name="folder"
            maxLength={4096}
            placeholder="/path/to/models"
            required
          />
        </label>
      </ActionForm>
    </details>
  );
  const unavailable =
    model ?? (noModel && models.length === 1 ? models[0] : undefined);
  return (
    <section
      aria-label="Model configuration"
      className="local-models model-configuration panel"
    >
      <div className="model-picker">
        <ActionForm
          button={findingModels ? "Finding models…" : "Rescan models"}
          pendingLabel="Searching…"
          secondary
          disabled={searchBusy}
          onRun={discover}
        >
          <label>
            Model
            <select
              aria-label="Model"
              value={model?.path ?? ""}
              disabled={!models.length}
              onChange={(e) => select(e.target.value)}
            >
              {!model && (
                <option value="" disabled>
                  {findingModels
                    ? "Finding local models…"
                    : "Choose a local model"}
                </option>
              )}
              {models.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
        </ActionForm>
        {model && <p className="model-metadata">{summary}</p>}
        {findingModels && (
          <p className="model-status" role="status">
            Scanning common model folders…
          </p>
        )}
        {!discovery && initial?.error && (
          <p className="model-status" role="alert">
            {initial.error}
          </p>
        )}
        {discovery && noModel && (
          <p className="model-status" role="status">
            {models.length
              ? "No compatible model is ready."
              : "No local models found."}
          </p>
        )}
        {discovery?.truncated && (
          <p className="model-status" role="status">
            Search limit reached. Choose a more specific folder to see other
            models.
          </p>
        )}
        {unavailable && !unavailable.ready && (
          <div className="model-status" role="status">
            <p>
              {unavailable.reason ||
                "Choose an EXL3 folder for MLXL3 Desktop or an MLX safetensors folder with a tokenizer."}
            </p>
            {unavailable.preparation_command && (
              <pre className="model-preparation-command">
                <code>{unavailable.preparation_command}</code>
              </pre>
            )}
          </div>
        )}
        {unavailable?.ready &&
          !usable(unavailable) &&
          unavailable.engine_reason && (
            <p className="model-status" role="status">
              {unavailable.engine_reason}
            </p>
          )}
        {directFolder && modelFolder}
      </div>
      <ResearchAgentLaunch
        key={model?.path ?? "no-model"}
        workspace={workspace}
        modelPath={model?.path ?? ""}
        adapter={model?.kind ?? ""}
        contextLimit={model?.context_limit ?? undefined}
        runtimeAvailable={model?.engine_ready === true}
        showMeasure
        canRun={!!model?.ready}
        disabled={inProgress}
        refresh={refresh}
        advancedActions={!directFolder && modelFolder}
      />
    </section>
  );
}
function BaselineMetrics({ run }: { run: Entry }) {
  const values = object(run.metrics);
  const promptTokens = number(object(list(run.samples)[0]).prompt_tokens);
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
      {promptTokens !== undefined && (
        <p className="note">
          Measured prompt · {promptTokens.toLocaleString("en-US")} tokens
        </p>
      )}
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

function modelWasLoaded(job?: Entry, run?: Entry) {
  return (
    Boolean(string(job?.model_loaded_at)) ||
    ["model_ready", "generating", "saving_measurement"].includes(
      string(job?.measurement_phase),
    ) ||
    (run?.fixture !== true &&
      list(run?.samples).some((sample) => {
        const metrics = object(object(sample).metrics);
        return (
          number(metrics.load_ms) !== undefined ||
          number(metrics.prefill_tps) !== undefined
        );
      }))
  );
}

function investigationProgress(
  investigation: Entry,
  workspace: Workspace,
  job?: Entry,
  run?: Entry,
): { label: string; message: string; load?: string } {
  const status = string(investigation.status, "queued");
  const jobStatus = string(job?.status, string(run?.status));
  const phase = string(job?.measurement_phase);
  const ready = modelWasLoaded(job, run);
  const endedEarly = (state: string) =>
    ["failed", "cancelled", "interrupted"].includes(state);
  if (status === "stopped") {
    return {
      label: "Stopped",
      message: string(
        investigation.reason,
        "The collected evidence is available in the partial report.",
      ),
    };
  }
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

function stageCounts(raw: unknown) {
  const counts = object(raw);
  const total = number(counts.total);
  const completed = number(counts.completed);
  return total !== undefined &&
    completed !== undefined &&
    Number.isInteger(total) &&
    Number.isInteger(completed) &&
    total > 0 &&
    completed >= 0 &&
    completed <= total
    ? { total, completed }
    : undefined;
}

const researchPhaseLabels: Record<string, string> = {
  preparing: "Preparing inputs",
  source_review: "Reviewing engine source",
  public_research: "Searching public sources",
  local_provider: "Consulting the local model",
  writing_report: "Writing the report",
};

function AgentProgress({
  investigation,
  progress,
  job,
  run,
  refresh,
}: {
  investigation: Entry;
  progress: ReturnType<typeof investigationProgress>;
  job?: Entry;
  run?: Entry;
  refresh: Refresh;
}) {
  const stage = object(investigation.research_progress);
  const steps = stageCounts(stage);
  const work = stageCounts(stage.work);
  const state = string(investigation.status);
  const phase = string(stage.phase);
  const finishing = Boolean(investigation.finish_requested_at);
  const benchmarkState = string(job?.status, string(run?.status));
  const benchmarkPhase = string(job?.measurement_phase);
  const fixture = run?.fixture === true;
  const measured =
    run?.status === "completed" &&
    (list(run.samples).length > 0 ||
      Object.keys(object(run.metrics)).length > 0);
  const baselineActive =
    state === "benchmarking" &&
    ["preparing", "running", "validating"].includes(benchmarkState);
  const baselinePhase = state === "benchmarking";
  const baselineWaiting =
    ["queued", "preparing"].includes(state) ||
    benchmarkState === "queued" ||
    (baselinePhase && !benchmarkState);
  let modelStatus = "Load unconfirmed";
  let measureStatus = "No measurement recorded";
  if (baselineWaiting) {
    modelStatus = "Waiting";
    measureStatus = "Waiting";
  } else if (baselineActive) {
    modelStatus =
      benchmarkPhase === "loading_model" ? "Loading" : "Awaiting confirmation";
    measureStatus = "In progress";
  } else if (["failed", "cancelled", "interrupted"].includes(benchmarkState)) {
    measureStatus = readable(benchmarkState);
  }
  if (modelWasLoaded(job, run)) modelStatus = "Load confirmed";
  if (measured) measureStatus = "Measured";
  if (fixture) {
    modelStatus = "Synthetic run";
    measureStatus = "Synthetic run";
  }
  const stageTitle = finishing
    ? "Saving partial report"
    : state === "queued"
      ? "Waiting to start"
      : baselinePhase
        ? progress.label
        : (researchPhaseLabels[phase] ??
          researchPhaseLabels[state] ??
          "Reviewing evidence");
  const stageDetail = finishing
    ? "The report will include the findings collected so far."
    : baselinePhase
      ? progress.message
      : string(stage.label, progress.message);
  return (
    <div className="agent-progress">
      <h2>{title(investigation)}</h2>
      <div className="agent-progress-stage" role="status" aria-atomic="true">
        <h3>{stageTitle}</h3>
        {stageDetail && stageDetail !== stageTitle + "." && (
          <p>{stageDetail}</p>
        )}
      </div>
      {steps && (
        <div className="agent-progress-counts">
          <progress
            className="agent-progress-bar"
            aria-label="Research stages completed"
            max={steps.total}
            value={steps.completed}
          />
          <div className="agent-progress-caption">
            <span>
              {steps.completed} of {steps.total} stages complete
            </span>
            {work && (
              <span>
                {work.completed} of {work.total} checks in this stage
              </span>
            )}
          </div>
        </div>
      )}
      <dl className="agent-progress-evidence">
        <div>
          <dt>Model</dt>
          <dd>{modelStatus}</dd>
        </div>
        <div>
          <dt>Baseline</dt>
          <dd>{measureStatus}</dd>
        </div>
      </dl>
      <ActionForm
        disabled={finishing}
        button={finishing ? "Saving partial report…" : "Stop and save report"}
        pendingLabel="Requesting partial report…"
        onRun={async (_, key) => {
          await submit(
            "/investigations/" +
              encodeURIComponent(investigation.id) +
              "/finish",
            {},
            key,
          );
          location.hash = link("Setup", investigation.id);
          await refresh();
        }}
      />
    </div>
  );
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
  const job = workspace.jobs.find(
    (j) => j.id === investigation.baseline_job_id,
  );
  const run = workspace.runs.find((r) => r.id === investigation.run_id);
  const savedEngine = workspace.engines.find((e) => e.id === run?.engine_id);
  const canReuse =
    investigation.measure_only === true &&
    state === "completed" &&
    run?.status === "completed" &&
    run.fixture !== true &&
    !savedEngine?.archived_at &&
    !!savedEngine?.snapshot;
  const progress = investigationProgress(investigation, workspace, job, run);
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
  const experiment = workspace.experiments.find(
    (e) => e.id === investigation.experiment_id,
  );
  const links = (
    <div className="button-row">
      {typeof investigation.run_id === "string" && (
        <a className="secondary" href={link("Runs", investigation.run_id)}>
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
  );
  const measurement = run?.status === "completed" && (
    <BaselineMetrics run={run} />
  );
  const findingRows = findings.map((finding, i) => (
    <article
      className="evidence-row"
      key={string(finding.evidence_id, String(i))}
    >
      <div className="row-between">
        <strong>{string(finding.title, "Finding")}</strong>
        {typeof finding.status === "string" && <Tag value={finding.status} />}
      </div>
      <p>{string(finding.summary)}</p>
    </article>
  ));
  const baselineReason = ["failed", "cancelled", "interrupted"].includes(
    string(run?.status, string(job?.status)),
  )
    ? string(run?.reason, string(job?.reason))
    : "";
  const baselineDetails = (run ||
    typeof investigation.engine_id === "string") && (
    <details className="disclosure agent-progress-details">
      <summary>
        <ChevronRight size={15} aria-hidden />
        Baseline and runtime details
      </summary>
      <div className="padded">
        {baselineReason && <p className="note">{baselineReason}</p>}
        {links}
      </div>
      {measurement}
      {findingRows}
    </details>
  );
  if (research && active) {
    return (
      <div className="optimization-progress">
        <section
          className="panel agent-investigation"
          aria-label="Investigation progress"
        >
          <AgentProgress
            investigation={investigation}
            progress={progress}
            job={job}
            run={run}
            refresh={refresh}
          />
          {baselineDetails}
        </section>
      </div>
    );
  }
  if (research && investigation.report_id) {
    return (
      <ResearchResult item={investigation} baseline={run} refresh={refresh} />
    );
  }
  return (
    <div className="optimization-progress">
      <Section
        title={
          investigation.measure_only
            ? active
              ? "Measurement progress"
              : "Model measurement"
            : active
              ? "Investigation progress"
              : "Investigation results"
        }
        action={<Tag value={progress.label} />}
      >
        <div className="padded">
          <h3>{title(investigation)}</h3>
          <p className="note">{displayDate(investigation.created_at)}</p>
          <div role="status">
            <p>{progress.message}</p>
            {progress.load && <p>{progress.load}</p>}
          </div>
          {active && !research && (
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
          {!research && links}
        </div>
        {!research && measurement}
        {research && baselineDetails}
        {!active &&
          !research &&
          typeof investigation.model_path === "string" && (
            <>
              {canReuse && (
                <div className="padded measurement-next-step">
                  <p className="note">
                    Reuse this workload and its saved runtime settings.
                  </p>
                  <ActionForm
                    button="Analyze this measurement"
                    disabled={agentBusy}
                    onRun={async (_, key) => {
                      const next = await submit<Entry>(
                        "/investigations/" +
                          encodeURIComponent(investigation.id) +
                          "/research/reuse",
                        {},
                        key,
                      );
                      await refresh();
                      location.hash = link("Setup", next.id);
                    }}
                  />
                </div>
              )}
              <details className="disclosure" open={!canReuse}>
                <summary>Start a new investigation</summary>
                <p className="padded note">
                  Investigate performance runs a new benchmark using the
                  workload and runtime profile shown below.
                </p>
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
            </>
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

        {!research && findingRows}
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
}: {
  workspace: Workspace;
  refresh: Refresh;
  selected: string;
}) {
  const investigations = workspace.investigations ?? [];
  const current = selected
    ? investigations.find((i) => i.id === selected)
    : investigations[0];
  const region = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected && current?.id === selected) region.current?.focus();
  }, [selected, current?.id]);
  const isActive = activeStatuses.includes(string(current?.status));
  useEffect(() => {
    if (!selected && isActive && current) {
      window.location.replace(link("Setup", current.id));
    }
  }, [selected, isActive, current?.id]);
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
  const showSetup = !selected && !isActive;
  const history = showSetup
    ? investigations.map((item) => (
        <div className="list-row" key={item.id}>
          <a href={link("Setup", item.id)}>
            {title(item)} <ChevronRight size={13} />
          </a>
          <span>{displayDate(item.created_at)}</span>
          <Tag value={investigationProgress(item, workspace).label} />
        </div>
      ))
    : [];
  return (
    <>
      {(selected || isActive) && result}
      {!!selected && !isActive && (
        <a className="secondary new-investigation" href={link("Setup")}>
          New investigation
        </a>
      )}
      {showSetup && !workspace.fixture && (
        <ModelSearch key="search" workspace={workspace} refresh={refresh} />
      )}
      {selected && !current && (
        <Empty title="Investigation unavailable">
          <a href={link("Setup")}>Return to workspace setup</a>
        </Empty>
      )}
      {history.length > 0 && (
        <div className="investigation-history">
          <Section title="Recent investigations">
            {history.slice(0, 3)}
            {history.length > 3 && (
              <details className="disclosure">
                <summary>Older investigations</summary>
                {history.slice(3)}
              </details>
            )}
          </Section>
        </div>
      )}
    </>
  );
}
