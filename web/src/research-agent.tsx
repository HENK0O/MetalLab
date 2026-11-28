import { useEffect, useState } from "react";
import { Download, FileJson2 } from "lucide-react";
import { connectedCheckout, useEngineConnection } from "./engine-connection";
import {
  ActionForm,
  Details,
  Failure,
  Properties,
  Reference,
  Tag,
} from "./components";
import {
  apiRoot,
  errorText,
  link,
  list,
  number,
  object,
  request,
  string,
  submit,
  title,
} from "./api";
import type { Entry, ObjectData, Refresh, Workspace } from "./api";

interface DesktopProfile {
  available: boolean;
  label?: string;
  values?: ObjectData;
  limitations?: string[];
}
const objectiveLabels: Record<string, string> = {
  decode_tps: "Decode throughput (tok/s)",
  prefill_tps: "Prefill throughput (tok/s)",
  ttft_ms: "Time to first token (ms)",
  peak_memory_bytes: "Peak allocator memory (bytes)",
};

function ResearchSources() {
  const [provider, setProvider] = useState(false),
    [share, setShare] = useState(false);
  return (
    <details className="plan-options">
      <summary>Research sources</summary>
      <p className="note">
        The agent uses pinned engine source, optimization history, and local
        measurements by default.
      </p>
      <label className="check-option">
        <input name="public_research" type="checkbox" />
        Retrieve relevant public papers and official technical sources.
      </label>
      <label className="check-option">
        <input
          type="checkbox"
          name="use_provider"
          checked={provider}
          onChange={(e) => {
            setProvider(e.target.checked);
            setShare(false);
          }}
        />
        Use a local model endpoint for additional hypotheses.
      </label>
      {provider && (
        <>
          <div className="fields">
            <label>
              Local provider endpoint
              <input
                name="provider_endpoint"
                type="url"
                maxLength={200}
                required
                placeholder="http://127.0.0.1:8080/v1"
                onChange={() => setShare(false)}
              />
            </label>
            <label>
              Provider model
              <input
                name="provider_model"
                required
                maxLength={100}
                onChange={() => setShare(false)}
              />
            </label>
          </div>
          <label className="check-option">
            <input
              name="share_excerpts"
              type="checkbox"
              checked={share}
              onChange={(e) => setShare(e.target.checked)}
            />
            Allow the selected local provider to read bounded repository
            excerpts.
          </label>
        </>
      )}
    </details>
  );
}
export function ResearchAgentLaunch({
  workspace,
  modelPath,
  adapter,
  previous,
  disabled,
  refresh,
  onStarted,
}: {
  workspace: Workspace;
  modelPath: string;
  adapter: string;
  previous?: Entry;
  disabled: boolean;
  refresh: Refresh;
  onStarted?: () => void;
}) {
  const { resolveEngine, openRepository } = useEngineConnection();
  const original = workspace.engines.find((e) => e.id === previous?.engine_id);
  const selectedEngine = resolveEngine(adapter, original);
  const source = selectedEngine?.id;
  const checkout = connectedCheckout(selectedEngine);
  const [desktop, setDesktop] = useState<DesktopProfile>(),
    [error, setError] = useState(""),
    [retry, setRetry] = useState(0);
  const [choice, setChoice] = useState("");
  const lastRun = previous
    ? workspace.runs.find((r) => r.id === previous.run_id)
    : undefined;
  const mlx = adapter === "mlxl3";
  useEffect(() => {
    if (!mlx) return;
    const abort = new AbortController();
    setError("");
    setDesktop(undefined);
    const query = new URLSearchParams({ model_path: modelPath });
    if (source) query.set("engine_id", source);
    request<{ desktop: DesktopProfile }>("/research-profiles?" + query, {
      signal: abort.signal,
    })
      .then((r) => {
        if (!abort.signal.aborted) setDesktop(r.desktop);
      })
      .catch((e) => {
        if (!abort.signal.aborted) setError(errorText(e));
      });
    return () => abort.abort();
  }, [modelPath, mlx, retry, source]);
  const profile =
    mlx && desktop?.available && choice !== "controlled"
      ? "desktop"
      : "controlled";
  const loading = mlx && !error && !desktop;
  const engineName = mlx ? "MLXL3" : "MLX-LM";
  const savedSettings =
    desktop?.label?.toLowerCase().includes("desktop") ?? false;
  const importedLabel = savedSettings
    ? "Saved MLXL3 Desktop settings"
    : "Engine defaults";
  const profileLabel = loading
    ? "Checking saved settings…"
    : profile === "desktop"
      ? importedLabel
      : "Controlled benchmark";
  return (
    <section aria-label="Optimization agent" className="panel research-launch">
      <header className="panel-header">
        <div>
          <h2>Optimization agent</h2>
          <p>
            Measure the selected engine and investigate changes that could
            improve this model.
          </p>
        </div>
      </header>
      <ActionForm
        button="Run optimization agent"
        pendingLabel="Starting optimization agent…"
        disabled={disabled || loading || !modelPath}
        onRun={async (data, key) => {
          const research: ObjectData = {
            objective: data.get("objective"),
            profile,
            public_research: data.has("public_research"),
            share_excerpts: data.has("share_excerpts"),
          };
          for (const name of [
            "goal",
            "prompt",
            "provider_endpoint",
            "provider_model",
          ]) {
            const value = data.get(name);
            if (typeof value === "string" && value.trim())
              research[name] = name === "prompt" ? value : value.trim();
          }
          if (data.get("max_tokens"))
            research.max_tokens = Number(data.get("max_tokens"));
          const result = await submit<Entry>(
            "/investigations",
            {
              model_path: modelPath,
              ...(source ? { engine_id: source } : {}),
              research,
            },
            key,
          );
          await refresh();
          onStarted?.();
          location.hash = link("Setup", result.id);
        }}
      >
        <div className="launch-summary">
          <div>
            <span>Engine</span>
            <strong>
              {engineName}
              {selectedEngine?.commit
                ? " · " + string(selectedEngine.commit).slice(0, 12)
                : ""}
            </strong>
            <code>
              {string(
                selectedEngine?.runtime,
                "Matching local executable detected at launch",
              )}
            </code>
          </div>
          <div>
            <span>Baseline profile</span>
            <strong>{profileLabel}</strong>
            <p>
              {loading
                ? "Reading local preferences for this model."
                : profile === "controlled"
                  ? "MetalLab runs the executable with fixed benchmark settings."
                  : savedSettings
                    ? "MetalLab runs the executable directly with preferences from the Desktop settings file."
                    : "MetalLab runs the executable directly with the engine’s default settings."}
            </p>
          </div>
        </div>
        {!checkout && (
          <div className="launch-connection-note">
            <p>
              Connect a repository so the agent can inspect the code behind this
              runtime.
            </p>
            <button
              type="button"
              className="secondary"
              onClick={() => openRepository(adapter)}
            >
              Connect engine source
            </button>
          </div>
        )}
        <details className="plan-options launch-options">
          <summary>Run settings and research sources</summary>
          {lastRun && (
            <details className="plan-options">
              <summary>Previous baseline configuration</summary>
              <Properties
                value={{
                  engine: title(original),
                  commit: original?.commit,
                  runtime: original?.runtime,
                  settings: lastRun.effective_config ?? "Unavailable",
                }}
              />
            </details>
          )}
          <div className="fields">
            <label>
              Baseline profile
              <select
                aria-label="Baseline profile"
                name="profile"
                value={profile}
                disabled={loading}
                onChange={(e) => setChoice(e.target.value)}
              >
                {loading && (
                  <option value="controlled">Reading desktop settings…</option>
                )}
                {mlx && desktop?.available && (
                  <option value="desktop">{importedLabel}</option>
                )}
                {!loading && (
                  <option value="controlled">Controlled benchmark</option>
                )}
              </select>
            </label>
            <label>
              Optimization objective
              <select
                aria-label="Optimization objective"
                name="objective"
                defaultValue="decode_tps"
              >
                {Object.entries(objectiveLabels).map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {error && (
            <>
              <Failure message={error} />
              <div>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => setRetry((r) => r + 1)}
                >
                  Retry profile detection
                </button>
              </div>
            </>
          )}
          {profile === "desktop" && desktop?.values && (
            <Details
              label="Imported baseline settings"
              value={desktop.values}
            />
          )}
          {desktop?.limitations?.map((s, i) => (
            <p className="note" key={i}>
              {s}
            </p>
          ))}
          <details className="plan-options">
            <summary>Goal and workload</summary>
            <label>
              Research goal
              <textarea
                name="goal"
                maxLength={600}
                rows={2}
                placeholder="Investigate low decode throughput for this model."
              />
            </label>
            <label>
              Benchmark prompt <small>optional</small>
              <textarea name="prompt" rows={2} maxLength={16384} />
            </label>
            <label>
              Maximum new tokens <small>optional</small>
              <input
                name="max_tokens"
                type="number"
                min="1"
                max="512"
                placeholder="64"
              />
            </label>
          </details>
          <ResearchSources />
        </details>
        {disabled && (
          <p className="note">
            Wait for the active investigation to finish before starting another.
          </p>
        )}
      </ActionForm>
    </section>
  );
}
export function ResearchResult({
  item,
  baseline,
}: {
  item: Entry;
  baseline?: Entry;
}) {
  const summary = object(item.research_summary),
    options = object(item.research),
    report = !!item.report_id;
  const partial =
    report && (item.report_status === "partial" || item.status === "stopped");
  const heading = partial
    ? "Partial optimization report"
    : report
      ? "Optimization report"
      : "Optimization research";
  const root =
    apiRoot + "/investigations/" + encodeURIComponent(item.id) + "/report";
  const filename =
    "metallab-optimization-" + item.id + (partial ? "-partial" : "");
  const hypotheses = list(summary.top_hypotheses).map(object);
  const baselineStatus = string(
    baseline?.status,
    string(summary.baseline_status),
  );
  const baselineReason = string(
    baseline?.reason,
    string(summary.baseline_reason),
  );
  return (
    <section className="agent-research-result" aria-label={heading}>
      <header className="panel-header">
        <div>
          <h2>{heading}</h2>
          {!report && typeof options.goal === "string" && <p>{options.goal}</p>}
        </div>
      </header>
      {report && (
        <div className="padded">
          <div className="button-row">
            <a className="primary" href={root} download={filename + ".md"}>
              <Download size={15} aria-hidden />
              Download Markdown report
            </a>
            <a
              className="secondary"
              href={root + "?format=json"}
              download={filename + ".json"}
            >
              <FileJson2 size={15} aria-hidden />
              Download JSON
            </a>
          </div>
        </div>
      )}
      {["failed", "cancelled", "interrupted"].includes(baselineStatus) && (
        <p className="padded note">
          Baseline {baselineStatus}.{" "}
          {baselineReason || "Measurement evidence is incomplete."}
        </p>
      )}
      {report && (
        <details className="disclosure">
          <summary>Report summary</summary>
          <Properties
            value={{
              commit: summary.commit,
              profile: summary.profile,
              optimization_records: number(summary.inventory_count),
              public_sources: number(summary.source_count),
              hypotheses: number(summary.hypothesis_count),
            }}
          />
          {hypotheses.map((h, i) => (
            <article className="evidence-row" key={i}>
              <div className="row-between">
                <strong>{string(h.title, "Hypothesis")}</strong>
                {!!h.status && <Tag value={h.status} />}
              </div>
              <p>{string(h.mechanism)}</p>
              {!!h.url && <Reference value={h.url} />}
            </article>
          ))}
          {list(summary.limitations).length > 0 && (
            <Details
              label="Limitations and open questions"
              value={summary.limitations}
            />
          )}
        </details>
      )}
    </section>
  );
}
