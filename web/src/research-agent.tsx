import { useEffect, useState } from "react";
import { Download, FileJson2, GitBranch } from "lucide-react";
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

function EngineConnection({
  engines,
  source,
  onSource,
  original,
  reuse,
}: {
  engines: Entry[];
  source: string;
  onSource: (source: string) => void;
  original?: Entry;
  reuse: boolean;
}) {
  const chosen = engines.find((e) => e.id === source);
  return (
    <>
      <label>
        Engine repository
        <select
          aria-label="Engine repository"
          name="engine_source"
          value={source}
          onChange={(e) => onSource(e.target.value)}
        >
          {(!reuse || !original) && (
            <option value="auto">Detect a matching local engine</option>
          )}
          {engines.map((e) => (
            <option key={e.id} value={e.id}>
              {title(e)} · {string(e.commit, "registered runtime").slice(0, 12)}
            </option>
          ))}
          <option value="checkout">Connect a local Git checkout</option>
        </select>
      </label>
      {source === "checkout" ? (
        <>
          <div className="fields">
            <label>
              Local Git checkout
              <input
                name="checkout"
                placeholder="/path/to/engine"
                defaultValue={string(original?.source_path)}
                required
                maxLength={4096}
              />
            </label>
            <label>
              Git revision
              <input name="revision" placeholder="HEAD" maxLength={200} />
            </label>
          </div>
          <label>
            Matching runtime executable <small>optional</small>
            <input
              name="runtime"
              placeholder="/path/to/engine-runtime"
              maxLength={4096}
            />
          </label>
          <p className="note">
            MetalLab pins the committed source and checks that the runtime
            matches the selected revision.
          </p>
        </>
      ) : chosen ? (
        <p className="note">
          <GitBranch size={15} aria-hidden />
          {typeof chosen.source_path === "string"
            ? chosen.source_path
            : chosen.runtime_only
              ? "Installed runtime · source checkout unavailable"
              : "Registered engine"}
          {typeof chosen.commit === "string" && (
            <code>{chosen.commit.slice(0, 12)}</code>
          )}
        </p>
      ) : (
        <p className="note">
          Choose a local Git checkout to investigate a particular fork, branch,
          or commit.
        </p>
      )}
    </>
  );
}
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
  const sameAdapter = workspace.engines.filter(
    (e) => e.kind === adapter || e.adapter === adapter,
  );
  const original = workspace.engines.find((e) => e.id === previous?.engine_id);
  const engines = previous
    ? sameAdapter.filter((e) => e.id === original?.id || e.source_path)
    : sameAdapter;
  const [source, setSource] = useState<string>(original?.id ?? "auto");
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
    if (source !== "auto" && source !== "checkout")
      query.set("engine_id", source);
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
    choice || (mlx && desktop?.available ? "desktop" : "controlled");
  const loading = mlx && !error && !desktop;
  const selectedEngine = engines.find((e) => e.id === source);
  return (
    <section aria-label="Optimization agent" className="panel">
      <header className="panel-header">
        <div>
          <h2>Optimization agent</h2>
          <p>
            Measure your engine configuration, inspect its existing
            optimizations, and generate a report with evidence and proposed
            experiments.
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
            "checkout",
            "revision",
            "runtime",
            "provider_endpoint",
            "provider_model",
          ]) {
            const value = data.get(name);
            if (typeof value === "string" && value.trim())
              research[name] = name === "prompt" ? value : value.trim();
          }
          if (data.get("max_tokens"))
            research.max_tokens = Number(data.get("max_tokens"));
          if (
            previous &&
            selectedEngine &&
            selectedEngine.id !== original?.id
          ) {
            research.checkout = selectedEngine.source_path;
            research.revision = selectedEngine.commit;
            if (selectedEngine.runtime)
              research.runtime = selectedEngine.runtime;
          }
          const result = previous
            ? await submit<Entry>(
                "/investigations/" +
                  encodeURIComponent(previous.id) +
                  "/research",
                research,
                key,
              )
            : await submit<Entry>(
                "/investigations",
                {
                  model_path: modelPath,
                  ...(selectedEngine ? { engine_id: selectedEngine.id } : {}),
                  research,
                },
                key,
              );
          await refresh();
          onStarted?.();
          location.hash = link("Setup", result.id);
        }}
      >
        <EngineConnection
          reuse={!!previous}
          engines={engines}
          source={source}
          onSource={setSource}
          original={original}
        />
        {selectedEngine?.runtime_only === true && (
          <p className="note">
            This runtime has no pinned source checkout. Choose “Connect a local
            Git checkout” for revision-specific source evidence.
          </p>
        )}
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
                <option value="desktop">
                  {desktop.label || "MLXL3 Desktop settings"}
                </option>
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
            label="Desktop settings used for this baseline"
            value={desktop.values}
          />
        )}
        {mlx && profile === "controlled" && !loading && (
          <p className="note">
            The controlled profile uses the benchmark’s fixed generation
            settings. Select Desktop settings to measure your saved
            configuration when available.
          </p>
        )}
        {desktop?.limitations?.map((s, i) => (
          <p className="note" key={i}>
            {s}
          </p>
        ))}
        {previous && (
          <p className="note">
            The agent records a fresh baseline for the selected repository,
            runtime, and profile.
          </p>
        )}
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
  const root =
    apiRoot + "/investigations/" + encodeURIComponent(item.id) + "/report";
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
    <section className="panel" aria-label="Optimization research">
      <header className="panel-header">
        <div>
          <h2>{report ? "Optimization report" : "Optimization research"}</h2>
          <p>
            {report
              ? "Review the measured baseline, optimization inventory, sources, and proposed experiments."
              : string(
                  options.goal,
                  "Investigate the measured engine and its existing optimization paths.",
                )}
          </p>
        </div>
      </header>
      {report && (
        <div className="padded">
          <div className="button-row">
            <a
              className="primary"
              href={root}
              download={"metallab-optimization-" + item.id + ".md"}
            >
              <Download size={15} aria-hidden />
              Download Markdown report
            </a>
            <a
              className="secondary"
              href={root + "?format=json"}
              download={"metallab-optimization-" + item.id + ".json"}
            >
              <FileJson2 size={15} aria-hidden />
              Download JSON
            </a>
          </div>
        </div>
      )}
      <Properties
        value={
          report
            ? {
                baseline: summary.baseline_status,
                commit: summary.commit,
                profile: summary.profile,
                optimization_records: number(summary.inventory_count),
                public_sources: number(summary.source_count),
                hypotheses: number(summary.hypothesis_count),
                local_provider: Boolean(summary.provider_used),
              }
            : {
                profile: options.profile,
                objective:
                  objectiveLabels[string(options.objective)] ??
                  options.objective,
                public_research: !!options.public_research,
                local_provider: !!options.provider_endpoint,
              }
        }
      />
      {["failed", "cancelled", "interrupted"].includes(baselineStatus) && (
        <p className="padded note">
          Baseline {baselineStatus}.{" "}
          {baselineReason || "Measurement evidence is incomplete."}
        </p>
      )}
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
      {typeof item.engine_id === "string" && (
        <div className="padded">
          <a className="text-action" href={link("Evidence", item.engine_id)}>
            Inspect engine evidence
          </a>
        </div>
      )}
    </section>
  );
}
