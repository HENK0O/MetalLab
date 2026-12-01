import { useEffect, useId, useRef, useState } from "react";
import type { ReactNode } from "react";
import { useEngineConnection } from "./engine-connection";
import { ActionForm, Details, Failure, Properties } from "./components";
import { errorText, link, request, string, submit, title } from "./api";
import type { Entry, ObjectData, Refresh, Workspace } from "./api";

interface DesktopProfile {
  available: boolean;
  label?: string;
  values?: ObjectData;
  limitations?: string[];
}
interface SourcePreview {
  status:
    | "matched"
    | "source_missing"
    | "runtime_missing"
    | "runtime_changed"
    | "engine_archived"
    | "unsupported";
  adapter: string | null;
  name: string | null;
  path: string | null;
  revision: string | null;
  executable: string | null;
  engine_id: string | null;
  selection: string | null;
  reason: string;
}
interface EnginePreview {
  desktop: DesktopProfile;
  source: SourcePreview;
  workload_caps?: Partial<Record<WorkloadPreset, number>>;
}
const workloadPresets = {
  small: { label: "Short prompt", output: 16 },
  medium: { label: "Medium prompt", output: 64 },
  long: { label: "Long prompt", output: 128 },
  sustained: { label: "Sustained generation", output: 256 },
} as const;
type WorkloadPreset = keyof typeof workloadPresets;
const objectiveLabels: Record<string, string> = {
  decode_tps: "Decode throughput (tok/s)",
  prefill_tps: "Prefill throughput (tok/s)",
  ttft_ms: "Time to first token (ms)",
  peak_memory_bytes: "Peak allocator memory (bytes)",
};

function LocalProviderOptions({ formId }: { formId: string }) {
  const [provider, setProvider] = useState(false),
    [share, setShare] = useState(false);
  return (
    <details className="plan-options">
      <summary>Local model provider</summary>
      <label className="check-option">
        <input
          type="checkbox"
          name="use_provider"
          form={formId}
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
                form={formId}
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
                form={formId}
                required
                maxLength={100}
                onChange={() => setShare(false)}
              />
            </label>
          </div>
          <label className="check-option">
            <input
              name="share_excerpts"
              form={formId}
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
  canRun = true,
  contextLimit,
  runtimeAvailable = false,
  showMeasure = false,
  refresh,
  advancedActions,
}: {
  workspace: Workspace;
  modelPath: string;
  adapter: string;
  previous?: Entry;
  disabled: boolean;
  canRun?: boolean;
  contextLimit?: number;
  runtimeAvailable?: boolean;
  showMeasure?: boolean;
  refresh: Refresh;
  advancedActions?: ReactNode;
}) {
  const formId = useId();
  const advancedOptions = useRef<HTMLDetailsElement>(null);
  const { resolveEngine, openRepository, restoreAutomaticSource } =
    useEngineConnection();
  const original = workspace.engines.find((e) => e.id === previous?.engine_id);
  const manualEngine = resolveEngine(adapter);
  const manualId = manualEngine?.id;
  const [preview, setPreview] = useState<{
    key: string;
    result?: EnginePreview;
    error?: string;
  }>();
  const [retry, setRetry] = useState(0);
  const [workload, setWorkload] = useState<WorkloadPreset | "">("");
  const [objective, setObjective] = useState("decode_tps");
  const [customPrompt, setCustomPrompt] = useState("");
  const [customLimit, setCustomLimit] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const previewKey = JSON.stringify([modelPath, adapter, manualId, retry]);
  const result = preview?.key === previewKey ? preview.result : undefined;
  const desktop = result?.desktop;
  const found = result?.source;
  const error = preview?.key === previewKey ? preview.error : undefined;
  const [override, setOverride] = useState<{
    engine?: string;
    value: "desktop" | "controlled";
  }>();
  const choice =
    override && override.engine === manualId ? override.value : "auto";
  const lastRun = previous
    ? workspace.runs.find((r) => r.id === previous.run_id)
    : undefined;
  const mlx = adapter === "mlxl3";
  const supported = mlx || adapter === "mlx-lm";
  useEffect(() => {
    if (!modelPath || !supported || !canRun) return;
    const abort = new AbortController();
    const query = new URLSearchParams({ model_path: modelPath });
    if (manualId) query.set("engine_id", manualId);
    request<EnginePreview>("/research-profiles?" + query, {
      signal: abort.signal,
    })
      .then((r) => {
        if (!abort.signal.aborted) setPreview({ key: previewKey, result: r });
      })
      .catch((e) => {
        if (!abort.signal.aborted)
          setPreview({ key: previewKey, error: errorText(e) });
      });
    return () => abort.abort();
  }, [modelPath, previewKey, manualId, supported, canRun]);
  const displayAdapter = adapter || string(manualEngine?.kind);
  const engineName =
    displayAdapter === "mlxl3"
      ? "MLXL3"
      : displayAdapter === "mlx-lm"
        ? "MLX-LM"
        : "";
  const runtime = string(found?.executable, string(manualEngine?.runtime));
  const runtimeLabel =
    engineName === "MLXL3" &&
    runtime.endsWith("/MLXL3 Desktop.app/Contents/Resources/runtime/mlxl3")
      ? "MLXL3 Desktop"
      : engineName;
  const matched =
    found?.status === "matched" && !!(manualId || found.selection);
  const canMeasure =
    canRun &&
    ((!found && runtimeAvailable) ||
      found?.status === "matched" ||
      (mlx && found?.status === "source_missing" && !!found.executable));
  let sourceStatus = "Choose a supported model";
  const checkingSource = !result && !error;
  const chooseSource = () => openRepository(displayAdapter || undefined);
  const recheckSource = () => setRetry((n) => n + 1);
  let recovery: "choose" | "recheck" | undefined;
  if (modelPath && engineName) {
    if (matched) sourceStatus = engineName + " source connected";
    else if (checkingSource) sourceStatus = "Finding matching source…";
    else if (found?.status === "engine_archived") {
      sourceStatus = "Build archived.";
      recovery = "choose";
    } else if (error || found?.status === "runtime_changed") {
      sourceStatus =
        found?.status === "runtime_changed"
          ? "Runtime changed."
          : "Could not verify the engine source.";
      recovery = "recheck";
    } else {
      sourceStatus =
        found?.status === "runtime_missing"
          ? "Runtime unavailable."
          : "No matching source found.";
      recovery = "choose";
    }
  }
  const canUseProfile = !!modelPath && !!engineName && canRun;
  const savedSettings =
    desktop?.label?.toLowerCase().includes("desktop") ?? false;
  const importedLabel = savedSettings
    ? "Saved MLXL3 Desktop settings"
    : "Engine defaults";
  const requiresDesktop = choice === "desktop";
  const desktopUnavailable = requiresDesktop && !desktop?.available;
  const profilePreview =
    !mlx || choice === "controlled"
      ? "Controlled benchmark"
      : !desktop
        ? error
          ? "Determined at launch"
          : "Checking saved settings…"
        : desktop.available
          ? importedLabel
          : requiresDesktop
            ? "Saved settings unavailable"
            : "Controlled benchmark";
  const presetLimit = workload
    ? (result?.workload_caps?.[workload] ?? workloadPresets[workload].output)
    : undefined;
  const tinyContext = contextLimit !== undefined && contextLimit < 512;
  const quickLimit = tinyContext
    ? Math.min(16, Math.max(1, Math.floor(contextLimit / 4)))
    : 16;
  const measureLimit = presetLimit ?? quickLimit;
  const custom = !!customPrompt.trim() || !!customLimit;
  const researchLimit =
    (!custom ? presetLimit : undefined) ??
    (tinyContext && !customPrompt.trim()
      ? Math.min(quickLimit, Number(customLimit || 64))
      : Number(customLimit || 64));

  async function launch(body: ObjectData, key: string) {
    if (submitting) return;
    setSubmitting(true);
    try {
      const investigation = await submit<Entry>("/investigations", body, key);
      await refresh();
      location.hash = link("Setup", investigation.id);
    } finally {
      setSubmitting(false);
    }
  }
  return (
    <section
      aria-label="Optimization agent"
      className="research-launch"
      onInvalid={() => {
        if (advancedOptions.current) advancedOptions.current.open = true;
      }}
    >
      <div className="launch-plan">
        {canUseProfile && (
          <div className="model-configuration-rows">
            <div className="configuration-row">
              <span>Runtime</span>
              <div>
                <strong>
                  {runtimeLabel ||
                    (modelPath ? "Unsupported format" : "Choose a model")}
                </strong>
              </div>
            </div>
            <div
              className="configuration-row"
              role="region"
              aria-label="Engine source"
            >
              <span>Engine source</span>
              <div className="configuration-source">
                <div role="status">
                  {matched ? (
                    <strong>{sourceStatus}</strong>
                  ) : (
                    <span>{sourceStatus}</span>
                  )}
                </div>
                {recovery && (
                  <button
                    type="button"
                    className="secondary source-recovery"
                    onClick={
                      recovery === "choose" ? chooseSource : recheckSource
                    }
                  >
                    {recovery === "choose"
                      ? "Choose source manually"
                      : "Recheck source"}
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
        {canUseProfile && !matched && found?.reason && (
          <p className="note launch-source-note">{found.reason}</p>
        )}
        {canUseProfile && (
          <div className="launch-workload">
            <label>
              Workload
              <select
                aria-label="Workload"
                value={workload}
                onChange={(e) =>
                  setWorkload(e.target.value as WorkloadPreset | "")
                }
              >
                <option value="">Default diagnostic</option>
                {Object.entries(workloadPresets).map(([id, value]) => (
                  <option value={id} key={id}>
                    {value.label}
                  </option>
                ))}
              </select>
            </label>
            <p className="note">
              Fresh model process and cold prompt cache.{" "}
              {contextLimit
                ? `Model context · ${contextLimit.toLocaleString("en-US")} tokens. `
                : ""}
              Prompt token count is recorded during measurement.
            </p>
          </div>
        )}
        {disabled && (
          <p className="note">
            Wait for the active investigation to finish before starting another.
          </p>
        )}
        <div className="launch-actions">
          {showMeasure && (
            <ActionForm
              button="Measure model"
              pendingLabel="Starting measurement…"
              disabled={disabled || submitting || !canMeasure}
              onRun={async (_, key) => {
                if (!canMeasure) return;
                await launch(
                  {
                    model_path: modelPath,
                    ...(manualId ? { engine_id: manualId } : {}),
                    ...(workload ? { workload_preset: workload } : {}),
                    measure_only: true,
                  },
                  key,
                );
              }}
            >
              <input type="hidden" name="workload" value={workload} />
              <input type="hidden" name="engine" value={manualId ?? ""} />
              {canUseProfile && (
                <p className="note">
                  Controlled baseline · up to {measureLimit} output tokens.
                  Measures throughput, latency, and memory.
                </p>
              )}
            </ActionForm>
          )}
          <ActionForm
            id={formId}
            button="Investigate performance"
            pendingLabel="Starting investigation…"
            secondary={showMeasure}
            disabled={
              disabled ||
              submitting ||
              desktopUnavailable ||
              !canRun ||
              !matched
            }
            onRun={async (data, key) => {
              if (!matched) return;
              const research: ObjectData = {
                objective,
                ...(choice === "auto" ? {} : { profile: choice }),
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
              try {
                await launch(
                  {
                    model_path: modelPath,
                    ...(manualId
                      ? { engine_id: manualId }
                      : { engine_selection: found?.selection }),
                    ...(workload && !custom
                      ? { workload_preset: workload }
                      : {}),
                    research,
                  },
                  key,
                );
              } catch (cause) {
                setRetry((n) => n + 1);
                throw cause;
              }
            }}
          >
            <input type="hidden" name="engine_id" value={manualId ?? ""} />
            <input
              type="hidden"
              name="engine_selection"
              value={manualId ? "" : (found?.selection ?? "")}
            />
            <input type="hidden" name="workload" value={workload} />
            {canUseProfile && (
              <p className="note">
                {profilePreview} · {objectiveLabels[objective]} ·{" "}
                {custom ? "custom workload · " : ""}up to {researchLimit} output
                tokens.
              </p>
            )}
          </ActionForm>
        </div>
      </div>
      <details ref={advancedOptions} className="plan-options launch-options">
        <summary>Advanced options</summary>
        <div className="manual-source-actions">
          {recovery !== "choose" && (
            <button type="button" className="secondary" onClick={chooseSource}>
              Choose source manually
            </button>
          )}
          {manualId && (
            <button
              type="button"
              className="secondary"
              onClick={() => restoreAutomaticSource(displayAdapter)}
            >
              Use automatic source
            </button>
          )}
          {canUseProfile && recovery !== "recheck" && (
            <button type="button" className="secondary" onClick={recheckSource}>
              Recheck source
            </button>
          )}
        </div>
        <Properties
          value={{
            source_selection: manualId ? "Manual" : "Automatic",
            ...(modelPath ? { model_folder: modelPath } : {}),
            ...(runtime ? { executable: runtime } : {}),
            ...(found?.path ? { checkout: found.path } : {}),
            ...(found?.revision ? { commit: found.revision } : {}),
            ...(canUseProfile ? { profile_preview: profilePreview } : {}),
          }}
        />
        {error && <Failure message={error} />}
        {canUseProfile && (
          <>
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
                  name="profile"
                  form={formId}
                  aria-label="Baseline profile"
                  value={choice}
                  onChange={(e) => {
                    const value = e.target.value;
                    setOverride(
                      value === "desktop" || value === "controlled"
                        ? { engine: manualId, value }
                        : undefined,
                    );
                  }}
                >
                  <option value="auto">Automatic</option>
                  {mlx && (desktop?.available || requiresDesktop) && (
                    <option value="desktop" disabled={!desktop?.available}>
                      {importedLabel}
                    </option>
                  )}
                  <option value="controlled">Controlled benchmark</option>
                </select>
              </label>
              <label>
                Optimization objective
                <select
                  aria-label="Optimization objective"
                  name="objective"
                  form={formId}
                  value={objective}
                  onChange={(e) => setObjective(e.target.value)}
                >
                  {Object.entries(objectiveLabels).map(([id, label]) => (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {choice !== "controlled" &&
              desktop?.available &&
              desktop.values && (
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
                  form={formId}
                  maxLength={600}
                  rows={2}
                  placeholder="Investigate low decode throughput for this model."
                />
              </label>
              <label>
                Benchmark prompt <small>optional</small>
                <textarea
                  name="prompt"
                  form={formId}
                  rows={2}
                  maxLength={16384}
                  value={customPrompt}
                  onChange={(e) => setCustomPrompt(e.target.value)}
                />
              </label>
              <label>
                Maximum new tokens <small>optional</small>
                <input
                  name="max_tokens"
                  form={formId}
                  type="number"
                  min="1"
                  max="512"
                  placeholder="64"
                  value={customLimit}
                  onChange={(e) => setCustomLimit(e.target.value)}
                />
              </label>
            </details>
            <label className="check-option public-research-option">
              <input name="public_research" form={formId} type="checkbox" />
              Search public papers and upstream code
            </label>
            <LocalProviderOptions formId={formId} />
          </>
        )}
        {advancedActions}
      </details>
    </section>
  );
}
