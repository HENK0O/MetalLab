import { useEffect, useState } from "react";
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
  canRun = true,
  refresh,
}: {
  workspace: Workspace;
  modelPath: string;
  adapter: string;
  previous?: Entry;
  disabled: boolean;
  canRun?: boolean;
  refresh: Refresh;
}) {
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
    if (!modelPath || !supported) return;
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
  }, [modelPath, previewKey, manualId, supported]);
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
  let sourceStatus = "Choose a supported model";
  if (modelPath && engineName) {
    if (matched) sourceStatus = engineName + " source connected";
    else if (error || (result && !found))
      sourceStatus = "Could not verify source. Open Configuration to retry.";
    else if (!found) sourceStatus = "Finding matching source…";
    else if (found.status === "runtime_missing")
      sourceStatus = "Runtime unavailable. Check Configuration.";
    else if (found.status === "runtime_changed")
      sourceStatus = "Runtime changed. Recheck the source in Configuration.";
    else
      sourceStatus =
        "No matching source found. Open Configuration to choose one.";
  }
  const canUseProfile = !!modelPath && !!engineName;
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
  return (
    <section aria-label="Optimization agent" className="research-launch">
      <ActionForm
        button="Find optimizations"
        pendingLabel="Starting optimization agent…"
        disabled={disabled || desktopUnavailable || !canRun || !matched}
        onRun={async (data, key) => {
          if (!matched) return;
          const research: ObjectData = {
            objective: data.get("objective"),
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
          let investigation: Entry;
          try {
            investigation = await submit<Entry>(
              "/investigations",
              {
                model_path: modelPath,
                ...(manualId
                  ? { engine_id: manualId }
                  : { engine_selection: found?.selection }),
                research,
              },
              key,
            );
          } catch (cause) {
            setRetry((n) => n + 1);
            throw cause;
          }
          await refresh();
          location.hash = link("Setup", investigation.id);
        }}
      >
        <input type="hidden" name="engine_id" value={manualId ?? ""} />
        <input
          type="hidden"
          name="engine_selection"
          value={manualId ? "" : (found?.selection ?? "")}
        />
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
            <div className="configuration-source" role="status">
              {matched ? (
                <strong>{sourceStatus}</strong>
              ) : (
                <span>{sourceStatus}</span>
              )}
            </div>
          </div>
        </div>
        <details className="plan-options launch-options">
          <summary>Configuration</summary>
          <div className="manual-source-actions">
            <button
              type="button"
              className="secondary"
              onClick={() =>
                openRepository(engineName ? displayAdapter : undefined)
              }
            >
              Choose source manually
            </button>
            {manualId && (
              <button
                type="button"
                className="secondary"
                onClick={() => restoreAutomaticSource(displayAdapter)}
              >
                Use automatic source
              </button>
            )}
            {modelPath && engineName && (
              <button
                type="button"
                className="secondary"
                onClick={() => setRetry((n) => n + 1)}
              >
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
          {!matched && found?.reason && <p className="note">{found.reason}</p>}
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
            </>
          )}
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
