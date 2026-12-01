import "./workspace-setup.css";
import { createContext, useContext, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { X } from "lucide-react";
import { ActionForm } from "./components";
import { object, string, submit, title } from "./api";
import type { Entry, ObjectData, Refresh, Workspace } from "./api";

const adapters = ["mlxl3", "mlx-lm"] as const;
function adapterLabel(kind: string) {
  return kind === "mlxl3" ? "MLXL3" : "MLX-LM";
}
export function connectedCheckout(engine?: Entry) {
  return string(
    engine?.source_path,
    engine?.runtime_only
      ? ""
      : string(engine?.snapshot && object(engine.snapshot).path),
  );
}
function compatible(engine: Entry, adapter: string) {
  return (engine.kind ?? engine.adapter) === adapter;
}
function storedSelections(key: string): ObjectData {
  try {
    return object(JSON.parse(localStorage.getItem(key) ?? "{}"));
  } catch {
    return {};
  }
}
interface ConnectionContext {
  resolveEngine: (adapter: string) => Entry | undefined;
  restoreAutomaticSource: (adapter: string) => void;
  openRepository: (adapter?: string) => void;
}
const Connection = createContext<ConnectionContext | undefined>(undefined);
export function useEngineConnection() {
  const connection = useContext(Connection);
  if (!connection)
    throw new Error("Engine selection requires workspace setup.");
  return connection;
}

export function EngineConnections({
  workspace,
  refresh,
  children,
}: {
  workspace: Workspace;
  refresh: Refresh;
  children: ReactNode;
}) {
  const storageKey =
    "metallab.engine-selection." +
    string(workspace.settings.workspace, "local");
  const [choices, setChoices] = useState(() => storedSelections(storageKey));
  const [editing, setEditing] = useState(false);
  const [adapter, setAdapter] = useState<string>("mlxl3");
  const [candidateId, setCandidateId] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  const repositories = workspace.engines.filter(
    (e) => !e.fixture && !e.archived_at && !!connectedCheckout(e),
  );
  function selectedRepository(kind: string) {
    const matches = repositories.filter((e) => compatible(e, kind));
    return matches.find((e) => e.id === choices[kind]) ?? matches[0];
  }
  // Earlier workspaces saved a preferred checkout. Only explicitly enabled
  // overrides bypass automatic source discovery.
  function resolveEngine(kind: string) {
    const adapter = kind || string(choices.lastAdapter);
    const active = object(choices.manualSources)[adapter];
    return repositories.find((e) => e.id === active && compatible(e, adapter));
  }
  function persist(next: ObjectData) {
    setChoices(next);
    try {
      localStorage.setItem(storageKey, JSON.stringify(next));
    } catch {
      // The selection still applies for the current session.
    }
  }
  function remember(kind: string, id: string) {
    persist({
      ...choices,
      lastAdapter: kind,
      [kind]: id,
      manualSources: { ...object(choices.manualSources), [kind]: id },
    });
  }
  function restoreAutomaticSource(kind: string) {
    const manualSources = { ...object(choices.manualSources) };
    delete manualSources[kind];
    persist({ ...choices, manualSources });
  }
  function changeAdapter(kind: string) {
    setAdapter(kind);
    setCandidateId(selectedRepository(kind)?.id ?? "new");
  }
  function openRepository(kind?: string) {
    const next =
      adapters.find((a) => a === kind) ??
      adapters.find((a) => a === choices.lastAdapter) ??
      adapters.find((a) => selectedRepository(a)) ??
      "mlxl3";
    changeAdapter(next);
    setEditing(true);
    opener.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
  }
  useEffect(() => {
    if (editing) dialog.current?.showModal();
  }, [editing]);
  function close() {
    dialog.current?.close();
  }
  const candidates = repositories.filter((e) => compatible(e, adapter));
  return (
    <Connection.Provider
      value={{ resolveEngine, openRepository, restoreAutomaticSource }}
    >
      {children}
      {editing && (
        <dialog
          ref={dialog}
          className="repository-dialog"
          aria-label="Engine repository"
          onClose={() => {
            setEditing(false);
            opener.current?.focus();
          }}
        >
          <header>
            <h2>Engine repository</h2>
            <button
              type="button"
              className="icon-button"
              aria-label="Close repository settings"
              onClick={close}
            >
              <X size={18} aria-hidden />
            </button>
          </header>
          <div className="repository-editor">
            <div className="fields">
              <label>
                Engine adapter
                <select
                  value={adapter}
                  onChange={(event) => changeAdapter(event.target.value)}
                >
                  {adapters.map((kind) => (
                    <option key={kind} value={kind}>
                      {adapterLabel(kind)}
                    </option>
                  ))}
                </select>
              </label>
              {candidates.length > 0 && (
                <label>
                  Repository connection
                  <select
                    value={candidateId}
                    onChange={(e) => setCandidateId(e.target.value)}
                  >
                    {candidates.map((e) => (
                      <option key={e.id} value={e.id}>
                        {title(e)} · {string(e.commit).slice(0, 12)} ·{" "}
                        {connectedCheckout(e)}
                      </option>
                    ))}
                    <option value="new">Connect another checkout</option>
                  </select>
                </label>
              )}
            </div>
            {candidateId !== "new" &&
              candidates.some((e) => e.id === candidateId) && (
                <button
                  type="button"
                  className="primary repository-confirm"
                  onClick={() => {
                    remember(adapter, candidateId);
                    close();
                  }}
                >
                  Use this source
                </button>
              )}
            {(candidateId === "new" || !candidates.length) && (
              <ActionForm
                key={adapter}
                button="Save connection"
                pendingLabel="Checking repository and runtime…"
                onRun={async (d, key) => {
                  const body: ObjectData = {
                    adapter,
                    path: String(d.get("path") ?? "").trim(),
                  };
                  for (const name of ["revision", "executable"]) {
                    const value = String(d.get(name) ?? "").trim();
                    if (value) body[name] = value;
                  }
                  const engine = await submit<Entry>("/engines", body, key);
                  remember(adapter, engine.id);
                  await refresh();
                  close();
                }}
              >
                <label>
                  Local repository folder
                  <input
                    name="path"
                    required
                    maxLength={4096}
                    placeholder="/path/to/engine"
                  />
                </label>
                <details className="plan-options">
                  <summary>Revision and runtime</summary>
                  <div className="fields">
                    <label>
                      Branch, tag, or commit
                      <input
                        name="revision"
                        maxLength={200}
                        placeholder="Use matching runtime revision"
                      />
                    </label>
                    <label>
                      Runtime executable path
                      <input
                        name="executable"
                        maxLength={4096}
                        placeholder="Detect matching runtime"
                      />
                    </label>
                  </div>
                </details>
              </ActionForm>
            )}
          </div>
        </dialog>
      )}
    </Connection.Provider>
  );
}
