import "./workspace-setup.css";
import { createContext, useContext, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { ChevronDown, FolderGit2, GitBranch, Plus, X } from "lucide-react";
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
  resolveEngine: (adapter: string, previous?: Entry) => Entry | undefined;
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
  const [adding, setAdding] = useState(true);
  const [focus, setFocus] = useState(0);
  const panel = useRef<HTMLElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  const path = useRef<HTMLInputElement>(null);
  const choose = useRef<HTMLSelectElement>(null);
  const repositories = workspace.engines.filter(
    (e) => !e.fixture && !!connectedCheckout(e),
  );
  function selectedRepository(kind: string) {
    const matches = repositories.filter((e) => compatible(e, kind));
    return matches.find((e) => e.id === choices[kind]) ?? matches[0];
  }
  function resolveEngine(kind: string, previous?: Entry) {
    return (
      selectedRepository(kind) ??
      (previous && compatible(previous, kind)
        ? previous
        : workspace.engines.find((e) => compatible(e, kind)))
    );
  }
  function remember(kind: string, id: string) {
    const next = { ...choices, [kind]: id };
    setChoices(next);
    try {
      localStorage.setItem(storageKey, JSON.stringify(next));
    } catch {
      // Workspace registrations remain available when browser storage is disabled.
    }
  }
  function openRepository(kind?: string) {
    const next =
      adapters.find((a) => a === kind) ??
      adapters.find((a) => selectedRepository(a)) ??
      "mlxl3";
    setAdapter(next);
    setAdding(!selectedRepository(next));
    setEditing(true);
    setFocus((n) => n + 1);
  }
  function close() {
    setEditing(false);
    toggle.current?.focus();
  }
  useEffect(() => {
    if (!focus) return;
    panel.current?.scrollIntoView({ block: "nearest" });
    (path.current ?? choose.current)?.focus({ preventScroll: true });
  }, [focus]);
  const current = adapters.flatMap((kind) => {
    const engine = selectedRepository(kind);
    return engine ? [{ kind, engine }] : [];
  });
  const candidates = repositories.filter((e) => compatible(e, adapter));
  return (
    <Connection.Provider value={{ resolveEngine, openRepository }}>
      {!workspace.fixture && (
        <section
          className="panel repository-connection"
          ref={panel}
          aria-label="Engine repository"
        >
          <div className="repository-heading">
            <span className="repository-icon" aria-hidden>
              <FolderGit2 size={21} />
            </span>
            <div className="repository-title">
              <h2>Engine repository</h2>
              <p>
                {current.length
                  ? "Connected to this workspace"
                  : "Connect the engine source you use for inference."}
              </p>
            </div>
            <button
              type="button"
              ref={toggle}
              className="secondary"
              aria-expanded={editing}
              onClick={() => (editing ? close() : openRepository())}
            >
              {editing ? (
                <X size={14} />
              ) : current.length ? (
                <ChevronDown size={14} />
              ) : (
                <Plus size={14} />
              )}
              {editing
                ? "Close"
                : current.length
                  ? "Manage connection"
                  : "Connect repository"}
            </button>
          </div>
          {current.map(({ kind, engine }) => (
            <div className="repository-summary" key={kind}>
              <div>
                <strong>{title(engine, adapterLabel(kind))}</strong>
                <span className="repository-commit">
                  <GitBranch size={13} aria-hidden />
                  {string(engine.commit).slice(0, 12)}
                </span>
              </div>
              <details>
                <summary>Connection details</summary>
                <dl>
                  <div>
                    <dt>Repository</dt>
                    <dd>
                      <code>{connectedCheckout(engine)}</code>
                    </dd>
                  </div>
                  <div>
                    <dt>{adapterLabel(kind)} executable</dt>
                    <dd>
                      <code>{string(engine.runtime, "Unavailable")}</code>
                    </dd>
                  </div>
                </dl>
              </details>
            </div>
          ))}
          {editing && (
            <div className="repository-editor">
              <div className="fields">
                <label>
                  Engine adapter
                  <select
                    value={adapter}
                    onChange={(event) => {
                      const kind = event.target.value;
                      setAdapter(kind);
                      setAdding(!selectedRepository(kind));
                    }}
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
                      ref={choose}
                      value={adding ? "new" : selectedRepository(adapter)?.id}
                      onChange={(e) => {
                        setAdding(e.target.value === "new");
                        if (e.target.value !== "new")
                          remember(adapter, e.target.value);
                      }}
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
              {(adding || !candidates.length) && (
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
                      ref={path}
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
          )}
        </section>
      )}
      {children}
    </Connection.Provider>
  );
}
