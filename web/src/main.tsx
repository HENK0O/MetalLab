import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  BookOpenText,
  ChevronRight,
  CircleGauge,
  Columns3,
  FlaskConical,
  FolderOpen,
  Menu,
  Monitor,
  Network,
  Radio,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
  X,
} from "lucide-react";
import {
  apiRoot,
  authenticate,
  errorText,
  initialToken,
  link,
  pages,
  request,
  RequestError,
  route,
} from "./api";
import type { Page, Workspace } from "./api";
import { ActionForm, Brand, Failure } from "./components";
import { Setup, Settings } from "./setup";
import { Runs } from "./runs";
import { Evidence, Experiments, Research } from "./investigation";
import { restoreTheme } from "./theme";
import "./style.css";

restoreTheme();
const bootstrap = initialToken();
const icons = {
  Setup: FolderOpen,
  Runs: Activity,
  Evidence: BookOpenText,
  Experiments: FlaskConical,
  Research: Network,
  Settings: Settings2,
};
const views = { Setup, Runs, Evidence, Experiments, Research, Settings };
function App() {
  const [ready, setReady] = useState(false),
    [authError, setAuthError] = useState(""),
    [workspace, setWorkspace] = useState<Workspace>(),
    [error, setError] = useState("");
  const [navigation, setNavigation] = useState(route),
    [connected, setConnected] = useState(false),
    [menu, setMenu] = useState(false);
  const latest = useRef(0);
  const closeMenu = useRef<HTMLButtonElement>(null);
  const openMenu = useRef<HTMLButtonElement>(null);
  const dismissMenu = useCallback(() => {
    setMenu(false);
    openMenu.current?.focus();
  }, []);
  useEffect(() => {
    if (!menu) return;
    closeMenu.current?.focus();
    const handleKey = (event: KeyboardEvent) => {
      if (
        event.key === "Escape" &&
        !event.defaultPrevented &&
        !document.querySelector("dialog[open]")
      ) {
        event.preventDefault();
        dismissMenu();
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [menu, dismissMenu]);
  const refresh = useCallback(async () => {
    const version = ++latest.current;
    try {
      const state = await request<Workspace>("/state");
      if (version === latest.current) {
        setWorkspace(state);
        setError("");
      }
    } catch (e) {
      if (version !== latest.current) return;
      if (e instanceof RequestError && e.code === "authentication_required") {
        setWorkspace(undefined);
        setReady(false);
        setAuthError(e.message);
        setConnected(false);
      } else setError(errorText(e));
    }
  }, []);
  useEffect(() => {
    authenticate(bootstrap)
      .then(() => setReady(true))
      .catch((e) => setAuthError(errorText(e)));
  }, []);
  useEffect(() => {
    const change = () => {
      setNavigation(route());
      setMenu(false);
    };
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  useEffect(() => {
    if (!ready) return;
    void refresh();
    const stream = new EventSource(apiRoot + "/events");
    let pending: ReturnType<typeof setTimeout> | undefined;
    const update = () => {
      if (pending === undefined)
        pending = setTimeout(() => {
          pending = undefined;
          void refresh();
        }, 120);
    };
    stream.onopen = () => {
      setConnected(true);
      update();
    };
    stream.onerror = () => setConnected(false);
    stream.onmessage = update;
    for (const name of ["job", "progress", "update", "state"])
      stream.addEventListener(name, update);
    const poll = setInterval(update, 5000);
    return () => {
      clearInterval(poll);
      clearTimeout(pending);
      stream.close();
    };
  }, [ready, refresh]);
  const page: Page =
    navigation.page ??
    (workspace?.fixture && workspace.runs.length > 0 ? "Runs" : "Setup");
  useEffect(() => {
    document.title = page + " · MetalLab";
  }, [page]);
  if (!ready)
    return (
      <div className="gate">
        <Brand />
        <main className="login">
          <Terminal size={30} aria-hidden />
          <h1>Connect to MetalLab</h1>
          {!authError ? (
            <p role="status">Opening the local workspace…</p>
          ) : (
            <>
              <p>Generate a one-time token with your local agent.</p>
              <pre>metallab browser --print-token</pre>
              <ActionForm
                button="Open workspace"
                onRun={async (data) => {
                  await authenticate(String(data.get("token")).trim());
                  setReady(true);
                }}
              >
                <label>
                  One-time token
                  <input
                    name="token"
                    type="password"
                    autoComplete="off"
                    required
                    autoFocus
                  />
                </label>
              </ActionForm>
            </>
          )}
        </main>
      </div>
    );
  const View = views[page];
  return (
    <div className="app">
      <a
        className="skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("main")?.focus();
        }}
      >
        Skip to content
      </a>
      <aside
        id="workspace-navigation"
        className={"sidebar " + (menu ? "expanded" : "")}
      >
        <div className="brand-row">
          <a href={link("Runs")} aria-label="MetalLab runs">
            <Brand />
          </a>
          <button
            className="menu-close icon-button"
            ref={closeMenu}
            onClick={dismissMenu}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>
        <div className="workspace-switch">
          <Columns3 size={18} aria-hidden />
          <div>
            <strong>
              {workspace?.fixture ? "Fixture workspace" : "Local workspace"}
            </strong>
            <small>Personal workspace</small>
          </div>
        </div>
        <nav aria-label="Workspace">
          <div className="nav-label">Workspace</div>
          {pages
            .filter((p) => p !== "Settings")
            .map((p) => {
              const Icon = icons[p];
              return (
                <a
                  key={p}
                  href={link(p)}
                  aria-current={page === p ? "page" : undefined}
                >
                  <Icon size={17} aria-hidden />
                  {p}
                </a>
              );
            })}
          <div className="nav-label system-label">System</div>
          <a
            href={link("Settings")}
            aria-current={page === "Settings" ? "page" : undefined}
          >
            <SlidersHorizontal size={17} aria-hidden />
            Settings
          </a>
        </nav>
        <div className="agent-status">
          <Radio size={18} aria-hidden />
          <div>
            <strong>Local agent</strong>
            <small>
              <i className={connected ? "online" : "offline"} />
              {connected ? "Connected" : "Reconnecting"}
            </small>
          </div>
        </div>
      </aside>
      <div className="workbench">
        <header className="bar">
          <button
            className="menu-open icon-button"
            ref={openMenu}
            aria-expanded={menu}
            aria-controls="workspace-navigation"
            aria-label="Open navigation"
            onClick={() => setMenu(!menu)}
          >
            <Menu size={19} />
          </button>
          <div className="breadcrumb">
            <Monitor size={15} aria-hidden />
            <span>Workspace</span>
            <ChevronRight size={13} aria-hidden />
            <b>{page}</b>
          </div>
          <div className="agent-type">
            {workspace?.fixture ? (
              <>
                <FlaskConical size={14} aria-hidden />
                Fixture data
              </>
            ) : (
              <>
                <ShieldCheck size={14} aria-hidden />
                Local agent
              </>
            )}
          </div>
        </header>
        <main id="main" tabIndex={-1} key={page}>
          {error && (
            <>
              <Failure message={error} />
              <button className="secondary" onClick={() => void refresh()}>
                Reconnect
              </button>
            </>
          )}
          {workspace ? (
            <View
              workspace={workspace}
              refresh={refresh}
              selected={navigation.id}
              detail={navigation.detail}
            />
          ) : (
            !error && (
              <p role="status">
                <CircleGauge size={17} /> Loading workspace…
              </p>
            )
          )}
        </main>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
