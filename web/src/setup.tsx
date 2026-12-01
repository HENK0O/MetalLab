import { ThemeSettings } from "./theme-settings";
import { LocalModels } from "./local-models";
import { EngineConnections } from "./engine-connection";
import { RecoveryInventory } from "./maintenance";
import { useEffect, useRef, useState } from "react";
import { Check, FlaskConical, FolderGit2, X } from "lucide-react";
import {
  ActionForm,
  DataTable,
  Details,
  Empty,
  Failure,
  Heading,
  Properties,
  Section,
} from "./components";
import {
  apiRoot,
  errorText,
  link,
  readable,
  request,
  string,
  submit,
  title,
} from "./api";
import type { Entry, ObjectData, Refresh, ViewProps } from "./api";

function Registry({ rows, label }: { rows: Entry[]; label: string }) {
  return rows.length ? (
    <DataTable
      label={label}
      rows={rows}
      rowKey={(r) => r.id}
      columns={[
        {
          label: "Name",
          sort: title,
          cell: (r) => <strong>{title(r)}</strong>,
        },
        {
          label: "Identifier",
          sort: (r) => r.id,
          cell: (r) => <code>{r.id}</code>,
        },
        {
          label: "Registration",
          cell: (r) => <Details label="Inspect" value={r} />,
        },
      ]}
    />
  ) : null;
}
type WorkloadPreset = {
  name: string;
  suite_version: number;
  prompt: string;
  held_out_prompt: string;
  seed: number;
  max_tokens: number;
};
function WorkloadForm({
  models,
  refresh,
}: {
  models: Entry[];
  refresh: Refresh;
}) {
  const [model, setModel] = useState(""),
    [presets, setPresets] = useState<WorkloadPreset[]>([]),
    [error, setError] = useState("");
  const [baseModel, setBaseModel] = useState("");
  const [base, setBase] = useState<WorkloadPreset>(),
    [draft, setDraft] = useState({
      name: "",
      prompt: "",
      held_out_prompt: "List the first three prime numbers.",
      max_tokens: "32",
      seed: "0",
    });
  useEffect(() => {
    const controller = new AbortController();
    setPresets([]);
    setError("");
    const query = model ? "?" + new URLSearchParams({ model_id: model }) : "";
    request<{ items: WorkloadPreset[] }>("/workload-presets" + query, {
      signal: controller.signal,
    })
      .then((response) => {
        if (!controller.signal.aborted) setPresets(response.items);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(errorText(e));
      });
    return () => controller.abort();
  }, [model]);
  function choose(name: string) {
    const preset = presets.find((p) => p.name === name);
    setBase(preset);
    setBaseModel(model);
    if (preset)
      setDraft({
        ...preset,
        max_tokens: String(preset.max_tokens),
        seed: String(preset.seed),
      });
  }
  function field(key: keyof typeof draft) {
    return {
      name: key,
      value: draft[key],
      onChange: (
        event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>,
      ) => setDraft({ ...draft, [key]: event.target.value }),
    };
  }
  return (
    <ActionForm
      button="Create workload"
      success="Workload created"
      onRun={async (d, key) => {
        await submit(
          "/workloads",
          {
            name: d.get("name"),
            prompt: d.get("prompt"),
            held_out_prompt: d.get("held_out_prompt"),
            max_tokens: Number(d.get("max_tokens")),
            seed: Number(d.get("seed")),
            ...(base
              ? { preset: base.name, suite_version: base.suite_version }
              : {}),
          },
          key,
        );
        await refresh();
      }}
    >
      <div className="fields">
        <label>
          Model for preset sizing
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">Default context size</option>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {title(m)}
              </option>
            ))}
          </select>
        </label>
        <label>
          Starting preset
          <select
            value={base?.name ?? ""}
            onChange={(e) => choose(e.target.value)}
          >
            <option value="">Manual workload</option>
            {base && !presets.some((p) => p.name === base.name) && (
              <option value={base.name}>
                {readable(base.name)} · v{base.suite_version}
              </option>
            )}
            {presets.map((p) => (
              <option key={p.name} value={p.name}>
                {readable(p.name)} · v{p.suite_version}
              </option>
            ))}
          </select>
        </label>
      </div>
      {base &&
        baseModel !== model &&
        presets.some((p) => p.name === base.name) && (
          <div className="form-footer">
            <button
              className="secondary"
              type="button"
              onClick={() => choose(base.name)}
            >
              Replace fields with resized preset
            </button>
          </div>
        )}
      {error && <Failure message={error} />}
      <label>
        Name
        <input
          {...field("name")}
          required
          maxLength={100}
          placeholder="Short greedy decode"
        />
      </label>
      <label>
        Prompt
        <textarea {...field("prompt")} required rows={4} maxLength={131072} />
      </label>
      <label>
        Held-out prompt
        <textarea
          {...field("held_out_prompt")}
          required
          rows={2}
          maxLength={131072}
        />
      </label>
      <div className="fields">
        <label>
          Maximum output tokens
          <input
            {...field("max_tokens")}
            type="number"
            min="1"
            max="4096"
            required
          />
        </label>
        <label>
          Seed
          <input
            {...field("seed")}
            type="number"
            min="0"
            max="2147483647"
            required
          />
        </label>
      </div>
    </ActionForm>
  );
}
type NativeDemo = {
  model: string;
  engine: string;
  chip: string;
  conditions: { power: string; protocol: string };
  decision: {
    verdict: string;
    plan: { minimum_effect_pct: number };
    cases: {
      case: string;
      held_out: boolean;
      objective: {
        baseline: number;
        candidate: number;
        effect_pct: number;
        interval_pct: [number, number];
        n: number;
      };
    }[];
  };
};
const demoRoute = "/demo/comparison";
const demoEffect = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 2,
  signDisplay: "exceptZero",
  style: "percent",
});

function DemoPreview() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [demo, setDemo] = useState<NativeDemo>();
  const [error, setError] = useState("");

  function load() {
    setError("");
    request<NativeDemo>(demoRoute)
      .then(setDemo)
      .catch((cause) => setError(errorText(cause)));
  }

  return (
    <>
      <button
        className="secondary"
        type="button"
        onClick={() => {
          dialog.current?.showModal();
          if (!demo) load();
        }}
      >
        Try the demo
      </button>
      <dialog
        ref={dialog}
        className="demo-preview"
        aria-labelledby="demo-preview-title"
      >
        <header>
          <h2 id="demo-preview-title">Demo comparison</h2>
          <button
            type="button"
            className="icon-button"
            aria-label="Close demo"
            onClick={() => dialog.current?.close()}
          >
            <X size={18} aria-hidden />
          </button>
        </header>
        {error ? (
          <>
            <p role="alert">{error}</p>
            <button type="button" className="secondary" onClick={load}>
              Retry demo
            </button>
          </>
        ) : demo ? (
          <>
            <p>
              Recorded on {demo.chip} with {demo.model} and two {demo.engine}{" "}
              builds.
            </p>
            <div className="demo-decision">
              <strong>{readable(demo.decision.verdict)}</strong>
              <p>
                Output matched across all{" "}
                {demo.decision.cases.reduce(
                  (count, item) => count + item.objective.n,
                  0,
                )}{" "}
                pairs. The 95% interval includes zero on both prompts.
              </p>
            </div>
            <div className="table-scroll">
              <table aria-label="Native paired measurements">
                <thead>
                  <tr>
                    <th scope="col">Prompt</th>
                    <th scope="col">Reference</th>
                    <th scope="col">Candidate</th>
                    <th scope="col">Paired effect</th>
                  </tr>
                </thead>
                <tbody>
                  {[...demo.decision.cases]
                    .sort((a, b) => Number(a.held_out) - Number(b.held_out))
                    .map(({ case: name, held_out, objective }) => (
                      <tr key={name}>
                        <th scope="row">{held_out ? "Held-out" : "Primary"}</th>
                        <td>{objective.baseline.toFixed(2)} tok/s</td>
                        <td>{objective.candidate.toFixed(2)} tok/s</td>
                        <td>
                          <strong>
                            {demoEffect.format(objective.effect_pct / 100)}
                          </strong>
                          <br />
                          <small>
                            95% interval{" "}
                            {objective.interval_pct
                              .map((value) => demoEffect.format(value / 100))
                              .join(" to ")}
                          </small>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
            <details className="disclosure">
              <summary>Conditions and guardrails</summary>
              <p>
                {demo.conditions.power}. A fresh model load for each arm. Eight
                measured pairs per prompt and a{" "}
                {demo.decision.plan.minimum_effect_pct}% minimum improvement.{" "}
                {demo.conditions.protocol}
              </p>
            </details>
            <a
              className="secondary"
              href={apiRoot + demoRoute + "?download=true"}
              download
            >
              Download anonymized measurements
            </a>
          </>
        ) : (
          <p role="status">Loading the native comparison…</p>
        )}
      </dialog>
    </>
  );
}

export function Setup({ workspace: w, refresh, selected }: ViewProps) {
  const [tab, setTab] = useState("Engine");
  const totals = [w.engines.length, w.models.length, w.workloads.length];
  const fields = async (route: string, data: FormData, key: string) => {
    const body: ObjectData = Object.fromEntries(data);
    if (!body.executable) delete body.executable;
    if (!body.revision) delete body.revision;
    await submit(route, body, key);
    await refresh();
  };
  return (
    <>
      {!selected && (
        <Heading
          title="Workspace setup"
          description={
            w.fixture
              ? "Manage the synthetic fixture workspace."
              : "Measure local inference or investigate a bottleneck in the engine source."
          }
          action={!w.fixture && <DemoPreview />}
        />
      )}
      <EngineConnections
        key={string(w.settings.workspace)}
        workspace={w}
        refresh={refresh}
      >
        <LocalModels workspace={w} refresh={refresh} selected={selected} />
      </EngineConnections>
      {!selected && (
        <details className="advanced-setup panel">
          <summary className="panel-header">
            <strong>Advanced setup</strong>
          </summary>
          <div className="padded">
            <div className="setup-steps">
              {["Engine", "Model", "Workload"].map((name, i) => (
                <button
                  key={name}
                  className={name === tab ? "selected" : ""}
                  onClick={() => setTab(name)}
                  aria-pressed={tab === name}
                >
                  <span className="step-number">
                    {totals[i] > 0 ? <Check size={16} /> : i + 1}
                  </span>
                  <div>
                    <strong>{name}</strong>
                    <small>{totals[i]} registered</small>
                  </div>
                </button>
              ))}
            </div>
            {tab === "Engine" && (
              <Section
                title="Engine checkout"
                detail="Register the committed revision you trust to execute locally."
              >
                <ActionForm
                  button="Register engine"
                  success="Engine registered"
                  onRun={(d, k) => fields("/engines", d, k)}
                >
                  <div className="fields">
                    <label>
                      Adapter
                      <select name="adapter">
                        <option value="mlxl3">MLXL3</option>
                        <option value="mlx-lm">MLX-LM</option>
                      </select>
                    </label>
                  </div>
                  <label>
                    Local checkout path
                    <input name="path" placeholder="/path/to/engine" required />
                  </label>
                  <details className="plan-options">
                    <summary>Revision and executable options</summary>
                    <label>
                      Git revision
                      <input
                        name="revision"
                        defaultValue="HEAD"
                        placeholder="HEAD"
                      />
                    </label>
                    <label>
                      Executable path <small>optional</small>
                      <input
                        name="executable"
                        placeholder="/path/to/trusted/executable"
                      />
                    </label>
                  </details>
                  <p className="note">
                    <FolderGit2 size={15} aria-hidden />
                    MetalLab snapshots the selected commit. Uncommitted changes
                    stay in your checkout.
                  </p>
                </ActionForm>
                <Registry rows={w.engines} label="Registered engines" />
              </Section>
            )}
            {tab === "Model" && (
              <Section
                title="Local model"
                detail="Choose a directory containing the model configuration, tokenizer, and weights."
              >
                <ActionForm
                  button="Register model"
                  success="Model registered"
                  onRun={(d, k) => fields("/models", d, k)}
                >
                  <label>
                    Model directory
                    <input name="path" placeholder="/path/to/model" required />
                  </label>
                </ActionForm>
                <Registry rows={w.models} label="Registered models" />
              </Section>
            )}
            {tab === "Workload" && (
              <Section
                title="Generation workload"
                detail="Use a fixed prompt, output limit, and seed for reproducible comparisons."
              >
                <WorkloadForm models={w.models} refresh={refresh} />
                <Registry rows={w.workloads} label="Registered workloads" />
              </Section>
            )}
            {!w.fixture && totals.every((n) => n === 0) && (
              <Section
                title="Developer fixture"
                detail="Switch this empty workspace to deterministic synthetic test data."
              >
                <ActionForm
                  secondary
                  button="Load fixture workspace"
                  onRun={async (_, key) => {
                    await submit("/fixture", {}, key);
                    await refresh();
                    location.hash = link("Runs");
                  }}
                >
                  <span className="note">
                    <FlaskConical size={16} />
                    Fixture data is labeled throughout the workspace.
                  </span>
                </ActionForm>
              </Section>
            )}
            {totals.every((n) => n > 0) && (
              <a href={link("Runs")} className="secondary">
                Open runs
              </a>
            )}
          </div>
        </details>
      )}
    </>
  );
}
export function Settings({ workspace: w, selected }: ViewProps) {
  const showTheme = selected === "theme";
  return (
    <>
      <Heading
        title="Settings"
        description="Choose your appearance and inspect the local agent’s configuration."
      />
      <nav className="tabbar settings-tabs" aria-label="Settings sections">
        <a
          href={link("Settings")}
          aria-current={!showTheme ? "page" : undefined}
        >
          General
        </a>
        <a
          href={link("Settings", "theme")}
          aria-current={showTheme ? "page" : undefined}
        >
          Theme
        </a>
      </nav>
      {showTheme ? <ThemeSettings /> : <GeneralSettings workspace={w} />}
    </>
  );
}

function GeneralSettings({
  workspace: w,
}: {
  workspace: ViewProps["workspace"];
}) {
  return (
    <>
      <Section title="Workspace">
        <Properties
          value={{
            mode: w.fixture ? "Fixture workspace" : "Local workspace",
            ...w.settings,
          }}
        />
      </Section>
      <Section title="Capabilities">
        {Object.keys(w.capabilities).length ? (
          <Properties value={w.capabilities} />
        ) : (
          <Empty title="No capabilities reported" />
        )}
      </Section>
      <Section title="Registered adapters">
        {w.engines.length ? (
          w.engines.map((e) => (
            <Details
              key={e.id}
              label={readable(string(e.name, e.id))}
              value={e}
            />
          ))
        ) : (
          <Empty title="No adapters registered">
            <a href={link("Setup")}>Register an engine</a> to inspect its
            compatibility.
          </Empty>
        )}
      </Section>
      <RecoveryInventory experiments={w.experiments} />
      <Section title="Diagnostics">
        <p className="padded">
          Inspect local requirements from the terminal with{" "}
          <code>metallab doctor</code>.
        </p>
      </Section>
    </>
  );
}
