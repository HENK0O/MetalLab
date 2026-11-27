import { useState } from "react";
import { Check, FlaskConical, FolderGit2 } from "lucide-react";
import {
  ActionForm,
  DataTable,
  Details,
  Empty,
  Heading,
  Properties,
  Section,
} from "./components";
import { link, readable, string, submit, title } from "./api";
import type { Entry, ObjectData, ViewProps } from "./api";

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
export function Setup({ workspace: w, refresh }: ViewProps) {
  const [tab, setTab] = useState("Engine");
  const totals = [w.engines.length, w.models.length, w.workloads.length];
  const fields = async (route: string, data: FormData, key: string) => {
    const body: ObjectData = Object.fromEntries(data);
    for (const k of ["max_tokens", "seed"])
      if (k in body) body[k] = Number(body[k]);
    if (!body.executable) delete body.executable;
    await submit(route, body, key);
    await refresh();
  };
  return (
    <>
      <Heading
        title="Workspace setup"
        description="Register a trusted engine, local model weights, and a repeatable workload."
      />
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
              <label>
                Git revision
                <input name="revision" defaultValue="HEAD" required />
              </label>
            </div>
            <label>
              Local checkout path
              <input name="path" placeholder="/path/to/engine" required />
            </label>
            <label>
              Executable path <small>optional</small>
              <input
                name="executable"
                placeholder="/path/to/trusted/executable"
              />
            </label>
            <p className="note">
              <FolderGit2 size={15} aria-hidden />
              MetalLab snapshots the selected commit. Uncommitted changes stay
              in your checkout.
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
          <ActionForm
            button="Create workload"
            success="Workload created"
            onRun={(d, k) => fields("/workloads", d, k)}
          >
            <label>
              Name
              <input
                name="name"
                required
                maxLength={100}
                placeholder="Short greedy decode"
              />
            </label>
            <label>
              Prompt
              <textarea name="prompt" required rows={4} maxLength={131072} />
            </label>
            <label>
              Held-out prompt
              <textarea
                name="held_out_prompt"
                required
                rows={2}
                maxLength={131072}
                defaultValue="List the first three prime numbers."
              />
            </label>
            <div className="fields">
              <label>
                Maximum output tokens
                <input
                  name="max_tokens"
                  type="number"
                  min="1"
                  max="4096"
                  defaultValue={32}
                  required
                />
              </label>
              <label>
                Seed
                <input
                  name="seed"
                  max="2147483647"
                  type="number"
                  min="0"
                  defaultValue="0"
                  required
                />
              </label>
            </div>
          </ActionForm>
          <Registry rows={w.workloads} label="Registered workloads" />
        </Section>
      )}
      {!w.fixture && totals.every((n) => n === 0) && (
        <Section
          title="Fixture workspace"
          detail="Explore the workflow with deterministic synthetic measurements. No model weights are required."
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
        <a href={link("Runs")} className="primary">
          Open runs
        </a>
      )}
    </>
  );
}
export function Settings({ workspace: w }: ViewProps) {
  return (
    <>
      <Heading
        title="Settings"
        description="Inspect this agent’s configuration, execution permissions, and hardware capabilities."
      />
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
      <Section title="Diagnostics">
        <p className="padded">
          Inspect local requirements from the terminal with{" "}
          <code>metallab doctor</code>.
        </p>
      </Section>
    </>
  );
}
