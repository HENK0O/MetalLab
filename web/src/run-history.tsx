import { useState } from "react";
import { DataTable, Empty, Section, Tag, displayDate } from "./components";
import { link, list, number, object, readable, string } from "./api";
import type { Entry, Workspace } from "./api";
import { displayedMetric, metricsList, runCondition } from "./run-measurements";
import "./run-history.css";

const objectives: Record<string, string> = {
  decode_tps: "Decode throughput",
  prefill_tps: "Prefill throughput",
  ttft_ms: "First-token latency",
  peak_memory_bytes: "Peak allocator memory",
};

const noFilters = { model: "", revision: "", objective: "", verdict: "" };

function runRows(runs: Entry[], workspace: Workspace) {
  const models = new Map(workspace.models.map((model) => [model.id, model]));
  const engines = new Map(
    workspace.engines.map((engine) => [engine.id, engine]),
  );
  const workloads = new Map(workspace.workloads.map((work) => [work.id, work]));
  const investigations = new Map(
    workspace.investigations.map((item) => [item.id, item]),
  );
  const results = new Map<string, { objective: string; verdict: string }[]>();
  for (const experiment of workspace.experiments) {
    const runId = string(experiment.run_id);
    const plan = object(experiment.plan);
    const decision = object(experiment.decision);
    const values = results.get(runId) ?? [];
    values.push({
      objective: string(
        plan.objective,
        string(plan.metric, string(decision.metric)),
      ),
      verdict: string(decision.verdict),
    });
    results.set(runId, values);
  }
  return runs.map((run) => {
    const manifest = object(run.manifest);
    const model = {
      ...models.get(string(run.model_id)),
      ...object(manifest.model),
    };
    const engine = {
      ...engines.get(string(run.engine_id)),
      ...object(manifest.engine),
    };
    const workload = {
      ...workloads.get(string(run.workload_id)),
      ...object(manifest.workload),
    };
    const comparisonResults = results.get(run.id) ?? [];
    const investigation = investigations.get(string(run.investigation_id));
    const objective = string(object(investigation?.research).objective);
    const scope = object(run.runtime_profile ?? manifest.runtime_profile);
    const hardware = object(manifest.hardware);
    const powerReport = string(list(hardware.power_source)[0]);
    return {
      run,
      workload,
      name: string(workload.name, string(run.name, run.id)),
      model: string(model.name, "Model unavailable"),
      modelKey: string(model.fingerprint, string(run.model_id)),
      revision: string(engine.commit),
      adapter: string(manifest.adapter, string(engine.kind)),
      profile: string(scope.label, string(scope.source)),
      runtimeSettings: JSON.stringify(run.effective_config ?? scope.settings),
      machine: [string(hardware.chip), string(hardware.os_build)]
        .filter(Boolean)
        .join(" · "),
      power: powerReport.replace(/^Now drawing from '([^']+)'$/, "$1"),
      condition: runCondition(run),
      measurements: object(run.metrics),
      promptTokens: number(object(list(run.samples)[0]).prompt_tokens),
      results: objective
        ? [{ objective, verdict: "" }, ...comparisonResults]
        : comparisonResults,
    };
  });
}

type RunRow = ReturnType<typeof runRows>[number];

function formatValue(value: number | undefined, unit = "") {
  return value === undefined
    ? "—"
    : value.toLocaleString("en-US", { maximumFractionDigits: 2 }) + unit;
}

function sameWorkload(first: RunRow, second: RunRow) {
  const prompt = string(first.workload.prompt);
  return (
    first.run.workload_id === second.run.workload_id ||
    (!!prompt &&
      prompt === second.workload.prompt &&
      first.workload.seed === second.workload.seed &&
      first.workload.max_tokens === second.workload.max_tokens)
  );
}

function RunComparison({
  first,
  second,
  onClear,
}: {
  first: RunRow;
  second: RunRow;
  onClear: () => void;
}) {
  const conditions = [
    ...(first.modelKey !== second.modelKey ? ["checkpoints"] : []),
    ...(sameWorkload(first, second) ? [] : ["workloads"]),
    ...(first.adapter !== second.adapter ||
    first.profile !== second.profile ||
    first.runtimeSettings !== second.runtimeSettings
      ? ["runtime settings"]
      : []),
    ...(first.condition !== second.condition ? ["startup conditions"] : []),
    ...(first.machine && second.machine && first.machine !== second.machine
      ? ["hosts"]
      : []),
    ...(first.power && second.power && first.power !== second.power
      ? ["power sources"]
      : []),
  ];
  const scope = (row: RunRow) => (
    <>
      <a href={link("Runs", row.run.id)}>{row.name}</a>
      <small>
        {row.model}
        {row.revision ? ` · ${row.revision.slice(0, 10)}` : ""}
      </small>
      <small>{displayDate(row.run.created_at)}</small>
    </>
  );
  return (
    <section className="run-comparison" aria-label="Selected measurements">
      <div className="run-comparison-heading">
        <h3>Compare measurements</h3>
        <button type="button" className="secondary" onClick={onClear}>
          Clear selection
        </button>
      </div>
      <p className="note">
        {conditions.length > 0
          ? `These measurements use different ${conditions.join(", ")}. `
          : ""}
        Relative change is the second value compared with the first. Each
        baseline is an independent measurement.
      </p>
      <div className="table-scroll">
        <table aria-label="Baseline comparison">
          <thead>
            <tr>
              <th scope="col">Measurement</th>
              <th scope="col">{scope(first)}</th>
              <th scope="col">{scope(second)}</th>
              <th scope="col">Change</th>
            </tr>
          </thead>
          <tbody>
            {metricsList.map(({ label, keys, unit }) => {
              const a = displayedMetric(first.measurements, keys);
              const b = displayedMetric(second.measurements, keys);
              const delta =
                a !== undefined && a > 0 && b !== undefined
                  ? (100 * (b - a)) / a
                  : undefined;
              return (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td>{formatValue(a, ` ${unit}`)}</td>
                  <td>{formatValue(b, ` ${unit}`)}</td>
                  <td>
                    {delta !== undefined && delta > 0 ? "+" : ""}
                    {formatValue(delta, "%")}
                  </td>
                </tr>
              );
            })}
            <tr>
              <th scope="row">Prompt tokens</th>
              <td>{formatValue(first.promptTokens)}</td>
              <td>{formatValue(second.promptTokens)}</td>
              <td>—</td>
            </tr>
            <tr>
              <th scope="row">Startup</th>
              <td>{first.condition}</td>
              <td>{second.condition}</td>
              <td>—</td>
            </tr>
            {(first.profile || second.profile) && (
              <tr>
                <th scope="row">Runtime profile</th>
                <td>{first.profile || "Unavailable"}</td>
                <td>{second.profile || "Unavailable"}</td>
                <td>—</td>
              </tr>
            )}
            {(first.machine || second.machine) && (
              <tr>
                <th scope="row">Host and OS build</th>
                <td>{first.machine || "Unavailable"}</td>
                <td>{second.machine || "Unavailable"}</td>
                <td>—</td>
              </tr>
            )}
            {(first.power || second.power) && (
              <tr>
                <th scope="row">Power at capture</th>
                <td>{first.power || "Unavailable"}</td>
                <td>{second.power || "Unavailable"}</td>
                <td>—</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function RunHistory({
  runs,
  workspace,
}: {
  runs: Entry[];
  workspace: Workspace;
}) {
  const [filters, setFilters] = useState(noFilters);
  const [comparison, setComparison] = useState<string[]>([]);
  const rows = runRows(runs, workspace);
  const modelOptions = new Map(
    rows.filter((row) => row.modelKey).map((row) => [row.modelKey, row.model]),
  );
  const revisionOptions = new Map(
    rows
      .filter((row) => row.revision)
      .map((row) => [row.revision, row.revision.slice(0, 12)]),
  );
  const resultRecords = rows.flatMap((row) => row.results);
  const objectiveOptions = new Map(
    resultRecords
      .filter((row) => row.objective)
      .map((row) => [
        row.objective,
        objectives[row.objective] ?? readable(row.objective),
      ]),
  );
  const verdictOptions = new Map(
    resultRecords
      .filter((row) => row.verdict)
      .map((row) => [row.verdict, readable(row.verdict)]),
  );
  const filtered = rows.filter(
    (row) =>
      (!filters.model || filters.model === row.modelKey) &&
      (!filters.revision || filters.revision === row.revision) &&
      ((!filters.objective && !filters.verdict) ||
        row.results.some(
          (item) =>
            (!filters.objective || filters.objective === item.objective) &&
            (!filters.verdict || filters.verdict === item.verdict),
        )),
  );
  const selected = comparison.flatMap(
    (id) => rows.find((row) => row.run.id === id) ?? [],
  );
  const canCompare =
    rows.filter((row) => row.run.status === "completed").length > 1;
  const count = `${runs.length} recorded ${runs.length === 1 ? "baseline" : "baselines"}`;

  return (
    <Section title="Run history" detail={count}>
      {rows.length ? (
        <>
          <div
            className="run-history-filters"
            role="group"
            aria-label="Filter run history"
          >
            {(
              [
                ["model", "Model", modelOptions],
                ["revision", "Revision", revisionOptions],
                ["objective", "Objective", objectiveOptions],
                ["verdict", "Verdict", verdictOptions],
              ] as const
            ).map(
              ([field, label, options]) =>
                options.size > 0 && (
                  <label key={field}>
                    {label}
                    <select
                      value={filters[field]}
                      onChange={(event) => {
                        const value = event.target.value;
                        setFilters((current) => ({
                          ...current,
                          [field]: value,
                        }));
                      }}
                    >
                      <option value="">All</option>
                      {[...options]
                        .sort((a, b) => a[1].localeCompare(b[1]))
                        .map(([key, text]) => (
                          <option key={key} value={key}>
                            {text}
                          </option>
                        ))}
                    </select>
                  </label>
                ),
            )}
          </div>
          {selected.length === 2 ? (
            <RunComparison
              first={selected[0]}
              second={selected[1]}
              onClear={() => setComparison([])}
            />
          ) : (
            canCompare && (
              <div className="run-history-selection">
                <p className="note" role="status">
                  {selected.length
                    ? "Select one more baseline to compare."
                    : "Select two baselines to compare."}
                </p>
                {selected.length > 0 && (
                  <button
                    type="button"
                    className="text-action"
                    onClick={() => setComparison([])}
                  >
                    Clear selection
                  </button>
                )}
              </div>
            )
          )}
          {filtered.length ? (
            <DataTable
              label="Run history"
              rows={filtered}
              rowKey={(row) => row.run.id}
              columns={[
                {
                  label: "Workload",
                  sort: (row) => row.name,
                  cell: (row) => (
                    <div className="run-history-name">
                      <a href={link("Runs", row.run.id)}>{row.name}</a>
                      <small>
                        {row.model}
                        {row.revision ? ` · ${row.revision.slice(0, 10)}` : ""}
                      </small>
                    </div>
                  ),
                },
                {
                  label: "Created",
                  sort: (row) => string(row.run.created_at),
                  cell: (row) => displayDate(row.run.created_at),
                },
                {
                  label: "State",
                  sort: (row) => string(row.run.status),
                  cell: (row) => <Tag value={row.run.status} />,
                },
                ...(canCompare
                  ? [
                      {
                        label: "Compare",
                        cell: (row: RunRow) =>
                          row.run.status === "completed" && (
                            <input
                              className="run-compare-checkbox"
                              type="checkbox"
                              aria-label={`Compare ${row.name} from ${displayDate(row.run.created_at)}`}
                              checked={comparison.includes(row.run.id)}
                              disabled={
                                comparison.length >= 2 &&
                                !comparison.includes(row.run.id)
                              }
                              onChange={(event) => {
                                const checked = event.target.checked;
                                setComparison((ids) =>
                                  checked
                                    ? [...ids, row.run.id]
                                    : ids.filter((id) => id !== row.run.id),
                                );
                              }}
                            />
                          ),
                      },
                    ]
                  : []),
              ]}
            />
          ) : (
            <Empty title="No baselines match these filters">
              <button
                type="button"
                className="text-action"
                onClick={() => setFilters(noFilters)}
              >
                Clear filters
              </button>
            </Empty>
          )}
        </>
      ) : (
        <Empty title="No measurements recorded" />
      )}
    </Section>
  );
}
