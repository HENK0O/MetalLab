import { useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  Clock3,
  Cpu,
  Database,
  Gauge,
  Play,
  Timer,
  Waves,
  X,
} from "lucide-react";
import {
  ActionForm,
  Choice,
  DataTable,
  Details,
  Empty,
  ExportPanel,
  Failure,
  Heading,
  Properties,
  Section,
  Tag,
  displayDate,
} from "./components";
import {
  apiRoot,
  errorText,
  link,
  list,
  number,
  object,
  readable,
  request,
  string,
  submit,
  title,
} from "./api";
import { Profiles } from "./profiles";
import type { Entry, ObjectData, ViewProps } from "./api";

export function useDetail(collection: string, entry: Entry | undefined) {
  const [detail, setDetail] = useState<Entry>(),
    [error, setError] = useState("");
  const id = entry?.id;
  const activeRevision = [
    "queued",
    "preparing",
    "running",
    "validating",
    "pausing",
  ].includes(string(entry?.status))
    ? entry
    : undefined;
  useEffect(() => {
    setError("");
    if (!id) return;
    const controller = new AbortController();
    request<Entry>("/" + collection + "/" + encodeURIComponent(id), {
      signal: controller.signal,
    })
      .then((result) => {
        if (!controller.signal.aborted) setDetail(result);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(errorText(e));
      });
    return () => controller.abort();
  }, [
    collection,
    id,
    activeRevision,
    entry?.status,
    entry?.updated_at,
    entry?.attempts,
  ]);
  return {
    data: entry
      ? { ...(detail?.id === entry.id ? detail : {}), ...entry }
      : undefined,
    error,
  };
}
function metricValue(metrics: ObjectData, key: string): number | undefined {
  const raw = metrics[key];
  return number(raw) ?? number(object(raw).value);
}
const metricsList = [
  {
    label: "Prefill throughput",
    keys: ["prefill_tps", "prompt_tps", "prefill_tokens_per_second"],
    unit: "tok/s",
    icon: Activity,
  },
  {
    label: "Decode throughput",
    keys: ["decode_tps", "generation_tps", "decode_tokens_per_second"],
    unit: "tok/s",
    icon: Gauge,
  },
  {
    label: "First token",
    keys: ["ttft_ms", "time_to_first_token_ms", "ttft_s"],
    unit: "ms",
    icon: Timer,
  },
  {
    label: "Peak allocator",
    keys: [
      "peak_memory_bytes",
      "peak_alloc_bytes",
      "peak_memory_gb",
      "peak_memory_mb",
      "peak_bytes",
    ],
    unit: "MiB",
    icon: Database,
  },
];
function Metrics({ metrics }: { metrics: ObjectData }) {
  return (
    <div className="metric-strip">
      {metricsList.map((def) => {
        const key = def.keys.find((k) => metricValue(metrics, k) !== undefined),
          raw = key ? metricValue(metrics, key) : undefined;
        let value = raw;
        if (value !== undefined && key?.endsWith("bytes")) value /= 1048576;
        if (value !== undefined && key?.endsWith("_gb")) value *= 1e9 / 1048576;
        if (value !== undefined && key?.endsWith("_mb")) value *= 1e6 / 1048576;
        if (value !== undefined && key === "ttft_s") value *= 1000;
        const Icon = def.icon;
        return (
          <article className="metric" key={def.label}>
            <span>
              <Icon size={16} aria-hidden />
              {def.label}
            </span>
            <div>
              <strong>
                {value === undefined
                  ? "—"
                  : value.toLocaleString("en-US", { maximumFractionDigits: 2 })}
              </strong>
              {value !== undefined && <small>{def.unit}</small>}
            </div>
            {value === undefined && <small>Unavailable</small>}
          </article>
        );
      })}
    </div>
  );
}
function Phases({ metrics }: { metrics: ObjectData }) {
  const first = metricValue(metrics, "ttft_ms");
  const total = metricValue(metrics, "total_ms");
  const load = metricValue(metrics, "load_ms");
  const phases =
    first !== undefined && total !== undefined && first >= 0 && total >= first
      ? [
          ...(load !== undefined && load >= 0
            ? [{ label: "Model load", ms: load }]
            : []),
          { label: "Request to first token", ms: first },
          { label: "Remainder of request", ms: total - first },
        ]
      : [];
  const sum = phases.reduce((s, p) => s + p.ms, 0);
  return (
    <Section
      title="Phase timing"
      detail="Model load is timed separately from the generation request."
      action={<Waves aria-hidden size={18} />}
    >
      {sum > 0 ? (
        <div className="phase-chart">
          <div className="phase-track" aria-hidden>
            {phases.map((p, i) => (
              <span
                key={p.label}
                className={"phase p" + i}
                style={{ flex: p.ms / sum }}
              />
            ))}
          </div>
          <dl className="phase-legend">
            {phases.map((p, i) => (
              <div key={p.label}>
                <dt>
                  <i className={"phase p" + i} />
                  {p.label}
                </dt>
                <dd>
                  {p.ms.toLocaleString("en-US", { maximumFractionDigits: 2 })}{" "}
                  ms
                </dd>
              </div>
            ))}
          </dl>
        </div>
      ) : (
        <Empty title="Phase durations unavailable">
          The adapter did not return comparable phase timers for this run.
        </Empty>
      )}
    </Section>
  );
}
const tabs = ["Overview", "Manifest", "Raw samples", "Profiles", "Artifacts"];
const tabSlug = (tab: string) => tab.toLowerCase().replaceAll(" ", "-");
export function Runs({ workspace: w, refresh, selected, detail }: ViewProps) {
  const [launch, setLaunch] = useState(false);
  const tab = tabs.find((t) => tabSlug(t) === detail) ?? "Overview";
  const ordered = [...w.runs].sort((a, b) =>
    string(b.created_at).localeCompare(string(a.created_at)),
  );
  const selectedRow = selected
    ? ordered.find((r) => r.id === selected)
    : ordered[0];
  const { data: run, error } = useDetail("runs", selectedRow);
  const ready = !!(w.engines.length && w.models.length && w.workloads.length);
  const metrics = object(run?.metrics);
  const workload = w.workloads.find((e) => e.id === run?.workload_id),
    engine = w.engines.find((e) => e.id === run?.engine_id);
  const model = w.models.find((e) => e.id === run?.model_id);
  const files = run
    ? w.artifacts.filter(
        (a) =>
          a.run_id === run?.id ||
          (run?.job_id && a.job_id === run.job_id) ||
          a.owner_id === run?.id,
      )
    : [];
  return (
    <>
      <Heading
        title="Baseline runs"
        description="Inspect inference measurements and the evidence behind each run."
        action={
          <button
            className="primary"
            onClick={() => setLaunch(!launch)}
            aria-expanded={launch}
          >
            {launch ? <X size={15} /> : <Play size={14} />}{" "}
            {launch ? "Close setup" : "Run baseline"}
          </button>
        }
      />
      {launch && (
        <Section
          title="New baseline"
          detail="The agent will measure one immutable engine, model, and workload."
        >
          <ActionForm
            button="Queue baseline"
            disabled={!ready}
            success="Baseline queued"
            onRun={async (d, k) => {
              const result = await submit<Entry>(
                "/baselines",
                Object.fromEntries(d),
                k,
              );
              await refresh();
              setLaunch(false);
              location.hash = link(
                "Runs",
                string(result.run_id, string(result.target_id)),
              );
            }}
          >
            <div className="fields three">
              <Choice label="Engine" name="engine_id" rows={w.engines} />
              <Choice label="Model" name="model_id" rows={w.models} />
              <Choice label="Workload" name="workload_id" rows={w.workloads} />
            </div>
            {!ready && (
              <p className="note">
                <a href={link("Setup")}>Complete workspace setup</a> to enable a
                baseline.
              </p>
            )}
          </ActionForm>
        </Section>
      )}
      {error && <Failure message={error} />}
      {run && (
        <>
          <div className="run-title">
            <div className="run-symbol">
              <Cpu size={22} />
            </div>
            <div>
              <div className="kicker">Selected baseline</div>
              <h2>
                {title(workload, string(run.name, "Baseline measurement"))}
              </h2>
            </div>
            <Tag value={run.status ?? "completed"} />
          </div>
          <div className="run-meta">
            <span>
              <Clock3 size={14} />
              {displayDate(run.created_at)}
            </span>
            <span>
              {title(engine, string(run.adapter, "Engine unavailable"))}
            </span>
            <span>{title(model, "Model unavailable")}</span>
          </div>
          <Metrics metrics={metrics} />
          <div className="tabbar" aria-label="Run detail views">
            {tabs.map((t) => (
              <button
                key={t}
                aria-pressed={tab === t}
                onClick={() => {
                  location.hash = link("Runs", run.id) + "/" + tabSlug(t);
                }}
              >
                {t}
              </button>
            ))}
          </div>
          {tab === "Overview" && (
            <>
              <Phases metrics={metrics} />
              <Section
                title="Run evidence"
                action={<ExportPanel id={run.id} />}
              >
                <div className="padded">
                  {typeof run.diagnosis === "string" && <p>{run.diagnosis}</p>}
                  <Properties
                    value={{
                      run_id: run.id,
                      workload: title(workload),
                      engine: title(engine),
                      model: title(model),
                      condition:
                        run.condition ??
                        object(run.manifest).condition ??
                        object(run.manifest).cache_condition,
                    }}
                  />
                  <a
                    className="text-action"
                    href={link("Evidence", string(run.engine_id))}
                  >
                    Inspect revision evidence <ArrowRight size={14} />
                  </a>
                </div>
              </Section>
            </>
          )}
          {tab === "Manifest" && (
            <Section title="Frozen run manifest">
              <pre>{JSON.stringify(run.manifest ?? {}, null, 2)}</pre>
              {Boolean(object(run.manifest).hardware) && (
                <Details
                  value={object(run.manifest).hardware}
                  label="Hardware and environment"
                />
              )}
            </Section>
          )}
          {tab === "Raw samples" && (
            <Section title="Measurements">
              <Properties value={metrics} />
              <Details label="Run event log" value={run.events ?? []} />
              <Details
                label={"Raw samples (" + list(run.samples).length + ")"}
                value={run.samples ?? []}
              />
            </Section>
          )}
          {tab === "Profiles" && (
            <Profiles
              key={run.id}
              run={run}
              profiles={w.profiles.filter((p) => p.run_id === run.id)}
              refresh={refresh}
            />
          )}
          {tab === "Artifacts" && (
            <Section
              title="Managed artifacts"
              action={<ExportPanel id={run.id} />}
            >
              {files.length ? (
                files.map((f) => (
                  <div className="list-row" key={f.id}>
                    <strong>{title(f, string(f.kind, f.id))}</strong>
                    <a
                      href={apiRoot + "/artifacts/" + encodeURIComponent(f.id)}
                      download
                    >
                      Download
                    </a>
                  </div>
                ))
              ) : (
                <Empty title="No separate artifacts" />
              )}
            </Section>
          )}
        </>
      )}
      {!run && (
        <Section title="Run inspection">
          <Empty
            title={
              selected ? "This run is unavailable" : "No baseline runs yet"
            }
          >
            {selected ? (
              <a href={link("Runs")}>Return to the latest run</a>
            ) : ready ? (
              "Queue a baseline to measure this workspace."
            ) : (
              <a href={link("Setup")}>
                Register an engine, model, and workload
              </a>
            )}
          </Empty>
        </Section>
      )}
      {run && w.experiments.some((e) => e.run_id === run.id) && (
        <Section title="Related comparisons">
          {w.experiments
            .filter((e) => e.run_id === run.id)
            .map((e) => (
              <div className="list-row" key={e.id}>
                <a href={link("Experiments", e.id)}>{title(e)}</a>
                <Tag value={object(e.decision).verdict ?? e.status} />
              </div>
            ))}
        </Section>
      )}
      <Section
        title="Run history"
        detail={
          ordered.length +
          " recorded " +
          (ordered.length === 1 ? "baseline" : "baselines")
        }
      >
        {ordered.length ? (
          <DataTable
            label="Run history"
            rows={ordered}
            rowKey={(r) => r.id}
            columns={[
              {
                label: "Workload",
                sort: (r) =>
                  title(
                    w.workloads.find((x) => x.id === r.workload_id),
                    r.id,
                  ),
                cell: (r) => (
                  <a href={link("Runs", r.id)}>
                    {title(
                      w.workloads.find((x) => x.id === r.workload_id),
                      r.id,
                    )}
                  </a>
                ),
              },
              {
                label: "Created",
                sort: (r) => string(r.created_at),
                cell: (r) => displayDate(r.created_at),
              },
              {
                label: "State",
                sort: (r) => string(r.status),
                cell: (r) => <Tag value={r.status ?? "completed"} />,
              },
            ]}
          />
        ) : (
          <Empty title="No measurements recorded" />
        )}
      </Section>
      {w.jobs.length > 0 && (
        <Section title="Job activity">
          {w.jobs.slice(0, 12).map((j) => (
            <div className="job-row" key={j.id}>
              <div>
                <strong>{readable(string(j.kind, "Job"))}</strong>
                <code>{j.id}</code>
                {Boolean(j.reason) && <small>{String(j.reason)}</small>}
                {Boolean(j.error) && <small>{String(j.error)}</small>}
              </div>
              <Tag value={j.status} />
              <Details label="Job details" value={j} />
              {["queued", "running", "preparing", "validating"].includes(
                string(j.status),
              ) && (
                <ActionForm
                  secondary
                  button="Cancel job"
                  onRun={async (_, k) => {
                    await submit(
                      "/jobs/" + encodeURIComponent(j.id) + "/cancel",
                      {},
                      k,
                    );
                    await refresh();
                  }}
                />
              )}
            </div>
          ))}
        </Section>
      )}
    </>
  );
}
