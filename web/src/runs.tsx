import { useEffect, useRef, useState } from "react";
import { ArrowRight, Clock3, Cpu, Play, Waves, X } from "lucide-react";
import {
  ActionForm,
  Choice,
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
import { RunHistory } from "./run-history";
import {
  displayedMetric,
  metricValue,
  metricsList,
  runCondition,
} from "./run-measurements";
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
function Metrics({ metrics }: { metrics: ObjectData }) {
  return (
    <div className="metric-strip">
      {metricsList.map((def) => {
        const value = displayedMetric(metrics, def.keys);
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
function Phases({ run, metrics }: { run: Entry; metrics: ObjectData }) {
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
      detail={`${runCondition(run)} Model load is timed separately from the generation request.`}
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
  const runTitle = useRef<HTMLDivElement>(null);
  const selectedRunId = selectedRow?.id;
  useEffect(() => {
    if (selected && selected === selectedRunId) runTitle.current?.focus();
  }, [selected, selectedRunId]);
  const { data: run, error } = useDetail("runs", selectedRow);
  const activeEngines = w.engines.filter((entry) => !entry.archived_at);
  const ready = !!(
    activeEngines.length &&
    w.models.length &&
    w.workloads.length
  );
  const metrics = object(run?.metrics);
  const manifest = object(run?.manifest);
  const frozenEngine = object(manifest.engine);
  const frozenModel = object(manifest.model);
  const frozenWork = object(manifest.workload);
  const frozenProfile = object(
    manifest.runtime_profile ?? run?.runtime_profile,
  );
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
              <Choice label="Engine" name="engine_id" rows={activeEngines} />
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
          <div className="run-title" ref={runTitle} tabIndex={-1}>
            <div className="run-symbol">
              <Cpu size={22} />
            </div>
            <div>
              <div className="kicker">Selected baseline</div>
              <h2>
                {title(workload, string(run.name, "Baseline measurement"))}
              </h2>
            </div>
            <div className="run-title-actions">
              <Tag value={run.status ?? "completed"} />
              {run.status === "completed" &&
                engine &&
                !engine.archived_at &&
                model &&
                workload && (
                  <ActionForm
                    key={run.id}
                    secondary
                    button="Repeat baseline"
                    pendingLabel="Queuing…"
                    onRun={async (_, key) => {
                      const queued = await submit<Entry>(
                        "/baselines/" + encodeURIComponent(run.id) + "/repeat",
                        {},
                        key,
                      );
                      await refresh();
                      location.hash = link("Runs", string(queued.run_id));
                    }}
                  />
                )}
            </div>
          </div>
          <div className="run-meta">
            <span>
              <Clock3 size={14} />
              {displayDate(run.created_at)}
            </span>
            <span>
              {title(engine, string(run.adapter, "Engine unavailable"))}
              {Boolean(engine?.archived_at) && " · Archived build"}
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
              <Phases run={run} metrics={metrics} />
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
                      condition: runCondition(run),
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
              <Properties
                value={{
                  engine_revision: frozenEngine.commit,
                  checkpoint: frozenModel.name,
                  workload: frozenWork.name,
                  prompt_tokens: number(
                    object(list(run.samples)[0]).prompt_tokens,
                  ),
                  generation_limit: frozenWork.max_tokens,
                  seed: frozenWork.seed,
                  model_profile: frozenProfile.label ?? frozenProfile.source,
                  startup_conditions: runCondition(run),
                  quality_protocol: manifest.quality,
                }}
              />
              {manifest.hardware !== undefined && (
                <Details
                  value={manifest.hardware}
                  label="Hardware and environment"
                />
              )}
              <Details label="Full manifest (JSON)" value={manifest} />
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
              engineArchived={Boolean(engine?.archived_at)}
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
      <RunHistory runs={ordered} workspace={w} />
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
