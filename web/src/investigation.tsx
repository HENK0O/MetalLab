import { CandidateCleanup } from "./maintenance";
import { useEffect, useState } from "react";
import {
  BookOpenText,
  GitBranch,
  ListFilter,
  Search,
  Square,
} from "lucide-react";
import {
  ActionForm,
  DataTable,
  Details,
  Empty,
  ExportPanel,
  Failure,
  Heading,
  Properties,
  Reference,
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
  textValue,
  title,
} from "./api";
import type { Entry, ObjectData, ViewProps } from "./api";
import { useDetail } from "./runs";

function Gates() {
  return (
    <details className="plan-options">
      <summary>Validation thresholds</summary>
      <div className="fields three">
        <label>
          Minimum gain (%)
          <input
            type="number"
            name="minimum_effect_pct"
            min="0"
            max="1000"
            step="0.1"
            defaultValue="5"
            required
          />
        </label>
        <label>
          Maximum TTFT increase (%)
          <input
            type="number"
            name="max_ttft_increase_pct"
            min="0"
            max="100"
            step="0.1"
            defaultValue="3"
            required
          />
        </label>
        <label>
          Maximum memory increase (%)
          <input
            type="number"
            name="max_memory_increase_pct"
            min="0"
            max="100"
            step="0.1"
            defaultValue="2"
            required
          />
        </label>
        <label>
          Trial timeout (s)
          <input
            type="number"
            name="per_job_seconds"
            min="5"
            max="86400"
            defaultValue="600"
            required
          />
        </label>
        <label>
          Peak memory limit (MiB)
          <input type="number" name="peak_mib" min="1" placeholder="Optional" />
        </label>
      </div>
      <p className="note">
        Validation requires exact greedy output on primary and held-out cases.
      </p>
    </details>
  );
}
function plan(data: FormData): ObjectData {
  const fields: ObjectData = {};
  for (const key of [
    "minimum_effect_pct",
    "max_ttft_increase_pct",
    "max_memory_increase_pct",
    "per_job_seconds",
  ])
    fields[key] = Number(data.get(key));
  if (data.get("peak_mib"))
    fields.max_peak_memory_bytes = Number(data.get("peak_mib")) * 1048576;
  return fields;
}

export function Evidence({ workspace: w, selected }: ViewProps) {
  const [noteOpen, setNoteOpen] = useState(false),
    [revision, setRevision] = useState(0);
  const [query, setQuery] = useState(""),
    [engine, setEngine] = useState(selected),
    [phase, setPhase] = useState(""),
    [status, setStatus] = useState("");
  const [results, setResults] = useState<ObjectData[]>([]),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    const timer = setTimeout(() => {
      const params = new URLSearchParams({ q: query });
      if (engine) params.set("engine_id", engine);
      request<{ items: ObjectData[] }>("/evidence?" + params, {
        signal: controller.signal,
      })
        .then((response) => {
          if (!controller.signal.aborted) {
            setResults(response.items);
            setError("");
            setLoading(false);
          }
        })
        .catch((e) => {
          if (!controller.signal.aborted) {
            setError(errorText(e));
            setLoading(false);
          }
        });
    }, 180);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query, engine, revision]);
  const getStatus = (e: ObjectData) =>
    string(e.status ?? e.activation ?? e.kind);
  const getPhase = (e: ObjectData) => string(e.phase ?? object(e.scope).phase);
  const statuses = [...new Set(results.map(getStatus).filter(Boolean))],
    phases = [...new Set(results.map(getPhase).filter(Boolean))];
  const items = results.filter(
    (e) =>
      (!phase || getPhase(e) === phase) && (!status || getStatus(e) === status),
  );
  return (
    <>
      <Heading
        title="Evidence"
        description="Find source anchors, dispatch conditions, and prior outcomes at a pinned revision."
        action={
          <button
            className="secondary"
            onClick={() => setNoteOpen(!noteOpen)}
            aria-expanded={noteOpen}
          >
            {noteOpen ? "Close note" : "Import note"}
          </button>
        }
      />
      {noteOpen && (
        <Section title="Import local evidence">
          <ActionForm
            button="Save note"
            disabled={!w.engines.length}
            onRun={async (d, k) => {
              await submit("/evidence", Object.fromEntries(d), k);
              setNoteOpen(false);
              setQuery("");
              setEngine(String(d.get("engine_id")));
              setRevision((n) => n + 1);
            }}
          >
            <label>
              Engine revision
              <select name="engine_id" required>
                {w.engines.map((e) => (
                  <option key={e.id} value={e.id}>
                    {title(e)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Note title
              <input name="title" maxLength={100} required />
            </label>
            <label>
              Research note
              <textarea name="text" maxLength={32768} rows={5} required />
            </label>
          </ActionForm>
        </Section>
      )}
      <Section
        title="Search evidence"
        action={<ListFilter aria-hidden size={18} />}
      >
        <div className="evidence-search">
          <label className="search-box">
            <Search size={17} aria-hidden />
            <span className="sr-only">Search source and history</span>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search source, symbols, and history"
            />
          </label>
          <div className="fields three">
            <label>
              Engine
              <select
                value={engine}
                onChange={(e) => setEngine(e.target.value)}
              >
                <option value="">All engines</option>
                {w.engines.map((e) => (
                  <option key={e.id} value={e.id}>
                    {title(e)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Phase
              <select value={phase} onChange={(e) => setPhase(e.target.value)}>
                <option value="">All phases</option>
                {phases.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            <label>
              Status
              <select
                value={status}
                onChange={(e) => setStatus(e.target.value)}
              >
                <option value="">All statuses</option>
                {statuses.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
          </div>
        </div>
      </Section>
      {w.engines.some((e) => e.coverage && (!engine || e.id === engine)) && (
        <Section title="Index coverage">
          {w.engines
            .filter((e) => e.coverage && (!engine || e.id === engine))
            .map((e) => (
              <Details key={e.id} label={title(e)} value={e.coverage} />
            ))}
        </Section>
      )}
      <Section
        title="Source and history"
        detail={
          loading
            ? "Searching the local index…"
            : items.length + " matching records"
        }
      >
        {error ? (
          <Failure message={error} />
        ) : !items.length && !loading ? (
          <Empty title="No matching evidence">
            Try another query or engine. Unindexed paths have unknown
            implementation status.
          </Empty>
        ) : (
          items.map((e, i) => {
            const anchor = object(e.reference ?? e.anchor),
              path = string(e.path ?? anchor.path),
              start = e.start_line ?? e.line_start ?? anchor.start_line;
            const commit = string(e.commit ?? anchor.commit);
            return (
              <article className="evidence-row" key={string(e.id, String(i))}>
                <div className="evidence-top">
                  <BookOpenText size={17} />
                  <strong>
                    {string(
                      e.title ?? e.symbol,
                      path || readable(string(e.kind, "Evidence record")),
                    )}
                  </strong>
                  {getStatus(e) && <Tag value={getStatus(e)} />}
                </div>
                {path && (
                  <code>
                    {path}
                    {start ? ":" + String(start) : ""}
                    {commit ? " @ " + commit.slice(0, 12) : ""}
                  </code>
                )}
                {typeof (e.summary ?? e.excerpt ?? e.text) === "string" && (
                  <p className="excerpt">
                    {String(e.summary ?? e.excerpt ?? e.text).slice(0, 1200)}
                  </p>
                )}
                {typeof e.profile_id === "string" &&
                  typeof e.run_id === "string" && (
                    <a href={link("Runs", e.run_id) + "/profiles"}>
                      Open run profiles
                    </a>
                  )}
                <Reference value={e.url ?? e.pinned_url ?? anchor} />
                <Details label="Evidence scope and provenance" value={e} />
              </article>
            );
          })
        )}
      </Section>
    </>
  );
}

function BaselineSelect({ rows }: { rows: Entry[] }) {
  return (
    <label>
      Baseline run
      <select name="run_id" required disabled={!rows.length}>
        {!rows.length && <option value="">No baseline runs</option>}
        {rows.map((r) => (
          <option key={r.id} value={r.id}>
            {string(r.name, r.id)} · {displayDate(r.created_at)}
          </option>
        ))}
      </select>
    </label>
  );
}
function RecordList({
  rows,
  name,
  page,
}: {
  rows: Entry[];
  name: string;
  page: "Experiments" | "Research";
}) {
  return (
    <Section title={name}>
      {rows.length ? (
        <DataTable
          label={name}
          rows={rows}
          rowKey={(r) => r.id}
          columns={[
            {
              label: "Record",
              sort: (r) => r.id,
              cell: (r) => (
                <a href={link(page, r.id)}>
                  <code>{r.id}</code>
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
              cell: (r) => <Tag value={r.status} />,
            },
          ]}
        />
      ) : (
        <Empty
          title={
            "No " +
            (page === "Research" ? "sessions" : "experiments") +
            " recorded"
          }
        />
      )}
    </Section>
  );
}
function recent(rows: Entry[], id: string) {
  return id
    ? rows.find((row) => row.id === id)
    : [...rows].sort((a, b) =>
        string(b.created_at).localeCompare(string(a.created_at)),
      )[0];
}
export function Experiments({ workspace: w, refresh, selected }: ViewProps) {
  const [form, setForm] = useState(false),
    [kind, setKind] = useState("config");
  const { data: ex, error } = useDetail(
    "experiments",
    recent(w.experiments, selected),
  );
  const worktreeRemoved =
    Boolean(ex?.worktree_removed) ||
    list(ex?.events)
      .map(object)
      .some((e) => e.state === "cleanup");
  const decision = object(ex?.decision),
    verdict = string(decision.verdict ?? ex?.decision);
  const runs = w.runs.filter((r) => !r.status || r.status === "completed");
  return (
    <>
      <Heading
        title="Experiments"
        description="Review one change against a pinned baseline and its quality gates."
        action={
          <button
            className="primary"
            aria-expanded={form}
            onClick={() => setForm(!form)}
          >
            <GitBranch size={15} />
            {form ? "Close proposal" : "New experiment"}
          </button>
        }
      />
      {form && (
        <Section title="Guided experiment">
          <ActionForm
            button={kind === "config" ? "Run experiment" : "Submit for review"}
            disabled={!runs.length}
            success="Proposal recorded"
            onRun={async (d, k) => {
              const body: ObjectData = {
                run_id: d.get("run_id"),
                objective: d.get("objective"),
                ...plan(d),
              };
              if (kind === "config")
                body.delta = { prefill_step_size: Number(d.get("step")) };
              else {
                body.patch = d.get("patch");
                body.allowed_paths = String(d.get("paths"))
                  .split("\n")
                  .map((p) => p.trim())
                  .filter(Boolean);
              }
              const result = await submit<Entry>("/experiments", body, k);
              await refresh();
              setForm(false);
              location.hash = link(
                "Experiments",
                string(result.experiment_id, result.id),
              );
            }}
          >
            <BaselineSelect rows={runs} />
            <label>
              Primary objective
              <select name="objective">
                <option value="decode_tps">
                  Increase decode throughput (tok/s)
                </option>
                <option value="prefill_tps">
                  Increase prefill throughput (tok/s)
                </option>
              </select>
            </label>
            <Gates />
            <label>
              Candidate type
              <select value={kind} onChange={(e) => setKind(e.target.value)}>
                <option value="config">Configuration recipe</option>
                <option value="source">Scoped source diff</option>
              </select>
            </label>
            {kind === "config" ? (
              <label>
                Prefill chunk size (tokens)
                <select name="step" defaultValue="512">
                  {[128, 256, 512, 1024, 2048, 4096].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
            ) : (
              <>
                <label>
                  Approved relative paths <small>one per line</small>
                  <textarea name="paths" required />
                </label>
                <label>
                  Unified diff
                  <textarea className="mono" name="patch" required rows={6} />
                </label>
              </>
            )}
            {!runs.length && (
              <p className="note">
                <a href={link("Runs")}>Complete a baseline</a> before testing a
                candidate.
              </p>
            )}
          </ActionForm>
        </Section>
      )}
      {error && <Failure message={error} />}
      {ex && (
        <Section
          title="Selected experiment"
          action={<ExportPanel id={ex.id} />}
        >
          <div className="padded decision">
            <Tag value={verdict || ex.status} />
            <h3>
              {string(
                ex.title ?? ex.name,
                ex.patch ? "Scoped source change" : "Configuration comparison",
              )}
            </h3>
            <Properties
              value={{
                baseline_run: ex.run_id,
                configuration: ex.delta,
                execution: ex.status,
              }}
            />
            {typeof (ex.rationale ?? ex.reason) === "string" && (
              <p>{String(ex.rationale ?? ex.reason)}</p>
            )}
            {decision.reasons !== undefined && (
              <Details label="Decision reasons" value={decision.reasons} />
            )}
            {Boolean(ex.run_id) && (
              <a className="text-action" href={link("Runs", string(ex.run_id))}>
                View baseline manifest
              </a>
            )}
          </div>
          {Boolean(ex.patch) && (
            <>
              <Details label="Proposed diff" value={ex.patch} />
              <Details
                label="Source review and guarded paths"
                value={ex.review}
              />
            </>
          )}
          {Boolean(ex.patch) && (
            <a
              className="secondary inline-action"
              download={"metallab-" + ex.id + ".patch"}
              href={
                apiRoot + "/experiments/" + encodeURIComponent(ex.id) + "/patch"
              }
            >
              Download patch
            </a>
          )}
          {ex.patch && !worktreeRemoved && ex.status === "awaiting_approval" ? (
            <WorkerApproval
              experiment={ex}
              worker={object(w.capabilities.worker)}
              refresh={refresh}
            />
          ) : null}
          <Comparison decision={decision} />
          <Details
            label="Decision and quality gates"
            value={ex.decision ?? "Awaiting validation"}
          />
          {ex.manifest !== undefined && (
            <Details label="Candidate manifest" value={ex.manifest} />
          )}
          <Details label="Experiment event log" value={ex.events ?? []} />
          <Details label="Paired samples" value={ex.pairs ?? []} />
          <Details label="Frozen experiment plan" value={ex.plan ?? ex} />
          {Boolean(ex.patch) && (
            <CandidateCleanup
              key={ex.id}
              experiment={ex}
              removed={worktreeRemoved}
              refresh={refresh}
            />
          )}
        </Section>
      )}
      {w.hypotheses.length > 0 && (
        <Section title="Candidate backlog">
          {w.hypotheses.map((h) => (
            <Details
              key={h.id}
              label={title(h, string(h.mechanism, h.id))}
              value={h}
            />
          ))}
        </Section>
      )}
      <RecordList
        rows={w.experiments}
        page="Experiments"
        name="Experiment history"
      />
    </>
  );
}
function WorkerApproval({
  experiment,
  worker,
  refresh,
}: {
  experiment: Entry;
  worker: ObjectData;
  refresh: () => Promise<void>;
}) {
  const contracts = list(worker.contracts).filter(
    (c): c is string => typeof c === "string",
  );
  const digest = string(object(experiment.review).sha256);
  if (worker.enrolled !== true || !contracts.length || !digest)
    return (
      <div className="padded">
        <h3>Source execution unavailable</h3>
        <p className="note">
          {string(
            worker.reason,
            "Register a verified native worker and a build contract to execute this diff.",
          )}
        </p>
      </div>
    );
  return (
    <ActionForm
      button="Approve and verify candidate"
      onRun={async (data, key) => {
        await submit(
          "/experiments/" + encodeURIComponent(experiment.id) + "/approve",
          { digest, contract: data.get("contract"), model: data.get("model") },
          key,
        );
        await refresh();
      }}
    >
      <p className="note">
        This approval is bound to the reviewed patch digest and a registered
        native worker contract.
      </p>
      <label>
        Build contract
        <select name="contract" required>
          {contracts.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      </label>
      <label>
        Worker model alias
        <input
          name="model"
          required
          pattern="[A-Za-z0-9_\-]{1,64}"
          maxLength={64}
        />
      </label>
    </ActionForm>
  );
}
function Comparison({ decision }: { decision: ObjectData }) {
  const cases = list(decision.cases).map(object);
  function signed(value: unknown, unit: string, sign = false) {
    const n = number(value);
    if (n === undefined) return "Unavailable";
    return (
      (sign && n > 0 ? "+" : "") +
      n.toLocaleString("en-US", { maximumFractionDigits: 2 }) +
      " " +
      unit
    );
  }
  return cases.length ? (
    <div className="comparisons">
      <h3>Paired comparison</h3>
      <p>
        {readable(string(decision.metric))} · {string(decision.phase)} ·{" "}
        {string(decision.direction)} is better
      </p>
      <DataTable
        label="Paired comparison"
        rows={cases}
        rowKey={(r) => string(r.case)}
        columns={[
          {
            label: "Case",
            sort: (r) => string(r.case),
            cell: (r) => string(r.case),
          },
          {
            label: "Pairs",
            sort: (r) => number(r.valid_pairs) ?? 0,
            cell: (r) => textValue(r.valid_pairs),
          },
          {
            label: "Baseline",
            cell: (r) => signed(object(r.objective).baseline, string(r.unit)),
          },
          {
            label: "Candidate",
            cell: (r) => signed(object(r.objective).candidate, string(r.unit)),
          },
          {
            label: "Change",
            cell: (r) => (
              <>
                {signed(
                  object(r.objective).absolute_change,
                  string(r.unit),
                  true,
                )}
                <small>
                  {signed(object(r.objective).effect_pct, "%", true)}
                </small>
              </>
            ),
          },
          {
            label: "95% interval",
            cell: (r) => {
              const ci = list(object(r.objective).interval_pct);
              return ci.length === 2
                ? signed(ci[0], "%", true) + " to " + signed(ci[1], "%", true)
                : "Insufficient pairs";
            },
          },
          { label: "Quality", cell: (r) => <Tag value={r.quality} /> },
        ]}
      />
      <Details
        label="Guardrail measurements by case"
        value={cases.map((c) => ({
          case: c.case,
          guards: c.guards,
          invalid_pairs: c.invalid_pairs,
        }))}
      />
    </div>
  ) : null;
}
function ResearchOptions() {
  const [review, setReview] = useState(false),
    [endpoint, setEndpoint] = useState(""),
    [model, setModel] = useState(""),
    [share, setShare] = useState(false);
  let localEndpoint = false;
  try {
    const url = new URL(endpoint);
    localEndpoint =
      url.protocol === "http:" &&
      ((url.hostname.startsWith("127.") &&
        url.hostname.split(".").length === 4 &&
        url.hostname
          .split(".")
          .every((o) => /^\d{1,3}$/.test(o) && Number(o) <= 255)) ||
        url.hostname === "[::1]") &&
      !url.username &&
      !url.password &&
      !url.search &&
      !url.hash &&
      ["/", "/v1", "/v1/"].includes(url.pathname);
  } catch {
    /* An empty or incomplete endpoint keeps excerpt sharing disabled. */
  }
  const canShare = review && localEndpoint && !!model.trim();
  return (
    <details className="plan-options">
      <summary>Advanced options</summary>
      <p className="note">
        Entering a URL authorizes one request for this session. Leave the URLs
        empty for offline research.
      </p>
      <label>
        Public reference URL
        <input name="public_url" type="url" placeholder="https://…" />
      </label>
      <div className="fields">
        <label>
          Local model endpoint
          <input
            name="provider_endpoint"
            type="url"
            placeholder="http://127.0.0.1:…"
            value={endpoint}
            required={!!model.trim()}
            onChange={(e) => {
              setEndpoint(e.target.value);
              setShare(false);
            }}
          />
        </label>
        <label>
          Provider model identifier
          <input
            name="provider_model"
            value={model}
            required={!!endpoint.trim()}
            onChange={(e) => {
              setModel(e.target.value);
              setShare(false);
            }}
          />
        </label>
      </div>
      <label className="check-option">
        <input
          type="checkbox"
          name="review_source"
          checked={review}
          onChange={(e) => {
            setReview(e.target.checked);
            setShare(false);
          }}
        />
        Reserve up to one candidate attempt for a source patch to review.
      </label>
      <label className="check-option">
        <input
          type="checkbox"
          name="share_source_excerpt"
          disabled={!canShare}
          checked={share}
          onChange={(e) => setShare(e.target.checked)}
        />
        Allow the local model to read up to five source lines to draft that
        patch.
      </label>
      {!canShare && (
        <p className="note">
          Source sharing requires source review, a local endpoint, and a model
          identifier.
        </p>
      )}
    </details>
  );
}
export function Research({ workspace: w, refresh, selected }: ViewProps) {
  const [form, setForm] = useState(false);
  const { data: s, error } = useDetail(
    "sessions",
    recent(w.sessions, selected),
  );
  const state = string(s?.status);
  const runs = w.runs.filter((r) => !r.status || r.status === "completed");
  return (
    <>
      <Heading
        title="Research sessions"
        description="Authorize a finite search and inspect every candidate decision."
        action={
          <button
            className="primary"
            aria-expanded={form}
            onClick={() => setForm(!form)}
          >
            {form ? "Close policy" : "New session"}
          </button>
        }
      />
      {form && (
        <Section
          title="Session policy"
          detail="Choose the baseline, objective, and budget for this session."
        >
          <ActionForm
            button="Start research session"
            disabled={!runs.length}
            success="Session started"
            onRun={async (d, k) => {
              const result = await submit<Entry>(
                "/sessions",
                {
                  run_id: d.get("run_id"),
                  objective: d.get("objective"),
                  max_candidates: Number(d.get("max_candidates")),
                  max_failures: Number(d.get("max_failures")),
                  artifact_budget_bytes: Number(d.get("artifact_kib")) * 1024,
                  stop_on_target: d.get("stop_on_target") === "yes",
                  review_source: d.has("review_source"),
                  share_source_excerpt: d.has("share_source_excerpt"),
                  wall_seconds: Number(d.get("minutes")) * 60,
                  ...plan(d),
                  ...(d.get("public_url")
                    ? { public_url: d.get("public_url") }
                    : {}),
                  ...(d.get("provider_endpoint")
                    ? {
                        provider_endpoint: d.get("provider_endpoint"),
                        provider_model: d.get("provider_model"),
                      }
                    : {}),
                },
                k,
              );
              await refresh();
              setForm(false);
              location.hash = link(
                "Research",
                string(result.session_id, result.id),
              );
            }}
          >
            <BaselineSelect rows={runs} />
            <Gates />
            <label>
              Primary objective
              <select name="objective">
                <option value="decode_tps">
                  Increase decode throughput (tok/s)
                </option>
                <option value="prefill_tps">
                  Increase prefill throughput (tok/s)
                </option>
              </select>
            </label>
            <div className="fields">
              <label>
                Candidate attempts
                <input
                  type="number"
                  min="1"
                  max="100"
                  required
                  defaultValue={3}
                  name="max_candidates"
                />
              </label>
              <label>
                Wall time (minutes)
                <input
                  type="number"
                  min="1"
                  max="1440"
                  required
                  defaultValue={30}
                  name="minutes"
                />
              </label>
            </div>
            <details className="plan-options">
              <summary>Stopping conditions</summary>
              <div className="fields">
                <label>
                  Maximum failures
                  <input
                    name="max_failures"
                    type="number"
                    required
                    defaultValue="2"
                    min="1"
                    max="10"
                  />
                </label>
                <label>
                  Artifact budget (KiB)
                  <input
                    name="artifact_kib"
                    type="number"
                    required
                    defaultValue="131072"
                    min="1"
                    max="2097152"
                  />
                </label>
                <label>
                  When the objective is reached
                  <select name="stop_on_target">
                    <option value="no">Continue within budget</option>
                    <option value="yes">Stop research</option>
                  </select>
                </label>
              </div>
            </details>
            <ResearchOptions />
            {!runs.length && (
              <p className="note">
                <a href={link("Runs")}>Complete a baseline</a> to start
                research.
              </p>
            )}
          </ActionForm>
        </Section>
      )}
      {error && <Failure message={error} />}
      {s && (
        <Section title="Selected session" action={<ExportPanel id={s.id} />}>
          <div className="padded">
            <div className="row-between">
              <h3>{readable(string(s.objective, "Research objective"))}</h3>
              <Tag value={state} />
            </div>
            <Properties
              value={{
                baseline: s.run_id,
                metric: readable(string(s.objective)) + " (tokens/s)",
                attempts: s.attempts,
                remaining_candidates: Math.max(
                  0,
                  (number(s.max_candidates) ?? 0) - (number(s.attempts) ?? 0),
                ),
                wall_budget_seconds: s.wall_seconds,
                remaining_seconds: s.remaining_seconds,
                phase: s.phase ?? s.status,
                stop_or_pause_reason: s.reason,
                minimum_gain_pct: s.minimum_effect_pct,
                max_ttft_increase_pct: s.max_ttft_increase_pct,
                max_memory_increase_pct: s.max_memory_increase_pct,
                artifact_budget_bytes: s.artifact_budget_bytes,
                used_bytes: s.consumed_bytes,
                allowed_candidates: list(s.allowed_types)
                  .filter((type): type is string => typeof type === "string")
                  .map(readable)
                  .join(", "),
                source_review: Boolean(s.review_source),
                share_source_excerpt: Boolean(s.share_source_excerpt),
                public_calls: s.public_calls,
                provider_calls: s.provider_calls,
                public_retrieval: Boolean(s.public_url),
                model_provider: Boolean(s.provider_endpoint),
              }}
            />
            {s.policy !== undefined && (
              <Details
                label="Guardrails and resource limits"
                value={s.policy}
              />
            )}
            {state === "paused" && (
              <p className="note">
                Resuming considers the next eligible candidate within the
                original budget.
              </p>
            )}
            <div className="button-row">
              {(state === "paused"
                ? ["resume", "stop"]
                : [
                      "queued",
                      "preparing",
                      "running",
                      "active",
                      "pausing",
                    ].includes(state)
                  ? state === "pausing"
                    ? ["stop"]
                    : ["pause", "stop"]
                  : []
              ).map((a) => (
                <ActionForm
                  secondary
                  key={a}
                  button={readable(a) + " session"}
                  onRun={async (_, k) => {
                    await submit(
                      "/sessions/" + encodeURIComponent(s.id) + "/" + a,
                      {},
                      k,
                    );
                    await refresh();
                  }}
                />
              ))}
            </div>
          </div>
          <Details
            label="Candidate outcomes and skipped work"
            value={s.candidates ?? s.results ?? s.history ?? list(s.skipped)}
          />
          <Details label="Session audit record" value={s} />
        </Section>
      )}
      {s && w.experiments.some((e) => e.session_id === s.id) && (
        <RecordList
          page="Experiments"
          name="Session experiments"
          rows={w.experiments.filter((e) => e.session_id === s.id)}
        />
      )}
      <RecordList rows={w.sessions} page="Research" name="Session history" />
      {!s && !form && (
        <p className="note">
          <Square size={12} aria-hidden />
          Autonomous research is off until you start a session.
        </p>
      )}
    </>
  );
}
