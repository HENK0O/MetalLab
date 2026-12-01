import { useEffect, useState } from "react";
import { ChevronRight, Download } from "lucide-react";
import { ActionForm, Tag } from "./components";
import {
  apiRoot,
  link,
  list,
  number,
  object,
  readable,
  request,
  string,
  submit,
} from "./api";
import type { Entry, ObjectData } from "./api";
import "./report-verification.css";

type VerificationState = {
  available: boolean;
  reason?: string | null;
  comparison?: Entry | null;
};

type Engine = { id: string; name: string; commit: string };

type GuidedState = VerificationState & {
  reference?: Engine | null;
  candidates?: Engine[];
  job?: {
    id: string;
    state: string;
    candidate?: Engine;
    cancel_requested?: boolean;
    progress?: { completed?: number; total?: number; message?: string };
    error?: string | null;
    raw_artifact_id?: string | null;
  } | null;
};

const activeStates = new Set(["queued", "preparing", "running", "validating"]);
const metricLabels: Record<string, string> = {
  decode_tps: "Decode throughput",
  prefill_tps: "Prefill throughput",
  ttft_ms: "Time to first token",
  peak_memory_bytes: "Peak allocator memory",
};

function displayMetric(value: unknown, unit: string) {
  const measured = number(value);
  if (measured === undefined) return "Unavailable";
  const bytes = unit === "bytes";
  const formatted = (bytes ? measured / 1048576 : measured).toLocaleString(
    "en-US",
    { maximumFractionDigits: 2 },
  );
  return [formatted, bytes ? "MiB" : unit].filter(Boolean).join(" ");
}

function percent(value: number) {
  return `${value >= 0 ? "+" : ""}${value.toFixed(2)}%`;
}

function metricRow(label: string, value: ObjectData, unit: string) {
  const effect = number(value.effect_pct);
  const bounds = list(value.interval_pct).map(number);
  const [low, high] = bounds;
  return (
    <tr key={label}>
      <th scope="row">{label}</th>
      <td>{displayMetric(value.baseline, unit)}</td>
      <td>{displayMetric(value.candidate, unit)}</td>
      <td>{effect === undefined ? "—" : percent(effect)}</td>
      <td>
        {low === undefined || high === undefined
          ? "—"
          : `${percent(low)} to ${percent(high)}`}
      </td>
    </tr>
  );
}

function ComparisonResult({
  comparison,
  guided,
}: {
  comparison: Entry;
  guided?: boolean;
}) {
  const decision = object(comparison.decision);
  const plan = object(decision.plan ?? comparison.plan);
  const conditions = object(comparison.comparison_conditions);
  const cases = list(decision.cases)
    .map(object)
    .sort((a, b) => Number(Boolean(a.held_out)) - Number(Boolean(b.held_out)));
  const objective = string(decision.metric);
  const minPairs = decision.phase === "screening" ? 2 : number(plan.min_pairs);
  const provenance = object(comparison.sample_provenance);
  const verified = number(provenance.hashes_verified) ?? 0;
  const reported = number(provenance.hashes_reported);
  const reportedOnly = Math.max(0, (reported ?? 0) - verified);
  const provenanceNotes = [
    verified > 0 &&
      `MetalLab verified ${verified} ${verified === 1 ? "hash" : "hashes"} against raw samples.`,
    reportedOnly > 0 &&
      `${reportedOnly} ${reportedOnly === 1 ? "hash was" : "hashes were"} supplied as reported digests.`,
    verified === 0 &&
      reported === undefined &&
      "Sample hashes were supplied as reported digests.",
  ]
    .filter(Boolean)
    .join(" ");
  const rawArtifact = string(comparison.raw_artifact_id);
  const candidate = object(comparison.candidate);
  const thresholds = [
    ["Minimum objective improvement", plan.minimum_effect_pct],
    ["First-token increase limit", plan.max_ttft_increase_pct],
    ["Memory increase limit", plan.max_memory_increase_pct],
  ] as const;
  const memoryCap = number(plan.max_peak_memory_bytes);
  const details = [
    string(comparison.token_evidence),
    string(conditions.power),
    string(conditions.model_state),
  ].filter(Boolean);
  const artifacts = list(comparison.artifact_ids).filter(
    (value): value is string =>
      typeof value === "string" && value !== rawArtifact,
  );
  const reasons = list(decision.reasons).filter(
    (reason): reason is string => typeof reason === "string",
  );
  const candidateName = string(candidate.name);
  const candidateRevision = string(
    candidate.revision,
    string(candidate.commit),
  );
  return (
    <div className="comparison-results">
      <div className="comparison-result-heading" aria-live="polite">
        <h3>{guided ? "Paired benchmark result" : "External measurements"}</h3>
        <Tag value={decision.verdict} />
      </div>
      {candidateName && (
        <p className="note">
          Candidate {candidateName}
          {candidateRevision && ` · ${candidateRevision.slice(0, 12)}`}
        </p>
      )}
      {reasons[0] && <p>{reasons[0]}</p>}
      {details.length > 0 && <p className="note">{details.join(" · ")}</p>}
      {(memoryCap !== undefined ||
        thresholds.some(([, value]) => number(value) !== undefined)) && (
        <dl className="verification-thresholds">
          {thresholds.map(([label, value]) => {
            const threshold = number(value);
            return threshold === undefined ? null : (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{threshold}%</dd>
              </div>
            );
          })}
          {memoryCap !== undefined && (
            <div>
              <dt>Absolute memory limit</dt>
              <dd>{displayMetric(memoryCap, "bytes")}</dd>
            </div>
          )}
        </dl>
      )}
      {cases.map((item) => {
        const label = readable(string(item.case, "Workload"));
        const guards = object(item.guards);
        const pairs = number(item.valid_pairs) ?? 0;
        const invalid = list(item.invalid_pairs).length;
        return (
          <section key={label}>
            <h4>
              {label === "Primary"
                ? "Primary prompt"
                : item.held_out
                  ? "Held-out prompt"
                  : label}
            </h4>
            <p className="note">
              {minPairs === undefined
                ? `${pairs} pairs`
                : `${pairs} valid pairs · ${minPairs} required`}{" "}
              · Output parity{" "}
              {readable(string(item.quality, "unavailable")).toLowerCase()}
              {invalid > 0 && ` · ${invalid} excluded`}
            </p>
            <div className="verification-table">
              <table aria-label={`${label} paired comparison`}>
                <thead>
                  <tr>
                    <th scope="col">Metric</th>
                    <th scope="col">Baseline median</th>
                    <th scope="col">Candidate median</th>
                    <th scope="col">Median paired effect</th>
                    <th scope="col">95% confidence interval</th>
                  </tr>
                </thead>
                <tbody>
                  {metricRow(
                    metricLabels[objective] ?? "Objective",
                    object(item.objective),
                    string(item.unit),
                  )}
                  {["ttft_ms", "peak_memory_bytes"]
                    .filter((metric) => metric !== objective && guards[metric])
                    .map((metric) => {
                      const guard = object(guards[metric]);
                      return metricRow(
                        metricLabels[metric],
                        object(guard.samples),
                        string(guard.unit),
                      );
                    })}
                </tbody>
              </table>
            </div>
          </section>
        );
      })}
      {provenanceNotes && <p className="note">{provenanceNotes}</p>}
      <details className="plan-options verification-evidence">
        <summary>Decision and sample evidence</summary>
        <div>
          {string(conditions.protocol) && <p>{string(conditions.protocol)}</p>}
          {string(decision.uncertainty) && (
            <p>{string(decision.uncertainty)}</p>
          )}
          {decision.phase === "confirmation" && (
            <p>
              To confirm an improvement, each prompt’s lower bound must clear
              the performance threshold and the upper bounds must stay within
              the cost limits.
            </p>
          )}
          {reasons.length > 0 && (
            <ul>
              {reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          )}
          {rawArtifact && (
            <a
              href={apiRoot + "/artifacts/" + encodeURIComponent(rawArtifact)}
              className="text-action"
              download
            >
              <Download size={14} aria-hidden /> Download raw sample evidence
            </a>
          )}
          {artifacts.map((id) => (
            <a
              key={id}
              href={apiRoot + "/artifacts/" + encodeURIComponent(id)}
              className="text-action"
              download
            >
              <Download size={14} aria-hidden />{" "}
              {guided
                ? "Download comparison evidence"
                : "Download imported evidence"}
            </a>
          ))}
        </div>
      </details>
    </div>
  );
}

export function ReportVerification({
  path,
  hasProposal,
}: {
  path: string;
  hasProposal: boolean;
}) {
  const route = path + "/verification";
  const guidedRoute = route + "/guided";
  const [verification, setVerification] = useState<{
    route: string;
    value: VerificationState;
  }>();
  const [guided, setGuided] = useState<{ route: string; value: GuidedState }>();
  const [pollError, setPollError] = useState("");
  const external =
    verification?.route === route ? verification.value : undefined;
  const native = guided?.route === guidedRoute ? guided.value : undefined;
  const job = native?.job;
  const activeJobId = job && activeStates.has(job.state) ? job.id : undefined;
  const isActive = Boolean(activeJobId);

  useEffect(() => {
    if (!hasProposal) return;
    const controller = new AbortController();
    request<VerificationState>(route, { signal: controller.signal })
      .then((value) => {
        if (!controller.signal.aborted) setVerification({ route, value });
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setVerification({
            route,
            value: {
              available: false,
              reason: "Could not load external comparison options.",
            },
          });
        }
      });
    request<GuidedState>(guidedRoute, { signal: controller.signal })
      .then((value) => {
        if (!controller.signal.aborted)
          setGuided({ route: guidedRoute, value });
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setGuided({
            route: guidedRoute,
            value: {
              available: false,
              reason: "Could not load guided benchmark options.",
            },
          });
        }
      });
    return () => controller.abort();
  }, [hasProposal, route, guidedRoute]);

  useEffect(() => {
    if (!hasProposal || !activeJobId) return;
    const controller = new AbortController();
    let timer: number;
    async function poll() {
      try {
        const value = await request<GuidedState>(guidedRoute, {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setPollError("");
        setGuided({ route: guidedRoute, value });
        if (!value.job || !activeStates.has(value.job.state)) return;
      } catch {
        if (controller.signal.aborted) return;
        setPollError("Could not refresh benchmark progress. Retrying…");
      }
      timer = window.setTimeout(poll, 1200);
    }
    timer = window.setTimeout(poll, 800);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [activeJobId, guidedRoute, hasProposal]);

  if (!hasProposal || (!external && !native)) return null;
  const comparison = native?.comparison ?? external?.comparison;
  const candidates = native?.candidates ?? [];
  const onlyExternalResult = Boolean(
    external?.comparison && !native?.comparison && !isActive,
  );
  return (
    <details
      className="disclosure report-verification"
      open={comparison || job ? true : undefined}
    >
      <summary>
        <ChevronRight size={14} aria-hidden />
        <span>
          {isActive
            ? "Paired benchmark running"
            : native?.comparison
              ? "Paired benchmark"
              : external?.comparison
                ? "Imported comparison"
                : "Verify this proposal"}
        </span>
        {isActive ? (
          <Tag value={job?.state} />
        ) : (
          comparison && <Tag value={object(comparison.decision).verdict} />
        )}
      </summary>
      <div className="report-verification-body">
        {isActive && job ? (
          <div className="verification-progress">
            <div role="status">
              {job.candidate && (
                <p className="note">Candidate {job.candidate.name}</p>
              )}
              <p>
                {job.progress?.message ?? "Preparing the paired benchmark…"}
              </p>
              {job.progress?.total !== undefined && job.progress.total > 0 && (
                <>
                  <progress
                    aria-label="Benchmark pairs completed"
                    max={job.progress.total}
                    value={job.progress.completed ?? 0}
                  />
                  <p className="note">
                    {job.progress.completed ?? 0} of {job.progress.total} pairs
                    completed
                  </p>
                </>
              )}
              {pollError && <p className="note">{pollError}</p>}
            </div>
            <ActionForm
              button={
                job.cancel_requested
                  ? "Cancellation requested"
                  : "Cancel benchmark"
              }
              pendingLabel="Cancelling…"
              disabled={job.cancel_requested}
              secondary
              onRun={async (_, key) => {
                await submit(
                  "/jobs/" + encodeURIComponent(job.id) + "/cancel",
                  {},
                  key,
                );
                setGuided((previous) => {
                  if (
                    previous?.route !== guidedRoute ||
                    previous.value.job?.id !== job.id
                  )
                    return previous;
                  return {
                    ...previous,
                    value: {
                      ...previous.value,
                      job: { ...previous.value.job, cancel_requested: true },
                    },
                  };
                });
              }}
            />
          </div>
        ) : (
          <>
            {job && job.state !== "completed" && (
              <div className="verification-progress" role="status">
                <p className="note">{job.error ?? `Benchmark ${job.state}.`}</p>
                {job.raw_artifact_id && (
                  <a
                    className="text-action"
                    href={
                      apiRoot +
                      "/artifacts/" +
                      encodeURIComponent(job.raw_artifact_id)
                    }
                    download
                  >
                    <Download size={14} aria-hidden /> Download partial sample
                    evidence
                  </a>
                )}
              </div>
            )}
            {native?.comparison && (
              <ComparisonResult comparison={native.comparison} guided />
            )}
            {native?.available && candidates.length > 0 ? (
              <ActionForm
                button={
                  native.comparison
                    ? "Run another paired benchmark"
                    : "Run paired benchmark"
                }
                pendingLabel="Starting benchmark…"
                onRun={async (data, key) => {
                  const candidate = data.get("candidate");
                  if (
                    typeof candidate !== "string" ||
                    !candidates.some((engine) => engine.id === candidate)
                  ) {
                    throw new Error("Choose a registered engine variant.");
                  }
                  const value = await submit<GuidedState>(
                    guidedRoute,
                    { candidate_engine_id: candidate },
                    key,
                  );
                  setPollError("");
                  setGuided((previous) =>
                    previous?.route === guidedRoute
                      ? { route: guidedRoute, value }
                      : previous,
                  );
                }}
              >
                <p className="note">
                  Compare an engine variant that implements the proposal.
                  MetalLab alternates the reference and candidate using the same
                  model, saved settings and two prompts. Keep the same power
                  source throughout the benchmark.
                </p>
                {native.reference && (
                  <p>
                    Reference engine <strong>{native.reference.name}</strong>{" "}
                    <code>{native.reference.commit.slice(0, 12)}</code>
                  </p>
                )}
                {candidates.length === 1 ? (
                  <>
                    <input
                      type="hidden"
                      name="candidate"
                      value={candidates[0].id}
                    />
                    <p>
                      Candidate engine <strong>{candidates[0].name}</strong>{" "}
                      <code>{candidates[0].commit.slice(0, 12)}</code>
                    </p>
                  </>
                ) : (
                  <label>
                    Candidate engine
                    <select name="candidate" required defaultValue="">
                      <option value="" disabled>
                        Choose an engine variant
                      </option>
                      {candidates.map((engine) => (
                        <option key={engine.id} value={engine.id}>
                          {engine.name} · {engine.commit.slice(0, 12)}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </ActionForm>
            ) : (
              native?.reason && (
                <p className="note">
                  {native.reason}
                  {native.reference && candidates.length === 0 && (
                    <>
                      {" "}
                      <a href={link("Setup")}>
                        Register an engine in Advanced setup
                      </a>
                    </>
                  )}
                </p>
              )
            )}
          </>
        )}
        {external && (external.available || external.comparison) && (
          <details
            className="plan-options external-comparison"
            open={onlyExternalResult ? true : undefined}
          >
            <summary>
              {external.comparison
                ? "External comparison"
                : "Import external comparison"}
            </summary>
            <div className="external-comparison-body">
              {external.comparison && (
                <ComparisonResult comparison={external.comparison} />
              )}
              {external.available && (
                <>
                  <p className="note">
                    Use the template to import measurements from another tool.
                    It includes the saved prompts and settings.
                  </p>
                  <a
                    className="text-action"
                    href={apiRoot + route + "/template"}
                    download
                  >
                    <Download size={14} aria-hidden /> Download comparison
                    template
                  </a>
                  <ActionForm
                    button="Import comparison"
                    secondary
                    onRun={async (data) => {
                      const file = data.get("comparison");
                      if (
                        !(file instanceof File) ||
                        !file.size ||
                        file.size > 1024 * 1024
                      ) {
                        throw new Error(
                          "Choose a comparison JSON file of up to 1 MiB.",
                        );
                      }
                      let payload: unknown;
                      try {
                        payload = JSON.parse(await file.text());
                      } catch {
                        throw new Error(
                          "The comparison file is not valid JSON.",
                        );
                      }
                      const body = object(payload);
                      if (!Object.keys(body).length)
                        throw new Error("Choose a filled comparison template.");
                      const imported = await submit<Entry>(route, body);
                      setVerification((previous) =>
                        previous?.route === route
                          ? {
                              route,
                              value: {
                                ...previous.value,
                                comparison: imported,
                              },
                            }
                          : previous,
                      );
                    }}
                  >
                    <label>
                      Comparison JSON
                      <input
                        type="file"
                        name="comparison"
                        accept=".json,application/json"
                        required
                      />
                    </label>
                  </ActionForm>
                </>
              )}
            </div>
          </details>
        )}
        {external?.reason &&
          !external.available &&
          !native?.available &&
          !native?.reason && <p className="note">{external.reason}</p>}
      </div>
    </details>
  );
}
