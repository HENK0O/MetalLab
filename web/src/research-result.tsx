import { useEffect, useRef, useState } from "react";
import { ChevronRight, Copy, Download } from "lucide-react";
import { ActionForm, Details, Properties } from "./components";
import { OperationTrace } from "./operation-trace";
import { ResearchCoverage } from "./research-coverage";
import { ReportVerification } from "./report-verification";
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
  title,
} from "./api";
import type { Entry, ObjectData, Refresh } from "./api";
import "./research-result.css";

const benchmarkDetailsVersion = 2;
const proposalSelectionVersion = 2;

function BenchmarkConditions({ conditions }: { conditions: ObjectData[] }) {
  return (
    <dl className="benchmark-conditions" aria-label="Comparison conditions">
      {conditions.map((condition) => (
        <div key={string(condition.label)}>
          <dt>{string(condition.label)}</dt>
          <dd>
            {string(condition.current)}{" "}
            <span className="note">in this run</span>
          </dd>
          <dd>
            {string(condition.recorded)}{" "}
            <span className="note">in the benchmark</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

function BenchmarkMeasurements({ benchmark }: { benchmark: ObjectData }) {
  const rows = list(benchmark.measurements).map(object);
  const hasMedians = rows.some(
    (row) =>
      number(row.control_tps) !== undefined ||
      number(row.candidate_tps) !== undefined,
  );
  if (!rows.some((row) => number(row.median_paired_change_pct) !== undefined))
    return null;

  const metric = string(benchmark.metric, "Measured throughput");
  const unit = string(benchmark.unit, "tok/s");
  return (
    <div className="verification-table">
      <table aria-label={metric + " by trial"}>
        <thead>
          <tr>
            <th scope="col">Prompt tokens</th>
            <th scope="col">Pairs</th>
            {hasMedians && <th scope="col">Baseline median ({unit})</th>}
            {hasMedians && <th scope="col">Candidate median ({unit})</th>}
            <th scope="col">Median paired effect</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => {
            const effect = number(row.median_paired_change_pct);
            const trial = [row.prompt, row.process, row.power]
              .filter(Boolean)
              .join(" · ");
            return (
              <tr key={index}>
                <th scope="row">
                  {number(row.prompt_tokens)?.toLocaleString("en-US") ?? "—"}
                  {trial && <small className="note"> · {trial}</small>}
                </th>
                <td>{number(row.pairs) ?? "—"}</td>
                {hasMedians && (
                  <td>{number(row.control_tps)?.toFixed(2) ?? "—"}</td>
                )}
                {hasMedians && (
                  <td>{number(row.candidate_tps)?.toFixed(2) ?? "—"}</td>
                )}
                <td>
                  {effect === undefined
                    ? "—"
                    : `${effect > 0 ? "+" : ""}${effect.toFixed(2)}%`}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="note">
        {metric}. The paired effect is the median of the relative changes within
        matching pairs.
      </p>
    </div>
  );
}

export function ResearchResult({
  item,
  baseline,
  refresh,
}: {
  item: Entry;
  baseline?: Entry;
  refresh: Refresh;
}) {
  const summary = object(item.research_summary);
  const embedded = object(summary.result_summary);
  const hasEmbedded = Boolean(string(embedded.headline));
  const hasReport = Boolean(item.report_id);
  const staleProposal =
    embedded.proposal_selection_version !== proposalSelectionVersion;
  const needsDetails =
    staleProposal ||
    !Array.isArray(embedded.prior_benchmarks) ||
    !Array.isArray(embedded.baseline_metrics) ||
    !Object.hasOwn(embedded, "experiment_brief") ||
    embedded.benchmark_details_version !== benchmarkDetailsVersion ||
    !Object.hasOwn(embedded, "proposal_evidence") ||
    (embedded.archived_proposal_excluded === true &&
      !Object.hasOwn(embedded, "legacy_reanalysis")) ||
    !Object.hasOwn(embedded, "capture_plan");
  const path = "/investigations/" + encodeURIComponent(item.id);
  const [legacy, setLegacy] = useState<{ path: string; summary: ObjectData }>();
  const [copy, setCopy] = useState<{
    path: string;
    status: "copied" | "manual";
  }>();
  const copyStatus = copy?.path === path ? copy.status : undefined;
  const manualCopy = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!hasReport || (hasEmbedded && !needsDetails)) return;
    const controller = new AbortController();
    request<ObjectData>(path + "/summary", { signal: controller.signal })
      .then((value) => {
        if (!controller.signal.aborted) setLegacy({ path, summary: value });
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setLegacy({
            path,
            summary: { headline: "Recommendation unavailable" },
          });
      });
    return () => controller.abort();
  }, [path, hasReport, hasEmbedded, needsDetails]);

  useEffect(() => {
    if (copyStatus === "manual") {
      manualCopy.current?.focus();
      manualCopy.current?.select();
    }
  }, [copyStatus]);

  const fetched = legacy?.path === path ? legacy.summary : {};
  const result =
    hasEmbedded && !staleProposal ? { ...embedded, ...fetched } : fetched;
  const ready = (hasEmbedded && !staleProposal) || legacy?.path === path;
  const partial = item.report_status === "partial" || item.status === "stopped";
  const heading = partial
    ? "Partial optimization report"
    : "Optimization report";
  const root = apiRoot + path + "/report";
  const filename =
    "metallab-optimization-" + item.id + (partial ? "-partial" : "");
  const headline = string(result.headline);
  const proposed = string(result.proposed);
  const why = string(result.why);
  const how = string(result.how_to_test);
  const brief = string(result.experiment_brief);
  const proposalEvidence = object(result.proposal_evidence);
  const capture = object(result.capture_plan);
  const captureTitle = string(capture.title);
  const operation = string(capture.operation);
  const workloadNotice = string(result.workload_notice);
  const archivedProposal = result.archived_proposal_excluded === true;
  const traceableOperation =
    operation === "mlxl3_clear_cache" && !archivedProposal;
  const reanalysis = object(result.legacy_reanalysis);
  const reanalysisId = string(reanalysis.investigation_id);
  const previousReportId = string(item.reanalyzed_report_id);
  const originalComparisons = list(reanalysis.comparisons).map(object);
  const baselineLabel = string(result.baseline_label, "Measured baseline");
  const metrics = list(result.baseline_metrics)
    .map(object)
    .flatMap((row) => {
      const value = number(row.value);
      return value === undefined || !string(row.label)
        ? []
        : [{ label: string(row.label), value, unit: string(row.unit) }];
    });
  const observed = list(result.observed).filter(
    (line): line is string => typeof line === "string" && Boolean(line),
  );
  const benchmarks = list(result.prior_benchmarks).map(object);
  const baselineId = string(result.baseline_id, string(item.run_id));
  const profilesLink = baselineId ? link("Runs", baselineId) + "/profiles" : "";
  const baselineStatus = string(
    baseline?.status,
    string(summary.baseline_status),
  );
  const baselineReason = string(
    baseline?.reason,
    string(summary.baseline_reason),
  );
  const progress = object(item.research_progress);
  const checked = number(object(progress.work).completed);
  const checks = number(object(progress.work).total);

  async function copyBrief() {
    try {
      await navigator.clipboard.writeText(brief);
      setCopy({ path, status: "copied" });
    } catch {
      setCopy({ path, status: "manual" });
      manualCopy.current?.select();
    }
  }

  return (
    <section className="panel optimization-result" aria-label={heading}>
      <header className="optimization-result-header">
        <div>
          <h2>{heading}</h2>
          <p className="note">{title(item)}</p>
          {previousReportId && (
            <a className="text-action" href={link("Setup", previousReportId)}>
              Open original report
            </a>
          )}
        </div>
        <div className="optimization-report-actions">
          {brief && (
            <button type="button" className="primary" onClick={copyBrief}>
              <Copy size={16} aria-hidden />
              Copy experiment brief
            </button>
          )}
          {hasReport && (
            <a className="secondary" href={root} download={filename + ".md"}>
              <Download size={16} aria-hidden />
              {archivedProposal
                ? "Download original Markdown report"
                : "Download Markdown report"}
            </a>
          )}
        </div>
      </header>
      {brief && (
        <div className="optimization-copy-feedback" data-visible={!!copyStatus}>
          <span role="status">
            {copyStatus === "copied"
              ? "Experiment brief copied."
              : copyStatus === "manual"
                ? "Copy the selected text."
                : ""}
          </span>
          {copyStatus === "manual" && (
            <textarea
              ref={manualCopy}
              aria-label="Experiment brief"
              readOnly
              value={brief}
              rows={6}
            />
          )}
        </div>
      )}
      {ready && (headline || observed.length > 0 || metrics.length > 0) && (
        <div
          className="optimization-result-body"
          data-metrics={!!metrics.length}
        >
          {headline && (
            <section
              className="optimization-recommendation"
              aria-label="Recommendation"
            >
              {proposed && (
                <p className="optimization-label optimization-label-proposed">
                  Proposed
                </p>
              )}
              <h3>{headline}</h3>
              {string(proposalEvidence.measurement) && (
                <p className="proposal-evidence">
                  {string(proposalEvidence.measurement)}
                  {!captureTitle && (
                    <> · {string(proposalEvidence.attribution)}</>
                  )}
                </p>
              )}
              {workloadNotice && <p className="note">{workloadNotice}</p>}
              {archivedProposal &&
                (reanalysisId ? (
                  <a className="text-action" href={link("Setup", reanalysisId)}>
                    Open reanalysis
                  </a>
                ) : reanalysis.available === true ? (
                  <ActionForm
                    button="Reanalyze saved measurement"
                    onRun={async (_, key) => {
                      const next = await submit<Entry>(
                        path + "/research/reuse",
                        {},
                        key,
                      );
                      await refresh();
                      location.hash = link("Setup", next.id);
                    }}
                  >
                    <p className="note">
                      Generate a new report from this recorded baseline.
                    </p>
                  </ActionForm>
                ) : (
                  string(reanalysis.reason) && (
                    <p className="note">{string(reanalysis.reason)}</p>
                  )
                ))}
              {why && <p>{why}</p>}
              {captureTitle && (
                <div className="optimization-test-plan">
                  <h4>{captureTitle}</h4>
                  <p>{string(capture.finding)}</p>
                  <p>{string(capture.instruction)}</p>
                  {traceableOperation && <OperationTrace path={path} />}
                </div>
              )}
              {proposed && proposed !== headline && <p>{proposed}</p>}
              {profilesLink &&
                proposed &&
                baselineLabel !== "Simulated baseline" && (
                  <>
                    {proposalEvidence.profile_available === true && (
                      <ActionForm
                        button="Capture CPU profile"
                        secondary
                        onRun={async (_, key) => {
                          await submit(
                            "/profiles",
                            { run_id: baselineId, phase: "process" },
                            key,
                          );
                          location.hash = profilesLink;
                        }}
                      >
                        <p className="note">
                          Sample CPU stacks on a fresh replay
                          {operation && (
                            <>
                              {" "}
                              and look for <code>{operation}</code>
                            </>
                          )}
                          .
                          {traceableOperation &&
                            " The operation trace records call counts."}
                        </p>
                      </ActionForm>
                    )}
                    <a className="text-action" href={profilesLink}>
                      Open baseline profiles
                    </a>
                  </>
                )}
              {how && (
                <details className="plan-options">
                  <summary>How to test the change</summary>
                  <p>{how}</p>
                </details>
              )}
              {!proposed && baselineId && (
                <a className="text-action" href={link("Runs", baselineId)}>
                  View baseline
                </a>
              )}
            </section>
          )}
          {metrics.length > 0 && (
            <section
              className="optimization-metrics"
              aria-label={baselineLabel}
            >
              <h3 className="optimization-label">{baselineLabel}</h3>
              <dl>
                {metrics.map(({ label, value, unit }) => (
                  <div key={label}>
                    <dt>{label}</dt>
                    <dd>
                      {value.toLocaleString("en-US", {
                        maximumFractionDigits: 1,
                      })}{" "}
                      <small>{unit}</small>
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
          {!metrics.length && observed.length > 0 && (
            <section className="optimization-observed">
              <h3 className="optimization-label">Observed</h3>
              <ul>
                {observed.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </section>
          )}
        </div>
      )}
      {hasReport && ready && !archivedProposal && (
        <ReportVerification path={path} hasProposal={!!proposed} />
      )}
      {archivedProposal && originalComparisons.length > 0 && (
        <details className="disclosure benchmark-history">
          <summary>
            <ChevronRight size={14} aria-hidden /> Comparisons for the original
            proposal ({originalComparisons.length})
          </summary>
          <ul>
            {originalComparisons.map((comparison) => {
              const id = string(comparison.id);
              return (
                <li key={id}>
                  <a className="text-action" href={link("Experiments", id)}>
                    {string(comparison.name)}
                  </a>
                  <p className="note">{readable(string(comparison.outcome))}</p>
                </li>
              );
            })}
          </ul>
        </details>
      )}
      {benchmarks.length > 0 && (
        <details className="disclosure benchmark-history">
          <summary>
            <ChevronRight size={14} aria-hidden /> Prior benchmarks (
            {benchmarks.length})
          </summary>
          <ul>
            {benchmarks.map((benchmark) => {
              const id = string(benchmark.id);
              const conditions = list(benchmark.conditions).map(object);
              const recorded = list(benchmark.measurements).length > 0;
              return (
                <li key={id}>
                  <h3>{string(benchmark.title)}</h3>
                  <p className="note">
                    <strong>{readable(string(benchmark.outcome))}</strong> ·{" "}
                    {string(benchmark.condition)}
                  </p>
                  {conditions.length > 0 && (
                    <BenchmarkConditions conditions={conditions.slice(0, 2)} />
                  )}
                  <BenchmarkMeasurements benchmark={benchmark} />
                  <p>{string(benchmark.summary)}</p>
                  <p className="note">{string(benchmark.validation)}</p>
                  {list(benchmark.unverified_conditions).length > 0 && (
                    <p className="note">
                      Unverified here ·{" "}
                      {list(benchmark.unverified_conditions).join(", ")}
                    </p>
                  )}
                  {benchmark.kind === "workspace" ? (
                    <a className="text-action" href={link("Experiments", id)}>
                      View experiment
                    </a>
                  ) : recorded || conditions.length > 2 ? (
                    <details className="plan-options">
                      <summary>
                        {recorded
                          ? "Measurements and protocol"
                          : "Other comparison conditions"}
                      </summary>
                      {conditions.length > 2 && (
                        <BenchmarkConditions conditions={conditions.slice(2)} />
                      )}
                      {string(benchmark.protocol) && (
                        <p className="note">{string(benchmark.protocol)}</p>
                      )}
                      {recorded && (
                        <a
                          className="text-action"
                          download={id + ".json"}
                          href={
                            "data:application/json;charset=utf-8," +
                            encodeURIComponent(
                              JSON.stringify(benchmark, null, 2),
                            )
                          }
                        >
                          Download benchmark record
                        </a>
                      )}
                    </details>
                  ) : (
                    <small className="note">{id}</small>
                  )}
                </li>
              );
            })}
          </ul>
        </details>
      )}
      {["failed", "cancelled", "interrupted"].includes(baselineStatus) && (
        <p className="optimization-baseline-note note">
          Baseline {baselineStatus}.{" "}
          {baselineReason || "Measurement evidence is incomplete."}
        </p>
      )}
      <details className="disclosure optimization-result-detail">
        <summary>
          <ChevronRight size={14} aria-hidden /> Evidence and report details
        </summary>
        {hasReport && (
          <ResearchCoverage
            result={result}
            fallbackSources={number(summary.source_count)}
          />
        )}
        {metrics.length > 0 && observed.length > 0 && (
          <section
            className="optimization-detail-observed"
            aria-label="Observed"
          >
            <h3 className="optimization-label">Observed</h3>
            <ul>
              {observed.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </section>
        )}
        <Properties
          value={{
            commit: summary.commit,
            profile: summary.profile,
            optimization_records: number(summary.inventory_count),
            hypotheses: number(summary.hypothesis_count),
            ...(partial &&
              typeof progress.label === "string" && {
                last_checkpoint: progress.label,
              }),
            ...(partial &&
              checked !== undefined &&
              checks !== undefined && {
                checks_completed: `${checked} of ${checks}`,
              }),
          }}
        />
        {list(summary.limitations).length > 0 && (
          <Details label="Limitations" value={summary.limitations} />
        )}
        <div className="optimization-detail-links">
          {baselineId && (
            <a className="text-action" href={link("Runs", baselineId)}>
              View baseline
            </a>
          )}
          {typeof item.engine_id === "string" && (
            <a className="text-action" href={link("Evidence", item.engine_id)}>
              Inspect evidence
            </a>
          )}
          {hasReport && (
            <a
              className="text-action"
              href={root + "?format=json"}
              download={filename + ".json"}
            >
              Download JSON
            </a>
          )}
        </div>
      </details>
    </section>
  );
}
