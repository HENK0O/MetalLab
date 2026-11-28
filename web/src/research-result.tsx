import { useEffect, useState } from "react";
import { ChevronRight, Download } from "lucide-react";
import { Details, Properties } from "./components";
import { ResearchCoverage } from "./research-coverage";
import {
  apiRoot,
  link,
  list,
  number,
  object,
  request,
  string,
  title,
} from "./api";
import type { Entry, ObjectData } from "./api";
import "./research-result.css";

export function ResearchResult({
  item,
  baseline,
}: {
  item: Entry;
  baseline?: Entry;
}) {
  const summary = object(item.research_summary);
  const embedded = object(summary.result_summary);
  const hasEmbedded = Boolean(string(embedded.headline));
  const hasReport = Boolean(item.report_id);
  const path = "/investigations/" + encodeURIComponent(item.id);
  const [legacy, setLegacy] = useState<{ path: string; summary: ObjectData }>();

  useEffect(() => {
    if (!hasReport || hasEmbedded) return;
    const controller = new AbortController();
    request<ObjectData>(path + "/summary", { signal: controller.signal })
      .then((value) => {
        if (!controller.signal.aborted) setLegacy({ path, summary: value });
      })
      .catch(() => {
        // Older results can still show the title saved with the report.
        if (!controller.signal.aborted) setLegacy({ path, summary: {} });
      });
    return () => controller.abort();
  }, [path, hasReport, hasEmbedded]);

  const result = hasEmbedded
    ? embedded
    : legacy?.path === path
      ? legacy.summary
      : {};
  const ready = hasEmbedded || legacy?.path === path;
  const partial = item.report_status === "partial" || item.status === "stopped";
  const heading = partial
    ? "Partial optimization report"
    : "Optimization report";
  const root = apiRoot + path + "/report";
  const filename =
    "metallab-optimization-" + item.id + (partial ? "-partial" : "");
  const headline = string(
    result.headline,
    string(object(list(summary.top_hypotheses)[0]).title),
  );
  const proposed = string(result.proposed);
  const why = string(result.why);
  const how = string(result.how_to_test);
  const observed = list(result.observed).filter(
    (line): line is string => typeof line === "string" && Boolean(line),
  );
  const baselineId = string(result.baseline_id, string(item.run_id));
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

  return (
    <section className="panel optimization-result" aria-label={heading}>
      <header className="optimization-result-header">
        <div>
          <h2>{heading}</h2>
          <p className="note">{title(item)}</p>
        </div>
        {hasReport && (
          <a className="primary" href={root} download={filename + ".md"}>
            <Download size={16} aria-hidden />
            Download Markdown report
          </a>
        )}
      </header>
      {ready && (headline || observed.length > 0) && (
        <div className="optimization-result-body">
          {headline && (
            <section
              className="optimization-recommendation"
              aria-label="Recommendation"
            >
              {(proposed || (!hasEmbedded && !string(result.headline))) && (
                <p className="optimization-label optimization-label-proposed">
                  Proposed
                </p>
              )}
              <h3>{headline}</h3>
              {proposed && proposed !== headline && <p>{proposed}</p>}
              {why && <p>{why}</p>}
              {how && (
                <div className="optimization-test-plan">
                  <h4>How to test</h4>
                  <p>{how}</p>
                </div>
              )}
            </section>
          )}
          {observed.length > 0 && (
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
      {hasReport && (
        <ResearchCoverage
          result={result}
          fallbackSources={number(summary.source_count)}
        />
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
