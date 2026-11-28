import { ChevronRight } from "lucide-react";
import { Reference } from "./components";
import { list, object, string } from "./api";
import type { ObjectData } from "./api";

function counted(value: unknown, singular: string, plural: string) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0
    ? value.toLocaleString("en-US") + " " + (value === 1 ? singular : plural)
    : undefined;
}

const referenceKinds = new Map([
  ["code", "Code"],
  ["test", "Test"],
  ["counterevidence", "Counterevidence"],
  ["public", "Public source"],
]);

export function ResearchCoverage({
  result,
  fallbackSources,
}: {
  result: ObjectData;
  fallbackSources?: number;
}) {
  const coverage = object(result.coverage);
  const metrics = [
    counted(coverage.source_files, "source file", "source files"),
    counted(coverage.test_files, "test file", "test files"),
    counted(
      coverage.mechanisms_compared,
      "mechanism compared",
      "mechanisms compared",
    ),
    counted(coverage.paths_compared, "path compared", "paths compared"),
    ...(coverage.public_enabled === false
      ? ["Public search was off"]
      : [
          counted(coverage.public_queries, "public query", "public queries"),
          counted(
            coverage.public_sources ?? fallbackSources,
            "public source",
            "public sources",
          ),
        ]),
  ].filter((label): label is string => !!label);
  const references = list(result.references)
    .map(object)
    .filter((ref) => string(ref.label) && referenceKinds.has(string(ref.kind)));
  if (!metrics.length && !references.length) return null;
  return (
    <section className="research-coverage" aria-label="Research coverage">
      <h3>Research coverage</h3>
      {metrics.length > 0 && (
        <ul className="coverage-metrics">
          {metrics.map((label) => (
            <li key={label}>{label}</li>
          ))}
        </ul>
      )}
      {references.length > 0 && (
        <details className="disclosure proposal-sources">
          <summary>
            <ChevronRight size={14} aria-hidden /> Sources behind this proposal
          </summary>
          <ul>
            {references.map((ref, index) => (
              <li key={index}>
                <span className="reference-kind">
                  {referenceKinds.get(string(ref.kind))}
                </span>
                <div>
                  <Reference value={ref.url} label={string(ref.label)} />
                  {string(ref.note) && <p>{string(ref.note)}</p>}
                </div>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
