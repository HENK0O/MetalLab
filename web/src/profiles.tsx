import { useState } from "react";
import { Download } from "lucide-react";
import {
  ActionForm,
  DataTable,
  Empty,
  Properties,
  Section,
  Tag,
  displayDate,
} from "./components";
import { apiRoot, list, number, object, readable, string, submit } from "./api";
import type { Entry, Refresh } from "./api";

const phases = [
  "unknown",
  "load",
  "prefill",
  "decode",
  "generation",
  "process",
];
const methods: Record<string, string> = {
  "xctrace-xml": "Instruments XML",
  "instruments-bundle": "Instruments recording",
  "macos-sample": "macOS CPU sample",
};

function ProfileRecord({ profile }: { profile: Entry }) {
  const capture = object(profile.capture),
    spans = list(capture.spans).map(object);
  const method = string(capture.method);
  return (
    <article className="evidence-row">
      <div className="row-between">
        <div>
          <h3>
            {methods[method] ?? (profile.path ? "Trace import" : "CPU sample")}
          </h3>
          <p className="note">
            {displayDate(profile.created_at)} ·{" "}
            {readable(string(capture.phase ?? profile.phase, "unknown"))} phase
          </p>
        </div>
        <Tag value={profile.status} />
      </div>
      {method ? (
        <>
          <Properties
            value={{
              sha256: capture.sha256,
              bytes: capture.size,
              coverage: capture.coverage,
              timing_scope: capture.timing_scope,
            }}
          />
          {spans.length > 0 && (
            <details className="disclosure">
              <summary>Trace spans ({spans.length})</summary>
              <DataTable
                label="Trace spans"
                rows={spans}
                rowKey={(r) => string(r.reference)}
                columns={[
                  {
                    label: "Reference",
                    sort: (r) => string(r.reference),
                    cell: (r) => <code>{string(r.reference)}</code>,
                  },
                  {
                    label: "Start (ns)",
                    sort: (r) => number(r.start_ns) ?? -1,
                    cell: (r) => number(r.start_ns) ?? "Unavailable",
                  },
                  {
                    label: "Duration (ns)",
                    sort: (r) => number(r.duration_ns) ?? -1,
                    cell: (r) => number(r.duration_ns) ?? "Unavailable",
                  },
                  {
                    label: "Byte offset",
                    sort: (r) => number(r.byte_offset) ?? -1,
                    cell: (r) => number(r.byte_offset) ?? "Unavailable",
                  },
                ]}
              />
            </details>
          )}
          <a
            className="text-action"
            href={
              apiRoot +
              "/profiles/" +
              encodeURIComponent(profile.id) +
              "/download"
            }
            download
          >
            <Download size={14} aria-hidden />
            Download original capture
          </a>
        </>
      ) : (
        <p className="note">
          {string(profile.reason, "Waiting for the profiling job.")}
        </p>
      )}
    </article>
  );
}
export function Profiles({
  run,
  profiles,
  refresh,
  engineArchived = false,
}: {
  run: Entry;
  profiles: Entry[];
  refresh: Refresh;
  engineArchived?: boolean;
}) {
  const [mode, setMode] = useState("import");
  const ready = run.status === "completed";
  const native = run.fixture === false && !engineArchived;
  return (
    <>
      <Section
        title="Supplemental profiling"
        detail="Collect a separate diagnostic capture for this baseline. Benchmark scores use the original timing samples."
      >
        <ActionForm
          button={mode === "import" ? "Import trace" : "Capture CPU sample"}
          disabled={!ready || (mode === "cpu" && !native)}
          success="Profiling job queued"
          onRun={async (d, key) => {
            await submit(
              "/profiles",
              {
                run_id: run.id,
                ...(mode === "import"
                  ? { path: d.get("path"), phase: d.get("phase") }
                  : { phase: "process" }),
              },
              key,
            );
            await refresh();
          }}
        >
          <div className="fields">
            <label>
              Profile source
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="import">Local trace or sample</option>
                <option disabled={!native} value="cpu">
                  Record a native CPU sample
                </option>
              </select>
            </label>
            {mode === "import" && (
              <label>
                Associated phase
                <select name="phase">
                  {phases.map((p) => (
                    <option value={p} key={p}>
                      {readable(p)}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
          {mode === "import" ? (
            <label>
              Trace path
              <input
                name="path"
                required
                maxLength={4096}
                placeholder="/path/to/recording.xml"
              />
              <span className="note">
                Choose an Instruments .trace bundle, xctrace XML, or macOS
                sample report.
              </span>
            </label>
          ) : (
            <p className="note">
              Run the registered native workload again to sample the engine
              process.
            </p>
          )}
          {!ready && (
            <p className="note">
              Select a completed baseline to collect a profile.
            </p>
          )}
          {!native && (
            <p className="note">
              Recording a CPU sample requires a native engine baseline.
            </p>
          )}
        </ActionForm>
      </Section>
      <Section title="Run profiles">
        {profiles.length ? (
          profiles.map((p) => <ProfileRecord key={p.id} profile={p} />)
        ) : (
          <Empty title="No profiles attached" />
        )}
      </Section>
    </>
  );
}
