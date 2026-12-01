import { useEffect, useState } from "react";
import { ActionForm, Tag } from "./components";
import { apiRoot, errorText, link, request, submit } from "./api";

type TraceStatus = {
  available: boolean;
  reason: string | null;
  setup_patch: boolean;
  trace_commit: string | null;
  job: { id: string; state: string; reason: string | null } | null;
  result: {
    calls: number;
    wall_ns: number;
    window_ns: number;
    artifact_id: string;
    trace_commit: string;
  } | null;
};

const working = new Set(["queued", "preparing", "running", "validating"]);
const milliseconds = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 3,
});

export function OperationTrace({ path }: { path: string }) {
  const route = path + "/operation-trace";
  const [loaded, setLoaded] = useState<{ route: string; value: TraceStatus }>();
  const [error, setError] = useState("");
  const state = loaded?.route === route ? loaded.value : undefined;
  const job = state?.job;
  const active = job ? working.has(job.state) : false;

  useEffect(() => {
    const controller = new AbortController();
    async function refresh() {
      try {
        const value = await request<TraceStatus>(route, {
          signal: controller.signal,
        });
        if (!controller.signal.aborted) {
          setLoaded({ route, value });
          setError("");
        }
      } catch (cause) {
        if (!controller.signal.aborted) setError(errorText(cause));
      }
    }
    void refresh();
    const timer = active ? window.setInterval(refresh, 1800) : undefined;
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [route, active]);

  const result = state?.result;
  return (
    <section className="operation-trace" aria-label="Allocator execution trace">
      {state?.available && !active && (
        <ActionForm
          secondary
          button={result ? "Record again" : "Measure cache clears"}
          onRun={async (_, key) => {
            const value = await submit<TraceStatus>(route, {}, key);
            setLoaded({ route, value });
          }}
        >
          <p className="note">
            Replays this request once with its saved settings and checks the
            output before showing counts.
          </p>
        </ActionForm>
      )}
      {active && job && (
        <ActionForm
          secondary
          button="Cancel trace"
          onRun={async (_, key) => {
            await submit(
              "/jobs/" + encodeURIComponent(job.id) + "/cancel",
              {},
              key,
            );
          }}
        >
          <p role="status">
            {job.state === "queued"
              ? "Trace queued."
              : "Measuring cache clears…"}
          </p>
        </ActionForm>
      )}
      {error && <p role="alert">{error}</p>}
      {job && !active && job.state !== "completed" && job.reason && (
        <p className="note" role="status">
          {job.reason}
        </p>
      )}
      {result && (
        <div className="operation-trace-result">
          <div className="row-between">
            <strong>
              {result.calls} {result.calls === 1 ? "call" : "calls"} between
              output tokens
            </strong>
            <Tag value="Output matched" />
          </div>
          <p>
            {milliseconds.format(result.wall_ns / 1e6)} ms cumulative host time
            over {milliseconds.format(result.window_ns / 1e6)} ms of decoding.
          </p>
          {result.calls === 0 && (
            <p>Drop this cache-clear proposal for the recorded request.</p>
          )}
          <a
            className="text-action"
            href={
              apiRoot + "/artifacts/" + encodeURIComponent(result.artifact_id)
            }
            download
          >
            Download operation trace
          </a>
        </div>
      )}
      {state && !state.available && (
        <div>
          <p className="note">{state.reason}</p>
          {state.setup_patch && (
            <details className="disclosure">
              <summary>Set up the trace build</summary>
              <p>
                Apply the cache trace patch to the matching MLXL3 checkout.
                Build with the <code>mlx,chat</code> features and register that
                executable in <a href={link("Setup")}>Setup</a>.
              </p>
              <a
                className="text-action"
                href={apiRoot + "/operation-trace/mlxl3-cache.patch"}
                download
              >
                Download the cache trace patch
              </a>
            </details>
          )}
        </div>
      )}
    </section>
  );
}
