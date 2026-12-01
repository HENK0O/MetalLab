import { useEffect, useState } from "react";
import { ChevronRight, Download } from "lucide-react";
import { ActionForm, Tag } from "./components";
import {
  apiRoot,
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

type BuildChanges = {
  paths: string[];
  total: number;
  proposal_path: string | null;
  touches_proposal: boolean | null;
};
type ProposalLink = {
  state: "target_changed" | "target_unchanged" | "settings_only" | "unknown";
  path?: string | null;
};

type Engine = { id: string; name: string; commit?: string | null };
type RegisteredBuild = Engine & {
  compatible: boolean;
  reasons: string[];
  changes?: BuildChanges | null;
  proposal_link?: ProposalLink | null;
};

type Mode = "check" | "confirmation";
type Setting =
  { key: "mtp_depth"; value: number } | { key: "mtp"; value: false };
type Target = { candidate_engine_id: string } | { setting: Setting };
type Cost = { loads: number; seconds: number | null };
type Estimate = { full: Cost; check: Cost; based_on?: string | null };
type QuickCheck = {
  state: "passed" | "failed" | "unverified";
  message: string;
  candidate: Engine;
  cases?: { case: "primary" | "held-out"; state: QuickCheck["state"] }[];
  setting?: Setting | null;
  proposal_link?: ProposalLink | null;
  raw_artifact_id?: string | null;
};
type StartBenchmark = (
  target: Target,
  mode: Mode,
  key: string,
) => Promise<void>;

type GuidedState = VerificationState & {
  reference?: Engine | null;
  candidates?: Engine[];
  builds?: RegisteredBuild[];
  estimate?: Estimate | null;
  check?: QuickCheck | null;
  settings?: {
    key: "mtp_depth";
    current: number;
    values: number[];
    can_disable_mtp?: boolean;
  } | null;
  comparison?:
    | (Entry & {
        proposal_link?: ProposalLink | null;
        setting?: Setting | null;
      })
    | null;
  job?: {
    id: string;
    state: string;
    candidate?: Engine;
    mode?: Mode;
    setting?: Setting | null;
    proposal_link?: ProposalLink | null;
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

function EngineLabel({ engine }: { engine: Engine }) {
  return (
    <>
      <strong>{engine.name}</strong>
      {engine.commit && (
        <>
          {" "}
          · <code>{engine.commit.slice(0, 12)}</code>
        </>
      )}
    </>
  );
}

function DownloadEvidence({
  artifact,
  label,
}: {
  artifact: string;
  label: string;
}) {
  return (
    <a
      href={apiRoot + "/artifacts/" + encodeURIComponent(artifact)}
      className="text-action"
      download
    >
      <Download size={14} aria-hidden /> {label}
    </a>
  );
}

function ChangedFiles({
  changes,
  describeProposal = true,
}: {
  changes: BuildChanges;
  describeProposal?: boolean;
}) {
  const {
    paths,
    total,
    proposal_path: proposal,
    touches_proposal: touches,
  } = changes;
  return (
    <>
      {proposal && describeProposal && (
        <p className="note">
          Proposed file <code>{proposal}</code>{" "}
          {touches === null
            ? "could not be checked in this diff."
            : touches
              ? "is included in this diff."
              : "is absent from this diff."}
        </p>
      )}
      {total > 0 ? (
        <details className="plan-options verification-changes">
          <summary>
            {total} changed {total === 1 ? "file" : "files"}
          </summary>
          <ul>
            {paths.map((path) => (
              <li key={path}>
                <code>{path}</code>
              </li>
            ))}
          </ul>
          {total > paths.length && (
            <p className="note">
              Showing {paths.length} of {total} files.
            </p>
          )}
        </details>
      ) : (
        <p className="note">The revisions have identical file trees.</p>
      )}
    </>
  );
}

function proposalLink(
  builds: RegisteredBuild[],
  engine?: Engine,
  setting?: Setting | null,
): ProposalLink | undefined {
  if (setting) return { state: "settings_only" };
  const build =
    engine &&
    builds.find(
      ({ id, commit }) => id === engine.id && commit === engine.commit,
    );
  if (build?.proposal_link) return build.proposal_link;
  const changes = build?.changes;
  if (!changes) return undefined;
  return {
    state:
      changes.touches_proposal === null
        ? "unknown"
        : changes.touches_proposal
          ? "target_changed"
          : "target_unchanged",
    path: changes.proposal_path,
  };
}

function readinessLabel(check?: QuickCheck) {
  if (check?.state === "passed") return "Settings and output matched";
  if (check?.state === "failed") return "Output check failed";
  if (check?.state === "unverified") return "Output parity unverified";
  return "Quick check pending";
}

function ProposalStatus({ link }: { link?: ProposalLink | null }) {
  return (
    <div>
      <dt>Link to proposal</dt>
      <dd>
        <strong>
          {link?.state === "target_unchanged"
            ? "Target file unchanged"
            : link?.state === "settings_only"
              ? "Settings-only comparison"
              : "Unconfirmed"}
        </strong>
        <span>
          {link?.state === "target_unchanged" ? (
            <>
              Proposed file <code>{link.path}</code> is absent from this diff.
            </>
          ) : link?.state === "target_changed" ? (
            <>
              <code>{link.path}</code> changed. Review the diff for the proposed
              change.
            </>
          ) : link?.state === "settings_only" ? (
            "This run changes an MTP setting on the reference revision."
          ) : (
            "Diff evidence is unavailable."
          )}
        </span>
      </dd>
    </div>
  );
}

function sameSetting(
  checked: Setting | null | undefined,
  target: Setting | undefined,
) {
  return checked?.key === target?.key && checked?.value === target?.value;
}

function settingChoice(setting?: Setting | null) {
  return setting?.key === "mtp" ? "off" : String(setting?.value ?? "");
}

function RegisteredBuilds({
  builds,
  selected,
  open,
}: {
  builds: RegisteredBuild[];
  selected: string;
  open: boolean;
}) {
  return (
    <details
      className="plan-options verification-builds"
      open={open || builds.every((build) => !build.compatible) || undefined}
    >
      <summary>Registered builds ({builds.length})</summary>
      <ul className="verification-build-list">
        {builds.map((build) => (
          <li key={build.id}>
            <div className="comparison-result-heading">
              <span>
                <EngineLabel engine={build} />
              </span>
              <Tag value={build.compatible ? "Compatible" : "Incompatible"} />
            </div>
            {build.reasons.map((reason) => (
              <p className="note" key={reason}>
                {reason}
              </p>
            ))}
            {build.compatible && !build.reasons.length && (
              <p className="note">Matches the report’s runtime requirements.</p>
            )}
            {build.id !== selected &&
              (build.changes ? (
                <ChangedFiles changes={build.changes} />
              ) : (
                <p className="note">
                  Changed files are unavailable for these revisions.
                </p>
              ))}
          </li>
        ))}
      </ul>
    </details>
  );
}

function costLabel({ loads, seconds }: Cost) {
  const elapsed =
    seconds === null
      ? "duration unavailable"
      : seconds < 60
        ? `about ${Math.max(1, Math.round(seconds))} seconds`
        : `about ${new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 }).format(seconds / 60)} min`;
  return `${loads} model loads · ${elapsed}`;
}

function BenchmarkActions({
  target,
  estimate,
  check,
  link,
  existingComparison,
  starting,
  onStart,
}: {
  target: Target | null;
  estimate?: Estimate | null;
  check?: QuickCheck;
  link?: ProposalLink;
  existingComparison?: boolean;
  starting: boolean;
  onStart: StartBenchmark;
}) {
  const checked = check?.state === "passed";
  function run(mode: Mode) {
    return async (_: FormData, key: string) => {
      if (target) await onStart(target, mode, key);
    };
  }
  return (
    <>
      {target && (
        <dl
          className="verification-statuses"
          aria-label="Comparison readiness and proposal scope"
        >
          <div>
            <dt>Build readiness</dt>
            <dd>
              <strong>{readinessLabel(check)}</strong>
            </dd>
          </div>
          <ProposalStatus link={link} />
        </dl>
      )}
      <div className="verification-launch-actions">
        {estimate?.check && (
          <ActionForm
            button="Run quick check"
            pendingLabel="Starting quick check…"
            secondary={checked}
            disabled={!target || starting}
            onRun={run("check")}
          >
            <p>Quick check</p>
            <p className="note">
              {costLabel(estimate.check)}. Checks settings and output parity on
              both prompts.
            </p>
          </ActionForm>
        )}
        <ActionForm
          button={
            existingComparison
              ? "Run another paired benchmark"
              : "Run paired benchmark"
          }
          pendingLabel="Starting benchmark…"
          secondary={Boolean(estimate?.check) && !checked}
          disabled={!target || starting}
          onRun={run("confirmation")}
        >
          {estimate?.full && (
            <>
              <p>Full confirmation</p>
              <p className="note">
                {costLabel(estimate.full)}. Eight measured pairs per prompt,
                plus warm-ups.
              </p>
            </>
          )}
        </ActionForm>
      </div>
    </>
  );
}

function BenchmarkLaunch({
  native,
  starting,
  onStart,
  onRegister,
}: {
  native: GuidedState;
  starting: boolean;
  onStart: StartBenchmark;
  onRegister: (data: FormData, key: string) => Promise<string>;
}) {
  const [selected, setSelected] = useState(
    () => native.job?.candidate?.id ?? native.check?.candidate.id ?? "",
  );
  const [settingValue, setSettingValue] = useState(() =>
    settingChoice(native.job?.setting ?? native.check?.setting),
  );
  const [registered, setRegistered] = useState(false);
  const candidates = native.candidates ?? [];
  const builds = native.builds ?? [];
  const check = native.check ?? undefined;
  const selectedEngine =
    candidates.length === 1
      ? candidates[0]
      : candidates.find(({ id }) => id === selected);
  const selectedBuild = builds.find(({ id }) => id === selectedEngine?.id);
  const settings = native.settings;
  const value = Number(settingValue);
  const candidateSetting: Setting | undefined =
    settingValue === "off" && settings?.can_disable_mtp
      ? { key: "mtp", value: false }
      : settings?.values.includes(value)
        ? { key: settings.key, value }
        : undefined;
  const settingTarget = candidateSetting ? { setting: candidateSetting } : null;
  return (
    <>
      {native.reference && (
        <div className="verification-launch">
          <p>
            Reference engine <EngineLabel engine={native.reference} />
          </p>
          {candidates.length > 0 && (
            <>
              {candidates.length === 1 ? (
                <p>
                  Candidate engine <EngineLabel engine={candidates[0]} />
                </p>
              ) : (
                <label>
                  Candidate engine
                  <select
                    value={selectedEngine?.id ?? ""}
                    onChange={(event) => setSelected(event.target.value)}
                    disabled={starting}
                  >
                    <option value="" disabled>
                      Choose an engine variant
                    </option>
                    {candidates.map((engine) => (
                      <option key={engine.id} value={engine.id}>
                        {engine.name}
                        {engine.commit && ` · ${engine.commit.slice(0, 12)}`}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {selectedBuild &&
                (selectedBuild.changes ? (
                  <ChangedFiles
                    changes={selectedBuild.changes}
                    describeProposal={false}
                  />
                ) : (
                  <p className="note">
                    Changed files are unavailable for these revisions.
                  </p>
                ))}
              <p className="note">
                Each execution loads the model in a fresh process. Keep the same
                power source throughout.
              </p>
            </>
          )}
        </div>
      )}
      {native.reason && <p className="note">{native.reason}</p>}
      {builds.length > 0 && (
        <RegisteredBuilds
          builds={builds}
          selected={selectedEngine?.id ?? ""}
          open={registered}
        />
      )}
      {native.reference && (
        <details className="plan-options">
          <summary>Register a candidate build</summary>
          <div className="verification-launch">
            <p className="note">
              Build the candidate with the same dependencies as the reference.
              Enter a local checkout and an executable you trust to run.
            </p>
            <ActionForm
              button="Register MLXL3 build"
              pendingLabel="Inspecting the build…"
              success="Build registered. Review its compatibility in Registered builds."
              disabled={starting}
              secondary
              onRun={async (data, key) => {
                const id = await onRegister(data, key);
                setSelected(id);
                setRegistered(true);
              }}
            >
              <label>
                Local checkout path
                <input
                  name="path"
                  maxLength={4096}
                  required
                  placeholder="/path/to/checkout"
                />
              </label>
              <label>
                Git revision
                <input
                  name="revision"
                  maxLength={200}
                  required
                  defaultValue="HEAD"
                />
              </label>
              <label>
                MLXL3 executable path
                <input
                  name="executable"
                  maxLength={4096}
                  required
                  placeholder="/path/to/mlxl3"
                />
              </label>
            </ActionForm>
          </div>
        </details>
      )}
      {native.estimate?.based_on && (
        <p className="note">{native.estimate.based_on}</p>
      )}
      {native.available && candidates.length > 0 && (
        <BenchmarkActions
          key={selectedEngine?.id ?? ""}
          target={
            selectedEngine ? { candidate_engine_id: selectedEngine.id } : null
          }
          estimate={native.estimate}
          check={
            !check?.setting &&
            check?.candidate.id === selectedEngine?.id &&
            check?.candidate.commit === selectedEngine?.commit
              ? check
              : undefined
          }
          link={proposalLink(builds, selectedEngine)}
          existingComparison={Boolean(native.comparison)}
          starting={starting}
          onStart={onStart}
        />
      )}
      {native.available && settings && settings.values.length > 0 && (
        <details
          className="plan-options"
          open={
            Boolean(native.job?.setting || native.check?.setting) || undefined
          }
        >
          <summary>Advanced · compare settings on the same build</summary>
          <div className="verification-launch">
            <p className="note">
              The saved reference uses MTP at depth {settings.current}.
            </p>
            <label>
              Candidate MTP setting
              <select
                value={settingValue}
                onChange={(event) => setSettingValue(event.target.value)}
                disabled={starting}
              >
                <option value="" disabled>
                  Choose an MTP setting
                </option>
                {settings.values.map((depth) => (
                  <option key={depth} value={depth}>
                    Depth {depth}
                  </option>
                ))}
                {settings.can_disable_mtp && (
                  <option value="off">Disable MTP</option>
                )}
              </select>
            </label>
            <BenchmarkActions
              key={settingChoice(candidateSetting)}
              target={settingTarget}
              estimate={native.estimate}
              check={
                sameSetting(check?.setting, candidateSetting) &&
                candidateSetting
                  ? check
                  : undefined
              }
              link={{ state: "settings_only" }}
              starting={starting}
              onStart={onStart}
            />
          </div>
        </details>
      )}
    </>
  );
}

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
  link,
}: {
  comparison: Entry;
  guided?: boolean;
  link?: ProposalLink | null;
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
      {guided && (
        <dl className="verification-statuses">
          <ProposalStatus link={link} />
        </dl>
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
            <DownloadEvidence
              artifact={rawArtifact}
              label="Download raw sample evidence"
            />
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
  const [starting, setStarting] = useState(false);
  const external =
    verification?.route === route ? verification.value : undefined;
  const native = guided?.route === guidedRoute ? guided.value : undefined;
  const job = native?.job;
  const activeJobId = job && activeStates.has(job.state) ? job.id : undefined;
  const isActive = Boolean(activeJobId);
  const isCheck = job?.mode === "check";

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
  const check = native?.check;
  const builds = native?.builds ?? [];
  const resultCandidate = object(native?.comparison?.candidate);
  const resultLink =
    native?.comparison?.proposal_link ??
    proposalLink(
      builds,
      {
        id: string(resultCandidate.id),
        name: string(resultCandidate.name),
        commit: string(resultCandidate.commit),
      },
      native?.comparison?.setting,
    );
  const onlyExternalResult = Boolean(
    external?.comparison && !native?.comparison && !isActive,
  );
  async function startBenchmark(target: Target, mode: Mode, key: string) {
    setStarting(true);
    try {
      const value = await submit<GuidedState>(
        guidedRoute,
        { ...target, mode },
        key,
      );
      setPollError("");
      setGuided((previous) =>
        previous?.route === guidedRoute
          ? { route: guidedRoute, value }
          : previous,
      );
    } finally {
      setStarting(false);
    }
  }
  async function registerBuild(data: FormData, key: string) {
    const body = Object.fromEntries(
      ["path", "revision", "executable"].map((name) => [
        name,
        String(data.get(name) ?? "").trim(),
      ]),
    );
    setStarting(true);
    try {
      const engine = await submit<Entry>(
        "/engines",
        { adapter: "mlxl3", ...body },
        key,
      );
      const value = await request<GuidedState>(guidedRoute);
      setGuided((previous) =>
        previous?.route === guidedRoute
          ? { route: guidedRoute, value }
          : previous,
      );
      return engine.id;
    } finally {
      setStarting(false);
    }
  }
  return (
    <details
      className="disclosure report-verification"
      open={comparison || job ? true : undefined}
    >
      <summary>
        <ChevronRight size={14} aria-hidden />
        <span>
          {isActive
            ? isCheck
              ? "Quick check running"
              : "Paired benchmark running"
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
            {job.proposal_link && (
              <dl className="verification-statuses">
                <ProposalStatus link={job.proposal_link} />
              </dl>
            )}
            <div role="status">
              {job.candidate && (
                <p className="note">Candidate {job.candidate.name}</p>
              )}
              <p>
                {job.progress?.message ??
                  (isCheck
                    ? "Preparing the quick check…"
                    : "Preparing the paired benchmark…")}
              </p>
              {job.progress?.total !== undefined && job.progress.total > 0 && (
                <>
                  <progress
                    aria-label={
                      isCheck
                        ? "Quick check model loads completed"
                        : "Benchmark pairs completed"
                    }
                    max={job.progress.total}
                    value={job.progress.completed ?? 0}
                  />
                  <p className="note">
                    {job.progress.completed ?? 0} of {job.progress.total}{" "}
                    {isCheck ? "model loads" : "pairs"} completed
                  </p>
                </>
              )}
              {pollError && <p className="note">{pollError}</p>}
            </div>
            <ActionForm
              button={
                job.cancel_requested
                  ? "Cancellation requested"
                  : isCheck
                    ? "Cancel quick check"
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
                <p className="note">
                  {job.error ??
                    `${isCheck ? "Quick check" : "Benchmark"} ${job.state}.`}
                </p>
                {job.raw_artifact_id && (
                  <DownloadEvidence
                    artifact={job.raw_artifact_id}
                    label="Download partial sample evidence"
                  />
                )}
              </div>
            )}
            {check && (
              <section className="verification-quick-result" aria-live="polite">
                <div className="comparison-result-heading">
                  <h3>Quick check result</h3>
                </div>
                <p className="note">
                  Candidate <EngineLabel engine={check.candidate} />
                </p>
                <dl
                  className="verification-statuses"
                  aria-label="Quick check readiness and proposal scope"
                >
                  <div>
                    <dt>Build readiness</dt>
                    <dd>
                      <strong>{readinessLabel(check)}</strong>
                    </dd>
                  </div>
                  <ProposalStatus
                    link={
                      check.proposal_link ??
                      proposalLink(builds, check.candidate, check.setting)
                    }
                  />
                </dl>
                <p>{check.message}</p>
                {!!check.cases?.length && (
                  <p className="note">
                    {check.cases
                      .map(
                        (row) =>
                          `${row.case === "primary" ? "Primary" : "Held-out"} prompt ${row.state}`,
                      )
                      .join(" · ")}
                  </p>
                )}
                {check.raw_artifact_id && (
                  <DownloadEvidence
                    artifact={check.raw_artifact_id}
                    label="Download quick check evidence"
                  />
                )}
              </section>
            )}
            {native?.comparison && (
              <ComparisonResult
                comparison={native.comparison}
                guided
                link={resultLink}
              />
            )}
            {native && (
              <BenchmarkLaunch
                key={guidedRoute}
                native={native}
                starting={starting}
                onStart={startBenchmark}
                onRegister={registerBuild}
              />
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
