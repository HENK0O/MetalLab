import { useState } from "react";
import { ActionForm, Empty, Properties, Section } from "./components";
import { link, object, readable, request, submit } from "./api";
import type { Entry, ObjectData, Refresh } from "./api";

type SourceCopy = {
  snapshot_id: string;
  status: string;
  allocated_bytes: number;
  commit?: string;
  candidate_id?: string;
  job_id?: string | null;
  engines?: string[];
  can_preview_cleanup?: boolean;
};

type Recovery = {
  items: SourceCopy[];
  totals: { sources: number; artifacts: number; profiles: number };
};

function space(bytes: number) {
  if (bytes >= 1024 ** 3) return (bytes / 1024 ** 3).toFixed(2) + " GiB";
  if (bytes >= 1024 ** 2) return (bytes / 1024 ** 2).toFixed(1) + " MiB";
  if (bytes >= 1024) return (bytes / 1024).toFixed(1) + " KiB";
  return bytes + " B";
}

export function RecoveryInventory({ experiments }: { experiments: Entry[] }) {
  const [inventory, setInventory] = useState<Recovery | null>(null);
  async function load() {
    setInventory(await request<Recovery>("/maintenance/recovery"));
  }

  return (
    <Section
      title="Benchmark storage"
      detail="See local source copies by revision and preview files you can reclaim."
    >
      <ActionForm secondary button="Inspect managed files" onRun={load} />
      {inventory && (
        <>
          <div className="padded">
            <Properties
              value={{
                source_copies: space(inventory.totals.sources),
                reports_and_samples: space(inventory.totals.artifacts),
                cpu_profiles: space(inventory.totals.profiles),
              }}
            />
            <p className="note">
              Sizes estimate allocated file blocks. A source copy includes its
              candidate worktrees.
            </p>
          </div>
          {inventory.items.length ? (
            inventory.items.map((item) => {
              const experiment = experiments.find(
                (row) => row.id === item.job_id,
              );
              const revision =
                item.commit ??
                inventory.items.find(
                  (row) =>
                    !row.candidate_id && row.snapshot_id === item.snapshot_id,
                )?.commit;
              return (
                <article
                  key={item.candidate_id ?? item.snapshot_id}
                  className="padded evidence-row"
                >
                  <div className="row-between">
                    <strong>
                      {item.candidate_id
                        ? "Candidate worktree"
                        : item.engines?.join(", ") || "Source copy"}
                      {revision && (
                        <>
                          {" "}
                          · <code>{revision.slice(0, 12)}</code>
                        </>
                      )}
                    </strong>
                    <span>{space(item.allocated_bytes)}</span>
                  </div>
                  <p className="note">
                    {item.engines?.length
                      ? "Used by a registered engine."
                      : readable(item.status)}
                  </p>
                  {item.can_preview_cleanup && (
                    <UnusedCopyCleanup copy={item} refresh={load} />
                  )}
                  {experiment && item.status === "registered candidate" && (
                    <CandidateCleanup
                      experiment={experiment}
                      removed={false}
                      refresh={load}
                    />
                  )}
                  {item.job_id && !experiment && (
                    <a href={link("Experiments", item.job_id)}>
                      Review this experiment
                    </a>
                  )}
                </article>
              );
            })
          ) : (
            <Empty title="No managed snapshots or worktrees" />
          )}
        </>
      )}
    </Section>
  );
}

function UnusedCopyCleanup({
  copy,
  refresh,
}: {
  copy: SourceCopy;
  refresh: Refresh;
}) {
  const route =
    "/maintenance/snapshots/" +
    encodeURIComponent(copy.snapshot_id) +
    "/cleanup";
  const [preview, setPreview] = useState<{
    preview_key: string;
    allocated_bytes: number;
  }>();
  return (
    <details className="disclosure">
      <summary>Unused source copy</summary>
      <ActionForm
        secondary
        button="Preview source cleanup"
        onRun={async (_, key) => {
          setPreview(await submit(route, { confirm: false }, key));
        }}
      />
      {preview && (
        <div className="cleanup-confirm">
          <ActionForm
            button="Remove unused source copy"
            onRun={async (_, key) => {
              await submit(
                route,
                { confirm: true, preview_key: preview.preview_key },
                key,
              );
              await refresh();
            }}
          >
            <p>
              Remove the unused copy of this revision and reclaim about{" "}
              {space(preview.allocated_bytes)}?
            </p>
          </ActionForm>
          <button
            type="button"
            className="secondary"
            onClick={() => setPreview(undefined)}
          >
            Keep source copy
          </button>
        </div>
      )}
    </details>
  );
}

export function CandidateCleanup({
  experiment,
  removed,
  refresh,
}: {
  experiment: Entry;
  removed: boolean;
  refresh: Refresh;
}) {
  const [preview, setPreview] = useState<ObjectData | null>(null);
  const route = "/maintenance/cleanup/" + encodeURIComponent(experiment.id);
  if (
    removed ||
    preview?.status === "removed" ||
    preview?.status === "already absent"
  )
    return (
      <p className="padded note">
        The candidate worktree has been removed. The patch and experiment
        history remain available.
      </p>
    );
  return (
    <details className="disclosure">
      <summary>Candidate worktree cleanup</summary>
      <ActionForm
        secondary
        button="Preview cleanup"
        onRun={async (_, key) => {
          setPreview(await submit<ObjectData>(route, { confirm: false }, key));
        }}
      />
      {preview && (
        <div className="padded">
          <Properties
            value={{
              experiment: experiment.id,
              registered_paths: preview.paths,
              bytes: preview.bytes,
              patch_sha256: preview.patch_sha256,
            }}
          />
          {preview.status === "preview" &&
            preview.job_id === experiment.id &&
            preview.patch_sha256 === object(experiment.review).sha256 && (
              <div className="cleanup-confirm">
                <ActionForm
                  button="Confirm worktree removal"
                  onRun={async (_, key) => {
                    setPreview(
                      await submit<ObjectData>(route, { confirm: true }, key),
                    );
                    await refresh();
                  }}
                >
                  <p>
                    Remove the listed candidate worktree for this experiment?
                  </p>
                </ActionForm>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => setPreview(null)}
                >
                  Keep worktree
                </button>
              </div>
            )}
        </div>
      )}
    </details>
  );
}
