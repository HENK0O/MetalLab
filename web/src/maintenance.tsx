import { useState } from "react";
import { ActionForm, Empty, Properties, Section } from "./components";
import { link, object, request, string, submit } from "./api";
import type { Entry, ObjectData, Refresh } from "./api";

export function RecoveryInventory() {
  const [items, setItems] = useState<ObjectData[] | null>(null);
  return (
    <Section
      title="Recovery inventory"
      detail="Inspect registered snapshots, candidate worktrees, and interrupted setup."
    >
      <ActionForm
        secondary
        button="Inspect managed files"
        onRun={async () => {
          setItems(
            (await request<{ items: ObjectData[] }>("/maintenance/recovery"))
              .items,
          );
        }}
      />
      {items === null ? null : !items.length ? (
        <Empty title="No managed snapshots or worktrees" />
      ) : (
        items.map((item) => (
          <div
            key={string(item.candidate_id, string(item.snapshot_id))}
            className="padded"
          >
            <Properties value={item} />
            {typeof item.job_id === "string" && (
              <a href={link("Experiments", item.job_id)}>
                Review this experiment
              </a>
            )}
          </div>
        ))
      )}
    </Section>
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
