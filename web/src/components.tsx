import { useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import {
  ArrowDownUp,
  ArrowUpRight,
  ChevronRight,
  Download,
  FileJson2,
  Inbox,
  TriangleAlert,
  X,
} from "lucide-react";
import {
  apiRoot,
  errorText,
  object,
  readable,
  request,
  string,
  textValue,
  title,
} from "./api";
import type { Entry, ObjectData } from "./api";

export function Brand() {
  return (
    <span className="brand">
      <span className="brand-mark" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      MetalLab
    </span>
  );
}
export function Tag({ value }: { value: unknown }) {
  const label = string(value, "Unknown");
  const tone = /^(completed|active|validated improvement|running|ready)$/i.test(
    label,
  )
    ? "positive"
    : /fail|interrupt|cancel|regression/i.test(label)
      ? "negative"
      : /paus|incomplete|inconclusive|pending|queued|prepar|provisional/i.test(
            label,
          )
        ? "warning"
        : "neutral";
  return (
    <span className={"tag " + tone}>
      <i />
      {readable(label)}
    </span>
  );
}
export function Heading({
  title: name,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <header className="view-header">
      <div>
        <h1>{name}</h1>
        {description && <p>{description}</p>}
      </div>
      {action}
    </header>
  );
}
export function Section({
  title: name,
  detail,
  action,
  children,
}: {
  title: string;
  detail?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <header className="panel-header">
        <div>
          <h2>{name}</h2>
          {detail && <p>{detail}</p>}
        </div>
        {action}
      </header>
      {children}
    </section>
  );
}
export function Empty({
  title: name,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <Inbox size={20} aria-hidden />
      <div>
        <strong>{name}</strong>
        {children && <p>{children}</p>}
      </div>
    </div>
  );
}
export function Failure({ message }: { message: string }) {
  return (
    <div className="error" role="alert">
      <TriangleAlert size={16} aria-hidden />
      {message}
    </div>
  );
}
export function Details({ label, value }: { label: string; value: unknown }) {
  return (
    <details className="disclosure">
      <summary>
        <ChevronRight size={15} aria-hidden />
        {label}
      </summary>
      <pre>{textValue(value)}</pre>
    </details>
  );
}
export function Properties({ value }: { value: ObjectData }) {
  return (
    <dl className="properties">
      {Object.entries(value).map(([key, v]) => (
        <div key={key}>
          <dt>{readable(key)}</dt>
          <dd>
            {typeof v === "object" && v !== null ? (
              <Details label="Inspect" value={v} />
            ) : (
              textValue(v)
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}
export function Choice({
  name,
  label,
  rows,
  value,
  setValue,
}: {
  name: string;
  label: string;
  rows: Entry[];
  value?: string;
  setValue?: (id: string) => void;
}) {
  return (
    <label>
      {label}
      <select
        name={name}
        required
        disabled={!rows.length}
        {...(setValue
          ? {
              value: value ?? "",
              onChange: (event: React.ChangeEvent<HTMLSelectElement>) =>
                setValue(event.target.value),
            }
          : {})}
      >
        {!rows.length && <option value="">None registered</option>}
        {rows.map((row) => (
          <option key={row.id} value={row.id}>
            {title(row)}
          </option>
        ))}
      </select>
    </label>
  );
}
export function ActionForm({
  id,
  onRun,
  children,
  button,
  pendingLabel = "Submitting…",
  disabled,
  secondary,
  success,
}: {
  id?: string;
  onRun: (data: FormData, key: string) => Promise<unknown>;
  children?: ReactNode;
  button: string;
  pendingLabel?: string;
  disabled?: boolean;
  secondary?: boolean;
  success?: string;
}) {
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [done, setDone] = useState(false);
  const retry = useRef({ signature: "", key: "" });
  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || disabled) return;
    const data = new FormData(event.currentTarget),
      signature = JSON.stringify([...data.entries()]);
    if (!retry.current.key || retry.current.signature !== signature)
      retry.current = { signature, key: crypto.randomUUID() };
    setBusy(true);
    setError("");
    setDone(false);
    try {
      await onRun(data, retry.current.key);
      retry.current.key = "";
      setDone(true);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <form
      id={id}
      onSubmit={run}
      className="action-form"
      onChange={() => {
        setError("");
        setDone(false);
      }}
    >
      {children}
      {error && <Failure message={error} />}
      <div className="form-footer">
        <button
          type="submit"
          className={secondary ? "secondary" : "primary"}
          disabled={busy || disabled}
        >
          {busy ? pendingLabel : button}
        </button>
        {done && success && (
          <span className="success" role="status">
            {success}
          </span>
        )}
      </div>
    </form>
  );
}
type Column<T> = {
  label: string;
  sort?: (row: T) => string | number;
  cell: (row: T) => ReactNode;
};
export function DataTable<T>({
  label,
  columns,
  rows,
  rowKey,
}: {
  label: string;
  columns: Column<T>[];
  rows: T[];
  rowKey: (row: T) => string;
}) {
  const [sort, setSort] = useState({ column: -1, asc: true });
  const sorter = columns[sort.column]?.sort;
  const ordered = sorter
    ? [...rows].sort((a, b) => {
        const left = sorter(a),
          right = sorter(b);
        return (
          (typeof left === "number" && typeof right === "number"
            ? left - right
            : String(left).localeCompare(String(right), undefined, {
                numeric: true,
              })) * (sort.asc ? 1 : -1)
        );
      })
    : rows;
  return (
    <div className="table-scroll">
      <table aria-label={label}>
        <thead>
          <tr>
            {columns.map((c, i) => (
              <th
                key={c.label}
                scope="col"
                aria-sort={
                  sort.column === i
                    ? sort.asc
                      ? "ascending"
                      : "descending"
                    : undefined
                }
              >
                {c.sort ? (
                  <button
                    type="button"
                    onClick={() =>
                      setSort({
                        column: i,
                        asc: sort.column !== i || !sort.asc,
                      })
                    }
                  >
                    {c.label}
                    <ArrowDownUp size={12} aria-hidden />
                  </button>
                ) : (
                  c.label
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ordered.map((r) => (
            <tr key={rowKey(r)}>
              {columns.map((c) => (
                <td key={c.label}>{c.cell(r)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function ExportPanel({ id }: { id: string }) {
  const [open, setOpen] = useState(false),
    [preview, setPreview] = useState<unknown>(null),
    [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  const path = "/exports/" + encodeURIComponent(id);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    dialog.current?.showModal();
    setPreview(null);
    setError("");
    request(path + "?format=json", { signal: controller.signal })
      .then(setPreview)
      .catch((e) => {
        if (!controller.signal.aborted) setError(errorText(e));
      });
    return () => controller.abort();
  }, [open, path]);
  return (
    <>
      <button className="secondary" onClick={() => setOpen(true)}>
        <Download size={15} aria-hidden />
        Export report
      </button>
      {open && (
        <dialog
          ref={dialog}
          onClose={() => setOpen(false)}
          aria-label="Export preview"
        >
          <header>
            <h2>Export preview</h2>
            <button
              className="icon-button"
              aria-label="Close export preview"
              onClick={() => dialog.current?.close()}
            >
              <X size={18} />
            </button>
          </header>
          <p>Review the shareable report before downloading it.</p>
          {error ? (
            <Failure message={error} />
          ) : preview === null ? (
            <p role="status">Loading preview…</p>
          ) : (
            <>
              <pre>{textValue(preview)}</pre>
              <div className="button-row">
                {["json", "markdown", "zip"].map((format) => (
                  <a
                    className="secondary"
                    key={format}
                    href={apiRoot + path + "?format=" + format}
                    download={
                      "metallab-" +
                      id +
                      "." +
                      (format === "markdown" ? "md" : format)
                    }
                  >
                    <FileJson2 size={14} aria-hidden />
                    {format === "markdown" ? "Markdown" : format.toUpperCase()}
                  </a>
                ))}
              </div>
            </>
          )}
        </dialog>
      )}
    </>
  );
}
export function Reference({
  value,
  label,
}: {
  value: unknown;
  label?: string;
}) {
  const ref = object(value),
    url = string(ref.url ?? ref.pinned_url ?? value);
  let href = "";
  try {
    const u = new URL(url);
    if (u.protocol === "https:" && !u.username && !u.password) href = u.href;
  } catch {
    /* Local references have no external URL. */
  }
  return href ? (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {label ?? "Source reference"} <ArrowUpRight size={12} aria-hidden />
    </a>
  ) : label ? (
    <span>{label}</span>
  ) : null;
}
export function displayDate(s: unknown) {
  const date = new Date(string(s));
  return Number.isFinite(date.getTime())
    ? date.toLocaleString("en-GB", {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "Unavailable";
}
