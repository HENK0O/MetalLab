export type ObjectData = Record<string, unknown>;
export type Entry = ObjectData & { id: string; created_at?: string };
export interface Workspace {
  fixture: boolean;
  investigations: Entry[];
  engines: Entry[];
  models: Entry[];
  workloads: Entry[];
  jobs: Entry[];
  runs: Entry[];
  experiments: Entry[];
  sessions: Entry[];
  hypotheses: Entry[];
  profiles: Entry[];
  artifacts: Entry[];
  capabilities: ObjectData;
  settings: ObjectData;
}

export const apiRoot = "/api/v1";
let csrf = "";

export class RequestError extends Error {
  constructor(
    public readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

export async function request<T>(
  route: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(apiRoot + route, {
    credentials: "same-origin",
    cache: "no-store",
    ...init,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new RequestError(
      body.error?.code ?? String(response.status),
      body.error?.message ??
        (typeof body.detail === "string"
          ? body.detail
          : "The agent could not complete this request."),
    );
  }
  return response.json() as Promise<T>;
}

export async function authenticate(token?: string) {
  const session = token
    ? await request<{ csrf: string }>("/auth/exchange", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token }),
      })
    : await request<{ csrf: string }>("/auth/session");
  csrf = session.csrf;
}

export function submit<T>(
  route: string,
  data: ObjectData,
  key: string = crypto.randomUUID(),
): Promise<T> {
  return request<T>(route, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-CSRF-Token": csrf,
      "Idempotency-Key": key,
    },
    body: JSON.stringify(data),
  });
}

export function object(value: unknown): ObjectData {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as ObjectData)
    : {};
}
export function list(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}
export function string(value: unknown, fallback = ""): string {
  return typeof value === "string" && value ? value : fallback;
}
export function number(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? value
    : undefined;
}
export function textValue(value: unknown): string {
  if (value === false) return "Disabled";
  if (value === true) return "Enabled";
  if (value === null || value === undefined || value === "")
    return "Unavailable";
  if (typeof value === "object") return JSON.stringify(value, null, 2);
  return String(value);
}
export function title(
  entry: Entry | undefined,
  fallback = "Unavailable",
): string {
  return entry
    ? string(entry.name, string(entry.adapter, string(entry.label, entry.id)))
    : fallback;
}
export function readable(value: string) {
  return value.replace(/[_-]/g, " ").replace(/^./, (c) => c.toUpperCase());
}
export function initialToken() {
  const params = new URLSearchParams(location.hash.slice(1));
  const token = params.get("token");
  if (token)
    history.replaceState(null, "", location.pathname + location.search);
  return token || undefined;
}
export type Page =
  "Setup" | "Runs" | "Evidence" | "Experiments" | "Research" | "Settings";
export const pages: Page[] = [
  "Setup",
  "Runs",
  "Evidence",
  "Experiments",
  "Research",
  "Settings",
];
export function route() {
  const [section, encoded, detail] = location.hash.slice(1).split("/");
  const page = pages.find((p) => p.toLowerCase() === section);
  let id = "";
  try {
    id = decodeURIComponent(encoded ?? "");
  } catch {
    /* Ignore malformed navigation input. */
  }
  return { page, id, detail };
}
export function link(page: Page, id = "") {
  return "#" + page.toLowerCase() + (id ? "/" + encodeURIComponent(id) : "");
}
export function errorText(error: unknown) {
  return error instanceof Error
    ? error.message
    : "The agent could not be reached.";
}
export type Refresh = () => Promise<void>;
export type ViewProps = {
  workspace: Workspace;
  refresh: Refresh;
  selected: string;
  detail?: string;
};
