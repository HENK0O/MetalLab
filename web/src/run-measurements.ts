import { Activity, Database, Gauge, Timer } from "lucide-react";
import { number, object, string } from "./api";
import type { Entry, ObjectData } from "./api";

export const metricsList = [
  {
    label: "Prefill throughput",
    keys: ["prefill_tps", "prompt_tps", "prefill_tokens_per_second"],
    unit: "tok/s",
    icon: Activity,
  },
  {
    label: "Decode throughput",
    keys: ["decode_tps", "generation_tps", "decode_tokens_per_second"],
    unit: "tok/s",
    icon: Gauge,
  },
  {
    label: "First token",
    keys: ["ttft_ms", "time_to_first_token_ms", "ttft_s"],
    unit: "ms",
    icon: Timer,
  },
  {
    label: "Peak allocator",
    keys: [
      "peak_memory_bytes",
      "peak_alloc_bytes",
      "peak_memory_gb",
      "peak_memory_mb",
      "peak_bytes",
    ],
    unit: "MiB",
    icon: Database,
  },
];

export function metricValue(
  metrics: ObjectData,
  key: string,
): number | undefined {
  const raw = metrics[key];
  return number(raw) ?? number(object(raw).value);
}

export function displayedMetric(metrics: ObjectData, keys: string[]) {
  for (const key of keys) {
    const value = metricValue(metrics, key);
    if (value === undefined) continue;
    if (key.endsWith("bytes")) return value / 1048576;
    if (key.endsWith("_gb")) return (value * 1e9) / 1048576;
    if (key.endsWith("_mb")) return (value * 1e6) / 1048576;
    if (key === "ttft_s") return value * 1000;
    return value;
  }
}

export function runCondition(run: Entry) {
  const manifest = object(run.manifest);
  const condition = string(
    run.condition ?? manifest.condition ?? manifest.cache_condition,
  );
  if (run.fixture || manifest.fixture) return "Simulated fixture";
  if (condition.startsWith("fresh process and model per trial"))
    return "Fresh model process. OS caches are uncontrolled.";
  return condition || "Startup conditions unavailable";
}
