import { test as base, expect } from "@playwright/test";
import { spawn, execFile } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";

const execute = promisify(execFile);
const binary = process.env.METALLAB_TEST_CLI || "metallab";
const test = base.extend<{
  agent: { url: string; token: () => Promise<string> };
}>({
  // Playwright reads the destructured names to resolve fixture dependencies.
  // oxlint-disable-next-line no-empty-pattern
  agent: async ({}, use) => {
    const dir = await mkdtemp(join(tmpdir(), "metallab-web-"));
    const reservation = createServer();
    reservation.listen(0, "127.0.0.1");
    await once(reservation, "listening");
    const address = reservation.address();
    if (!address || typeof address === "string")
      throw new Error("Missing test port");
    const port = String(address.port);
    await new Promise<void>((done) => reservation.close(() => done()));
    const args = ["--workspace", dir];
    const server = spawn(binary, [...args, "serve", "--port", port], {
      stdio: "ignore",
    });
    const exited = new Promise<void>((done) => {
      server.once("exit", () => done());
      server.once("error", () => done());
    });
    const url = "http://127.0.0.1:" + port;
    try {
      await expect
        .poll(
          async () => {
            if (server.exitCode !== null)
              throw new Error("The local test agent could not start.");
            try {
              return (await fetch(url)).ok;
            } catch {
              return false;
            }
          },
          { timeout: 20_000 },
        )
        .toBe(true);
      await use({
        url,
        token: async () =>
          (
            await execute(binary, [...args, "browser", "--print-token"])
          ).stdout.trim(),
      });
    } finally {
      server.kill("SIGTERM");
      const timer = setTimeout(() => server.kill("SIGKILL"), 4_000);
      await exited;
      clearTimeout(timer);
      await rm(dir, { recursive: true, force: true });
    }
  },
});

test("local registration, synthetic baseline, evidence, paired experiment and report", async ({
  page,
  agent,
}) => {
  const failures: string[] = [];
  page.on("pageerror", (e) => failures.push(e.message));
  await page.goto(agent.url);
  await page.getByLabel("One-time token").fill(await agent.token());
  await page.getByRole("button", { name: "Open workspace" }).click();
  await expect(
    page.getByRole("heading", { name: "Workspace setup" }),
  ).toBeVisible();
  await expect(page.getByLabel("Git revision")).toBeHidden();
  await page.getByText("Advanced setup", { exact: true }).click();
  await expect(page.getByLabel("Git revision")).toBeHidden();
  await page
    .getByLabel("Local checkout path")
    .fill("/missing-metallab-test-checkout");
  await page.getByRole("button", { name: "Register engine" }).click();
  await expect(page.getByRole("alert")).toBeVisible();

  await page.getByRole("button", { name: "Load fixture workspace" }).click();
  await expect(
    page.getByRole("heading", { name: "Baseline runs" }),
  ).toBeVisible();
  await expect(
    page.locator(".metric").filter({ hasText: "Decode throughput" }),
  ).toContainText("32");
  await expect(page.locator(".agent-type")).toHaveText("Fixture data");
  if (process.env.METALLAB_CAPTURE_SCREENSHOT === "1") {
    await page.evaluate(() => scrollTo(0, 0));
    await page.screenshot({
      path: resolve("../docs/screenshot.png"),
      animations: "disabled",
    });
  }
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Baseline runs" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Manifest", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Frozen run manifest" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Artifacts", exact: true }).click();
  await expect(
    page.getByRole("link", { name: "Download", exact: true }).first(),
  ).toBeVisible();
  await page.getByRole("button", { name: "Export report" }).click();
  await expect(
    page.getByRole("dialog", { name: "Export preview" }),
  ).toContainText("metallab.report.v1");
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "ZIP", exact: true }).click();
  expect((await download).suggestedFilename()).toMatch(/zip/i);
  await page.keyboard.press("Escape");
  await page.getByRole("link", { name: "Evidence", exact: true }).click();
  await page.getByRole("searchbox").fill("prefill");
  await expect(page.locator(".evidence-row").first()).toContainText(
    "prefill_step_size",
  );
  await page.getByText("Evidence scope and provenance").first().click();
  await expect(page.locator(".evidence-row details[open]")).toContainText(
    "confidence",
  );

  await page.getByRole("button", { name: "Import note" }).click();
  await page.getByLabel("Note title").fill("Peak allocator observation");
  await page
    .getByLabel("Research note")
    .fill("Synthetic note on allocator measurement boundaries.");
  await page.getByRole("button", { name: "Save note" }).click();
  await expect(page.getByRole("button", { name: "Save note" })).toHaveCount(0);
  await page.getByRole("searchbox").fill("Peak allocator observation");
  await expect(
    page
      .locator(".evidence-row")
      .filter({ hasText: "Peak allocator observation" }),
  ).toHaveCount(1);
  await page.getByRole("link", { name: "Experiments", exact: true }).click();
  await page.getByRole("button", { name: "New experiment" }).click();
  await page.getByLabel("Prefill chunk size").selectOption("512");
  await page.getByRole("button", { name: "Run experiment" }).click();
  await expect(
    page.getByRole("table", { name: "Paired comparison" }),
  ).toContainText("held-out", { timeout: 45_000 });
  await expect(
    page.getByRole("table", { name: "Paired comparison" }),
  ).toContainText("Passed");
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await page.getByRole("button", { name: "New session" }).click();
  await page.getByLabel("Candidate attempts").fill("2");
  await page.getByRole("button", { name: "Start research session" }).click();
  await expect(
    page.getByRole("heading", { name: "Selected session" }),
  ).toBeVisible();
  await expect(page.locator(".row-between .tag")).toHaveText(
    /completed|stopped/i,
    { timeout: 60_000 },
  );
  await page.getByRole("button", { name: "Export report" }).click();
  await expect(page.getByRole("dialog")).toContainText("consumed_bytes");
  expect(failures).toEqual([]);
});

test("keyboard navigation and empty workspace on a narrow display", async ({
  page,
  agent,
}) => {
  await page.setViewportSize({ width: 480, height: 780 });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await expect(
    page.getByRole("heading", { name: "Workspace setup" }),
  ).toBeVisible();
  expect(new URL(page.url()).hash).not.toContain("token");
  await page.keyboard.press("Tab");
  await expect(
    page.getByRole("link", { name: "Skip to content" }),
  ).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.locator("#main")).toBeFocused();
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("link", { name: "Runs", exact: true }).click();
  await expect(page.getByText("No baseline runs yet")).toBeVisible();
  await page.getByRole("button", { name: "Run baseline" }).click();
  await expect(
    page.getByRole("button", { name: "Queue baseline" }),
  ).toBeDisabled();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("resource guard preserves research attempts across resume and stop", async ({
  page,
  agent,
}) => {
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByText("Advanced setup", { exact: true }).click();
  await page.getByRole("button", { name: "Load fixture workspace" }).click();
  await expect(
    page.locator(".metric").filter({ hasText: "Decode throughput" }),
  ).toContainText("32");
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await page.getByRole("button", { name: "New session" }).click();
  await page.getByText("Stopping conditions", { exact: true }).click();
  await page.getByLabel("Artifact budget (KiB)").fill("1");
  await page.getByRole("button", { name: "Start research session" }).click();
  await expect(page.locator(".row-between .tag")).toHaveText("Paused");
  await expect(
    page.locator(".properties").filter({ hasText: "Remaining candidates" }),
  ).toContainText("artifact budget");
  await page.getByRole("button", { name: "Resume session" }).click();
  await expect
    .poll(
      async () =>
        await page
          .locator("dt", { hasText: /^Attempts$/ })
          .locator("+ dd")
          .textContent(),
    )
    .toBe("2");
  await expect(page.locator(".row-between .tag")).toHaveText("Paused");
  await page.getByRole("button", { name: "Stop session" }).click();
  await expect(page.locator(".row-between .tag")).toHaveText("Stopped");
  await page.reload();
  await expect(page.getByRole("button", { name: "Stop session" })).toHaveCount(
    0,
  );
  await expect(page.locator(".row-between .tag")).toHaveText("Stopped");
  await page.getByRole("button", { name: "Export report" }).click();
  await expect(page.getByRole("dialog")).toContainText("Stopped by user");
});

test("XML profile import preserves timing evidence and original bytes", async ({
  page,
  agent,
}, testInfo) => {
  const xml =
    "<trace-query-result><node><row><start-time>100</start-time><duration>17</duration></row></node></trace-query-result>";
  const path = testInfo.outputPath("synthetic-profile.xml");
  await writeFile(path, xml);
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByText("Advanced setup", { exact: true }).click();
  await page.getByRole("button", { name: "Load fixture workspace" }).click();
  await expect(
    page.locator(".metric").filter({ hasText: "Decode throughput" }),
  ).toContainText("32");
  await page.getByRole("button", { name: "Profiles", exact: true }).click();
  await expect(
    page.getByRole("option", { name: "Record a native CPU sample" }),
  ).toBeDisabled();
  await page.getByLabel("Trace path").fill(path);
  await page.getByLabel("Associated phase").selectOption("prefill");
  await page.getByRole("button", { name: "Import trace" }).click();
  await page.getByText("Trace spans (1)", { exact: true }).click();
  const row = page
    .getByRole("table", { name: "Trace spans" })
    .getByRole("row")
    .last();
  await expect(row.getByRole("cell").nth(2)).toHaveText("17");
  await expect(
    page.locator(".metric").filter({ hasText: "Decode throughput" }),
  ).toContainText("32");
  const downloadEvent = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download original capture" }).click();
  const download = await downloadEvent;
  const archivePath = testInfo.outputPath("download.xml");
  await download.saveAs(archivePath);
  expect(await readFile(archivePath, "utf8")).toBe(xml);
  await page.getByRole("link", { name: "Evidence", exact: true }).click();
  await page.getByRole("link", { name: "Open run profiles" }).click();
  await expect(
    page.getByRole("heading", { name: "Instruments XML" }),
  ).toBeVisible();
});

test("source policy requires explicit consent and clears it when the destination changes", async ({
  page,
  agent,
}) => {
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByText("Advanced setup", { exact: true }).click();
  await page.getByRole("button", { name: "Load fixture workspace" }).click();
  await expect(
    page.locator(".metric").filter({ hasText: "Decode throughput" }),
  ).toContainText("32");
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await page.getByRole("button", { name: "New session" }).click();
  await page.getByText("Advanced options", { exact: true }).click();
  const review = page.getByRole("checkbox", {
    name: /Reserve up to one candidate/,
  });
  const share = page.getByRole("checkbox", { name: /Allow the local model/ });
  await expect(review).not.toBeChecked();
  await expect(share).toBeDisabled();
  await review.check();
  await page
    .getByLabel("Local model endpoint")
    .fill("http://127.0.0.1:8181/v1");
  await page.getByLabel("Provider model identifier").fill("fixture-local");
  await share.check();
  await page
    .getByLabel("Local model endpoint")
    .fill("http://127.0.0.1:8282/v1");
  await expect(share).not.toBeChecked();
  await page.getByLabel("Local model endpoint").fill("");
  await page.getByLabel("Provider model identifier").fill("");
  await expect(share).toBeDisabled();
  await page.getByLabel("Candidate attempts").fill("1");
  await page.getByRole("button", { name: "Start research session" }).click();
  const value = (name: string) =>
    page
      .locator("dt")
      .filter({ hasText: new RegExp("^" + name + "$") })
      .locator("+ dd");
  await expect(value("Allowed candidates")).toContainText("Source review");
  await expect(value("Share source excerpt")).toHaveText("Disabled");
  await page.reload();
  await expect(value("Source review")).toHaveText("Enabled");
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await page.getByRole("button", { name: "Inspect managed files" }).click();
  await expect(
    page.getByText("No managed snapshots or worktrees"),
  ).toBeVisible();
});

test("workload preset remains traceable after editing its generation settings", async ({
  page,
  agent,
}) => {
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByText("Advanced setup", { exact: true }).click();
  await page.getByRole("button", { name: "Load fixture workspace" }).click();
  await expect(
    page.locator(".metric").filter({ hasText: "Decode throughput" }),
  ).toContainText("32");
  await page.getByRole("link", { name: "Setup", exact: true }).click();
  await page.getByText("Advanced setup", { exact: true }).click();
  await page.getByRole("button", { name: /Workload.*registered/ }).click();
  await page
    .getByLabel("Model for preset sizing")
    .selectOption({ label: "Synthetic token model" });
  const preset = page.getByLabel("Starting preset");
  await expect(preset.getByRole("option")).toHaveCount(7);
  await preset.selectOption("repeated-prefix");
  const duration = page.getByLabel("Maximum output tokens");
  await expect(
    page.getByRole("textbox", { name: "Prompt", exact: true }),
  ).not.toHaveValue("");
  await page
    .getByRole("textbox", { name: "Name", exact: true })
    .fill("Edited repeat case");
  await duration.fill("7");
  await page.getByRole("button", { name: "Create workload" }).click();
  const recorded = page
    .getByRole("row")
    .filter({ hasText: "Edited repeat case" });
  await recorded.getByText("Inspect").click();
  await expect(recorded).toContainText('"preset": "repeated-prefix"');
  await expect(recorded).toContainText('"suite_version": 1');
  await expect(recorded).toContainText('"max_tokens": 7');
});

test("model discovery shows incompatible local weights before any benchmark", async ({
  page,
  agent,
}) => {
  const folder = await mkdtemp(join(tmpdir(), "metallab-model-search-"));
  try {
    await writeFile(
      join(folder, "local-test.gguf"),
      "synthetic discovery input",
    );
    await page.goto(
      agent.url + "/#token=" + encodeURIComponent(await agent.token()),
    );
    await expect(
      page.getByRole("button", { name: "Find local models" }),
    ).toBeVisible();
    await expect(page.getByLabel("Git revision")).toBeHidden();
    expect(
      await page.evaluate(
        () => getComputedStyle(document.documentElement).colorScheme,
      ),
    ).toBe("dark");
    await page.getByText("Search a specific folder", { exact: true }).click();
    await page.getByLabel("Model search folder").fill(folder);
    await page.getByRole("button", { name: "Find local models" }).click();
    const models = page.getByRole("combobox", { name: "Model", exact: true });
    await expect(models).toHaveValue(/local-test\.gguf$/);
    await expect(
      page.getByText(/GGUF requires a different inference engine/),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Find optimizations" }),
    ).toBeDisabled();
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("theme settings apply distinct palettes and restore the selected theme", async ({
  page,
  agent,
}) => {
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  const root = page.locator("html");
  await expect(root).toHaveAttribute("data-theme", "dusk");
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await page.getByRole("link", { name: "Theme", exact: true }).click();

  await page.setViewportSize({ width: 420, height: 860 });
  const group = page.getByRole("group", { name: "Theme", exact: true });
  const palettes = ["Dusk", "Ember", "Ocean", "Orchid", "Aurora", "Daybreak"];
  const gradients = new Set<string>();
  for (const name of palettes) {
    const option = group.getByRole("radio", { name, exact: true });
    await option.check();
    await expect(option).toBeChecked();
    await expect(root).toHaveAttribute("data-theme", name.toLowerCase());
    gradients.add(
      await page
        .locator(".workbench")
        .evaluate((entry) => getComputedStyle(entry).backgroundImage),
    );
  }
  expect(gradients.size).toBe(palettes.length);
  expect(
    [...gradients].every((value) => value.includes("radial-gradient")),
  ).toBe(true);
  await expect(root).toHaveCSS("color-scheme", "light");
  await page.reload();
  await expect(group.getByRole("radio", { name: "Daybreak" })).toBeChecked();
  await page.getByRole("link", { name: "General", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Workspace", exact: true }),
  ).toBeVisible();
  await expect(root).toHaveAttribute("data-theme", "daybreak");
  await page.getByRole("link", { name: "Theme", exact: true }).click();
  const ocean = group.getByRole("radio", { name: "Ocean", exact: true });
  await ocean.focus();
  await page.keyboard.press("Space");
  await expect(ocean).toBeChecked();
  await page.reload();
  await expect(root).toHaveAttribute("data-theme", "ocean");
  await expect(root).toHaveCSS("color-scheme", "dark");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(420);
});

test("baseline progress distinguishes a queued job from a confirmed model load", async ({
  page,
  agent,
}) => {
  const baseline = {
    id: "baseline-job",
    kind: "baseline",
    status: "queued",
    measurement_phase: "",
    model_loaded_at: "",
  };
  const investigation = {
    id: "example-investigation",
    name: "Example model",
    status: "benchmarking",
    baseline_job_id: baseline.id,
    engine_id: "example-engine",
    reason: "",
  };
  await page.route("**/api/v1/state", async (route) => {
    await route.fulfill({
      json: {
        fixture: false,
        engines: [],
        models: [],
        workloads: [],
        runs: [],
        experiments: [],
        sessions: [],
        hypotheses: [],
        profiles: [],
        artifacts: [],
        capabilities: {},
        settings: {},
        investigations: [investigation],
        jobs: [
          baseline,
          {
            id: "index-job",
            kind: "index",
            target_id: investigation.engine_id,
            status: "running",
          },
        ],
      },
    });
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await expect(
    page.getByText("Baseline queued", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText(/indexing the engine source/)).toBeVisible();

  baseline.status = "running";
  baseline.measurement_phase = "loading_model";
  await page.reload();
  await expect(page.getByText("Loading model", { exact: true })).toBeVisible();

  baseline.measurement_phase = "model_ready";
  baseline.model_loaded_at = "2026-01-01T00:00:00Z";
  await page.reload();
  await expect(page.getByText("Model ready", { exact: true })).toBeVisible();

  baseline.status = "failed";
  baseline.measurement_phase = "loading_model";
  baseline.model_loaded_at = "";
  investigation.status = "failed";
  investigation.reason = "macOS reports memory pressure.";
  await page.reload();
  await expect(
    page.getByText(investigation.reason, { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText(/No model-load confirmation was recorded/),
  ).toBeVisible();
});

test("research shows confirmed stage counts and saves a partial report on request", async ({
  page,
  agent,
}) => {
  const investigation = {
    id: "research-progress",
    name: "Example model",
    status: "analyzing",
    research: { goal: "Trace the decode path", public_research: true },
    research_progress: {
      phase: "source_review",
      label: "Inspecting decode dispatch",
      completed: 2,
      total: 5,
      work: { completed: 1, total: 3 },
    },
    finish_requested_at: "",
    report_status: "",
    report_id: "",
    research_summary: {
      result_summary: {
        headline: "Measure speculative verification cost",
        proposed: "Profile the target verifier by accepted depth.",
        why: "The baseline executed 18 speculative blocks.",
        how_to_test: "Re-run the same prompt and compare exact output tokens.",
        observed: ["18 speculative blocks executed."],
        coverage: {
          source_files: 14,
          mechanisms_compared: 2,
          public_queries: 1,
          public_sources: 1,
          public_enabled: true,
        },
        references: [
          { kind: "code", label: "native/src/qwen35.rs:112", url: null },
          {
            kind: "public",
            label: "Versioned inference paper",
            url: "https://arxiv.org/abs/2302.01318v3",
            note: "Check hardware comparability.",
          },
        ],
      },
    },
  };
  await page.route("**/api/v1/state", async (route) => {
    await route.fulfill({
      json: {
        fixture: false,
        investigations: [investigation],
        jobs: [],
        engines: [],
        models: [],
        workloads: [],
        runs: [],
        experiments: [],
        sessions: [],
        hypotheses: [],
        profiles: [],
        artifacts: [],
        capabilities: {},
        settings: {},
      },
    });
  });
  await page.route(
    "**/investigations/research-progress/finish",
    async (route) => {
      expect(route.request().method()).toBe("POST");
      expect(route.request().postDataJSON()).toEqual({});
      investigation.finish_requested_at = "2026-01-01T00:00:00Z";
      await route.fulfill({ json: investigation });
    },
  );
  await page.route(
    "**/investigations/research-progress/report",
    async (route) => {
      await route.fulfill({
        contentType: "text/markdown",
        body: "# Partial report\n\nEvidence collected before stopping.\n",
      });
    },
  );
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  const progress = page.getByRole("progressbar", {
    name: "Research stages completed",
  });
  await expect(progress).toHaveAttribute("value", "2");
  await expect(progress).toHaveAttribute("max", "5");
  await expect(page.getByText("Inspecting decode dispatch")).toBeVisible();
  await expect(page.getByText("1 of 3 checks in this stage")).toBeVisible();

  await page.getByRole("button", { name: "Stop and save report" }).click();
  await expect(
    page.getByRole("button", { name: "Saving partial report…" }),
  ).toBeDisabled();
  await expect(
    page.getByRole("link", { name: "Download Markdown report" }),
  ).toBeHidden();

  investigation.status = "stopped";
  investigation.report_status = "partial";
  investigation.report_id = "report";
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Partial optimization report" }),
  ).toBeVisible();
  await expect(progress).toBeHidden();
  await expect(
    page.getByRole("heading", {
      name: "Measure speculative verification cost",
    }),
  ).toBeVisible();
  await expect(page.getByText("Proposed", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Observed" })).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "How to test" }),
  ).toBeVisible();
  await expect(
    page.getByText("18 speculative blocks executed.", { exact: true }),
  ).toBeVisible();
  const coverage = page.getByRole("region", { name: "Research coverage" });
  await expect(coverage.getByText("14 source files")).toBeVisible();
  await expect(coverage.getByText("1 public query")).toBeVisible();
  await coverage
    .getByText("Sources behind this proposal", { exact: true })
    .click();
  await expect(coverage.getByText("native/src/qwen35.rs:112")).toBeVisible();
  await expect(
    coverage.getByRole("link", { name: "Versioned inference paper" }),
  ).toHaveAttribute("href", "https://arxiv.org/abs/2302.01318v3");
  const download = page.getByRole("link", { name: "Download Markdown report" });
  await expect(download).toHaveAttribute("download", /-partial\.md$/);
  const received = page.waitForEvent("download");
  await download.click();
  expect((await received).suggestedFilename()).toMatch(/-partial\.md$/);
});

test("matches the engine source automatically before research", async ({
  page,
  agent,
}) => {
  const model = {
    id: "model",
    path: "/local/model",
    name: "Example checkpoint",
    kind: "mlxl3",
  };
  const investigations: Record<string, unknown>[] = [];
  const selection = "a".repeat(64);
  await page.route("**/api/v1/state", (route) =>
    route.fulfill({
      json: {
        fixture: false,
        engines: [],
        investigations,
        jobs: [],
        models: [model],
        workloads: [],
        runs: [],
        experiments: [],
        sessions: [],
        hypotheses: [],
        profiles: [],
        artifacts: [],
        capabilities: {},
        settings: {},
      },
    }),
  );
  await page.route("**/api/v1/research-profiles?*", (route) => {
    const query = new URL(route.request().url()).searchParams;
    expect(query.get("model_path")).toBe(model.path);
    expect(query.has("engine_id")).toBe(false);
    return route.fulfill({
      json: {
        desktop: {
          available: true,
          label: "MLXL3 Desktop",
          values: {},
          limitations: [],
        },
        source: {
          status: "matched",
          adapter: "mlxl3",
          name: "MLXL3 Desktop",
          path: "/local/engine",
          revision: "a".repeat(40),
          engine_id: null,
          reason: "",
          selection,
        },
      },
    });
  });
  let launch;
  await page.route("**/api/v1/investigations", (route) => {
    launch = route.request().postDataJSON();
    const queued = {
      id: "automatic",
      name: model.name,
      status: "queued",
      research: launch.research,
    };
    investigations.unshift(queued);
    return route.fulfill({ json: queued });
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  const launcher = page.getByRole("region", { name: "Optimization agent" });
  const source = launcher.getByRole("region", { name: "Engine source" });
  await expect(source.getByText(/MLXL3 source connected/)).toBeVisible();
  await expect(
    launcher.getByRole("checkbox", {
      name: "Search public papers and upstream code",
    }),
  ).not.toBeChecked();
  await expect(
    launcher.getByRole("button", { name: "Choose source manually" }),
  ).toBeHidden();
  await expect(
    launcher.getByText("/local/engine", { exact: true }),
  ).toBeHidden();
  await launcher.getByRole("button", { name: "Find optimizations" }).click();
  await expect(page).toHaveURL(/#setup\/automatic$/);
  expect(launch).toMatchObject({
    model_path: model.path,
    engine_selection: selection,
    research: { public_research: false },
  });
  expect(launch).not.toHaveProperty("engine_id");
});

test("uses the manual source from Configuration when discovery cannot match a checkout", async ({
  page,
  agent,
}) => {
  const engine = {
    id: "runtime",
    kind: "mlxl3",
    adapter: "mlxl3",
    name: "Installed engine",
    commit: "a".repeat(40),
    runtime: "/local/bin/mlxl3-rs",
    runtime_only: true,
    source_path: "",
  };
  const engines = [engine];
  const model = {
    path: "/local/model",
    name: "Example checkpoint",
    kind: "mlxl3",
    size_bytes: null,
    engine_ready: true,
    ready: true,
  };
  const investigation = {
    id: "prior",
    name: model.name,
    model_path: model.path,
    adapter: "mlxl3",
    engine_id: "runtime",
    status: "completed",
  };
  const runs = [investigation];
  await page.route("**/api/v1/state", (route) =>
    route.fulfill({
      json: {
        fixture: false,
        engines,
        investigations: runs,
        jobs: [],
        models: [],
        workloads: [],
        runs: [],
        experiments: [],
        sessions: [],
        hypotheses: [],
        profiles: [],
        artifacts: [],
        capabilities: {},
        settings: { workspace: "/private/example" },
      },
    }),
  );
  await page.route("**/api/v1/engines", async (route) => {
    expect(route.request().postDataJSON()).toEqual({
      adapter: "mlxl3",
      path: "/local/engine",
      revision: "optimized",
      executable: "/local/bin/optimized",
    });
    const saved = {
      ...engine,
      id: "connected",
      name: "Local engine",
      runtime_only: false,
      source_path: "/local/engine",
      runtime: "/local/bin/optimized",
      commit: "b".repeat(40),
    };
    engines.push(saved);
    await route.fulfill({ json: saved });
  });
  await page.route("**/api/v1/local-models/search", (route) =>
    route.fulfill({
      json: { items: [model], searched: ["/local"], truncated: false },
    }),
  );
  let profileEngine: string | null = null;
  await page.route("**/api/v1/research-profiles?*", async (route) => {
    profileEngine = new URL(route.request().url()).searchParams.get(
      "engine_id",
    );
    await route.fulfill({
      json: {
        desktop: {
          available: true,
          label: "MLXL3 Desktop",
          values: { mtp: true, mtp_depth: 3 },
          limitations: [],
        },
        source: {
          status: profileEngine ? "matched" : "source_missing",
          adapter: "mlxl3",
          name: profileEngine ? "Local engine" : "MLXL3 Desktop",
          path: profileEngine ? "/local/engine" : null,
          revision: (profileEngine ? "b" : "a").repeat(40),
          engine_id: profileEngine,
          reason: profileEngine ? "" : "No matching local checkout was found.",
          selection: profileEngine ? "b".repeat(64) : null,
        },
      },
    });
  });
  let launch;
  await page.route("**/api/v1/investigations", async (route) => {
    launch = route.request().postDataJSON();
    const queued = {
      ...investigation,
      id: "new-run",
      status: "queued",
      engine_id: launch.engine_id,
    };
    runs.unshift(queued);
    await route.fulfill({ json: queued });
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  const configuration = page.getByRole("region", {
    name: "Model configuration",
  });
  const models = configuration.getByRole("combobox", {
    name: "Model",
    exact: true,
  });
  await configuration
    .getByRole("button", { name: "Find local models" })
    .click();
  await models.selectOption(model.path);
  const launcher = page.getByRole("region", { name: "Optimization agent" });
  const manual = launcher.getByRole("button", {
    name: "Choose source manually",
  });
  await expect(
    launcher.getByRole("button", { name: "Find optimizations" }),
  ).toBeDisabled();
  await expect(manual).toBeHidden();
  await launcher.getByText("Configuration", { exact: true }).click();
  await manual.click();
  const connection = page.getByRole("dialog", { name: "Engine repository" });
  await connection
    .getByRole("textbox", { name: "Local repository folder" })
    .fill("/local/engine");
  await connection.getByText("Revision and runtime", { exact: true }).click();
  await connection
    .getByRole("textbox", { name: "Branch, tag, or commit" })
    .fill("optimized");
  await connection
    .getByRole("textbox", { name: "Runtime executable path" })
    .fill("/local/bin/optimized");
  await connection.getByRole("button", { name: "Save connection" }).click();
  await expect(connection).toBeHidden();
  await expect(
    configuration.getByRole("button", { name: "Find optimizations" }),
  ).toBeEnabled();

  engines.unshift({
    ...engines[1],
    id: "another",
    source_path: "/local/another",
    runtime: "/local/bin/another",
  });
  await page.reload();
  await configuration
    .getByRole("button", { name: "Find local models" })
    .click();
  await models.selectOption(model.path);
  const source = launcher.getByRole("region", { name: "Engine source" });
  await expect(source.getByText(/MLXL3 source connected/)).toBeVisible();
  await expect(manual).toBeHidden();
  const profile = launcher.getByRole("combobox", { name: "Baseline profile" });
  await expect(profile).toBeHidden();
  const executable = launcher.getByText("/local/bin/optimized", {
    exact: true,
  });
  const checkout = launcher.getByText("/local/engine", { exact: true });
  await expect(executable).toBeHidden();
  await expect(checkout).toBeHidden();
  await launcher.getByText("Configuration", { exact: true }).click();
  await expect(
    launcher.getByRole("button", { name: "Use automatic source" }),
  ).toBeVisible();
  await expect(profile).toHaveValue("auto");
  await expect.poll(() => profileEngine).toBe("connected");
  await profile.selectOption("controlled");
  await expect(profile).toHaveValue("controlled");
  await profile.selectOption("auto");
  await expect(executable).toBeVisible();
  await expect(checkout).toBeVisible();
  await launcher.getByText("Configuration", { exact: true }).click();
  await launcher.getByRole("button", { name: "Find optimizations" }).click();
  await expect(page).toHaveURL(/#setup\/new-run$/);
  expect(launch).toMatchObject({
    model_path: model.path,
    engine_id: "connected",
    research: {
      public_research: false,
      share_excerpts: false,
    },
  });
  expect(launch.research).not.toHaveProperty("profile");
  expect(launch).not.toHaveProperty("engine_selection");
});
