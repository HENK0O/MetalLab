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
  browserName,
}) => {
  await page.setViewportSize({ width: 480, height: 780 });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await expect(
    page.getByRole("heading", { name: "Workspace setup" }),
  ).toBeVisible();
  expect(new URL(page.url()).hash).not.toContain("token");
  await page.keyboard.press(browserName === "webkit" ? "Alt+Tab" : "Tab");
  await expect(
    page.getByRole("link", { name: "Skip to content" }),
  ).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.locator("#main")).toBeFocused();
  const menu = page.getByRole("button", { name: "Open navigation" });
  await menu.click();
  await expect(
    page.getByRole("button", { name: "Close navigation" }),
  ).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  await expect(menu).toBeFocused();
  await menu.click();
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
    await page.route("**/api/v1/local-models/search", async (route) => {
      if (route.request().postDataJSON().folder) return route.continue();
      await route.fulfill({
        json: { items: [], searched: [], truncated: false },
      });
    });
    await page.goto(
      agent.url + "/#token=" + encodeURIComponent(await agent.token()),
    );
    await expect(
      page.getByRole("button", { name: "Rescan models" }),
    ).toBeVisible();
    await expect(page.getByLabel("Git revision")).toBeHidden();
    expect(
      await page.evaluate(
        () => getComputedStyle(document.documentElement).colorScheme,
      ),
    ).toBe("dark");
    await page.getByText("Search a specific folder", { exact: true }).click();
    await page.getByLabel("Model search folder").fill(folder);
    await page.getByRole("button", { name: "Search folder" }).click();
    const models = page.getByRole("combobox", { name: "Model", exact: true });
    await expect(
      models.locator("option").filter({ hasText: "local-test" }),
    ).toBeAttached();
    await expect(models).toHaveValue("");
    await models.selectOption({ label: "local-test" });
    await expect(models).toHaveValue(/local-test\.gguf$/);
    await expect(
      page.getByText(/GGUF requires a different inference engine/),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Measure model" }),
    ).toBeDisabled();
    await expect(
      page.getByRole("button", { name: "Investigate performance" }),
    ).toBeDisabled();
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("the first-screen demo leaves the real workspace unchanged", async ({
  page,
  agent,
}) => {
  let fixtureWrites = 0;
  await page.route("**/api/v1/fixture", (route) => {
    fixtureWrites += 1;
    return route.abort();
  });
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  const demo = page.getByRole("button", { name: "Try the demo" });
  await demo.click();
  const dialog = page.getByRole("dialog", { name: "Demo comparison" });
  await expect(dialog).toContainText("Inconclusive");
  await expect(dialog).toContainText("Output matched across all 16 pairs");
  await expect(
    dialog.getByRole("table", { name: "Native paired measurements" }),
  ).toContainText("+10.51%");
  await dialog.getByText("Conditions and guardrails", { exact: true }).click();
  await expect(dialog).toContainText("Battery Power");
  await expect(
    dialog.getByRole("link", { name: "Download anonymized measurements" }),
  ).toHaveAttribute("href", "/api/v1/demo/comparison?download=true");
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  expect(fixtureWrites).toBe(0);
  expect(
    await page.evaluate(
      async () => (await (await fetch("/api/v1/state")).json()).fixture,
    ),
  ).toBe(false);
});

test("settings previews engine archiving and separately reclaims managed source", async ({
  page,
  agent,
}) => {
  const engine = {
    id: "archive-test-build",
    name: "Older local build",
    kind: "mlxl3",
    commit: "a".repeat(40),
    snapshot: { id: "b".repeat(32) },
  };
  let archived = false;
  let reclaimed = false;
  const requests: string[] = [];
  await page.route("**/api/v1/state", async (route) => {
    const live = await route.fetch();
    const state = await live.json();
    await route.fulfill({
      response: live,
      json: {
        ...state,
        engines: [
          { ...engine, ...(archived ? { archived_at: "2026-12-01" } : {}) },
        ],
      },
    });
  });
  await page.route("**/maintenance/builds/*/archive", async (route) => {
    const { confirm } = route.request().postDataJSON();
    requests.push(confirm ? "archive" : "preview archive");
    archived ||= confirm === true;
    await route.fulfill({
      json: {
        archived_at: archived ? "2026-12-01" : null,
        reclaimable_bytes: 1536 * 1024 ** 2,
      },
    });
  });
  await page.route("**/maintenance/recovery", async (route) => {
    await route.fulfill({
      json: {
        totals: {
          sources: reclaimed ? 0 : 1536 * 1024 ** 2,
          artifacts: 12,
          profiles: 0,
        },
        items: reclaimed
          ? []
          : [
              {
                snapshot_id: engine.snapshot.id,
                allocated_bytes: 1536 * 1024 ** 2,
                commit: engine.commit,
                status: "registered",
                engines: archived ? [] : [engine.name],
                can_preview_cleanup: archived,
              },
            ],
      },
    });
  });
  await page.route("**/maintenance/snapshots/*/cleanup", async (route) => {
    const { confirm, preview_key } = route.request().postDataJSON();
    if (confirm) {
      expect(preview_key).toBe("reviewed-source");
      requests.push("reclaim");
      reclaimed = true;
    } else {
      requests.push("preview reclaim");
    }
    await route.fulfill({
      json: {
        preview_key: "reviewed-source",
        allocated_bytes: 1536 * 1024 ** 2,
      },
    });
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await page.locator("summary").filter({ hasText: engine.name }).click();
  await page.getByRole("button", { name: "Preview build archive" }).click();
  await expect(
    page.getByText("About 1.50 GiB can be reclaimed", { exact: false }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Archive build", exact: true })
    .click();
  await expect(
    page.getByText("Its measurements and reports are available in history.", {
      exact: false,
    }),
  ).toBeVisible();
  expect(requests).toEqual(["preview archive", "archive"]);
  await page.getByText("Unused source copy", { exact: true }).click();
  await page.getByRole("button", { name: "Preview source cleanup" }).click();
  await page.getByRole("button", { name: "Remove unused source copy" }).click();
  await expect(
    page.getByText("No managed snapshots or worktrees"),
  ).toBeVisible();
  expect(requests).toEqual([
    "preview archive",
    "archive",
    "preview reclaim",
    "reclaim",
  ]);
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

test("saved measurements and superseded reports open a new analysis", async ({
  page,
  agent,
}) => {
  const measurement = {
    id: "local-measurement",
    name: "Example model",
    status: "completed",
    measure_only: true,
    model_path: "/tmp/example-model",
    engine_id: "engine",
    run_id: "saved-baseline",
  };
  const research = {
    ...measurement,
    id: "reused-measurement-research",
    status: "analyzing",
    measure_only: false,
    research: { objective: "decode_tps" },
    research_progress: {
      phase: "source_review",
      label: "Reviewing the saved measurement.",
    },
  };
  const archived = {
    ...research,
    id: "original-report",
    name: "Original Inkling report",
    status: "completed",
    report_id: "original-markdown",
    research_summary: {
      result_summary: { headline: "Time the image encoder" },
    },
  };
  const resumed = {
    ...research,
    id: "reanalysis",
    reanalyzed_report_id: archived.id,
  };
  const investigations = [measurement, archived];
  await page.route("**/api/v1/state", async (route) => {
    await route.fulfill({
      json: {
        fixture: false,
        engines: [{ id: "engine", kind: "mlxl3", snapshot: {} }],
        models: [],
        workloads: [],
        runs: [
          {
            id: "saved-baseline",
            engine_id: "engine",
            status: "completed",
            metrics: { decode_tps: 29 },
          },
        ],
        experiments: [],
        sessions: [],
        hypotheses: [],
        profiles: [],
        artifacts: [],
        capabilities: {},
        settings: {},
        investigations,
        jobs: [],
      },
    });
  });
  await page.route("**/local-measurement/research/reuse", async (route) => {
    expect(route.request().method()).toBe("POST");
    investigations.unshift(research);
    await route.fulfill({ json: research });
  });
  let reanalyzed = false;
  await page.route("**/original-report/summary", (route) =>
    route.fulfill({
      json: {
        headline: "Confirm the text decode call",
        proposed: "Capture calls on the measured request.",
        workload_notice: "The original image-encoder target was removed.",
        archived_proposal_excluded: true,
        legacy_reanalysis: {
          available: !reanalyzed,
          investigation_id: reanalyzed ? resumed.id : undefined,
          comparisons: [
            {
              id: "historical-comparison",
              name: "Earlier candidate",
              outcome: "inconclusive",
            },
          ],
        },
      },
    }),
  );
  await page.route("**/original-report/research/reuse", async (route) => {
    expect(route.request().method()).toBe("POST");
    reanalyzed = true;
    investigations.unshift(resumed);
    await route.fulfill({ json: resumed });
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByRole("link", { name: "Example model" }).click();
  await page.getByRole("button", { name: "Analyze this measurement" }).click();
  await expect(page).toHaveURL(/#setup\/reused-measurement-research$/);
  await expect(
    page.getByText("Reviewing the saved measurement."),
  ).toBeVisible();
  await page.evaluate(() => (location.hash = "#setup/original-report"));
  await expect(page.getByText("Confirm the text decode call")).toBeVisible();
  await expect(page.getByText("Time the image encoder")).toHaveCount(0);
  await expect(page.getByText("Verify this proposal")).toHaveCount(0);
  await page.getByText("Comparisons for the original proposal (1)").click();
  await expect(
    page.getByRole("link", { name: "Earlier candidate" }),
  ).toHaveAttribute("href", "#experiments/historical-comparison");
  await page
    .getByRole("button", { name: "Reanalyze saved measurement" })
    .click();
  await expect(page).toHaveURL(/#setup\/reanalysis$/);
  await expect(
    page.getByText("Reviewing the saved measurement."),
  ).toBeVisible();
  await page.goBack();
  await expect(
    page.getByRole("link", { name: "Open reanalysis" }),
  ).toHaveAttribute("href", "#setup/reanalysis");
});

test("research shows confirmed stage counts and saves a partial report on request", async ({
  page,
  agent,
}) => {
  const experimentBrief =
    "# Compare verifier dispatch\n\nBaseline and validation.";
  let imported = false;
  let guidedState = "idle";
  let guidedMode = "confirmation";
  let checkPassed = false;
  let confirmationComplete = false;
  let candidateRegistered = false;
  let guidedSetting: { key: string; value: number | boolean } | null = null;
  const reference = { id: "reference", name: "MLXL3", commit: "a".repeat(40) };
  const variant = {
    id: "variant",
    name: "Grouped verifier",
    commit: "b".repeat(40),
  };
  const incompatible = {
    id: "incompatible-build",
    name: "Different bridge build",
    commit: "c".repeat(40),
    compatible: false,
    reasons: ["Native bridge protocol 2. Expected protocol 1."],
  };
  const comparison = {
    id: "recorded-comparison",
    artifact_ids: ["recorded-evidence"],
    raw_artifact_id: "raw-imported-evidence",
    sample_provenance: { hashes_verified: 1, hashes_reported: 32 },
    comparison_conditions: { power: "AC Power", model_state: "resident" },
    token_evidence: "Ordered token IDs",
    decision: {
      verdict: "trade-off",
      metric: "decode_tps",
      phase: "confirmation",
      plan: {
        min_pairs: 8,
        minimum_effect_pct: 5,
        max_ttft_increase_pct: 3,
        max_memory_increase_pct: 2,
      },
      cases: [
        {
          case: "primary",
          valid_pairs: 8,
          quality: "passed",
          unit: "tok/s",
          objective: {
            baseline: 52.12,
            candidate: 56,
            effect_pct: 7.44,
            interval_pct: [4, 9.5],
          },
          guards: {
            ttft_ms: {
              unit: "ms",
              samples: { baseline: 400, candidate: 430, effect_pct: 7.5 },
            },
            peak_memory_bytes: {
              unit: "bytes",
              samples: { baseline: 1048576, candidate: 1048576, effect_pct: 0 },
            },
          },
        },
        {
          case: "held_out",
          held_out: true,
          valid_pairs: 2,
          quality: "passed",
          unit: "tok/s",
          objective: { baseline: 51, candidate: 54, effect_pct: 5.88 },
        },
      ],
    },
  };
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: async (value: string) => {
          if (sessionStorage.getItem("reject-brief")) throw new Error("Denied");
          sessionStorage.setItem("copied-brief", value);
        },
      },
    });
  });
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
        experiment_brief: experimentBrief,
        proposal_evidence: {
          measurement: "Generation measured",
          attribution: "Operation and cost to verify",
          profile_available: true,
        },
        capture_plan: {
          title: "Measure the proposed operation",
          finding: "The proposed call still needs its own timing.",
          instruction:
            "Replay the saved request and record the caller, call count and total wall time.",
          operation: "verify_tokens_exact",
        },
        baseline_id: "run-verified",
        benchmark_details_version: 2,
        proposal_selection_version: 2,
        baseline_metrics: [
          { label: "Decode throughput", value: 52.12, unit: "tok/s" },
        ],
        prior_benchmarks: [
          {
            id: "historical-inkling",
            kind: "registry",
            title: "Pack Q, R and gate",
            outcome: "inconclusive",
            condition: "Inkling · different conditions",
            metric: "Decode throughput",
            unit: "tok/s",
            conditions: [
              { label: "Prompt tokens", current: "30", recorded: "41" },
              {
                label: "Model loading",
                current: "Fresh process",
                recorded: "resident",
              },
              {
                label: "Power",
                current: "AC Power",
                recorded: "Battery Power",
              },
            ],
            measurements: [
              {
                prompt_tokens: 41,
                pairs: 8,
                control_tps: 28.44,
                candidate_tps: 28.5,
                median_paired_change_pct: -1.17,
              },
            ],
          },
        ],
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
  await page.route(
    "**/investigations/research-progress/verification",
    async (route) => {
      if (route.request().method() === "POST") {
        expect(route.request().postDataJSON()).toEqual({
          version: 1,
          evidence: "sample",
        });
        imported = true;
        await route.fulfill({ json: comparison });
      } else {
        await route.fulfill({
          json: { available: true, comparison: imported ? comparison : null },
        });
      }
    },
  );
  await page.route("**/api/v1/engines", async (route) => {
    expect(route.request().method()).toBe("POST");
    expect(route.request().postDataJSON()).toEqual({
      adapter: "mlxl3",
      path: "/tmp/variant-checkout",
      revision: "HEAD",
      executable: "/tmp/variant-mlxl3",
    });
    candidateRegistered = true;
    await route.fulfill({ json: incompatible });
  });
  await page.route(
    "**/investigations/research-progress/verification/guided",
    async (route) => {
      if (route.request().method() === "POST") {
        const body = route.request().postDataJSON();
        guidedMode = body.mode;
        guidedSetting = body.setting ?? null;
        if (guidedSetting) {
          expect(body).toEqual({
            mode: "check",
            setting: { key: "mtp", value: false },
          });
        } else {
          expect(body).toEqual({
            mode: guidedMode,
            candidate_engine_id: variant.id,
          });
        }
        guidedState = "running";
      }
      const isCheck = guidedMode === "check";
      await route.fulfill({
        json: {
          available: true,
          reference,
          candidates: [variant],
          builds: [
            {
              ...variant,
              compatible: true,
              reasons: ["Native bridge and dependencies match."],
              changes: {
                paths: ["native/src/qwen35.rs"],
                total: 1,
                proposal_path: "native/src/inkling2.rs",
                touches_proposal: false,
              },
            },
            ...(candidateRegistered ? [incompatible] : []),
          ],
          estimate: {
            full: { loads: 36, seconds: 240 },
            check: { loads: 4, seconds: 28 },
            based_on: "Estimate uses the saved model load and request time.",
          },
          settings: {
            key: "mtp_depth",
            current: 3,
            values: [1, 2],
            can_disable_mtp: true,
          },
          check: checkPassed
            ? {
                state: "passed",
                message: "Both builds loaded and produced identical output.",
                candidate: variant,
                cases: [
                  { case: "primary", state: "passed" },
                  { case: "held-out", state: "passed" },
                ],
                raw_artifact_id: "raw-check-evidence",
              }
            : null,
          comparison: confirmationComplete
            ? {
                ...comparison,
                id: "guided-comparison",
                candidate: variant,
                artifact_ids: ["raw-local-evidence"],
                raw_artifact_id: "raw-local-evidence",
                sample_provenance: {
                  hashes_verified: 32,
                  hashes_reported: 0,
                },
              }
            : null,
          job:
            guidedState === "idle"
              ? null
              : {
                  id: "guided-job",
                  state: guidedState,
                  mode: guidedMode,
                  candidate: guidedSetting
                    ? { ...reference, name: "MTP disabled" }
                    : variant,
                  setting: guidedSetting,
                  raw_artifact_id:
                    guidedState === "cancelled" ? "raw-partial-evidence" : null,
                  progress: {
                    completed: isCheck ? 2 : 3,
                    total: isCheck ? 4 : 16,
                    message: "Measuring the candidate",
                  },
                },
        },
      });
    },
  );
  await page.route("**/jobs/guided-job/cancel", async (route) => {
    expect(route.request().method()).toBe("POST");
    guidedState = "cancelled";
    await route.fulfill({ json: { id: "guided-job", status: "cancelled" } });
  });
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
  await expect(
    page.getByText("Generation measured", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Measure the proposed operation" }),
  ).toBeVisible();
  await expect(
    page.getByText("The proposed call still needs its own timing."),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Capture CPU profile" }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Open baseline profiles" }),
  ).toHaveAttribute("href", /run-verified\/profiles$/);
  await page.getByText("How to test the change", { exact: true }).click();
  await expect(
    page.getByText("Re-run the same prompt and compare exact output tokens."),
  ).toBeVisible();
  await page.getByText("Prior benchmarks (1)", { exact: true }).click();
  const history = page.getByRole("table", {
    name: "Decode throughput by trial",
  });
  await expect(
    history.getByRole("columnheader", { name: "Baseline median (tok/s)" }),
  ).toBeVisible();
  await expect(history.getByRole("cell", { name: "28.44" })).toBeVisible();
  await expect(history.getByRole("cell", { name: "28.50" })).toBeVisible();
  await expect(history.getByRole("cell", { name: "-1.17%" })).toBeVisible();
  await expect(page.getByText("Inconclusive", { exact: true })).toBeVisible();
  await expect(
    page.getByText("Battery Power in the benchmark", { exact: true }),
  ).toBeHidden();
  await page.getByText("Measurements and protocol", { exact: true }).click();
  await expect(
    page.getByText("Battery Power in the benchmark", { exact: true }),
  ).toBeVisible();
  const measured = page.getByRole("region", { name: "Measured baseline" });
  await expect(measured.getByText("Decode throughput")).toBeVisible();
  await expect(measured.getByText("52.1 tok/s")).toBeVisible();
  const copy = page.getByRole("button", { name: "Copy experiment brief" });
  await copy.click();
  await expect(page.getByText("Experiment brief copied.")).toBeVisible();
  expect(
    await page.evaluate(() => sessionStorage.getItem("copied-brief")),
  ).toBe(experimentBrief);
  await page.evaluate(() => sessionStorage.setItem("reject-brief", "1"));
  await copy.click();
  const manual = page.getByRole("textbox", { name: "Experiment brief" });
  await expect(manual).toHaveValue(experimentBrief);
  await expect(manual).toBeFocused();

  const coverage = page.getByRole("region", { name: "Research coverage" });
  await expect(coverage).toBeHidden();
  await page.getByText("Evidence and report details", { exact: true }).click();
  await expect(page.getByRole("heading", { name: "Observed" })).toBeVisible();
  await expect(
    page.getByText("18 speculative blocks executed.", { exact: true }),
  ).toBeVisible();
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
  await page.getByText("Verify this proposal", { exact: true }).click();
  await expect(
    page.getByText(/^Candidate engine Grouped verifier/),
  ).toBeVisible();
  await expect(
    page
      .getByRole("paragraph")
      .filter({ hasText: /36 model loads · about 4 min/ }),
  ).toBeVisible();
  await expect(
    page
      .getByRole("paragraph")
      .filter({ hasText: /4 model loads · about 28 seconds/ }),
  ).toBeVisible();
  await expect(
    page.getByText(
      /Proposed file native\/src\/inkling2\.rs is absent from this diff/,
    ),
  ).toBeVisible();
  await page.getByText("1 changed file", { exact: true }).click();
  await expect(
    page.getByText("native/src/qwen35.rs", { exact: true }),
  ).toBeVisible();
  const register = page.getByText("Register a candidate build", {
    exact: true,
  });
  await register.click();
  const registration = register.locator("..");
  await registration
    .getByLabel("Local checkout path")
    .fill("/tmp/variant-checkout");
  await registration
    .getByLabel("MLXL3 executable path")
    .fill("/tmp/variant-mlxl3");
  await registration
    .getByRole("button", { name: "Register MLXL3 build" })
    .click();
  await expect(
    page.getByText("Registered builds (2)", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText("Compatible", { exact: true })).toBeVisible();
  await expect(page.getByText("Incompatible", { exact: true })).toBeVisible();
  await expect(
    page.getByText("Native bridge protocol 2. Expected protocol 1."),
  ).toBeVisible();
  await page.getByRole("button", { name: "Run quick check" }).click();
  await expect(
    page.getByRole("progressbar", {
      name: "Quick check model loads completed",
    }),
  ).toHaveAttribute("value", "2");
  await expect(page.getByText("2 of 4 model loads completed")).toBeVisible();
  guidedState = "completed";
  checkPassed = true;
  await expect(
    page.getByRole("heading", { name: "Quick check result" }),
  ).toBeVisible();
  await expect(
    page.getByText("Primary prompt passed · Held-out prompt passed"),
  ).toBeVisible();
  const scopeStatus = page.locator(
    'dl[aria-label="Comparison readiness and proposal scope"]',
  );
  await expect(scopeStatus).toContainText("Settings and output matched");
  await expect(scopeStatus).toContainText("Target file unchanged");
  await expect(scopeStatus).toContainText("Link to proposal");
  await expect(
    page.getByRole("link", { name: "Download quick check evidence" }),
  ).toHaveAttribute("href", /\/artifacts\/raw-check-evidence$/);
  await expect(
    page.getByRole("heading", { name: "Paired benchmark result" }),
  ).toBeHidden();
  await page.getByRole("button", { name: "Run paired benchmark" }).click();
  await expect(
    page.getByRole("progressbar", { name: "Benchmark pairs completed" }),
  ).toHaveAttribute("value", "3");
  await expect(page.getByText("3 of 16 pairs completed")).toBeVisible();
  await page.reload();
  await page.getByRole("button", { name: "Cancel benchmark" }).click();
  await expect(page.getByText("Benchmark cancelled.")).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Download partial sample evidence" }),
  ).toHaveAttribute("href", /\/artifacts\/raw-partial-evidence$/);
  await page.getByText("Import external comparison", { exact: true }).click();
  await page.getByLabel("Comparison JSON").setInputFiles({
    name: "comparison.json",
    mimeType: "application/json",
    buffer: Buffer.from('{"version":1,"evidence":"sample"}'),
  });
  await page.getByRole("button", { name: "Import comparison" }).click();
  await expect(
    page.getByText("Imported comparison", { exact: true }),
  ).toBeVisible();
  const paired = page.getByRole("table", { name: "Primary paired comparison" });
  await expect(paired).toContainText("+7.44%");
  await expect(paired).toContainText("+4.00% to +9.50%");
  await expect(paired).toContainText("430 ms");
  await expect(
    page.getByText("8 valid pairs · 8 required · Output parity passed"),
  ).toBeVisible();
  await expect(
    page.getByText("2 valid pairs · 8 required · Output parity passed"),
  ).toBeVisible();
  await expect(page.getByText("Minimum objective improvement")).toBeVisible();
  await expect(
    page.getByText(/MetalLab verified 1 hash against raw samples/),
  ).toContainText("31 hashes were supplied as reported digests.");
  await page.getByText("Decision and sample evidence", { exact: true }).click();
  await expect(
    page.getByRole("link", { name: "Download raw sample evidence" }),
  ).toHaveAttribute("href", /\/artifacts\/raw-imported-evidence$/);
  await expect(
    page.getByRole("link", { name: "Download imported evidence" }),
  ).toHaveAttribute("href", /\/artifacts\/recorded-evidence$/);
  await page.reload();
  await expect(paired).toBeVisible();
  await page.getByRole("button", { name: "Run paired benchmark" }).click();
  await expect(page.getByText("3 of 16 pairs completed")).toBeVisible();
  guidedState = "completed";
  confirmationComplete = true;
  await expect(
    page.getByRole("heading", { name: "Paired benchmark result" }),
  ).toBeVisible();
  await expect(
    page.getByText("MetalLab verified 32 hashes against raw samples."),
  ).toBeVisible();
  await page.setViewportSize({ width: 390, height: 780 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  const advanced = page.getByText(
    "Advanced · compare settings on the same build",
    { exact: true },
  );
  await advanced.click();
  const settings = advanced.locator("..");
  const mtp = settings.getByLabel("Candidate MTP setting");
  await expect(mtp.getByRole("option", { name: "Depth 2" })).toHaveCount(1);
  await mtp.selectOption("off");
  await expect(
    settings.getByText("Settings-only comparison", { exact: true }),
  ).toBeVisible();
  await settings.getByRole("button", { name: "Run quick check" }).click();
  await expect(page.getByText("Candidate MTP disabled")).toBeVisible();
});

test("discovers models once and remembers a compatible selection", async ({
  page,
  agent,
}) => {
  const models = [
    {
      path: "/local/incompatible",
      name: "Incompatible",
      kind: "unsupported",
      ready: false,
    },
    {
      path: "/local/first",
      name: "First checkpoint",
      kind: "mlxl3",
      ready: true,
    },
    {
      path: "/local/second",
      name: "Second checkpoint",
      kind: "mlxl3",
      ready: true,
    },
  ];
  await page.route("**/api/v1/state", (route) =>
    route.fulfill({
      json: {
        fixture: false,
        engines: [],
        investigations: [],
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
        settings: { workspace: "/private/discovery" },
      },
    }),
  );
  let scans = 0;
  let launches = 0;
  await page.route("**/api/v1/local-models/search", (route) => {
    scans += 1;
    expect(route.request().postDataJSON()).toEqual({});
    return route.fulfill({
      json: { items: models, searched: ["/local"], truncated: false },
    });
  });
  await page.route("**/api/v1/research-profiles?*", (route) =>
    route.fulfill({
      json: {
        desktop: { available: false },
        source: { status: "matched", selection: "a".repeat(64) },
      },
    }),
  );
  await page.route("**/api/v1/investigations", (route) => {
    launches += 1;
    return route.abort();
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  const picker = page.getByRole("combobox", { name: "Model", exact: true });
  await expect(picker).toHaveValue(models[1].path);
  expect(scans).toBe(1);
  await picker.selectOption(models[2].path);
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  await expect(picker).toBeHidden();
  await page.getByRole("link", { name: "Setup", exact: true }).click();
  await expect(picker).toHaveValue(models[2].path);
  expect(scans).toBe(1);
  await page.reload();
  await expect(picker).toHaveValue(models[2].path);
  expect(scans).toBe(2);
  expect(launches).toBe(0);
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
  const advanced = launcher.getByText("Advanced options", { exact: true });
  const publicSearch = launcher.getByRole("checkbox", {
    name: "Search public papers and upstream code",
  });
  await expect(publicSearch).toBeHidden();
  await expect(
    launcher.getByRole("button", { name: "Choose source manually" }),
  ).toBeHidden();
  await expect(
    launcher.getByText("/local/engine", { exact: true }),
  ).toBeHidden();
  await advanced.click();
  await expect(publicSearch).toBeVisible();
  await expect(publicSearch).not.toBeChecked();
  await expect(
    launcher.getByRole("button", { name: "Measure model" }),
  ).toBeEnabled();
  await launcher
    .getByLabel("Optimization objective")
    .selectOption("prefill_tps");
  await advanced.click();
  await launcher
    .getByRole("button", { name: "Investigate performance" })
    .click();
  await expect(page).toHaveURL(/#setup\/automatic$/);
  expect(launch).toMatchObject({
    model_path: model.path,
    engine_selection: selection,
    research: { public_research: false, objective: "prefill_tps" },
  });
  expect(launch).not.toHaveProperty("engine_id");
});

test("offers direct manual source recovery when discovery cannot match a checkout", async ({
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
          executable: profileEngine ? "/local/bin/optimized" : engine.runtime,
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
      id: launch.measure_only ? "measure-only" : "new-run",
      status: launch.measure_only ? "completed" : "queued",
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
  await expect(models).toHaveValue(model.path);
  const launcher = page.getByRole("region", { name: "Optimization agent" });
  const manual = launcher.getByRole("button", {
    name: "Choose source manually",
  });
  await expect(
    launcher.getByRole("button", { name: "Investigate performance" }),
  ).toBeDisabled();
  const measure = launcher.getByRole("button", { name: "Measure model" });
  await expect(measure).toBeEnabled();
  await launcher
    .getByRole("combobox", { name: "Workload" })
    .selectOption("long");
  await expect(
    launcher.getByText(/Controlled baseline · up to 128 output tokens/),
  ).toBeVisible();
  await measure.click();
  await expect(page).toHaveURL(/#setup\/measure-only$/);
  expect(launch).toEqual({
    model_path: model.path,
    measure_only: true,
    workload_preset: "long",
  });
  await page.getByRole("link", { name: "New investigation" }).click();
  await expect(manual).toBeVisible();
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
    configuration.getByRole("button", { name: "Investigate performance" }),
  ).toBeEnabled();

  engines.unshift({
    ...engines[1],
    id: "another",
    source_path: "/local/another",
    runtime: "/local/bin/another",
  });
  await page.reload();
  await expect(models).toHaveValue(model.path);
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
  await launcher.getByText("Advanced options", { exact: true }).click();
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
  await launcher.getByText("Advanced options", { exact: true }).click();
  await launcher
    .getByRole("button", { name: "Investigate performance" })
    .click();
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

test("run history filters, compares recorded measurements and repeats a selected baseline", async ({
  page,
  agent,
}) => {
  const workload = {
    id: "short",
    name: "Short prompt",
    prompt: "Explain a cache.",
    seed: 0,
    max_tokens: 32,
  };
  const checkpoint = {
    id: "checkpoint",
    name: "Test checkpoint",
    fingerprint: "checkpoint-fp",
  };
  const alternate = {
    id: "alternate",
    name: "Other checkpoint",
    fingerprint: "alternate-fp",
  };
  const engineA = {
    id: "rev-a",
    name: "Engine A",
    commit: "a".repeat(40),
    kind: "mlxl3",
  };
  const engineB = {
    id: "rev-b",
    name: "Engine B",
    commit: "b".repeat(40),
    kind: "mlxl3",
  };
  const cases = [
    {
      id: "baseline-a",
      model: checkpoint,
      engine: engineA,
      decode: 40,
      condition: "fresh process and model per trial; OS caches uncontrolled",
    },
    {
      id: "baseline-b",
      model: checkpoint,
      engine: engineB,
      decode: 36,
      condition: "Resident model",
    },
    {
      id: "baseline-other",
      model: alternate,
      engine: engineA,
      decode: 64,
      condition: "Resident model",
    },
  ];
  const runs = cases.map(({ id, model, engine, decode, condition }, index) => ({
    id,
    created_at: `2026-01-0${index + 1}T10:00:00Z`,
    status: "completed",
    engine_id: engine.id,
    model_id: model.id,
    workload_id: workload.id,
    metrics: { decode_tps: decode, ttft_ms: 90 },
    manifest: { engine, model, workload, condition },
    samples: [{ prompt_tokens: 17 }],
  }));
  const repeated = { ...runs[0], id: "baseline-repeat", status: "queued" };
  const state = {
    fixture: false,
    engines: [engineA, engineB],
    models: [checkpoint, alternate],
    workloads: [workload],
    investigations: [],
    experiments: [
      {
        id: "comparison-b",
        run_id: "baseline-b",
        plan: { objective: "decode_tps" },
        decision: { verdict: "regression" },
      },
    ],
    jobs: [],
    runs,
    profiles: [],
    artifacts: [],
    hypotheses: [],
    sessions: [],
    capabilities: {},
    settings: {},
  };
  let repeatedPath = "";
  await page.route("**/api/v1/state", (route) =>
    route.fulfill({ json: state }),
  );
  await page.route("**/api/v1/runs/*", (route) => {
    const id = new URL(route.request().url()).pathname.split("/").at(-1);
    return route.fulfill({ json: runs.find((row) => row.id === id) });
  });
  await page.route("**/api/v1/baselines/*/repeat", (route) => {
    repeatedPath = new URL(route.request().url()).pathname;
    expect(route.request().postDataJSON()).toEqual({});
    runs.unshift(repeated);
    return route.fulfill({ json: { run_id: repeated.id } });
  });
  await page.goto(
    agent.url + "/#token=" + encodeURIComponent(await agent.token()),
  );
  await page.getByRole("link", { name: "Runs", exact: true }).click();
  const history = page.getByRole("table", { name: "Run history" });
  const filters = page.getByRole("group", { name: "Filter run history" });
  await expect(history.getByRole("row")).toHaveCount(4);
  await filters.getByLabel("Model").selectOption("checkpoint-fp");
  await expect(history.getByRole("row")).toHaveCount(3);
  await filters.getByLabel("Revision").selectOption(engineB.commit);
  await filters.getByLabel("Objective").selectOption("decode_tps");
  await filters.getByLabel("Verdict").selectOption("regression");
  await expect(history.getByRole("row")).toHaveCount(2);
  await expect(history.getByRole("row").nth(1)).toContainText("bbbbbbbbbb");
  for (const label of ["Revision", "Objective", "Verdict"])
    await filters.getByLabel(label).selectOption("");
  await history
    .getByRole("row")
    .filter({ hasText: "aaaaaaaaaa" })
    .getByRole("checkbox")
    .check();
  await history
    .getByRole("row")
    .filter({ hasText: "bbbbbbbbbb" })
    .getByRole("checkbox")
    .check();
  const comparison = page.getByRole("table", { name: "Baseline comparison" });
  await expect(
    comparison.getByRole("row").filter({ hasText: "Decode throughput" }),
  ).toContainText("-10%");
  await expect(comparison).toContainText("Fresh model process");
  await expect(comparison).toContainText("17");
  await expect(page.getByText(/different startup conditions/)).toBeVisible();
  await page.setViewportSize({ width: 390, height: 780 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await history
    .getByRole("row")
    .filter({ hasText: "aaaaaaaaaa" })
    .getByRole("link", { name: "Short prompt" })
    .click();
  await page.getByRole("button", { name: "Repeat baseline" }).click();
  await expect(page).toHaveURL(/#runs\/baseline-repeat$/);
  expect(repeatedPath).toBe("/api/v1/baselines/baseline-a/repeat");
});
