import { defineConfig } from "@playwright/test";

// Each test starts its own authenticated local agent and private data directory.
export default defineConfig({
  testDir: "./tests",
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 20_000 },
  reporter: "list",
  use: {
    viewport: { width: 1360, height: 960 },
    colorScheme: "light",
    launchOptions: { executablePath: process.env.METALLAB_TEST_BROWSER },
    trace: "off",
    video: "off",
  },
});
