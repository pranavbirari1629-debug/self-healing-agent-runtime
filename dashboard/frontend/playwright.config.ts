import { defineConfig } from "@playwright/test";
const url = "http://127.0.0.1:8128";
export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  timeout: 15000,
  use: {
    baseURL: url,
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
  },
  webServer: {
    command: "python ../../launch.py --port 8128",
    url,
    timeout: 15000,
  },
});
