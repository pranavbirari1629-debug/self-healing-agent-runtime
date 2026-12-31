import { test, expect, type Page } from "@playwright/test";
async function open(page: Page) {
  await page.goto("/");
  await expect(page.getByText("Recovered · retry")).toBeVisible();
}
test("run, inspect, filter logs, export", async ({ page }) => {
  await open(page);
  await page.getByRole("button", { name: /Attempt 2/ }).click();
  await expect(page.getByText(/"records_synced": 24/).first()).toBeVisible();
  const search = page.getByRole("searchbox");
  await search.fill("xyznotpresent");
  await expect(page.getByText(/No log records/)).toBeVisible();
  await search.fill("orchestration");
  await page.getByRole("button", { name: "INFO", exact: true }).click();
  await expect(page.locator(".log-row").first()).toBeVisible();
  await page.locator(".log-row__summary").first().click();
  await expect(page.locator(".json-pre")).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByText("Export run").click();
  expect((await download).suggestedFilename()).toMatch(/^dash-.*json$/);
});
test("failed rerun clears stale success, logs and download", async ({
  page,
}) => {
  await open(page);
  await page.route("**/api/run", (r) => r.abort());
  await page.getByText("Run scenario").click();
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page.locator(".trace,.log-row")).toHaveCount(0);
  await expect(page.getByText("Export run")).toHaveCount(0);
});
test("loading and empty state", async ({ page }) => {
  let done: () => void = () => {};
  const pending = new Promise<void>((resolve) => {
    done = resolve;
  });
  await page.route("**/api/scenarios", async (r) => {
    await pending;
    await r.fulfill({ json: { scenarios: [] } });
  });
  await page.goto("/");
  await expect(page.getByText("Connecting to SHAR…")).toBeVisible();
  done();
  await expect(page.getByText("No scenarios available.")).toBeVisible();
});
test("all scenario buttons execute and guard can veto retries", async ({
  page,
}) => {
  await open(page);
  for (let i = 1; i < 8; i++) {
    await page.locator("aside button").nth(i).click();
    await expect(page.locator(".trace")).toHaveCount(0);
    await page.getByText("Run scenario").click();
    await expect(page.locator(".trace button")).toHaveCount(
      [2, 1, 2, 1, 1, 1, 3, 4][i],
    );
  }
  await page.getByRole("switch").click();
  await page.getByText("Run scenario").click();
  await expect(page.getByText("Escalated", { exact: true })).toBeVisible();
  await expect(page.locator(".trace button")).toHaveCount(2);
});
test("agent uses one tool and verifies the goal", async ({ page }) => {
  await open(page);
  await page.getByRole("button", { name: "Agent", exact: true }).click();
  await page.getByText("Run agent").click();
  await expect(page.getByText("Scripted · Completed")).toBeVisible();
  await expect(page.locator("pre:visible").first()).toHaveText("24");
  await expect(
    page
      .getByText("Goal verification")
      .locator("..")
      .getByText("Verified", { exact: true }),
  ).toBeVisible();
});
test("benchmark runs four configurations", async ({ page }) => {
  await open(page);
  await page.getByText("Benchmarks", { exact: true }).click();
  await page.getByText("Run benchmark").click();
  await expect(page.locator(".bar")).toHaveCount(4);
  await expect(page.locator("tbody tr")).toHaveCount(16);
});
test("mobile lab and results fit viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 840 });
  await open(page);
  for (const tab of ["Recovery lab", "Agent", "Benchmarks"]) {
    await page.getByRole("button", { name: tab, exact: true }).click();
    if (tab === "Agent") {
      await page.getByText("Run agent").click();
      await expect(page.getByText("Scripted · Completed")).toBeVisible();
    }
    if (tab === "Benchmarks") {
      await page.getByText("Run benchmark").click();
      await expect(page.locator(".bar")).toHaveCount(4);
    }
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBe(390);
  }
});
test("live mode requires explicit confirmation and sends only planner selection", async ({
  page,
}) => {
  await page.route("**/api/health", async (route) => {
    const response = await route.fetch();
    await route.fulfill({
      json: { ...(await response.json()), live_enabled: true },
    });
  });
  let calls = 0;
  await page.route("**/api/agent", async (route) => {
    calls++;
    expect(route.request().headers()["x-shar-live"]).toBe("confirm");
    expect(route.request().postDataJSON()).toEqual({ planner: "gemini" });
    await route.fulfill({ status: 403, json: { message: "Test rejection" } });
  });
  await open(page);
  await page.getByRole("button", { name: "Agent", exact: true }).click();
  await page.getByLabel("Planner").selectOption("gemini");
  page.once("dialog", (d) => d.dismiss());
  await page.getByText("Run Gemini").click();
  expect(calls).toBe(0);
  page.once("dialog", (d) => d.accept());
  await page.getByText("Run Gemini").click();
  await expect(page.getByRole("alert")).toHaveText("Test rejection");
  expect(calls).toBe(1);
});
test("compare, inspect a different policy and clear stale traces", async ({
  page,
}) => {
  await open(page);
  await page.getByRole("button", { name: "Use dark theme" }).click();
  await page.getByRole("button", { name: /Delayed recovery/ }).click();
  await page.getByRole("button", { name: "Compare policies" }).click();
  await expect(page.locator(".policy-cards button")).toHaveCount(3);
  await expect(page.locator(".trace button")).toHaveCount(3);
  await page.getByRole("button", { name: /Attempt 3/ }).click();
  await page.getByRole("button", { name: /Adaptive Escalated/ }).click();
  await expect(page.locator(".trace button")).toHaveCount(2);
  await expect(page.locator(".detail h2")).toHaveText("Attempt 1");
  await page.getByRole("button", { name: /Stale backup/ }).click();
  await expect(page.locator(".policy-cards")).toHaveCount(0);
  await page.getByText("Run scenario").click();
  await expect(page.locator(".metrics")).toContainText("Recovered · fallback");
  await expect(page.locator(".metrics")).toContainText("Failed");
  await open(page);
  await expect(
    page.getByRole("button", { name: "Use light theme" }),
  ).toBeVisible();
});
