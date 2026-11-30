import { readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

const WCAG_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

// Every built page is tested, so a new page is covered without editing this file.
function builtRoutes(): string[] {
  const routes: string[] = [];
  for (const entry of readdirSync("dist", { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const path = relative("dist", join(entry.parentPath, entry.name)).replaceAll("\\", "/");
    if (path === "index.html") routes.push("/");
    else if (path.endsWith("/index.html")) routes.push(`/${path.slice(0, -"index.html".length)}`);
    else if (path === "404.html") routes.push("/404.html");
  }
  return routes.sort();
}

// Console errors include CSP violations, which axe cannot see.
async function collectErrors(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  await page.addInitScript(() => {
    document.addEventListener("securitypolicyviolation", (event) => {
      console.error(`CSP blocked ${event.blockedURI} (${event.violatedDirective})`);
    });
  });
  return errors;
}

test("the theme toggle switches, is remembered and stays accessible", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== "desktop-light", "Toggle check runs once.");
  await page.goto("/");
  const toggle = page.getByRole("button", { name: "Dark theme" });
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  await toggle.click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  const results = await new AxeBuilder({ page }).withTags(WCAG_TAGS).analyze();
  expect(results.violations.map((violation) => violation.id)).toEqual([]);
});

test("every evidence crop opens and loads with its reading as its text", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== "desktop-light", "Evidence check runs once.");
  await page.goto("/");
  const readings = page.locator(".readings details");
  expect(await readings.count()).toBe(4);
  for (const reading of await readings.all()) {
    await reading.locator("summary").click();
    const image = reading.locator("img");
    await expect(image).toHaveAttribute("alt", /\S/);
    await expect
      .poll(() => image.evaluate((element: HTMLImageElement) => element.naturalWidth))
      .toBeGreaterThan(0);
  }
});

for (const route of builtRoutes()) {
  test.describe(route, () => {
    test("meets WCAG 2.2 AA with no console or CSP errors", async ({ page }) => {
      const errors = await collectErrors(page);
      await page.goto(route);
      const results = await new AxeBuilder({ page }).withTags(WCAG_TAGS).analyze();
      const violations = results.violations.map(
        (violation) =>
          `${violation.id}: ${violation.nodes.map((node) => node.target.join(" ")).join(" | ")}`,
      );
      expect(violations).toEqual([]);
      expect(errors).toEqual([]);
    });

    test("fits the viewport without horizontal scrolling", async ({ page }) => {
      await page.goto(route);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
    });

    test("starts keyboard navigation at a visible skip link", async ({ page }) => {
      await page.goto(route);
      await page.keyboard.press("Tab");
      const focused = page.locator(":focus");
      await expect(focused).toHaveText("Skip to content");
      const outline = await focused.evaluate((element) => getComputedStyle(element).outlineStyle);
      expect(outline).not.toBe("none");
    });

    test("reflows at 320 px (WCAG 1.4.10)", async ({ page }, testInfo) => {
      test.skip(testInfo.project.name !== "phone-light", "Width test runs once.");
      await page.setViewportSize({ width: 320, height: 640 });
      await page.goto(route);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
    });

    test("nothing animates without the visitor's input (WCAG 2.2.2)", async ({
      page,
    }, testInfo) => {
      test.skip(testInfo.project.name !== "desktop-light", "Motion check runs once.");
      await page.emulateMedia({ reducedMotion: "no-preference" });
      await page.goto(route);
      await page.waitForTimeout(1000);
      const running = await page.evaluate(
        () =>
          document.getAnimations().filter((animation) => animation.playState === "running").length,
      );
      expect(running).toBe(0);
    });
  });
}
