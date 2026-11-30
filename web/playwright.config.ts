import { defineConfig } from "@playwright/test";

const desktop = { width: 1440, height: 900 };
const phone = { width: 390, height: 844 };

export default defineConfig({
  testDir: "tests",
  fullyParallel: true,
  reporter: "list",
  use: {
    baseURL: "http://localhost:4321",
    browserName: "chromium",
    // The site has no motion; this keeps axe from measuring colours mid-transition.
    reducedMotion: "reduce",
  },
  // CSP only runs in the built site, so tests use `astro preview`, never `astro dev`.
  webServer: {
    command: "npm run preview -- --port 4321",
    url: "http://localhost:4321",
    reuseExistingServer: false,
  },
  // colorScheme is set per project so it applies before the first paint.
  projects: [
    { name: "desktop-light", use: { viewport: desktop, colorScheme: "light" } },
    { name: "desktop-dark", use: { viewport: desktop, colorScheme: "dark" } },
    { name: "phone-light", use: { viewport: phone, colorScheme: "light" } },
    { name: "phone-dark", use: { viewport: phone, colorScheme: "dark" } },
  ],
});
