import { defineConfig } from "astro/config";

export default defineConfig({
  // The public address is chosen before publishing; until then pages carry no canonical link.
  trailingSlash: "always",
  // Astro 7 defaults to "jsx", which removes the space between inline elements such as links.
  compressHTML: true,
  // Shiki highlighting is not supported by the CSP below, and the site shows no code blocks.
  markdown: { syntaxHighlight: false },
  // Hashes every script and style Astro emits into a CSP meta tag on each page.
  security: { csp: true },
});
