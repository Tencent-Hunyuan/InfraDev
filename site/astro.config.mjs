import { defineConfig } from "astro/config";
import react from "@astrojs/react";

// GitHub Pages serves a project site under /<repo>/; .github/workflows/pages.yml
// passes that prefix as SITE_BASE. Every internal link goes through
// src/lib/url.ts, so a build with the default base works at the root.
export default defineConfig({
  site: process.env.SITE_URL || "http://localhost:4321",
  base: process.env.SITE_BASE || "/",
  integrations: [react()],
  trailingSlash: "ignore",
});
