import { defineConfig } from "cf/config";
import site from "./src/site.json" with { type: "json" };

/** A Worker of its own that only serves the files of `dist`. It does not touch any other Worker of the account. */
export default defineConfig({
  worker: {
    name: site.worker,
    compatibilityDate: "2026-12-01",
    domains: [site.domain],
    workersDev: false,
    previewUrls: false,
    assets: { notFoundHandling: "none" },
  },
});
