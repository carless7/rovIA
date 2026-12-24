import { existsSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import type { Connect, Plugin } from "vite";
import { defaultClientConditions } from "vite";
import { defineConfig } from "vitest/config";
import site from "./src/site.json" with { type: "json" };
import strings from "./src/strings.json" with { type: "json" };

const root = import.meta.dirname;
const TYPES: Record<string, string> = { json: "application/json", png: "image/png", jpg: "image/jpeg" };

/** Writes the site data and the English texts into index.html, so that it says something before the script loads. */
const texts: Plugin = {
  name: "texts",
  transformIndexHtml: {
    order: "pre",
    handler: (html) =>
      html
        .replace(/(data-i18n="([\w.]+)"[^>]*>)(?=<\/)/g, (_, tag, key: keyof typeof strings) => {
          if (!strings[key]) throw new Error(`index.html uses an unknown text: ${key}`);
          return tag + strings[key].en.replace("{name}", site.name);
        })
        .replaceAll("%NAME%", site.name)
        .replaceAll("%ADDRESS%", `https://${site.domain}`)
        .replaceAll("%REPOSITORY%", site.repository),
  },
};

/**
 * The gallery, the model and the results come from the training side. Until they exist, development uses the made-up
 * files in dev-data. WEB_DATA=folder forces a folder, also when previewing a build.
 */
function dataFiles(forced: string | undefined): Connect.NextHandleFunction {
  return (request, response, next) => {
    const path = decodeURIComponent((request.url ?? "").split("?")[0]);
    if (!/^\/(gallery\/|model\/|results\.json$)/.test(path) || path.includes("..")) return next();
    if (!forced && existsSync(join(root, "public", path))) return next();
    const file = join(resolve(root, forced ?? "dev-data"), path);
    if (!existsSync(file) || !statSync(file).isFile()) return void response.writeHead(404).end();
    response.setHeader("Content-Type", TYPES[path.split(".").pop()!] ?? "application/octet-stream");
    response.end(readFileSync(file));
  };
}

/** The headers of the real host, read from the same file it reads. Only handles what that file uses. */
function hostHeaders(): Connect.NextHandleFunction {
  const rules: { match: RegExp; headers: [string, string][] }[] = [];
  for (const line of readFileSync(join(root, "public/_headers"), "utf8").split(/\r?\n/)) {
    if (!line.trim() || line.startsWith("#")) continue;
    if (/^\S/.test(line)) {
      const pattern = line.trim().replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace("*", ".*");
      rules.push({ match: new RegExp(`^${pattern}$`), headers: [] });
    } else {
      const [name, ...value] = line.split(":");
      rules.at(-1)!.headers.push([name.trim(), value.join(":").trim()]);
    }
  }
  return (request, response, next) => {
    const path = (request.url ?? "").split("?")[0];
    for (const { match, headers } of rules) {
      if (match.test(path)) for (const [name, value] of headers) response.setHeader(name, value);
    }
    next();
  };
}

const host: Plugin = {
  name: "host",
  configureServer: ({ middlewares }) => void middlewares.use(dataFiles(process.env.WEB_DATA)),
  configurePreviewServer: ({ middlewares }) => {
    middlewares.use(hostHeaders());
    if (process.env.WEB_DATA) middlewares.use(dataFiles(process.env.WEB_DATA));
  },
};

export default defineConfig({
  appType: "mpa", // a missing file has to be a 404, not the home page
  plugins: [texts, host],
  // Use the runtime files we host instead of a copy packed inside the script.
  resolve: { conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions] },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  worker: { format: "es" },
  build: { target: "es2023", assetsInlineLimit: 0, chunkSizeWarningLimit: 600 },
  server: {
    headers: { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" },
  },
  test: { include: ["tests/**/*.test.ts"] },
});
