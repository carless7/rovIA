/** Checks the build against the limit of the host and our own budget. Run it after every build. */

import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

const HOST_LIMIT = 25 * 1024 * 1024;
const FIRST_LOAD_LIMIT = 2_000_000;
const dist = join(import.meta.dirname, "..", "dist");

const files = readdirSync(dist, { recursive: true, encoding: "utf8" })
  .map((name) => name.replaceAll("\\", "/"))
  .filter((name) => statSync(join(dist, name)).isFile());
const size = (name) => statSync(join(dist, name)).size;
const packed = (name) => gzipSync(readFileSync(join(dist, name))).length;
const kb = (bytes) => `${Math.round(bytes / 1000)} kB`.padStart(9);

const errors = files.filter((name) => size(name) > HOST_LIMIT).map((name) => `${name} is over 25 MiB`);
for (const name of files.filter((name) => size(name) > 1e6)) console.log(kb(size(name)), name, `(gzip ${kb(packed(name)).trim()})`);

// What the first visit downloads: page, script, styles, fonts and the photos of the gallery strip.
const page = files.filter((name) => /^(index\.html|favicon\.svg|assets\/index-.*\.(js|css)|assets\/.*\.woff2)$/.test(name));
let first = page.reduce((sum, name) => sum + (name.endsWith("woff2") ? size(name) : packed(name)), 0);
console.log(kb(first), "page, script, styles and fonts");
if (files.includes("gallery/gallery.json")) {
  const { items } = JSON.parse(readFileSync(join(dist, "gallery/gallery.json"), "utf8"));
  const shown = items.find((item) => item.kind === "success") ?? items[0];
  const wanted = new Set([
    ...items.map((item) => item.thumb ?? item.image),
    ...["image", "prediction", "confidence", "label"].map((key) => shown[key]).filter(Boolean),
  ]);
  const photos = [...wanted].reduce((sum, name) => sum + size(`gallery/${name}`), 0);
  console.log(kb(photos), `photos (${items.length})`);
  first += photos;
} else {
  console.log("     none  photos: web/public/gallery does not exist yet");
}
console.log(kb(first), "first visit, without the network");
if (first > FIRST_LOAD_LIMIT) errors.push(`the first visit is over ${kb(FIRST_LOAD_LIMIT).trim()}. A small "thumb" for each gallery photo fixes it.`);

for (const error of errors) console.error(`ERROR: ${error}`);
process.exit(errors.length ? 1 : 0);
