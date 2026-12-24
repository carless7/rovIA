/**
 * Films a short tour of the built app, for the README and as a backup of the live demo.
 *   npm run build && node scripts/record.mjs <folder> <language> <photo>:<x>,<y>:<x>,<y> <photo>:<x>,<y> ...
 * Each photo is followed by the destinations to click, as fractions of its width and height. #doubts opens a section.
 * Writes one PNG per change on screen and frames.json with the seconds at which each one appeared, and social.jpg, the
 * picture that other sites show next to a link (copy it to public/).
 * scripts/make_gif.py turns the folder into a GIF.
 */

import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";
import { preview } from "vite";

const [folder, language, ...tour] = process.argv.slice(2);
if (!tour.length) throw new Error("say where to save the frames, the language and the photos");
const stops = tour.map((stop) => {
  const [id, ...goals] = stop.split(":");
  return { id, goals: goals.map((goal) => goal.split(",").map(Number)) };
});
const out = resolve(folder);
rmSync(join(out, "frames"), { recursive: true, force: true });
mkdirSync(join(out, "frames"), { recursive: true });

const root = join(import.meta.dirname, "..");
process.env.WEB_DATA ??= "dist";
const server = await preview({ root, preview: { port: 4198 }, logLevel: "warn" });
const browser = await chromium.launch({
  channel: process.env.BROWSER ?? (process.platform === "win32" ? "msedge" : "chrome"),
  args: ["--disable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 1200, height: 750 } });
await page.goto(server.resolvedUrls.local[0]);
await page.click(`[data-lang="${language}"]`);
const ready = () => page.locator("#readout .length").waitFor();
await ready();
await page.click(`[data-id="${stops[0].id}"]`);
await page.waitForTimeout(4200);
await page.setViewportSize({ width: 1200, height: 630 });
await page.waitForTimeout(500);
await page.screenshot({ path: join(out, "social.jpg"), quality: 85, type: "jpeg" });
await page.setViewportSize({ width: 1200, height: 750 });
await page.waitForTimeout(500);

// The page has no mouse pointer in a recording, so one is drawn on top. The rules of the page do not allow
// inline styles in HTML, but do allow changing them from a script.
await page.evaluate(() => {
  const dot = document.createElement("div");
  dot.id = "pointer";
  Object.assign(dot.style, {
    position: "fixed", zIndex: 99, width: "22px", height: "22px", margin: "-11px 0 0 -11px", borderRadius: "50%",
    background: "rgba(255,255,255,.75)", border: "2px solid #191919", pointerEvents: "none", left: "-50px", top: "0",
  });
  document.body.append(dot);
  addEventListener("mousemove", (e) => Object.assign(dot.style, { left: `${e.clientX}px`, top: `${e.clientY}px` }));
  addEventListener("mousedown", () => (dot.style.background = "#F47230"));
  addEventListener("mouseup", () => setTimeout(() => (dot.style.background = "rgba(255,255,255,.75)"), 250));
});

const times = [];
const client = await page.context().newCDPSession(page);
client.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
  writeFileSync(join(out, "frames", `${String(times.length).padStart(4, "0")}.png`), Buffer.from(data, "base64"));
  times.push(metadata.timestamp);
  client.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});

const box = await page.locator("#stage").boundingBox();
const go = async (x, y) => {
  await page.mouse.move(box.x + box.width * x, box.y + box.height * y, { steps: 22 });
  await page.waitForTimeout(150);
  await page.mouse.down();
  await page.waitForTimeout(80);
  await page.mouse.up();
  await page.waitForTimeout(6200); // the route, the drive and the look back
};

await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.9);
await client.send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
await page.waitForTimeout(700);
for (const [i, { id, goals }] of stops.entries()) {
  if (id.startsWith("#")) {
    const tab = await page.locator(`nav a[href="${id}"]`).boundingBox();
    await page.mouse.move(tab.x + tab.width / 2, tab.y + tab.height / 2, { steps: 18 });
    await page.mouse.down();
    await page.mouse.up();
    await page.waitForTimeout(1800);
    if (id !== "#fails") continue;
    await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5, { steps: 18 });
    await page.mouse.down();
    for (const x of [0.2, 0.8]) await page.mouse.move(box.x + box.width * x, box.y + box.height * 0.5, { steps: 45 });
    await page.mouse.up();
    await page.waitForTimeout(900);
    continue;
  }
  if (i) {
    const thumb = await page.locator(`[data-id="${id}"]`).boundingBox();
    await page.mouse.move(thumb.x + thumb.width / 2, thumb.y + thumb.height / 2, { steps: 18 });
    await page.mouse.down();
    await page.mouse.up();
    await page.waitForTimeout(2000);
  }
  for (const [x, y] of goals) await go(x, y);
}
await client.send("Page.stopScreencast");
writeFileSync(join(out, "frames.json"), JSON.stringify(times.map((t) => +(t - times[0]).toFixed(3))));
console.log(`${times.length} frames, ${(times.at(-1) - times[0]).toFixed(1)} s`);
await browser.close();
await server.close();
process.exit(0);
