import { join } from "node:path";
import { chromium } from "playwright-core";
import { preview } from "vite";
const out = process.argv[2], root = join(import.meta.dirname, "..");
const server = await preview({ root, preview: { port: 4197 }, logLevel: "warn" });
const url = server.resolvedUrls.local[0];
const browser = await chromium.launch({ channel: "msedge", args: ["--disable-gpu"] });
const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" })).newPage();
await page.goto(url + "?lang=ca"); await page.locator("#readout .length").waitFor();
const ids = await page.locator("[data-id]").evaluateAll((all) => [...new Set(all.map((e) => e.dataset.id))]);
const extra = { "rock-shore": [0.12, 0.13], "stone-log": [0.3, 0.45], "spirit-dune": [0.1, 0.45], "smooth-ground": [0.3, 0.3], "sand-tongue": [0.75, 0.3] };
for (const id of ids) {
  await page.locator(`button[data-id="${id}"]`).first().click(); await page.waitForTimeout(500);
  if (extra[id]) { const b = await page.locator("#stage").boundingBox(); await page.mouse.click(b.x + b.width * extra[id][0], b.y + b.height * extra[id][1]); await page.waitForTimeout(400); }
  await page.locator("#stage").screenshot({ path: join(out, `s-${id}.png`) });
  console.log(id, (await page.locator("#readout").innerText()).replaceAll("\n", " | ").slice(0, 230));
}
await page.locator(`button[data-id="${ids[0]}"]`).first().click(); await page.waitForTimeout(400);
for (const y of await page.evaluate(() => { const h = document.body.scrollHeight; return Array.from({ length: Math.ceil(h / 700) }, (_, i) => i * 700); })) { await page.evaluate((v) => scrollTo(0, v), y); await page.waitForTimeout(150); }
await page.evaluate(() => scrollTo(0, 0)); await page.waitForTimeout(300);
await page.screenshot({ path: join(out, "page.png"), fullPage: true });
const phone = await (await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" })).newPage();
await phone.goto(url); await phone.locator("#readout .length").waitFor(); await phone.screenshot({ path: join(out, "phone.png"), fullPage: true });
await browser.close(); await server.close();
