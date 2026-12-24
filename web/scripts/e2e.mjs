/**
 * Drives the built app in the browser installed on this computer, with the made-up photos of dev-data.
 *   npm run build && npm run e2e
 * BROWSER=chrome or BROWSER=msedge chooses the browser. SHOTS=folder saves screenshots.
 * WEB_DATA=folder uses other data, and WEB_DATA=dist/ the data of the build itself.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { inflateSync } from "node:zlib";
import { chromium } from "playwright-core";
import { preview } from "vite";

const root = join(import.meta.dirname, "..");
process.env.WEB_DATA ??= "dev-data";
const data = resolve(root, process.env.WEB_DATA);
const read = (path) => JSON.parse(readFileSync(join(data, path), "utf8"));
const { items, size } = read("gallery/gallery.json");
const strings = JSON.parse(readFileSync(join(root, "src/strings.json"), "utf8"));

const server = await preview({ root, preview: { port: Number(process.env.PORT ?? 4199) }, logLevel: "warn" });
const url = server.resolvedUrls.local[0];
const browser = await chromium.launch({
  channel: process.env.BROWSER ?? (process.platform === "win32" ? "msedge" : "chrome"),
  args: process.env.GPU ? ["--enable-unsafe-webgpu"] : ["--disable-gpu"],
});

const problems = [];
async function open(options = {}, prepare = async () => {}) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...options });
  const page = await context.newPage();
  page.on("pageerror", (error) => problems.push(error.stack));
  page.on("console", (message) => {
    if (message.type() === "error" || message.type() === "warning") problems.push(message.text());
  });
  await prepare(page);
  await page.goto(url);
  return page;
}
const shot = async (page, name, fullPage = false) => {
  if (process.env.SHOTS) await page.screenshot({ path: join(process.env.SHOTS, `${name}.png`), fullPage });
};
const section = async (page, name) => {
  await page.click(`nav a[href="#${name}"]`);
  await page.locator(`#view-${name}`).waitFor();
};
const readout = (page) => page.locator("#readout").innerText();
const ready = (page) => page.locator("#readout .length").waitFor();
const clickAt = async (page, x, y) => {
  const box = await page.locator("#stage").boundingBox();
  await page.mouse.click(box.x + box.width * x, box.y + box.height * y);
};

/** Class values of a grey PNG written by Pillow, read without the app's own decoder. */
function pngBytes(path) {
  const file = readFileSync(join(data, "gallery", path));
  const parts = [];
  for (let at = 8; at < file.length; at += file.readUInt32BE(at) + 12) {
    if (file.toString("latin1", at + 4, at + 8) === "IDAT") parts.push(file.subarray(at + 8, at + 8 + file.readUInt32BE(at)));
  }
  const raw = inflateSync(Buffer.concat(parts));
  const out = Buffer.alloc(size * size);
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const i = row * size + col;
      const [a, b, c] = [col && out[i - 1], row && out[i - size], row && col && out[i - size - 1]];
      const near = [a, b, c].reduce((x, y) => (Math.abs(a + b - c - y) < Math.abs(a + b - c - x) ? y : x));
      out[i] = raw[row * (size + 1) + 1 + col] + [0, a, b, (a + b) >> 1, near][raw[row * (size + 1)]];
    }
  }
  return out;
}

const tests = {
  async "shows a photo with a route, without errors"() {
    const page = await open();
    await ready(page);
    assert.equal(await page.evaluate(() => crossOriginIsolated), true);
    assert.equal(await page.locator("#strip button").count(), items.length);
    await page.waitForTimeout(2500);
    await shot(page, "explore");
    await page.context().close();
  },

  async "paints exactly the classes of prediction.png"() {
    const page = await open();
    await ready(page);
    const id = await page.locator('#strip [aria-current="true"]').getAttribute("data-id");
    const expected = pngBytes(items.find((item) => item.id === id).prediction);
    await section(page, "how");
    await page.waitForFunction((side) => document.querySelector("#step-terrain").width === side, size);
    const seen = await page.evaluate(() => {
      const canvas = document.querySelector("#step-terrain");
      return [...canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data];
    });
    const palette = JSON.parse(readFileSync(join(root, "src/colours.json"), "utf8"));
    const colours = Object.fromEntries(
      ["soil", "bedrock", "sand", "big_rock"].map((name, value) => [
        palette[name].match(/[0-9a-f]{2}/g).map((byte) => Number.parseInt(byte, 16)).join(),
        value,
      ]),
    );
    let checked = 0;
    expected.forEach((value, i) => {
      const painted = seen[4 * i + 3] === 255 ? colours[seen.slice(4 * i, 4 * i + 3).join()] : 4;
      if (painted === undefined) return; // a darker line between two classes
      assert.equal(painted, value, `pixel ${i}`);
      checked++;
    });
    assert.ok(checked > 0.6 * expected.length, `only ${checked} pixels checked`);
    await page.context().close();
  },

  async "changes photo, destination, costs and language"() {
    const page = await open();
    await ready(page);
    const other = items.findLast((item) => item.kind === "success");
    await page.click(`[data-id="${other.id}"]`);
    await page.locator(`[data-id="${other.id}"][aria-current="true"]`).waitFor();
    assert.equal(await page.locator("#photo-title").innerText(), other.title.en);
    const first = await readout(page);
    await clickAt(page, 0.4, 0.7);
    await page.waitForFunction((text) => document.querySelector("#readout").innerText !== text, first);
    assert.equal(await page.locator("#hint").isHidden(), true);

    await page.click("summary");
    const values = [];
    for (const [id, value] of [["sand", "1"], ["margin", "1"], ["doubt", "20"]]) {
      await page.locator(`#${id}`).fill(value);
      await page.waitForTimeout(100);
      values.push(await page.locator(`output[for="${id}"]`).innerText());
    }
    assert.deepEqual(values, ["same as soil", "1.0 m", "as much as possible"]);
    await page.click("#reset");
    assert.equal(await page.locator('output[for="sand"]').innerText(), "8 times soil");

    await page.click('[data-lang="ca"]');
    assert.equal(await page.locator("h1").innerText(), strings["explore.title"].ca);
    assert.equal(await page.evaluate(() => document.documentElement.lang), "ca");
    await page.reload();
    await ready(page);
    assert.equal(await page.locator("h1").innerText(), strings["explore.title"].ca);
    await page.context().close();
  },

  async "explains why there is no route"() {
    const page = await open();
    await ready(page);
    const id = await page.locator('#strip [aria-current="true"]').getAttribute("data-id");
    const mask = pngBytes(items.find((item) => item.id === id).prediction);
    const middle = (value) => {
      // The centre of a 7 x 7 block of cells of that class, so that no free cell is close enough.
      const [cell, reach] = [size / 128, 5 * (size / 128)];
      for (let row = reach; row < size - reach; row += cell) {
        for (let col = reach; col < size - reach; col += cell) {
          let all = true;
          for (let r = row - reach; all && r < row + reach; r += 2)
            for (let c = col - reach; all && c < col + reach; c += 2) all = mask[r * size + c] === value;
          if (all) return [(col + 1) / size, (row + 1) / size];
        }
      }
      return null;
    };
    for (const [value, key] of [[4, "route.blockedOut"], [3, "route.blockedRock"]]) {
      const spot = middle(value);
      if (!spot) continue;
      await clickAt(page, ...spot);
      await page.locator("#stage-message").waitFor();
      assert.equal(await readout(page), strings[key].en);
    }
    await shot(page, "blocked");
    await page.context().close();
  },

  async "works with the keyboard"() {
    const page = await open();
    await ready(page);
    const before = await readout(page);
    await page.focus("#stage");
    for (const key of ["ArrowDown", "ArrowDown", "ArrowDown", "ArrowLeft"]) await page.keyboard.press(key);
    assert.match(await page.locator(".probe").innerText(), /\w/);
    await page.keyboard.press("Enter");
    await page.waitForFunction((text) => document.querySelector("#readout").innerText !== text, before);
    await page.context().close();
  },

  async "runs the network in the browser"() {
    const page = await open();
    await ready(page);
    await page.click("#live-button");
    await page.waitForFunction(() => /\d ms/.test(document.querySelector("#live-text").innerText), null, { timeout: 120_000 });
    const text = await page.locator("#live-text").innerText();
    console.log(`       ${text}`);
    // A trained model has to give the same labels here as in Python. The toy model of dev-data does not.
    const match = Number(text.match(/([\d.]+)%/)[1]);
    if (read("model/model.json").trained) assert.ok(match >= 99.5, `only ${match}% of the pixels match`);
    assert.match(await readout(page), /\w/); // a route, or the reason why there is none
    await page.waitForTimeout(2500);
    await shot(page, "live");
    await page.context().close();
  },

  async "has five sections, and none of them scrolls beside the photo"() {
    const tall = [];
    for (const [width, height] of [[820, 674], [1008, 842], [1024, 768], [1280, 720], [1366, 768], [1440, 900], [1920, 1080]]) {
      const page = await open({ viewport: { width, height } });
      await ready(page);
      for (const lang of ["ca", "en"]) {
        await page.click(`[data-lang="${lang}"]`);
        for (const name of ["doubts", "fails", "how", "results", "explore"]) {
          await section(page, name);
          assert.equal(await page.locator(".panel > section:visible").count(), 1);
          const extra = await page.evaluate(() =>
            ["html", ".panel", "#models"].map((which) => {
              const node = document.querySelector(which);
              return Math.max(0, node.scrollHeight - node.clientHeight);
            }),
          );
          if (extra.some(Boolean)) tall.push(`${name} at ${width} x ${height} in ${lang}: ${extra}`);
        }
      }
      await page.context().close();
    }
    assert.deepEqual(tall, []);
  },

  async "keeps the photo from one section to the next, and the back button works"() {
    const page = await open();
    await ready(page);
    const title = () => page.locator("#photo-title").innerText();
    await section(page, "fails");
    const failure = items.find((item) => item.kind === "failure") ?? items.find((item) => item.kind !== "success");
    if (!failure) return page.context().close();
    await page.getByRole("heading", { name: failure.title.en }).waitFor();
    assert.equal(await page.locator("#strip button").count(), items.filter((item) => item.kind !== "success").length);
    const box = await page.locator("#lens").boundingBox();
    await page.mouse.click(box.x + box.width * 0.8, box.y + box.height * 0.5);
    assert.ok(Math.abs((await page.locator("#lens input").inputValue()) - 80) < 4);

    await section(page, "doubts");
    assert.equal(await title(), failure.title.en);
    const seen = () => page.evaluate(() => document.querySelector("#lens .one").toDataURL());
    const doubt = await seen();
    await page.getByRole("button", { name: strings["doubts.experts"].en }).click();
    assert.notEqual(await seen(), doubt);

    await page.goBack();
    await page.locator("#view-fails").waitFor();
    await page.getByRole("button", { name: strings["fails.open"].en }).click();
    await page.locator("#view-explore").waitFor();
    assert.equal(await title(), failure.title.en);
    assert.equal(await page.locator("#strip button").count(), items.length);
    await page.goto(`${url}#how`);
    await page.reload();
    await page.locator("#view-how").waitFor();
    await page.context().close();
  },

  async "says when the network is not trained, and shows results when it is"() {
    const model = { ...read("model/model.json"), trained: false };
    let results = { ...read("results.json"), final: false };
    const prepare = (page) =>
      Promise.all([
        page.route("**/model/model.json", (route) => route.fulfill({ json: model })),
        page.route("**/results.json", (route) => route.fulfill({ json: results })),
      ]);
    let page = await open({}, prepare);
    await ready(page);
    assert.equal(await page.locator("#view-explore .untrained").isVisible(), true);
    await section(page, "results");
    assert.equal(await page.locator("main table").count(), 0);
    assert.equal(await page.getByText("mIoU").count(), 0);
    await page.context().close();

    model.trained = true;
    results = {
      final: true,
      test_images: 7,
      without_rock: { val: 0.75, test: 0.5, rock_share: 0.002 },
      routes: { trips: 100, avoidable: 10, solved: 0.5, danger_straight: 0.25, danger_route: 0.125 },
      models: ["A", "B"].map((name, i) => ({
        id: name,
        name: { en: `Model ${name}`, ca: `Model ${name}` },
        val_miou: 0.5,
        test_miou: i ? 0.25 : null,
        iou: { soil: 0.75, bedrock: 0.5, sand: 0.25, big_rock: 0.125 },
        parameters: 1234567,
        selected: i === 1,
      })),
      deployment: [{ variant: { en: "32 bits", ca: "32 bits" }, megabytes: 1.5, test_miou: 0.25, cpu_ms: 12 }],
    };
    page = await open({}, prepare);
    await ready(page);
    assert.equal(await page.locator(".untrained:visible").count(), 0);
    await section(page, "results");
    assert.equal(await page.locator("main table:visible").count(), 2);
    await shot(page, "results", true);
    await page.context().close();
  },

  async "keeps working when files are missing"() {
    const missing = (...paths) => async (page) => {
      for (const path of paths) await page.route(path, (route) => route.fulfill({ status: 200, body: "<html>" }));
    };
    let page = await open({}, missing("**/model/**", "**/results.json"));
    await ready(page);
    assert.equal(await page.locator("#live-text").innerText(), strings["live.missing"].en);
    await page.context().close();
    page = await open({}, missing("**/model/*.onnx*"));
    await ready(page);
    await page.click("#live-button");
    await page.getByText(strings["live.failed"].en).waitFor({ timeout: 60_000 });
    await page.context().close();
    page = await open({}, missing("**/gallery/**"));
    await page.getByText(strings["explore.noGallery"].en).waitFor();
    await shot(page, "no-gallery");
    await page.context().close();
  },

  async "fits a small screen in both languages"() {
    const page = await open({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
    await ready(page);
    for (const lang of ["ca", "en"]) {
      await page.click(`[data-lang="${lang}"]`);
      const extra = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(extra <= 0, `${extra} px too wide in ${lang}`);
    }
    const before = await readout(page);
    const box = await page.locator("#stage").boundingBox();
    await page.touchscreen.tap(box.x + box.width * 0.35, box.y + box.height * 0.7);
    await page.waitForFunction((text) => document.querySelector("#readout").innerText !== text, before);
    await page.waitForTimeout(2000);
    await shot(page, "small", true);
    await page.context().close();
  },

  async "does not animate when asked not to"() {
    const page = await open({ reducedMotion: "reduce" });
    await ready(page);
    assert.equal(await page.evaluate(() => document.getAnimations().length), 0);
    await page.context().close();
  },
};

let failed = 0;
for (const [name, test] of Object.entries(tests)) {
  if (process.env.ONLY && !name.includes(process.env.ONLY)) continue;
  problems.length = 0;
  try {
    await test();
    assert.deepEqual(problems, []);
    console.log(`  ok   ${name}`);
  } catch (error) {
    failed++;
    console.log(`  FAIL ${name}\n${error.stack}\n${problems.join("\n")}`);
  }
}
await browser.close();
await server.close();
process.exit(failed ? 1 : 0);
