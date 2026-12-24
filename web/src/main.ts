import "@fontsource/b612/latin-400.css";
import "@fontsource/b612/latin-700.css";
import "./style.css";
import { type Gallery, galleryUrl, type Item, type Layers, loadGrey, loadJson, loadLayers, type Model, type Results, titleOf } from "./data.ts";
import { agreement } from "./decode.ts";
import { $, h } from "./dom.ts";
import { renderDoubts } from "./doubts.ts";
import { centre, depthAtRow, fit, flag, ribbon, rowAtDepth, smooth } from "./draw.ts";
import { casesOf, renderFail } from "./fails.ts";
import { renderResults } from "./how.ts";
import { showLens } from "./lens.ts";
import { type Key, language, number, setLanguage, startLanguage, t, translatePage } from "./i18n.ts";
import { type LiveResult, type Progress, runLive, RUNTIME_BYTES } from "./live.ts";
import { CLASS_NAMES, costImage, shareColours, show, terrainImage } from "./paint.ts";
import {
  BIG_ROCK,
  type Camera,
  type Cell,
  costGrid,
  DEFAULT_CONFIG,
  defaultStart,
  estimateHorizon,
  GRID,
  metresByClass,
  OUT,
  plan,
  type PlannerConfig,
  type Route,
  SAND,
  straightLine,
} from "./planner.ts";
import { topSpeed } from "./rover.ts";
import { Stage } from "./stage.ts";
import { drawTopView } from "./topview.ts";

let gallery: Gallery = { size: 512, items: [] };
let model: Model | null = null;
let results: Results | null = null;

interface Photo {
  item: Item;
  data: Layers;
  camera: Camera;
}

/** The photo on screen. */
let current: Photo | null = null;
let goal: Cell | null = null;
let config: PlannerConfig = { ...DEFAULT_CONFIG };
let cost: Float64Array = new Float64Array();
let route: Route | null = null;
/** Photos where the visitor ran the network, by id. */
const live = new Map<string, LiveResult & { match: number }>();
let liveStep: Progress | "failed" | null = null;

/** Every section is another way to look at the same large photo. The address says which one is open. */
const SECTIONS = ["explore", "doubts", "fails", "how", "results"] as const;
let section: (typeof SECTIONS)[number] = "explore";
let step = 4;

const stage = new Stage($("#stage"));
const untrained = (): boolean => model?.trained === false || results?.final === false;

// ---------------------------------------------------------------- Route

function makeCamera(horizon: number): Camera {
  const { height_m = 2, fov_deg = 45 } = model?.camera ?? {};
  return { size: gallery.size, horizon, heightM: height_m, fovDeg: fov_deg };
}

/** A first destination that makes the point: far enough, and with something to avoid on the way. */
function suggestGoal(grid: Float64Array, mask: Uint8Array, camera: Camera): Cell {
  const start = defaultStart(grid);
  let best: Cell = [GRID >> 1, GRID >> 1];
  let bestScore = -Infinity;
  for (const depth of [7, 11]) {
    const row = Math.floor((rowAtDepth(camera, depth) / camera.size) * GRID);
    if (!start || row < 0 || row >= start[0] - 8) continue;
    for (const col of [26, 44, 64, 84, 102]) {
      const found = plan(grid, camera, [row, col], start);
      if (found.status !== "ok") continue;
      const [, , sand, rock] = metresByClass(found.cells, mask, camera);
      const direct = metresByClass(straightLine(start, [row, col]), mask, camera);
      const score = direct[SAND] + 3 * direct[BIG_ROCK] - 2 * (sand + rock) + depth / 20;
      if (score > bestScore) [best, bestScore] = [[row, col], score];
    }
  }
  return best;
}

function recompute(options: { reveal?: boolean; animate?: boolean } = {}): void {
  if (!current) return;
  const { data, camera } = current;
  cost = costGrid(data.mask, camera, config, data.confidence);
  goal ??= suggestGoal(cost, data.mask, camera);
  route = plan(cost, camera, goal);
  stage.setTerrain(terrainImage(data.mask, camera.size, cost), options.reveal);
  drawRoute(options.animate, options.reveal ? 1100 : 0);
}

function drawRoute(animate = false, delay = 0): void {
  if (!current || !goal || !route) return;
  const { data, camera } = current;
  const { cells } = route;
  const end = cells.at(-1) ?? goal;
  stage.setPlan({ camera, mask: data.mask, rover: current.item.rover, start: defaultStart(cost), goal: end, cells }, animate, delay);
  renderReadout();
  if (section === "how") renderSteps();
}

function problem(): string {
  if (!current || !goal || !route) return "";
  if (route.status === "no_path") return t("route.noPath");
  if (route.status === "no_start") return t("route.noStart");
  if (route.status !== "goal_blocked") return "";
  const step = current.camera.size / GRID;
  const pixel = (goal[0] + 0.5) * step * current.camera.size + (goal[1] + 0.5) * step;
  return t(current.data.mask[pixel] === OUT ? "route.blockedOut" : "route.blockedRock");
}

function renderReadout(): void {
  if (!current || !route) return;
  const { data, camera } = current;
  const message = section === "explore" ? problem() : "";
  const alert = $("#stage-message");
  alert.textContent = message;
  alert.hidden = !message;

  const box = $("#readout");
  if (message) return box.replaceChildren(h("p", { class: "problem" }, message));
  if (route.cells.length < 2) return box.replaceChildren(h("p", { class: "problem" }, t("route.here")));

  const metres = metresByClass(route.cells, data.mask, camera);
  const direct = metresByClass(straightLine(route.cells[0], route.cells.at(-1)!), data.mask, camera);
  const danger = direct[SAND] + direct[BIG_ROCK];
  const minutes = Math.round(route.lengthM / topSpeed(current.item.rover) / 60);
  const bar = h("div", { class: "crossing" });
  const list = h("ul", { class: "crossed" });
  metres.forEach((value, i) => {
    if (value < 0.05) return;
    const part = h("i", { class: CLASS_NAMES[i] });
    part.style.flexGrow = String(value);
    bar.append(part);
    const name = h("span", { class: "key" }, h("i", { class: CLASS_NAMES[i] }), t(`class.${i}` as Key));
    list.append(h("li", {}, name, h("b", {}, t("route.metres", { metres: number(value, 1) }))));
  });
  box.replaceChildren(
    h("p", { class: "length" }, t("route.length", { metres: number(route.lengthM, 1) })),
    h("p", { class: "small" }, t("route.time", { minutes: number(Math.max(1, minutes)) })),
    h("p", { class: "small crosses" }, t("route.crosses")),
    bar,
    list,
    h(
      "p",
      { class: "small" },
      danger < 0.05 ? t("route.straightClear") : t("route.straight", { metres: number(danger, 1) }),
    ),
  );
}

// The view from above follows the rover.
stage.onDrive = (metres) => {
  if (!current || !route) return;
  const share = metres === null ? null : metres / Math.max(route.lengthM, 0.1);
  drawTopView($("#topview"), current.data.mask, current.camera, route.cells, share === null ? null : Math.min(1, share));
};

stage.onChoose = (cell) => {
  if (!current) return;
  goal = cell;
  route = plan(cost, current.camera, goal);
  $("#hint").hidden = true;
  drawRoute(true);
};

stage.describe = ([row, col]) => {
  if (!current) return "";
  const { data, camera } = current;
  const step = camera.size / GRID;
  const y = (row + 0.5) * step;
  const value = data.mask[y * camera.size + (col + 0.5) * step];
  const name = t(`class.${Math.min(value, OUT)}` as Key);
  return value >= OUT ? name : `${name}, ${t("route.length", { metres: number(depthAtRow(camera, y), 0) })}`;
};

// ---------------------------------------------------------------- Controls

const sliders = {
  sand: $<HTMLInputElement>("#sand"),
  margin: $<HTMLInputElement>("#margin"),
  doubt: $<HTMLInputElement>("#doubt"),
  opacity: $<HTMLInputElement>("#opacity"),
};

function renderControls(): void {
  sliders.sand.value = String(config.sand);
  sliders.margin.value = String(config.clearanceM);
  sliders.doubt.value = String(config.doubt);
  const { sand, clearanceM, doubt } = config;
  const level = doubt === 0 ? 0 : doubt <= 4 ? 1 : doubt <= 10 ? 2 : 3;
  const texts: [HTMLInputElement, string][] = [
    [sliders.sand, sand === 1 ? t("control.sandSame") : t("control.sandValue", { n: number(sand) })],
    [sliders.margin, t("control.marginValue", { n: number(clearanceM, 1) })],
    [sliders.doubt, t(`control.doubt${level}` as Key)],
  ];
  for (const [slider, text] of texts) {
    slider.setAttribute("aria-valuetext", text);
    $(`output[for="${slider.id}"]`).textContent = text;
  }
}

let waiting = 0;
function changeConfig(next: Partial<PlannerConfig>): void {
  config = { ...config, ...next };
  renderControls();
  // Several input events can arrive between two frames: one route per frame is enough.
  cancelAnimationFrame(waiting);
  waiting = requestAnimationFrame(() => recompute());
}

sliders.sand.addEventListener("input", () => changeConfig({ sand: sliders.sand.valueAsNumber }));
sliders.margin.addEventListener("input", () => changeConfig({ clearanceM: sliders.margin.valueAsNumber }));
sliders.doubt.addEventListener("input", () => changeConfig({ doubt: sliders.doubt.valueAsNumber }));
const opacity = (): number => sliders.opacity.valueAsNumber / 100;
sliders.opacity.addEventListener("input", () => {
  stage.setOpacity(opacity());
  renderSection();
});
$("#reset").addEventListener("click", () => changeConfig(DEFAULT_CONFIG));

// ---------------------------------------------------------------- Photos

function renderStrip(): void {
  const list = $("#strip");
  list.replaceChildren(
    ...(section === "fails" ? casesOf(gallery.items) : gallery.items).map((item) => {
      const title = titleOf(item);
      const picture = h("img", { src: galleryUrl(item.thumb ?? item.image), alt: "", decoding: "async" });
      return h(
        "button",
        { type: "button", "aria-label": title, title, "data-id": item.id, onclick: () => void select(item) },
        picture,
      );
    }),
  );
  markStrip();
}

function markStrip(): void {
  for (const button of document.querySelectorAll<HTMLElement>("#strip button")) {
    button.setAttribute("aria-current", String(button.dataset.id === current?.item.id));
  }
}

/** After a live run the colours, the doubts and the horizon come from the visitor's own result. */
function withLive(item: Item, stored: Layers, { mask, confidence }: LiveResult): Photo {
  return { item, data: { ...stored, mask, confidence }, camera: makeCamera(estimateHorizon(mask, gallery.size)) };
}

let asked = "";
async function select(item: Item): Promise<void> {
  asked = item.id;
  const message = $("#stage-message");
  const slow = setTimeout(() => {
    message.textContent = t("explore.loading");
    message.hidden = false;
  }, 250);
  try {
    const stored = await loadLayers(item, gallery.size);
    if (asked !== item.id) return;
    const own = live.get(item.id);
    current = own ? withLive(item, stored, own) : { item, data: stored, camera: makeCamera(item.horizon) };
    goal = null;
    if (liveStep === "failed") liveStep = null;
    stage.setPhoto(galleryUrl(item.image), titleOf(item));
    // The same photo, out of focus, fills the rest of the screen.
    $("main").style.setProperty("--backdrop", `url("${galleryUrl(item.thumb ?? item.image)}")`);
    recompute({ reveal: true, animate: true });
    renderPhoto();
  } catch (error) {
    console.info(error);
    if (asked !== item.id) return;
    message.textContent = t("explore.noPhoto");
    message.hidden = false;
  } finally {
    clearTimeout(slow);
  }
}

/** Everything that depends on the chosen photo, apart from the route. */
function renderPhoto(): void {
  if (!current) return;
  const { item } = current;
  $("#photo-title").textContent = titleOf(item);
  $("#photo-from").textContent = t("explore.from", { rover: item.rover, split: t(`split.${item.split}`) });
  markStrip();
  renderSection();
  renderLive();
}

/** What the large photo shows, and the part of the panel that goes with it. */
function renderSection(): void {
  if (section === "fails") {
    renderFail(current?.item ?? null, current?.data ?? null, gallery.size, opacity(), !untrained(), () => open("explore"));
  }
  if (!current) return;
  if (section === "doubts") renderDoubts(current.item, current.data, gallery.size, opacity());
  if (section === "how") renderSteps();
}

function open(next: (typeof SECTIONS)[number]): void {
  if (location.hash === `#${next}`) showSection(next);
  else location.hash = next; // and the event below does the rest, so that the back button works
}

function showSection(next: (typeof SECTIONS)[number]): void {
  section = next;
  $("main").dataset.view = section;
  for (const name of SECTIONS) {
    $(`#view-${name}`).hidden = name !== section;
    const link = $(`nav a[href="#${name}"]`);
    if (name === section) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $(".panel").scrollTop = 0;
  window.scrollTo(0, 0);
  renderStrip();
  renderReadout();
  const cases = casesOf(gallery.items);
  if (section === "fails" && cases.length && current && !cases.includes(current.item)) void select(cases[0]);
  else renderSection();
}

const sectionAsked = (): (typeof SECTIONS)[number] | undefined => SECTIONS.find((name) => location.hash === `#${name}`);
window.addEventListener("hashchange", () => {
  const next = sectionAsked();
  if (next) showSection(next);
});

/** The four pictures of "How it works" follow the route, and the chosen one is also the large photo. */
function renderSteps(): void {
  if (!current || !route) return;
  const { item, data, camera } = current;
  const url = galleryUrl(item.image);
  for (const image of document.querySelectorAll<HTMLImageElement>("#steps img")) if (!image.src.endsWith(url)) image.src = url;
  const terrain = terrainImage(data.mask, camera.size);
  const costs = costImage(cost);
  show($("#step-terrain"), terrain);
  show($("#step-cost"), costs);
  const line = route.cells.map((cell) => centre(camera, cell));
  const draw = (ctx: CanvasRenderingContext2D, width: number, thick: number, height: number): void => {
    const scale = width / camera.size;
    const points = line.map(([x, y]) => [x * scale, y * scale] as [number, number]);
    if (!points.length) return;
    ribbon(ctx, smooth(points), () => thick);
    flag(ctx, points[points.length - 1], height);
  };
  const { ctx, width } = fit($("#step-route"));
  draw(ctx, width, 3, 20);
  for (const button of document.querySelectorAll<HTMLElement>("#steps button")) {
    button.setAttribute("aria-pressed", String(button.dataset.step === String(step)));
  }
  showLens({
    photo: url,
    alt: titleOf(item),
    image: step === 2 ? terrain : step === 3 ? costs : null,
    opacity: 1,
    terrain: step === 2,
    lines: step === 4 ? (context, side) => draw(context, side, side / 90, 34) : undefined,
  });
}

for (const button of document.querySelectorAll<HTMLElement>("#steps button")) {
  button.addEventListener("click", () => {
    step = Number(button.dataset.step);
    renderSteps();
  });
}

// ---------------------------------------------------------------- The network, live

function renderLive(): void {
  const text = $("#live-text");
  const button = $<HTMLButtonElement>("#live-button");
  button.hidden = !model;
  if (!model) return void (text.textContent = t("live.missing"));
  const done = current && live.get(current.item.id);
  const busy = liveStep !== null && liveStep !== "failed";
  button.disabled = busy;
  button.textContent = t(done ? "live.again" : "live.button");
  if (liveStep === "failed") text.textContent = t("live.failed");
  else if (liveStep?.step === "download") {
    text.textContent = t("live.download", { percent: number(liveStep.share * 100) });
  } else if (liveStep) text.textContent = t(liveStep.step === "starting" ? "live.starting" : "live.running");
  else if (done) {
    const { backend, ms, match } = done;
    text.textContent = t("live.done", {
      ms: number(ms),
      backend: backend.name === "webgpu" ? t("live.webgpu") : t("live.wasm", { threads: backend.threads }),
      // Rounded down, so that it only says 100 when every pixel matches.
      percent: number(Math.floor(match * 1000) / 10, match === 1 ? 0 : 1),
    });
  } else {
    text.textContent = t("live.text", { mb: number(Math.ceil((RUNTIME_BYTES + model.bytes) / 1e6)) });
  }
}

$("#live-button").addEventListener("click", async () => {
  if (!model || !current) return;
  const { item } = current;
  const progress = (step: Progress): void => {
    liveStep = step;
    renderLive();
  };
  progress({ step: "starting" });
  try {
    const input = await loadGrey(item.input, gallery.size);
    const before = await loadLayers(item, gallery.size);
    const result = await runLive(model, input, progress);
    live.set(item.id, { ...result, match: agreement(result.mask, before.mask) });
    liveStep = null;
    if (current?.item.id === item.id) {
      current = withLive(item, before, result);
      recompute({ reveal: true, animate: true });
      renderPhoto();
    }
  } catch (error) {
    console.info(error);
    liveStep = "failed";
  }
  renderLive();
});

// ---------------------------------------------------------------- Page

function render(): void {
  translatePage();
  for (const button of document.querySelectorAll<HTMLElement>("[data-lang]")) {
    button.setAttribute("aria-pressed", String(button.dataset.lang === language()));
  }
  if (matchMedia("(pointer: coarse)").matches) $("#hint").textContent = t("explore.hintTouch");
  for (const node of document.querySelectorAll<HTMLElement>(".untrained")) node.hidden = !untrained();
  renderControls();
  renderStrip();
  renderPhoto();
  renderReadout();
  renderResults(results, untrained());
  stage.draw();
}

for (const button of document.querySelectorAll<HTMLElement>("[data-lang]")) {
  button.addEventListener("click", () => {
    setLanguage(button.dataset.lang === "ca" ? "ca" : "en");
    render();
  });
}
let resized = 0;
window.addEventListener("resize", () => {
  cancelAnimationFrame(resized);
  resized = requestAnimationFrame(() => drawRoute());
});

async function start(): Promise<void> {
  startLanguage();
  shareColours();
  stage.setOpacity(opacity());
  const [photos, network, numbers] = await Promise.all([
    loadJson<Gallery>("/gallery/gallery.json"),
    loadJson<Model>("/model/model.json"),
    loadJson<Results>("/results.json"),
  ]);
  gallery = photos?.items?.length ? photos : gallery;
  model = network;
  results = numbers;
  render();
  if (!gallery.items.length) {
    document.body.classList.add("no-photos");
    const message = $("#stage-message");
    message.textContent = t("explore.noGallery");
    message.hidden = false;
    message.removeAttribute("aria-hidden"); // usually the panel says it too, but now it is empty
    return;
  }
  await select(gallery.items.find((item) => item.kind === "success") ?? gallery.items[0]);
  showSection(sectionAsked() ?? section);
  await document.fonts.ready;
  stage.draw();
}

void start();
