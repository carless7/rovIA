/** The large photo: terrain on top, the route, the rover that drives it, and choosing a destination. */

import { centre, cross, dashed, fit, flag, label, metresToPixels, type Point, ribbon, ring, rowAtDepth, smooth } from "./draw.ts";
import { along, groundPath, headingAt, type Path, rockFeet } from "./drive.ts";
import { type Camera, type Cell, GRID } from "./planner.ts";
import { show } from "./paint.ts";
import { drawRover, halfTrack, type Pose } from "./rover.ts";

export interface Plan {
  camera: Camera;
  mask: Uint8Array;
  /** Name of the rover that took the photo. */
  rover: string;
  start: Cell | null;
  goal: Cell;
  /** Empty when there is no route. */
  cells: Cell[];
}

const DEPTHS = [30, 20, 10, 5, 3, 2];
const DRAW_MS = 900;
/** The rover stops before the flag, in metres. */
const STOP_M = 0.55;
const LOOK_MS = 700;
/** Real rovers are a hundred times slower. */
const driveMs = (metres: number): number => Math.min(6500, Math.max(1800, metres * 420));
const calm = matchMedia("(prefers-reduced-motion: reduce)");

export class Stage {
  /** Called with the chosen cell. */
  onChoose: (cell: Cell) => void = () => {};
  /** Returns what there is at a cell, for the label that follows the pointer. */
  describe: (cell: Cell) => string = () => "";
  /** Called while the rover moves, with the metres driven. Null when there is no rover on the way. */
  onDrive: (metres: number | null) => void = () => {};

  private photo: HTMLImageElement;
  private terrain: HTMLCanvasElement;
  private lines: HTMLCanvasElement;
  private probe: HTMLElement;
  private plan: Plan | null = null;
  private crosshair: Cell | null = null;
  private progress = 1;
  /** How far the rover is: 0 at the start and 1 at the flag. */
  private travel = 0;
  /** After arriving, the head turns to look at the visitor. */
  private look = 0;
  private frame = 0;
  private path: Path | null = null;
  private feet: Uint16Array | null = null;
  private rover = document.createElement("canvas");
  private cover = document.createElement("canvas");

  constructor(private root: HTMLElement) {
    this.photo = root.querySelector("img")!;
    this.terrain = root.querySelector("canvas.terrain")!;
    this.lines = root.querySelector("canvas.lines")!;
    this.probe = root.querySelector(".probe")!;

    root.addEventListener("click", (event) => {
      const cell = this.cellAt(event);
      this.crosshair = null;
      if (cell) this.onChoose(cell);
      this.point(null); // it would cover the rover when it arrives
    });
    root.addEventListener("pointermove", (event) => {
      if (event.pointerType !== "touch") this.point(this.cellAt(event));
    });
    root.addEventListener("pointerleave", () => this.point(null));
    root.addEventListener("keydown", (event) => this.key(event));
    root.addEventListener("blur", () => {
      this.crosshair = null;
      this.point(null);
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(root);
  }

  setPhoto(url: string, alt: string): void {
    this.photo.src = url;
    this.photo.alt = alt;
  }

  /** `reveal` uncovers the colours from the rover towards the horizon. */
  setTerrain(image: ImageData, reveal = false): void {
    show(this.terrain, image);
    if (reveal && !calm.matches) {
      const timing = { duration: 1100, delay: 250, easing: "cubic-bezier(0.3, 0, 0.2, 1)", fill: "backwards" } as const;
      this.terrain.animate([{ clipPath: "inset(100% 0 0 0)" }, { clipPath: "inset(0 0 0 0)" }], timing);
      const scan = this.root.querySelector<HTMLElement>(".scan")!;
      scan.hidden = false;
      const sweep = scan.animate([{ top: "100%" }, { top: "0%" }], timing);
      sweep.onfinish = () => (scan.hidden = true);
    }
  }

  setOpacity(value: number): void {
    this.terrain.style.opacity = String(value);
  }

  setPlan(plan: Plan | null, animate = false, delay = 0): void {
    if (plan && plan.mask !== this.plan?.mask) this.feet = rockFeet(plan.mask, plan.camera.size);
    this.plan = plan;
    this.path =
      plan && plan.cells.length > 1
        ? groundPath(plan.camera, smooth(plan.cells.map((cell) => centre(plan.camera, cell))))
        : null;
    cancelAnimationFrame(this.frame);
    this.progress = 1;
    if (!animate || calm.matches || !this.path) {
      if (calm.matches || !this.path) [this.travel, this.look] = [0, 0];
      this.draw();
      return;
    }
    const drive = driveMs(this.path.total);
    const begin = performance.now() + delay;
    const part = (now: number, from: number, length: number): number => {
      const t = Math.min(1, Math.max(0, (now - begin - from) / length));
      return t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2;
    };
    const tick = (now: number): void => {
      this.progress = part(now, 0, DRAW_MS);
      this.travel = part(now, DRAW_MS * 0.8, drive);
      this.look = part(now, DRAW_MS * 0.8 + drive, LOOK_MS);
      this.draw();
      if (this.look < 1) this.frame = requestAnimationFrame(tick);
    };
    tick(begin - 1);
  }

  private cellAt(event: MouseEvent): Cell | null {
    const box = this.root.getBoundingClientRect();
    const col = Math.floor(((event.clientX - box.left) / box.width) * GRID);
    const row = Math.floor(((event.clientY - box.top) / box.height) * GRID);
    return row >= 0 && row < GRID && col >= 0 && col < GRID ? [row, col] : null;
  }

  private point(cell: Cell | null): void {
    const text = cell && this.describe(cell);
    this.probe.hidden = !text;
    if (!cell || !text) return;
    this.probe.textContent = text;
    this.probe.style.left = `${((cell[1] + 0.5) / GRID) * 100}%`;
    this.probe.style.top = `${((cell[0] + 0.5) / GRID) * 100}%`;
    this.probe.classList.toggle("left", cell[1] > GRID * 0.6);
    this.probe.classList.toggle("below", cell[0] < GRID * 0.12);
  }

  private key(event: KeyboardEvent): void {
    const moves: Record<string, Cell> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    const move = moves[event.key];
    const current = this.crosshair ?? this.plan?.goal ?? ([GRID / 2, GRID / 2] as Cell);
    if (move) {
      const step = event.shiftKey ? 1 : 4;
      const clamp = (value: number): number => Math.min(GRID - 1, Math.max(0, value));
      this.crosshair = [clamp(current[0] + move[0] * step), clamp(current[1] + move[1] * step)];
      this.point(this.crosshair);
      this.draw();
    } else if (event.key === "Enter" || event.key === " ") {
      this.crosshair = null;
      this.onChoose(current);
    } else {
      return;
    }
    event.preventDefault();
  }

  draw(): void {
    const { ctx, width } = fit(this.lines);
    ctx.clearRect(0, 0, width, width);
    if (!this.plan || !width) return this.onDrive(null);
    const { camera, start, goal, cells, rover } = this.plan;
    const scale = width / camera.size;
    const at = (cell: Cell): Point => centre(camera, cell).map((v) => v * scale) as Point;

    // Distance marks on the right edge. They show how fast the ground runs away towards the horizon.
    let previous = -Infinity;
    for (const metres of DEPTHS) {
      const y = rowAtDepth(camera, metres) * scale;
      if (y < 12 || y > width - 12 || y - previous < 20) continue;
      previous = y;
      ctx.fillStyle = "#fff";
      ctx.fillRect(width - 10, y - 0.75, 10, 1.5);
      label(ctx, `${metres} m`, [width - 15, y], "right");
    }

    const size = (point: Point): number =>
      Math.min(width / 64, Math.max(2.5, metresToPixels(camera, point[1] / scale, 0.08) * scale));
    const end = at(goal);
    const from = start && at(start);
    if (from && cells.length > 1) {
      if (this.progress === 1) dashed(ctx, from, end);
      ribbon(ctx, smooth(cells.map(at)), size, this.progress);
    }

    const pose = this.pose();
    const standing = (): void => {
      if (cells.length) flag(ctx, end, 34);
      else cross(ctx, end, 9);
    };
    // The nearer of the two is drawn on top.
    const flagBehind = !pose || rowAtDepth(camera, pose.z) * scale >= end[1];
    if (flagBehind) standing();
    if (from && this.travel > 0.12) ring(ctx, from, Math.max(8, size(from)), Math.max(3.5, size(from) * 0.45));
    if (pose) {
      this.drawTracks(ctx, pose, scale);
      this.drawRover(ctx, pose, scale);
      if (this.travel < 0.02) {
        const row = rowAtDepth(camera, pose.z);
        label(ctx, rover, [(camera.size / 2) * scale + (pose.x * (row - camera.horizon) * scale) / camera.heightM, (row + metresToPixels(camera, row, 0.2)) * scale + 20]);
      }
    }
    if (!flagBehind) standing();
    this.onDrive(this.path && pose ? pose.driven : null);

    if (this.crosshair) {
      const [x, y] = at(this.crosshair);
      ring(ctx, [x, y], 11, 11);
      ring(ctx, [x, y], 1, 1);
    }
  }

  /** Where the rover is and where it looks. Without a route it waits at the start. */
  private pose(): Pose | null {
    const { plan, path } = this;
    if (!plan?.start) return null;
    if (!path) {
      const [[x, z]] = groundPath(plan.camera, [centre(plan.camera, plan.start)]).points;
      return { x, z, heading: 0, driven: 0, look: 0 };
    }
    const driven = Math.max(0, path.total - STOP_M) * this.travel;
    const [x, z] = along(path, driven);
    const heading = headingAt(path, driven);
    // Turn the head towards the camera, by the shorter side.
    const back = Math.atan2(-x, -z) - heading;
    return { x, z, heading, driven, look: this.look * 0.9 * Math.atan2(Math.sin(back), Math.cos(back)) };
  }

  /** Two lines of wheel marks behind the rover, and dust while it moves. */
  private drawTracks(ctx: CanvasRenderingContext2D, { driven }: Pose, scale: number): void {
    const { plan, path } = this;
    if (!plan || !path || driven < 0.05) return;
    const { camera, rover } = plan;
    const project = (x: number, z: number): Point => {
      const row = rowAtDepth(camera, z);
      return [(camera.size / 2 + (x * (row - camera.horizon)) / camera.heightM) * scale, row * scale];
    };
    const beside = (metres: number, side: number): Point => {
      const [x, z] = along(path, metres);
      const heading = headingAt(path, metres);
      const half = side * halfTrack(camera, rover, z);
      return project(x + Math.cos(heading) * half, z - Math.sin(heading) * half);
    };
    ctx.save();
    ctx.lineCap = "butt";
    ctx.strokeStyle = "rgb(12 14 17 / 0.42)";
    const step = 0.07;
    for (const side of [-1, 1]) {
      for (let m = 0; m < driven; m += step) {
        const [a, b] = [beside(m, side), beside(Math.min(driven, m + step * 0.62), side)];
        ctx.lineWidth = Math.max(1, metresToPixels(camera, a[1] / scale, 0.055) * scale);
        ctx.beginPath();
        ctx.moveTo(...a);
        ctx.lineTo(...b);
        ctx.stroke();
      }
    }
    if (this.travel < 1) {
      for (let i = 1; i < 9; i++) {
        const metres = driven - i * 0.13;
        if (metres < 0) break;
        for (const side of [-1, 1]) {
          const [x, y] = beside(metres, side * (1 + 0.12 * Math.sin(metres * 37 + side)));
          const radius = metresToPixels(camera, y / scale, 0.035 + i * 0.018) * scale;
          ctx.fillStyle = `rgb(235 232 226 / ${0.3 * (1 - i / 9)})`;
          ctx.beginPath();
          ctx.ellipse(x, y - radius * 0.7, radius * 1.4, radius, 0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }

  /** The rover goes on a canvas of its own, where the rocks in front of it can be cut out. */
  private drawRover(ctx: CanvasRenderingContext2D, pose: Pose, scale: number): void {
    const { plan, feet, rover, cover } = this;
    if (!plan || !feet) return;
    const { camera } = plan;
    const { size } = camera;
    [rover.width, rover.height] = [this.lines.width, this.lines.height];
    const own = rover.getContext("2d")!;
    const ratio = rover.width / (size * scale);
    own.setTransform(ratio, 0, 0, ratio, 0, 0);
    drawRover(own, camera, plan.rover, pose, scale);

    const row = rowAtDepth(camera, pose.z);
    const reach = Math.ceil(metresToPixels(camera, row, 1.2));
    const middle = Math.round(size / 2 + (pose.x * (row - camera.horizon)) / camera.heightM);
    const [left, top] = [Math.max(0, middle - reach), Math.max(0, Math.round(row) - reach)];
    const [right, bottom] = [Math.min(size, middle + reach), Math.min(size, Math.round(row) + reach)];
    if (right > left && bottom > top) {
      [cover.width, cover.height] = [right - left, bottom - top];
      const flat = cover.getContext("2d")!;
      const image = flat.createImageData(cover.width, cover.height);
      let hidden = false;
      for (let y = top; y < bottom; y++) {
        for (let x = left; x < right; x++) {
          if (feet[y * size + x] <= row + 2) continue;
          image.data[4 * ((y - top) * cover.width + x - left) + 3] = 255;
          hidden = true;
        }
      }
      if (hidden) {
        flat.putImageData(image, 0, 0);
        own.globalCompositeOperation = "destination-out";
        own.drawImage(cover, left * scale, top * scale, cover.width * scale, cover.height * scale);
      }
    }
    ctx.drawImage(rover, 0, 0, size * scale, size * scale);
  }
}
