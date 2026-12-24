/** The large photo: terrain on top, the route, and choosing a destination with a pointer or the keyboard. */

import { centre, cross, dashed, fit, flag, label, metresToPixels, type Point, ribbon, ring, rowAtDepth, smooth } from "./draw.ts";
import { type Camera, type Cell, GRID } from "./planner.ts";
import { show } from "./paint.ts";

export interface Plan {
  camera: Camera;
  start: Cell | null;
  goal: Cell;
  /** Empty when there is no route. */
  cells: Cell[];
}

const DEPTHS = [30, 20, 10, 5, 3, 2];
const DRAW_MS = 1300;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

export class Stage {
  /** Called with the chosen cell. */
  onChoose: (cell: Cell) => void = () => {};
  /** Returns what there is at a cell, for the label that follows the pointer. */
  describe: (cell: Cell) => string = () => "";
  roverText = "";

  private photo: HTMLImageElement;
  private terrain: HTMLCanvasElement;
  private lines: HTMLCanvasElement;
  private probe: HTMLElement;
  private plan: Plan | null = null;
  private crosshair: Cell | null = null;
  private progress = 1;
  private frame = 0;

  constructor(private root: HTMLElement) {
    this.photo = root.querySelector("img")!;
    this.terrain = root.querySelector("canvas.terrain")!;
    this.lines = root.querySelector("canvas.lines")!;
    this.probe = root.querySelector(".probe")!;

    root.addEventListener("click", (event) => {
      const cell = this.cellAt(event);
      this.crosshair = null;
      if (cell) this.onChoose(cell);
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
      this.terrain.animate([{ clipPath: "inset(100% 0 0 0)" }, { clipPath: "inset(0 0 0 0)" }], {
        duration: 900,
        easing: "cubic-bezier(0.3, 0, 0.2, 1)",
      });
    }
  }

  setOpacity(value: number): void {
    this.terrain.style.opacity = String(value);
  }

  setPlan(plan: Plan | null, animate = false, delay = 0): void {
    this.plan = plan;
    cancelAnimationFrame(this.frame);
    if (!animate || calm.matches || !plan?.cells.length) {
      this.progress = 1;
      this.draw();
      return;
    }
    const begin = performance.now() + delay;
    const tick = (now: number): void => {
      const t = Math.min(1, Math.max(0, (now - begin) / DRAW_MS));
      this.progress = t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2;
      this.draw();
      if (t < 1) this.frame = requestAnimationFrame(tick);
    };
    this.progress = 0;
    this.draw();
    this.frame = requestAnimationFrame(tick);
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
    if (!this.plan || !width) return;
    const { camera, start, goal, cells } = this.plan;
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
    if (start) {
      const from = at(start);
      if (cells.length > 1) {
        if (this.progress === 1) dashed(ctx, from, end);
        ribbon(ctx, smooth(cells.map(at)), size, this.progress);
      }
      const reach = Math.max(12, size(from) * 1.5);
      ring(ctx, from, reach, reach * 0.45);
      label(ctx, this.roverText, [from[0], from[1] - reach * 0.45 - 14]);
    }
    if (cells.length) flag(ctx, end, 34);
    else cross(ctx, end, 9);

    if (this.crosshair) {
      const [x, y] = at(this.crosshair);
      ring(ctx, [x, y], 11, 11);
      ring(ctx, [x, y], 1, 1);
    }
  }
}
