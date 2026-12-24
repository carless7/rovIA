/** Lines and marks drawn on the photo and on the view from above. */

import { type Camera, type Cell, focal, GRID, ground } from "./planner.ts";

export type Point = [x: number, y: number];

const INK = "#0c0e11";
const PAPER = "#fff";

/** Centre of a cell in mask pixels: column first. */
export function centre(camera: Camera, [row, col]: Cell): Point {
  const step = camera.size / GRID;
  return [(col + 0.5) * step, (row + 0.5) * step];
}

/** The grid only allows eight directions. This rounds the corners without moving the ends. */
export function smooth(points: Point[]): Point[] {
  let line = points;
  for (let pass = 0; pass < 10; pass++) {
    line = line.map((point, i) => {
      if (i === 0 || i === line.length - 1) return point;
      const [a, b] = [line[i - 1], line[i + 1]];
      return [(a[0] + 2 * point[0] + b[0]) / 4, (a[1] + 2 * point[1] + b[1]) / 4];
    });
  }
  return line;
}

/** Size on the photo, in mask pixels, of something `metres` wide standing on that row. */
export const metresToPixels = (camera: Camera, row: number, metres: number): number =>
  (metres * Math.max(row - camera.horizon, 1)) / camera.heightM;

export const rowAtDepth = (camera: Camera, metres: number): number =>
  camera.horizon + (camera.heightM * focal(camera.size, camera.fovDeg)) / metres;

export function depthAtRow(camera: Camera, row: number): number {
  return ground(camera, row, camera.size / 2)[1];
}

/** A line that gets wider towards the camera. `until` between 0 and 1 draws only the first part of it. */
export function ribbon(
  ctx: CanvasRenderingContext2D,
  points: Point[],
  width: (point: Point) => number,
  until = 1,
): void {
  const lengths = points.slice(1).map((p, i) => Math.hypot(p[0] - points[i][0], p[1] - points[i][1]));
  let left = lengths.reduce((a, b) => a + b, 0) * until;
  const parts: [Point, Point][] = [];
  for (let i = 0; i < lengths.length && left > 0; i++) {
    const [a, b] = [points[i], points[i + 1]];
    const f = Math.min(1, left / Math.max(lengths[i], 1e-6));
    parts.push([a, [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]]);
    left -= lengths[i];
  }
  ctx.save();
  ctx.lineCap = "round";
  for (const [colour, extra] of [
    [INK, 3],
    [PAPER, 0],
  ] as const) {
    ctx.strokeStyle = colour;
    for (const [a, b] of parts) {
      ctx.lineWidth = width(a) + extra;
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.stroke();
    }
  }
  ctx.restore();
}

export function dashed(ctx: CanvasRenderingContext2D, from: Point, to: Point): void {
  ctx.save();
  ctx.lineCap = "butt";
  for (const [colour, width] of [
    [INK, 4],
    [PAPER, 1.75],
  ] as const) {
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.setLineDash([7, 6]);
    ctx.beginPath();
    ctx.moveTo(...from);
    ctx.lineTo(...to);
    ctx.stroke();
  }
  ctx.restore();
}

/** A survey flag standing on the ground. */
export function flag(ctx: CanvasRenderingContext2D, [x, y]: Point, height: number): void {
  ctx.save();
  ctx.lineJoin = "round";
  const outline = (draw: () => void): void => {
    ctx.beginPath();
    draw();
    ctx.lineWidth = 5;
    ctx.strokeStyle = INK;
    ctx.stroke();
    ctx.lineWidth = 2;
    ctx.strokeStyle = PAPER;
    ctx.stroke();
  };
  outline(() => ctx.ellipse(x, y, height * 0.28, height * 0.1, 0, 0, Math.PI * 2));
  outline(() => {
    ctx.moveTo(x, y);
    ctx.lineTo(x, y - height);
    ctx.lineTo(x + height * 0.55, y - height * 0.8);
    ctx.lineTo(x, y - height * 0.6);
  });
  ctx.fillStyle = PAPER;
  ctx.fill();
  ctx.restore();
}

export function cross(ctx: CanvasRenderingContext2D, [x, y]: Point, reach: number): void {
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(x - reach, y - reach);
  ctx.lineTo(x + reach, y + reach);
  ctx.moveTo(x + reach, y - reach);
  ctx.lineTo(x - reach, y + reach);
  ctx.lineCap = "round";
  ctx.strokeStyle = INK;
  ctx.lineWidth = 8;
  ctx.stroke();
  ctx.strokeStyle = PAPER;
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.restore();
}

export function ring(ctx: CanvasRenderingContext2D, [x, y]: Point, rx: number, ry: number): void {
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = PAPER;
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.restore();
}

export function label(
  ctx: CanvasRenderingContext2D,
  text: string,
  [x, y]: Point,
  align: CanvasTextAlign = "center",
): void {
  ctx.save();
  ctx.font = "13px B612, sans-serif";
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";
  ctx.lineWidth = 4;
  ctx.strokeStyle = INK;
  ctx.strokeText(text, x, y);
  ctx.fillStyle = PAPER;
  ctx.fillText(text, x, y);
  ctx.restore();
}

/** Matches the canvas to its size on screen and returns a context measured in CSS pixels. */
export function fit(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; width: number; height: number } {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const { clientWidth: width, clientHeight: height } = canvas;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width, height };
}
