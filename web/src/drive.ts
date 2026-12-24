/** The route as a path on the ground, in metres, and what stands between the camera and the rover. */

import type { Point } from "./draw.ts";
import { BIG_ROCK, type Camera, ground } from "./planner.ts";

export interface Path {
  points: Point[];
  /** Metres from the start to each point. */
  lengths: number[];
  total: number;
}

/** `line` is in mask pixels. */
export function groundPath(camera: Camera, line: Point[]): Path {
  const points = line.map(([x, y]) => ground(camera, y, x));
  const lengths = [0];
  for (let i = 1; i < points.length; i++) {
    lengths.push(lengths[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  }
  return { points, lengths, total: lengths.at(-1) ?? 0 };
}

/** The point at so many metres from the start. */
export function along({ points, lengths, total }: Path, metres: number): Point {
  const wanted = Math.min(total, Math.max(0, metres));
  let i = 1;
  while (i < points.length - 1 && lengths[i] < wanted) i++;
  if (points.length < 2) return points[0];
  const f = (wanted - lengths[i - 1]) / Math.max(lengths[i] - lengths[i - 1], 1e-9);
  const [a, b] = [points[i - 1], points[i]];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
}

/** Direction of travel, looking a little back and forward so that the rover turns gently. 0 is away from the camera. */
export function headingAt(path: Path, metres: number, reach = 0.35): number {
  const [a, b] = [along(path, metres - reach), along(path, metres + reach)];
  return Math.atan2(b[0] - a[0], b[1] - a[1]);
}

/**
 * For every pixel of big rock, the row where that rock meets the ground, below it. A rock hides what is farther than
 * its foot. Other pixels are 0.
 */
export function rockFeet(mask: Uint8Array, size: number): Uint16Array {
  const feet = new Uint16Array(size * size);
  for (let col = 0; col < size; col++) {
    for (let row = size - 1; row > 0; row--) {
      const i = row * size + col;
      if (mask[i] === BIG_ROCK) feet[i] = (row < size - 1 && feet[i + size]) || row;
    }
  }
  return feet;
}
