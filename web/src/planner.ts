/** Port of src/rovia/planner.py. Both are checked against tests/fixtures/planner: change them together. */

export const SOIL = 0;
export const BEDROCK = 1;
export const SAND = 2;
export const BIG_ROCK = 3;
export const OUT = 4;
export const UNKNOWN = 255;

export const GRID = 128;
export const MAX_RANGE_M = 30;

/** Row and column. In the grid unless said otherwise. */
export type Cell = [row: number, col: number];

/** Camera in units of the square mask it belongs to. */
export interface Camera {
  size: number;
  horizon: number;
  heightM: number;
  fovDeg: number;
}

/** Costs are multipliers of distance: sand at 8 means one metre of sand is as bad as eight metres of soil. */
export interface PlannerConfig {
  soil: number;
  bedrock: number;
  sand: number;
  unknown: number;
  doubt: number;
  rockFraction: number;
  outFraction: number;
  clearanceM: number;
}

export const DEFAULT_CONFIG: Readonly<PlannerConfig> = {
  soil: 1,
  bedrock: 1.3,
  sand: 8,
  unknown: 4,
  doubt: 4,
  rockFraction: 0.12,
  outFraction: 0.5,
  clearanceM: 0.3,
};

export type RouteStatus = "ok" | "goal_blocked" | "no_path" | "no_start";

export interface Route {
  status: RouteStatus;
  cells: Cell[];
  cost: number;
  lengthM: number;
}

export function focal(size: number, fovDeg: number): number {
  return size / 2 / Math.tan((fovDeg * Math.PI) / 180 / 2);
}

/** Lateral position and depth in metres. Rows at or above the horizon are clamped just below it. */
export function ground(camera: Camera, row: number, col: number): [x: number, z: number] {
  const below = Math.max(row - camera.horizon, 1);
  return [
    ((col - camera.size / 2) * camera.heightM) / below,
    (camera.heightM * focal(camera.size, camera.fovDeg)) / below,
  ];
}

/** Horizon row, from where the usable terrain starts (30 metres away) in the central half of the image. */
export function estimateHorizon(mask: Uint8Array, size: number, heightM = 2, fovDeg = 45): number {
  const quarter = Math.floor(size / 4);
  const starts: number[] = [];
  for (let col = quarter; col < size - quarter; col++) {
    for (let row = 0; row < size; row++) {
      if (mask[row * size + col] !== OUT) {
        starts.push(row);
        break;
      }
    }
  }
  starts.sort((a, b) => a - b);
  const first = starts.length ? starts[Math.floor((starts.length - 1) / 2)] : size / 2;
  return first - (heightM * focal(size, fovDeg)) / MAX_RANGE_M;
}

/** GRID x GRID cost per metre, row by row. Blocked cells are infinite. Confidence holds bytes: 255 is certain. */
export function costGrid(
  mask: Uint8Array,
  camera: Camera,
  config: PlannerConfig,
  confidence: Uint8Array | null = null,
): Float64Array {
  const { size } = camera;
  if (mask.length !== size * size || size % GRID) {
    throw new Error(`the mask must be square with a side multiple of ${GRID}`);
  }
  const step = size / GRID;
  const area = step * step;

  const price = new Float64Array(256).fill(config.unknown);
  price[SOIL] = config.soil;
  price[BEDROCK] = config.bedrock;
  price[SAND] = config.sand;

  const cost = new Float64Array(GRID * GRID);
  const rocks = new Uint32Array(GRID * GRID);
  const outs = new Uint32Array(GRID * GRID);
  for (let row = 0; row < size; row++) {
    const line = Math.floor(row / step) * GRID;
    for (let col = 0; col < size; col++) {
      const pixel = row * size + col;
      const cell = line + Math.floor(col / step);
      const value = mask[pixel];
      cost[cell] += price[value];
      if (confidence) cost[cell] += config.doubt * (1 - confidence[pixel] / 255);
      if (value === BIG_ROCK) rocks[cell]++;
      else if (value === OUT) outs[cell]++;
    }
  }

  const blocked = new Uint8Array(GRID * GRID);
  const f = focal(size, camera.fovDeg);
  for (let r = 0; r < GRID; r++) {
    // Reach of the margin around a rock on this row, in cells.
    const below = Math.max((r + 0.5) * step - camera.horizon, 1);
    const rx = Math.min((config.clearanceM * below) / camera.heightM / step, 6);
    const ry = Math.min((config.clearanceM * below * below) / (camera.heightM * f) / step, 6);
    for (let c = 0; c < GRID; c++) {
      const cell = r * GRID + c;
      cost[cell] /= area;
      if (outs[cell] / area > config.outFraction) blocked[cell] = 1;
      if (rocks[cell] / area <= config.rockFraction) continue;
      blocked[cell] = 1;
      for (let dr = -Math.trunc(ry); dr <= Math.trunc(ry); dr++) {
        for (let dc = -Math.trunc(rx); dc <= Math.trunc(rx); dc++) {
          const inside = (dr / Math.max(ry, 1e-9)) ** 2 + (dc / Math.max(rx, 1e-9)) ** 2 <= 1;
          const rr = r + dr;
          const cc = c + dc;
          if (inside && rr >= 0 && rr < GRID && cc >= 0 && cc < GRID) blocked[rr * GRID + cc] = 1;
        }
      }
    }
  }
  for (let cell = 0; cell < cost.length; cell++) if (blocked[cell]) cost[cell] = Infinity;
  return cost;
}

/** Closest free cell within a radius. Ties go to the lowest row, then the lowest column. */
export function nearestFree(cost: Float64Array, row: number, col: number, radius: number): Cell | null {
  let best: Cell | null = null;
  let bestDistance = radius * radius + 1;
  for (let r = Math.max(0, row - radius); r < Math.min(GRID, row + radius + 1); r++) {
    for (let c = Math.max(0, col - radius); c < Math.min(GRID, col + radius + 1); c++) {
      const distance = (r - row) ** 2 + (c - col) ** 2;
      if (distance < bestDistance && Number.isFinite(cost[r * GRID + c])) {
        best = [r, c];
        bestDistance = distance;
      }
    }
  }
  return best;
}

/** Where the rover is: the free cell closest to the bottom centre (the rover itself may fill the bottom). */
export function defaultStart(cost: Float64Array): Cell | null {
  return nearestFree(cost, GRID - 1, GRID / 2, GRID);
}

/** Metres on the ground between two cells of the grid. */
export function cellDistance(camera: Camera, a: Cell, b: Cell): number {
  const step = camera.size / GRID;
  const [xa, za] = ground(camera, (a[0] + 0.5) * step, (a[1] + 0.5) * step);
  const [xb, zb] = ground(camera, (b[0] + 0.5) * step, (b[1] + 0.5) * step);
  return Math.hypot(xa - xb, za - zb);
}

/** Binary heap of (priority, cell), smallest priority first. */
class Queue {
  private keys: number[] = [];
  private values: number[] = [];

  get size(): number {
    return this.keys.length;
  }

  push(key: number, value: number): void {
    const { keys, values } = this;
    let i = keys.length;
    keys.push(key);
    values.push(value);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (keys[parent] <= key) break;
      keys[i] = keys[parent];
      values[i] = values[parent];
      i = parent;
    }
    keys[i] = key;
    values[i] = value;
  }

  pop(): number {
    const { keys, values } = this;
    const top = values[0];
    const key = keys.pop()!;
    const value = values.pop()!;
    const length = keys.length;
    if (length) {
      let i = 0;
      for (;;) {
        let child = 2 * i + 1;
        if (child >= length) break;
        if (child + 1 < length && keys[child + 1] < keys[child]) child++;
        if (keys[child] >= key) break;
        keys[i] = keys[child];
        values[i] = values[child];
        i = child;
      }
      keys[i] = key;
      values[i] = value;
    }
    return top;
  }
}

const failed = (status: RouteStatus): Route => ({ status, cells: [], cost: Infinity, lengthM: 0 });

/** Cheapest route with A*, moving in eight directions and never cutting the corner of a blocked cell. */
export function plan(cost: Float64Array, camera: Camera, goal: Cell, from: Cell | null = null): Route {
  const start = from ?? defaultStart(cost);
  if (!start) return failed("no_start");
  const snapped = nearestFree(cost, goal[0], goal[1], 3);
  if (!snapped) return failed("goal_blocked");

  const step = camera.size / GRID;
  const xs = new Float64Array(GRID * GRID);
  const zs = new Float64Array(GRID * GRID);
  let cheapest = Infinity; // keeps the heuristic admissible
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) {
      const cell = r * GRID + c;
      [xs[cell], zs[cell]] = ground(camera, (r + 0.5) * step, (c + 0.5) * step);
      if (cost[cell] < cheapest) cheapest = cost[cell];
    }
  }
  const distance = (a: number, b: number): number => Math.hypot(xs[a] - xs[b], zs[a] - zs[b]);

  const first = start[0] * GRID + start[1];
  const last = snapped[0] * GRID + snapped[1];
  const best = new Float64Array(GRID * GRID).fill(Infinity);
  const previous = new Int32Array(GRID * GRID).fill(-1);
  const closed = new Uint8Array(GRID * GRID);
  const queue = new Queue();
  best[first] = 0;
  queue.push(distance(first, last) * cheapest, first);

  while (queue.size) {
    const cell = queue.pop();
    if (closed[cell]) continue;
    if (cell === last) {
      const cells: Cell[] = [];
      let lengthM = 0;
      for (let at = cell; at !== -1; at = previous[at]) {
        cells.push([Math.floor(at / GRID), at % GRID]);
        if (previous[at] !== -1) lengthM += distance(at, previous[at]);
      }
      return { status: "ok", cells: cells.reverse(), cost: best[last], lengthM };
    }
    closed[cell] = 1;
    const r = Math.floor(cell / GRID);
    const c = cell % GRID;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const rr = r + dr;
        const cc = c + dc;
        if ((!dr && !dc) || rr < 0 || rr >= GRID || cc < 0 || cc >= GRID) continue;
        const next = rr * GRID + cc;
        if (cost[next] === Infinity || closed[next]) continue;
        if (dr && dc && (cost[r * GRID + cc] === Infinity || cost[rr * GRID + c] === Infinity)) continue;
        const total = best[cell] + (distance(cell, next) * (cost[cell] + cost[next])) / 2;
        if (total < best[next]) {
          best[next] = total;
          previous[next] = cell;
          queue.push(total + distance(next, last) * cheapest, next);
        }
      }
    }
  }
  return failed("no_path");
}

/** Baseline route: go straight to the goal in the image, whatever is in between. */
export function straightLine(start: Cell, goal: Cell): Cell[] {
  const steps = Math.max(Math.abs(goal[0] - start[0]), Math.abs(goal[1] - start[1]), 1);
  return Array.from({ length: steps + 1 }, (_, i) => [
    Math.floor(start[0] + ((goal[0] - start[0]) * i) / steps + 0.5),
    Math.floor(start[1] + ((goal[1] - start[1]) * i) / steps + 0.5),
  ]);
}

/** Metres of a route over each terrain class. A cell with several classes is shared between them. */
export function metresByClass(cells: Cell[], mask: Uint8Array, camera: Camera): [number, number, number, number] {
  const metres: [number, number, number, number] = [0, 0, 0, 0];
  const step = camera.size / GRID;
  const share = (cell: Cell, length: number): void => {
    const counts = [0, 0, 0, 0];
    let total = 0;
    for (let row = cell[0] * step; row < (cell[0] + 1) * step; row++) {
      for (let col = cell[1] * step; col < (cell[1] + 1) * step; col++) {
        const value = mask[row * camera.size + col];
        if (value < 4) {
          counts[value]++;
          total++;
        }
      }
    }
    if (total) counts.forEach((count, index) => (metres[index] += (length * count) / total));
  };
  for (let i = 1; i < cells.length; i++) {
    const half = cellDistance(camera, cells[i - 1], cells[i]) / 2;
    share(cells[i - 1], half);
    share(cells[i], half);
  }
  return metres;
}
