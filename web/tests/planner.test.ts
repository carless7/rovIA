import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  type Camera,
  type Cell,
  cellDistance,
  costGrid,
  defaultStart,
  estimateHorizon,
  GRID,
  metresByClass,
  nearestFree,
  OUT,
  plan,
  type PlannerConfig,
} from "../src/planner.ts";

const folder = new URL("../../tests/fixtures/planner/", import.meta.url);
const files = readdirSync(folder).filter((name) => name.endsWith(".json"));

function decodeRuns(runs: number[]): Uint8Array {
  const total = runs.reduce((sum, value, i) => (i % 2 ? sum + value : sum), 0);
  const out = new Uint8Array(total);
  let at = 0;
  for (let i = 0; i < runs.length; i += 2) {
    out.fill(runs[i], at, at + runs[i + 1]);
    at += runs[i + 1];
  }
  return out;
}

const close = (actual: number, expected: number): void =>
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-6);

it("finds the shared cases", () => expect(files.length).toBeGreaterThanOrEqual(5));

describe.each(files)("%s", (name) => {
  const fixture = JSON.parse(readFileSync(new URL(name, folder), "utf8"));
  const { size, expected } = fixture;
  const goal: Cell = fixture.goal;
  const mask = decodeRuns(fixture.mask_rle);
  const confidence = fixture.confidence_rle && decodeRuns(fixture.confidence_rle);
  const config: PlannerConfig = {
    soil: fixture.config.soil,
    bedrock: fixture.config.bedrock,
    sand: fixture.config.sand,
    unknown: fixture.config.unknown,
    doubt: fixture.config.doubt,
    rockFraction: fixture.config.rock_fraction,
    outFraction: fixture.config.out_fraction,
    clearanceM: fixture.config.clearance_m,
  };
  const horizon = estimateHorizon(mask, size);
  const camera: Camera = { size, horizon, heightM: 2, fovDeg: 45 };
  const cost = costGrid(mask, camera, config, confidence);
  const route = plan(cost, camera, goal);

  it("has the same horizon, start and costs", () => {
    close(horizon, expected.horizon);
    expect(defaultStart(cost)).toEqual(expected.start);
    const finite = cost.filter(Number.isFinite);
    expect(cost.length - finite.length).toBe(expected.blocked_cells);
    close(finite.reduce((sum, value) => sum + value, 0), expected.cost_sum);
  });

  it("finds a route of the same cost", () => {
    expect(route.status).toBe(expected.status);
    if (expected.route_cost === null) expect(route.cost).toBe(Infinity);
    else close(route.cost, expected.route_cost);
  });

  it("returns a valid route", () => {
    if (route.status !== "ok") return expect(route.cells).toEqual([]);
    expect(route.cells[0]).toEqual(expected.start);
    expect(route.cells.at(-1)).toEqual(nearestFree(cost, goal[0], goal[1], 3));
    let total = 0;
    let length = 0;
    route.cells.forEach(([r, c], i) => {
      expect(cost[r * GRID + c]).toBeLessThan(Infinity);
      if (!i) return;
      const [pr, pc] = route.cells[i - 1];
      expect(Math.max(Math.abs(r - pr), Math.abs(c - pc))).toBe(1);
      expect(cost[pr * GRID + c]).toBeLessThan(Infinity);
      expect(cost[r * GRID + pc]).toBeLessThan(Infinity);
      const metres = cellDistance(camera, [pr, pc], [r, c]);
      length += metres;
      total += (metres * (cost[pr * GRID + pc] + cost[r * GRID + c])) / 2;
    });
    close(total, route.cost);
    close(length, route.lengthM);
    close(metresByClass(route.cells, mask, camera).reduce((a, b) => a + b), length);
  });
});

describe("route states", () => {
  const camera: Camera = { size: GRID, horizon: -20, heightM: 2, fovDeg: 45 };
  const free = (): Float64Array => new Float64Array(GRID * GRID).fill(1);

  it("reports a goal inside a blocked area", () => {
    const cost = free();
    cost.fill(Infinity, 0, 20 * GRID);
    expect(plan(cost, camera, [5, 60]).status).toBe("goal_blocked");
  });

  it("moves the goal to free ground when it is close", () => {
    const cost = free();
    cost.fill(Infinity, 0, 20 * GRID);
    expect(plan(cost, camera, [18, 60]).cells.at(-1)).toEqual([20, 60]);
  });

  it("reports an image without free ground", () => {
    expect(plan(new Float64Array(GRID * GRID).fill(Infinity), camera, [50, 50]).status).toBe("no_start");
    const sky = new Uint8Array(GRID * GRID).fill(OUT);
    expect(estimateHorizon(sky, GRID)).toBeLessThan(GRID / 2);
  });

  it("returns a single cell when the goal is the start", () => {
    const route = plan(free(), camera, [GRID - 1, GRID / 2]);
    expect(route).toMatchObject({ status: "ok", cost: 0, lengthM: 0 });
    expect(route.cells).toHaveLength(1);
  });
});
