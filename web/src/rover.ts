/**
 * A small 3D rover standing on the ground of the photo, seen by the same camera as the planner.
 *
 * Shapes are in metres: x to the right, y up and z forward. At its real size a rover would fill the photo, because the
 * camera that took it is on the rover's own mast, so it is drawn smaller. Only greys: colour means terrain.
 */

import type { Point } from "./draw.ts";
import { type Camera, focal } from "./planner.ts";

type Vec = [x: number, y: number, z: number];

interface Face {
  points: Vec[];
  grey: number;
}

interface Part {
  faces: Face[];
  centre: Vec;
  /** Parts under the deck or beside it are drawn before the body when they are farther, and after it when nearer. */
  place: "below" | "side" | "body" | "top";
  /** Turns with the wheels or with the head. */
  moves?: "wheel" | "head";
}

export interface Pose {
  /** Metres on the ground: to the right of the camera, and away from it. */
  x: number;
  z: number;
  /** Radians. 0 drives away from the camera, and positive turns to the right. */
  heading: number;
  /** Metres driven, to turn the wheels. */
  driven: number;
  /** Radians that the head turns from straight ahead. */
  look: number;
}

/** Fraction of the real size. */
const SCALE = 0.22;
/** Far away it stays visible, at least this share of the photo's width. */
const SMALLEST = 0.055;
const LIGHT: Vec = [-0.45, 0.8, -0.4];
const INK = "#0c0e11";

const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const minus = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const times = (a: Vec, k: number): Vec => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a: Vec, b: Vec): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const across = (a: Vec, b: Vec): Vec => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: Vec): Vec => times(a, 1 / (Math.hypot(...a) || 1));
const middle = (points: Vec[]): Vec => times(points.reduce(add), 1 / points.length);

/** A solid between two outlines with the same number of corners. */
function solid(near: Vec[], far: Vec[], grey: number, place: Part["place"], sides?: (i: number) => number): Part {
  const faces: Face[] = [
    { points: near, grey },
    { points: far, grey },
    ...near.map((point, i) => {
      const next = (i + 1) % near.length;
      return { points: [point, near[next], far[next], far[i]], grey: sides?.(i) ?? grey };
    }),
  ];
  return { faces, centre: middle([...near, ...far]), place };
}

function box([x, y, z]: Vec, [w, h, l]: Vec, grey: number, place: Part["place"], top = grey): Part {
  const outline = (height: number): Vec[] => [
    [x - w / 2, height, z - l / 2],
    [x + w / 2, height, z - l / 2],
    [x + w / 2, height, z + l / 2],
    [x - w / 2, height, z + l / 2],
  ];
  const part = solid(outline(y - h / 2), outline(y + h / 2), grey, place);
  part.faces[1].grey = top;
  return part;
}

/** A square tube from one point to another. */
function tube(from: Vec, to: Vec, thick: number, grey: number, place: Part["place"]): Part {
  const along = unit(minus(to, from));
  const u = times(unit(across(along, Math.abs(along[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0])), thick / 2);
  const v = times(unit(across(along, u)), thick / 2);
  const outline = (at: Vec): Vec[] => [add(add(at, u), v), add(minus(at, u), v), minus(minus(at, u), v), add(at, minus(u, v))];
  return solid(outline(from), outline(to), grey, place);
}

const TREADS = 18;
function wheel([x, y, z]: Vec, radius: number, width: number, place: Part["place"]): Part {
  const outline = (side: number): Vec[] =>
    Array.from({ length: TREADS }, (_, i) => {
      const angle = (i / TREADS) * Math.PI * 2;
      return [x + (side * width) / 2, y + Math.sin(angle) * radius, z + Math.cos(angle) * radius];
    });
  const part = solid(outline(-1), outline(1), 0.36, place, (i) => (i % 2 ? 0.78 : 0.42));
  part.moves = "wheel";
  return part;
}

function disc([x, y, z]: Vec, radius: number, thick: number, corners: number, grey: number, place: Part["place"]): Part {
  const outline = (height: number): Vec[] =>
    Array.from({ length: corners }, (_, i) => {
      const angle = ((i + 0.5) / corners) * Math.PI * 2;
      return [x + Math.sin(angle) * radius, height, z + Math.cos(angle) * radius];
    });
  return solid(outline(y), outline(y + thick), grey, place);
}

const both = (make: (side: number) => Part[]): Part[] => [...make(-1), ...make(1)];

/** Curiosity: 3 m long, six large wheels, and a power source behind. Perseverance has almost the same body. */
function curiosity(): Part[] {
  const parts = [
    ...both((s) => [
      ...[1.08, -0.02, -1.1].map((z) => wheel([s * 1.14, 0.27, z], 0.27, 0.42, "side")),
      tube([s * 0.8, 0.95, 0.15], [s * 0.95, 0.52, 1.08], 0.1, 0.62, "side"),
      tube([s * 0.8, 0.95, 0.15], [s * 0.95, 0.68, -0.58], 0.1, 0.62, "side"),
      tube([s * 0.95, 0.68, -0.58], [s * 0.95, 0.42, -0.02], 0.09, 0.56, "side"),
      tube([s * 0.95, 0.68, -0.58], [s * 0.95, 0.42, -1.1], 0.09, 0.56, "side"),
    ]),
    // The power source, tilted, with its fins.
    solid(
      [[-0.3, 0.8, -0.98], [0.3, 0.8, -0.98], [0.3, 1.3, -0.98], [-0.3, 1.3, -0.98]],
      [[-0.24, 1.08, -1.72], [0.24, 1.08, -1.72], [0.24, 1.52, -1.72], [-0.24, 1.52, -1.72]],
      0.24,
      "side",
      (i) => (i % 2 ? 0.2 : 0.34),
    ),
    box([0, 0.95, 0], [1.42, 0.46, 1.9], 0.66, "body", 0.94),
    box([0, 0.86, 1.12], [1.1, 0.26, 0.3], 0.34, "side"),
    box([-0.3, 1.21, 0.35], [0.5, 0.06, 0.7], 0.72, "top", 0.6),
    box([0.28, 1.23, -0.35], [0.55, 0.1, 0.5], 0.8, "top", 0.7),
    tube([-0.45, 1.18, -0.55], [-0.45, 1.45, -0.55], 0.06, 0.6, "top"),
    disc([-0.45, 1.45, -0.55], 0.27, 0.05, 6, 0.86, "top"),
    tube([0.46, 1.18, 0.72], [0.46, 1.98, 0.72], 0.13, 0.86, "top"),
  ];
  const head = box([0.46, 2.12, 0.72], [0.62, 0.3, 0.34], 0.95, "top");
  const eye = box([0.46, 2.12, 0.9], [0.24, 0.2, 0.05], 0.08, "top");
  return [...parts, { ...head, moves: "head" }, { ...eye, moves: "head" }];
}

/** Spirit and Opportunity: smaller, and covered by a wide deck of solar panels. */
function twin(): Part[] {
  const deck: Vec[] = [
    [-0.34, 0, 0.72], [0.34, 0, 0.72], [0.52, 0, 0.3], [1.12, 0, 0.12], [1.12, 0, -0.42], [0.5, 0, -0.56], [0.3, 0, -0.98],
    [-0.3, 0, -0.98], [-0.5, 0, -0.56], [-1.12, 0, -0.42], [-1.12, 0, 0.12], [-0.52, 0, 0.3],
  ];
  const at = (y: number): Vec[] => deck.map(([x, , z]) => [x, y, z]);
  const panel = (x: number, z: number, w: number, l: number): Part => box([x, 0.8, z], [w, 0.01, l], 0.2, "top");
  const parts = [
    ...both((s) => [
      ...[0.7, -0.02, -0.7].map((z) => wheel([s * 0.56, 0.14, z], 0.14, 0.2, "below")),
      tube([s * 0.36, 0.5, 0], [s * 0.5, 0.28, 0.7], 0.06, 0.6, "below"),
      tube([s * 0.36, 0.5, 0], [s * 0.5, 0.28, -0.7], 0.06, 0.6, "below"),
    ]),
    box([0, 0.55, 0], [0.7, 0.32, 0.9], 0.6, "body"),
    solid(at(0.74), at(0.79), 0.8, "body"),
    ...both((s) => [panel(s * 0.79, -0.15, 0.56, 0.42), panel(s * 0.22, -0.2, 0.36, 0.52)]),
    panel(0, -0.74, 0.5, 0.34),
    disc([0.3, 0.98, 0.25], 0.16, 0.03, 10, 0.88, "top"),
    tube([0.3, 0.8, 0.25], [0.3, 0.98, 0.25], 0.04, 0.6, "top"),
    tube([0, 0.8, 0.52], [0, 1.4, 0.52], 0.1, 0.9, "top"),
  ];
  const head = box([0, 1.48, 0.52], [0.46, 0.16, 0.16], 0.95, "top");
  const eyes = both((s) => [box([s * 0.15, 1.48, 0.61], [0.1, 0.1, 0.03], 0.08, "top")]);
  return [...parts, ...[head, ...eyes].map((part): Part => ({ ...part, moves: "head" }))];
}

const MODELS = {
  curiosity: { parts: curiosity(), width: 2.7, track: 1.14, wheel: 0.27, neck: [0.46, 0, 0.72] as Vec, speed: 0.04 },
  twin: { parts: twin(), width: 2.24, track: 0.56, wheel: 0.14, neck: [0, 0, 0.52] as Vec, speed: 0.05 },
};
const modelOf = (rover: string): (typeof MODELS)["curiosity"] =>
  /spirit|opportunity/i.test(rover) ? MODELS.twin : MODELS.curiosity;

/** Metres per second at its best, on flat and hard ground. */
export const topSpeed = (rover: string): number => modelOf(rover).speed;

export function scaleAt(camera: Camera, rover: string, z: number): number {
  const real = (focal(camera.size, camera.fovDeg) * modelOf(rover).width) / z;
  // The twins are smaller, but on screen they must be easy to see too.
  const scale = modelOf(rover) === MODELS.twin ? SCALE * 1.15 : SCALE;
  return Math.max(scale, (SMALLEST * camera.size) / real);
}

/** Metres from the middle of the rover to each line of wheels, as drawn. */
export const halfTrack = (camera: Camera, rover: string, z: number): number => modelOf(rover).track * scaleAt(camera, rover, z);

/** Draws the rover. `unit` is the size of a mask pixel on the canvas. */
export function drawRover(ctx: CanvasRenderingContext2D, camera: Camera, rover: string, pose: Pose, scaleUp: number): void {
  const model = modelOf(rover);
  const size = scaleAt(camera, rover, pose.z);
  const f = focal(camera.size, camera.fovDeg);
  const [sin, cos] = [Math.sin(pose.heading), Math.cos(pose.heading)];
  const place = ([x, y, z]: Vec): Vec => [
    pose.x + (x * cos + z * sin) * size,
    y * size,
    pose.z + (z * cos - x * sin) * size,
  ];
  const eye: Vec = [0, camera.heightM, 0];
  const project = ([x, y, z]: Vec): Point => {
    const depth = Math.max(z, 0.2);
    return [
      (camera.size / 2 + (f * x) / depth) * scaleUp,
      (camera.horizon + (f * (camera.heightM - y)) / depth) * scaleUp,
    ];
  };

  const roll = pose.driven / (model.wheel * size);
  const turn = ({ moves, centre }: Part, point: Vec): Vec => {
    if (moves === "wheel") {
      const [y, z] = [point[1] - centre[1], point[2] - centre[2]];
      const [s, c] = [Math.sin(-roll), Math.cos(-roll)];
      return [point[0], centre[1] + y * c + z * s, centre[2] + z * c - y * s];
    }
    if (moves === "head") {
      const [x, z] = [point[0] - model.neck[0], point[2] - model.neck[2]];
      const [s, c] = [Math.sin(pose.look), Math.cos(pose.look)];
      return [model.neck[0] + x * c + z * s, point[1], model.neck[2] + z * c - x * s];
    }
    return point;
  };

  const parts = model.parts.map((part) => {
    const faces = part.faces.map(({ points, grey }) => ({ points: points.map((p) => place(turn(part, p))), grey }));
    const centre = middle(faces.flatMap((face) => face.points));
    return { place: part.place, faces, centre, away: Math.hypot(...minus(centre, eye)) };
  });
  const body = Math.hypot(...minus(place([0, 0.9, 0]), eye));
  const order = (part: (typeof parts)[number]): number =>
    part.place === "below" ? 0 : part.place === "body" ? 2 : part.place === "top" ? 4 : part.away > body ? 1 : 3;
  parts.sort((a, b) => order(a) - order(b) || b.away - a.away);

  const trace = (points: Point[]): void => {
    points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
  };

  // The shadow: every face flattened on the ground, away from the light. All drawn in the same direction, as one shape.
  const light = unit(LIGHT);
  ctx.save();
  ctx.beginPath();
  for (const { points } of parts.flatMap((part) => part.faces)) {
    const flat = points.map(([x, y, z]) => project([x - (light[0] / light[1]) * y, 0, z - (light[2] / light[1]) * y]));
    const area = flat.reduce((sum, [x, y], i) => {
      const [nx, ny] = flat[(i + 1) % flat.length];
      return sum + x * ny - nx * y;
    }, 0);
    trace(area < 0 ? flat.reverse() : flat);
  }
  ctx.fillStyle = "rgb(12 14 17 / 0.5)";
  ctx.fill();

  const seen: { line: Point[]; colour: string }[] = [];
  for (const { faces, centre } of parts) {
    for (const { points, grey } of faces) {
      const at = middle(points);
      let normal = unit(across(minus(points[1], points[0]), minus(points[2], points[1])));
      if (dot(normal, minus(at, centre)) < 0) normal = times(normal, -1);
      if (dot(normal, minus(eye, at)) <= 0) continue;
      const value = Math.round(255 * grey * (0.5 + 0.5 * Math.max(0, dot(normal, light))));
      seen.push({ line: points.map(project), colour: `rgb(${value} ${value} ${value})` });
    }
  }
  // An ink outline around the whole rover, so that it stands out on any ground.
  ctx.lineJoin = "round";
  ctx.strokeStyle = INK;
  ctx.lineWidth = Math.max(2.5, Math.min(5, scaleUp * 3));
  ctx.beginPath();
  for (const { line } of seen) trace(line);
  ctx.stroke();
  for (const { line, colour } of seen) {
    ctx.beginPath();
    trace(line);
    ctx.fillStyle = colour;
    ctx.strokeStyle = colour;
    ctx.lineWidth = 0.6;
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}
