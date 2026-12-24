/** The same terrain seen from above, assuming flat ground. It shows how perspective squeezes far away metres. */

import { fit, type Point, ribbon, smooth } from "./draw.ts";
import { along } from "./drive.ts";
import { CLASS_PIXELS } from "./paint.ts";
import { type Camera, type Cell, focal, GRID, ground } from "./planner.ts";

const REACHES = [6, 9, 14, 20, 30];
const RINGS = [2, 5, 10, 20, 30];
/** Seen by the camera but not analysed: a light grey. */
const UNSEEN = 0x46969696;

/** The terrain only changes with the photo, the reach and the size on screen. */
let kept: { mask: Uint8Array; key: string; image: ImageData } | null = null;

export function drawTopView(
  canvas: HTMLCanvasElement,
  mask: Uint8Array,
  camera: Camera,
  cells: Cell[],
  /** Share of the route that the rover has driven. */
  driven: number | null = null,
): void {
  const { ctx, width, height } = fit(canvas);
  if (!width) return;
  const step = camera.size / GRID;
  const place = ([row, col]: Cell): Point => ground(camera, (row + 0.5) * step, (col + 0.5) * step);
  const farthest = cells.length ? Math.max(...cells.map((cell) => place(cell)[1])) : 8;
  const reach = REACHES.find((metres) => metres >= farthest * 1.12) ?? 30;

  const half = Math.tan((camera.fovDeg * Math.PI) / 360);
  const scale = Math.min((height - 16) / reach, (width - 40) / (2 * half * reach));
  const middle = width / 2;
  const base = height - 8;
  const f = focal(camera.size, camera.fovDeg);

  const key = [canvas.width, canvas.height, reach, camera.horizon].join();
  if (kept?.mask !== mask || kept.key !== key) {
    // Each point of the drawing looks up its pixel in the photo.
    const image = ctx.createImageData(canvas.width, canvas.height);
    const pixels = new Uint32Array(image.data.buffer);
    const ratio = canvas.width / width;
    for (let py = 0; py < canvas.height; py++) {
      const z = (base - (py + 0.5) / ratio) / scale;
      if (z <= 0 || z > reach) continue;
      const below = (camera.heightM * f) / z;
      const row = Math.floor(camera.horizon + below);
      if (row < 0 || row >= camera.size) continue;
      for (let px = 0; px < canvas.width; px++) {
        const x = ((px + 0.5) / ratio - middle) / scale;
        const col = Math.floor(camera.size / 2 + (x * below) / camera.heightM);
        if (col < 0 || col >= camera.size || x * x + z * z > reach * reach) continue;
        pixels[py * canvas.width + px] = CLASS_PIXELS[mask[row * camera.size + col]] ?? UNSEEN;
      }
    }
    kept = { mask, key, image };
  }
  ctx.putImageData(kept.image, 0, 0);

  const ink = getComputedStyle(canvas).color;
  ctx.strokeStyle = ink;
  ctx.fillStyle = ink;
  ctx.font = "12px B612, sans-serif";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 1;
  const angle = Math.atan(half);
  for (const metres of RINGS) {
    if (metres > reach || (metres === 2 && reach > 9)) continue;
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    ctx.arc(middle, base, metres * scale, -Math.PI / 2 - angle, -Math.PI / 2 + angle);
    ctx.stroke();
    ctx.globalAlpha = 1;
    const edge: Point = [middle + Math.sin(angle) * metres * scale, base - Math.cos(angle) * metres * scale];
    ctx.fillText(`${metres} m`, Math.min(edge[0] + 5, width - 30), edge[1] + 3);
  }
  ctx.globalAlpha = 0.55;
  ctx.beginPath();
  for (const side of [-1, 1]) {
    ctx.moveTo(middle, base);
    ctx.lineTo(middle + side * Math.sin(angle) * reach * scale, base - Math.cos(angle) * reach * scale);
  }
  ctx.stroke();
  ctx.globalAlpha = 1;

  const line = smooth(cells.map((cell) => place(cell)).map(([x, z]) => [middle + x * scale, base - z * scale]));
  if (!line.length) return;
  ribbon(ctx, line, () => 3);
  ctx.fillStyle = "#fff";
  ctx.lineWidth = 2;
  for (const [x, y] of [line[0], line[line.length - 1]]) {
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  if (driven === null) return;
  // The smoothed line has as many points as cells, and here every metre has the same length.
  const path = { points: line, lengths: [0], total: 0 };
  for (let i = 1; i < line.length; i++) {
    path.total += Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]);
    path.lengths.push(path.total);
  }
  const [x, y] = along(path, driven * path.total);
  const [ahead, behind] = [along(path, driven * path.total + 4), along(path, driven * path.total - 4)];
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Math.atan2(ahead[0] - behind[0], behind[1] - ahead[1]));
  ctx.fillStyle = "#fff";
  ctx.strokeStyle = "#0c0e11";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, -11);
  ctx.lineTo(7, 7);
  ctx.lineTo(0, 3);
  ctx.lineTo(-7, 7);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}
