import type { Point } from "./mission-draft";

type OccupancyGrid = {
  origin_xy_m: readonly [number, number];
  cell_m: number;
  width: number;
  height: number;
  cells: readonly number[];
};

export type RoomGrid = {
  origin: readonly [number, number];
  cell: number;
  width: number;
  height: number;
  factor: number;
  display: string[];
  planner: string[];
};

// A mixed, missing or conflicting block never becomes traversable after resampling.
export function roomGrid(grid: OccupancyGrid, maxSide = 64): RoomGrid | null {
  const { width, height, cell_m, origin_xy_m, cells } = grid;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
    width > 256 || height > 256 || cells.length !== width * height ||
    !Number.isFinite(cell_m) || cell_m <= 0 ||
    origin_xy_m.length !== 2 || !origin_xy_m.every(Number.isFinite) ||
    cells.some(cell => ![-1, 0, 1, 2].includes(cell))) return null;
  const factor = Math.ceil(Math.max(width, height) / maxSide);
  const cell = cell_m * factor;
  if (cell < 0.01 || cell > 2) return null;
  const cols = Math.ceil(width / factor);
  const rows = Math.ceil(height / factor);
  const display: string[] = [];
  for (let y = 0; y < rows; y++) {
    let row = "";
    for (let x = 0; x < cols; x++) {
      const values = new Set<number>();
      for (let j = y * factor; j < (y + 1) * factor; j++) {
        for (let i = x * factor; i < (x + 1) * factor; i++) {
          values.add(i >= width || j >= height ? -1 : cells[j * width + i]);
        }
      }
      row += values.has(2) ? "!" : values.has(1) ? "#" : values.has(-1) ? "?" : ".";
    }
    display.push(row);
  }
  return { origin: origin_xy_m, cell, factor, width: cols, height: rows, display,
    planner: display.map(row => row.replaceAll("!", "?")) };
}

export function gridPoint(grid: RoomGrid, point: Point | undefined): point is Point {
  return !!point && Number.isInteger(point.x) && Number.isInteger(point.y) &&
    point.x >= 0 && point.x < grid.width && point.y >= 0 && point.y < grid.height;
}

export function metricPoint(grid: RoomGrid, point: Point) {
  return [grid.origin[0] + (point.x + 0.5) * grid.cell, grid.origin[1] + (point.y + 0.5) * grid.cell];
}

// Exact distance from a grid centre (or a route segment midpoint) to
// the closed rectangles of occupied/unknown cells and the map boundary.
export function clearanceAt(grid: RoomGrid, point: Point) {
  const x = point.x + .5, y = point.y + .5;
  let clearance = Math.min(x, y, grid.width - x, grid.height - y);
  const x0 = Math.max(0, Math.floor(x - clearance));
  const x1 = Math.min(grid.width - 1, Math.floor(x + clearance));
  const y0 = Math.max(0, Math.floor(y - clearance));
  const y1 = Math.min(grid.height - 1, Math.floor(y + clearance));
  for (let j = y0; j <= y1; j++) {
    for (let i = x0; i <= x1; i++) {
      if (grid.planner[j][i] === ".") continue;
      const dx = Math.max(i - x, x - i - 1, 0);
      const dy = Math.max(j - y, y - j - 1, 0);
      clearance = Math.min(clearance, Math.hypot(dx, dy));
    }
  }
  return Math.max(0, clearance * grid.cell);
}

export function centreMask(grid: RoomGrid, radius: number) {
  return grid.planner.map((row, y) => Array.from(row, (char, x) =>
    char === "." && clearanceAt(grid, { x, y }) > radius + 1e-12 ? "o" : " ").join(""));
}
