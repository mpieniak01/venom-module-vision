"""Non-actuating centreline hypotheses in one native frame at a time.

H40 room labels may have entirely unknown occupancy. Quest outlines can omit
obstacles. Even a route with sufficient clearance here needs independent checks.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, dist, sqrt

import numpy as np

from .mission_quest_obstacles import quest_obstacles
from .mission_room_evidence import _MAX_GRID_CELLS, _MAX_VERTICES, _intersect
from .mission_route import MotionProfile, _clearance

_STEP = 0.05
_PROFILES = (("rider-pi", 0.14), ("loona", 0.11))
_MARGIN = 0.03
_EPS = 1e-8
_MOVES = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
type Point = tuple[float, float]
type Cell = tuple[int, int]


def _point(value, integer=False) -> Point:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(
            type(a) not in (int, float)
            or (integer and type(a) is not int)
            or not -1e9 <= a <= 1e9
            for a in value
        )
    ):
        raise ValueError("invalid_point")
    return value[0], value[1]


def _rows(pixels: np.ndarray, token: bytes):
    return [row.tobytes().decode("ascii") for row in np.where(pixels, token, b"?")]


def _read_grid(rows, alphabet):
    if (
        not isinstance(rows, list)
        or not 1 <= len(rows) <= 2048
        or not isinstance(rows[0], str)
        or not 1 <= len(rows[0]) <= 2048
        or len(rows) * len(rows[0]) > _MAX_GRID_CELLS
        or any(
            not isinstance(row, str) or len(row) != len(rows[0]) or set(row) - alphabet
            for row in rows
        )
    ):
        raise ValueError("invalid_grid")
    return np.frombuffer("".join(rows).encode("ascii"), dtype="S1").reshape(
        len(rows), -1
    )


def _polygon_gap(edges, x, y):
    """Signed membership by ray crossing, Euclidean clearance to finite sides."""
    inside = np.zeros_like(x, dtype=bool)
    gap2 = np.full_like(x, np.inf, dtype=float)
    for (a, b), (c, d) in edges:
        dx, dy = c - a, d - b
        norm = dx * dx + dy * dy
        if not norm:
            raise ValueError("invalid_outline")
        if dy:
            left = (x - a) * dy
            right = (y - b) * dx
            inside ^= ((b > y) != (d > y)) & (
                (left < right) if dy > 0 else (left > right)
            )
        u, v = x - a, y - b
        t = np.clip((u * dx + v * dy) / norm, 0, 1)
        gap2 = np.minimum(gap2, (u - t * dx) ** 2 + (v - t * dy) ** 2)
    return np.where(inside, np.sqrt(gap2), 0)


def _clear_vertices(a, b, vertices, r):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    for px, py in vertices:
        u, v = px - a[0], py - a[1]
        t = max(0, min(1, (u * dx + v * dy) / length2))
        if (u - dx * t) ** 2 + (v - dy * t) ** 2 <= r * r:
            return False
    return True


def _clear_boxes(a, b, boxes, r):
    """Check arbitrary Quest connectors against closed, occupied squares."""
    if not boxes.size:
        return True
    half = _STEP / 2
    for point in (a, b):
        offsets = np.maximum(0, np.abs(boxes - point) - half)
        if np.any(np.sum(offsets**2, axis=1) <= r * r):
            return False
    if a == b:
        return True
    dx, dy = b[0] - a[0], b[1] - a[1]
    x, y = (boxes - a).T
    # Separating axes for an intersection: square axes and segment normal.
    cross = np.abs(dx * y - dy * x)
    if np.any(
        (np.abs(x - dx / 2) <= half + abs(dx) / 2)
        & (np.abs(y - dy / 2) <= half + abs(dy) / 2)
        & (cross <= half * (abs(dx) + abs(dy)))
    ):
        return False
    # For disjoint segments, minimum distance is attained by an endpoint
    # of one or the other. Endpoints of the robot segment were checked above.
    for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        u, v = x + i * half, y + j * half
        t = np.clip((u * dx + v * dy) / (dx * dx + dy * dy), 0, 1)
        if np.any((u - dx * t) ** 2 + (v - dy * t) ** 2 <= r * r):
            return False
    return True


@dataclass
class _Patch:
    origin: Point
    step: float
    cell_m: float
    occupied: np.ndarray | None
    gap: np.ndarray
    lattice: np.ndarray | None
    edges: list
    boxes: np.ndarray

    def native(self, cell: Cell) -> Point:
        return (
            self.origin[0] + self.step * cell[0],
            self.origin[1] + self.step * cell[1],
        )

    def nearest(self, p: Point) -> Cell:
        return (
            round((p[0] - self.origin[0]) / self.step),
            round((p[1] - self.origin[1]) / self.step),
        )

    def fits(self, p, r):
        if self.edges:
            return bool(
                _polygon_gap(self.edges, *p) > r and _clear_boxes(p, p, self.boxes, r)
            )
        x, y = self.nearest(p)
        return (
            0 <= y < self.gap.shape[0]
            and 0 <= x < self.gap.shape[1]
            and self.gap[y, x] > r
        )

    def connector(self, a, b, r):
        # Both endpoints have already passed the footprint check.
        # Sub-picometre displacements are covered by the numerical margin.
        return dist(a, b) < 1e-12 or (
            not any(_intersect(a, b, c, d) for c, d in self.edges)
            and _clear_vertices(a, b, (c for c, _ in self.edges), r)
            and _clear_boxes(a, b, self.boxes, r)
        )

    def links(self, p, r):
        x, y = self.nearest(p)
        offsets = ((0, 0), *_MOVES) if self.edges else ((0, 0),)
        for dx, dy in offsets:
            i, j = x + dx, y + dy
            if (
                0 <= j < self.gap.shape[0]
                and 0 <= i < self.gap.shape[1]
                and self.gap[j, i] > r
                and self.connector(p, self.native((i, j)), r)
            ):
                yield i, j

    def edge(self, cell, nxt, r):
        x, y = cell
        i, j = nxt
        if self.lattice is not None and self.lattice[y + j + 1, x + i + 1] <= r:
            return False
        if not self.edges:
            return True
        # A Quest step is shorter than either radius, ruling out crossing
        # after endpoint checks. For any boundary point, squared distance
        # can dip at most length^2 / 4 below the smaller endpoint value.
        length2 = ((x - i) ** 2 + (y - j) ** 2) * self.step**2
        if min(self.gap[y, x], self.gap[j, i]) ** 2 > r * r + length2 / 4:
            return True
        return _clear_vertices(
            self.native(cell), self.native(nxt), (c for c, _ in self.edges), r
        )


def _patch(source, scale):
    edges = []
    boxes = np.empty((0, 2))
    if source["kind"] == "h40":
        if type(scale) not in (int, float) or not 0.01 <= scale <= 1:
            raise ValueError("invalid_h40_scale")
        origin = _point(source.get("origin"), True)
        step = 1
        zone = _read_grid(source.get("grid"), set("o+?"))
        occupied = _read_grid(source.get("occupied"), set("#?")) == b"#"
        if zone.shape != occupied.shape:
            raise ValueError("invalid_grid")
        free = (zone != b"?") & ~occupied
        gap = None
    else:
        if scale is not None:
            raise ValueError("unexpected_h40_scale")
        raw = source.get("outline")
        if not isinstance(raw, list) or not 3 <= len(raw) <= _MAX_VERTICES:
            raise ValueError("invalid_outline")
        points = [_point(p) for p in raw]
        edges = list(zip(points, points[1:] + points[:1]))
        step = scale = _STEP
        xs, ys = zip(*points)
        origin = (min(xs) + step / 2, min(ys) + step / 2)
        w, h = ceil((max(xs) - min(xs)) / step), ceil((max(ys) - min(ys)) / step)
        if not w or not h or max(w, h) > 2048 or w * h > _MAX_GRID_CELLS:
            raise ValueError("invalid_quest_extent")
        occupied = quest_obstacles(source, origin, step, w, h)
        if occupied is None and "mesh_band_m" in source:
            raise ValueError("missing_mesh")
        if occupied is not None and (
            occupied.shape != (h, w) or occupied.dtype != bool
        ):
            raise ValueError("invalid_grid")
        y, x = np.indices((h, w))
        gap = _polygon_gap(edges, origin[0] + step * x, origin[1] + step * y)
        if occupied is None or not occupied.any():
            return _Patch(origin, step, scale, occupied, gap, None, edges, boxes)
        boxes = np.argwhere(occupied)[:, ::-1] * step + origin
        free = ~occupied
    # Reuse the planner's exact squared-distance transform on half cells.
    # A half-step midpoint and the two ends certify each axial/diagonal step.
    # Values already excluded for the smallest robot cannot serve either.
    profile = MotionProfile(
        scale, min(radius for _, radius in _PROFILES), _MARGIN, 0.2, 0.35
    )
    lattice = np.asarray(_clearance(_rows(free, b"."), profile)) * (scale / 2)
    centres = lattice[1::2, 1::2]
    gap = centres if gap is None else np.minimum(gap, centres)
    return _Patch(origin, step, scale, occupied, gap, lattice, edges, boxes)


def _path(patch, start, goal, r):
    if start == goal:
        return [start]
    if patch.edges and patch.connector(start, goal, r):
        return [start, goal]
    targets = set(patch.links(goal, r))
    if not targets:
        return []
    previous = {}
    costs = {}
    queue = []
    for cell in patch.links(start, r):
        p = patch.native(cell)
        cost = dist(start, p)
        costs[cell] = cost
        heappush(queue, (cost + dist(p, goal), cost, cell))
    h, w = patch.gap.shape
    while queue:
        _, cost, cell = heappop(queue)
        if cost != costs[cell]:
            continue
        if cell in targets:
            path = [cell]
            while cell in previous:
                cell = previous[cell]
                path.append(cell)
            path.reverse()
            # Remove only collinear intermediate lattice centres.
            corners = [
                a
                for prev, a, nxt in zip(path, path[1:], path[2:])
                if prev[0] + nxt[0] != 2 * a[0] or prev[1] + nxt[1] != 2 * a[1]
            ]
            result = [start]
            for p in [patch.native(c) for c in (path[0], *corners, path[-1])] + [goal]:
                if p != result[-1]:
                    result.append(p)
            return result
        for dx, dy in _MOVES:
            x, y = nxt = cell[0] + dx, cell[1] + dy
            if not (0 <= x < w and 0 <= y < h and patch.gap[y, x] > r):
                continue
            total = cost + patch.step * (sqrt(2) if dx and dy else 1)
            if total >= costs.get(nxt, float("inf")) or not patch.edge(cell, nxt, r):
                continue
            previous[nxt] = cell
            costs[nxt] = total
            heappush(queue, (total + dist(patch.native(nxt), goal), total, nxt))
    return []


def _profile(patch, robot, radius, start, goal):
    r = radius + _MARGIN + _EPS
    mask = patch.gap > r
    path = []
    status, reason = "mask", "hypothesis"
    if start is not None:
        if not patch.fits(start, r):
            reason = "start_clearance"
        elif not patch.fits(goal, r):
            reason = "goal_clearance"
        else:
            path = _path(patch, start, goal, r)
            if not path:
                reason = "no_corridor"
        status = "route" if path else "blocked"
    elif not mask.any():
        status, reason = "blocked", "no_corridor"
    return {
        "robot": robot,
        "radius_m": radius,
        "margin_m": _MARGIN,
        "mask": _rows(mask, b"o"),
        "cells": int(mask.sum()),
        "status": status,
        "reason": reason,
        "path": [list(p) for p in path],
        "distance_m": sum(dist(a, b) for a, b in zip(path, path[1:]))
        * patch.cell_m
        / patch.step
        if path
        else None,
    }


def room_corridors(
    source: dict, start=None, goal=None, *, h40_cell_m: float | None = None
) -> dict:
    """Preview a server-resolved source. Origin denotes the first cell centre."""
    if (
        not isinstance(source, dict)
        or source.get("status") != "preview"
        or source.get("kind") not in ("h40", "quest")
        or source.get("map_status") not in ("pending", "validated")
        or source.get("layer_status") not in ("pending", "validated")
    ):
        raise ValueError("invalid_source")
    if (start is None) != (goal is None):
        raise ValueError("point_pair_required")
    if start is not None:
        integer = source["kind"] == "h40"
        start, goal = _point(start, integer), _point(goal, integer)
    patch = _patch(source, h40_cell_m)
    return {
        "kind": source["kind"],
        "origin": list(patch.origin),
        "step": patch.step,
        "cell_m": patch.cell_m,
        "fusion_allowed": False,
        "traversability_confirmed": False,
        "occupied": None if patch.occupied is None else _rows(patch.occupied, b"#"),
        "profiles": [
            _profile(patch, robot, radius, start, goal) for robot, radius in _PROFILES
        ],
    }
