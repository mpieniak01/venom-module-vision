import type { Reference } from "./mission-tracking";
export type Robot = "rider-pi" | "loona";
export type Point = { x: number; y: number };
export type Start = Point & { heading: number };
export type View = Start & { id: string };
export type Visit = { view_id: string; checked_ms: number; checked_regions: string[] };
export type Obstacle = Point & { clear_s: number };
export type Patch = {
  start?: Start;
  profile?: { radius_m: number; margin_m: number };
  robot: Robot; cell_m: number; grid: string[]; goal?: (Point & { heading?: number }) | null;
};
export type Example = Patch & { start: Start; goal: NonNullable<Patch["goal"]> };
export type Hunt = {
  reference?: Reference;
  selection?: string; description: string; objectId: string; views: View[]; history: Visit[] };
export const emptyHunt: Hunt = { description: "", objectId: "", views: [], history: [] };
export const profiles = {
  "rider-pi": { radius_m: 0.14, margin_m: 0.03, speed_m_s: 0.25, turn_s_45: 0.25 },
  loona: { radius_m: 0.11, margin_m: 0.03, speed_m_s: 0.2, turn_s_45: 0.35 },
};
const limits = {
  accel_m_s2: 0.5, brake_m_s2: 0.7, lateral_m_s2: 0.35, latency_s: 0.15,
  min_turn_radius_m: 0.08, allow_arcs: true, allow_pivot: true,
};

export function draftMission(example: Example, hunt?: Hunt, simulate = false, obstacle?: Obstacle) {
  const { goal, ...scene } = example;
  const task = hunt ? { search: {
    target: hunt.selection ? { selection_id: hunt.selection } : hunt.objectId ? { object_id: hunt.objectId } : { description: hunt.description.trim() },
    regions: hunt.views.map(v => v.id),
    views: hunt.views.map(v => ({ ...v, regions: [v.id] })),
    started_ms: 0, now_ms: hunt.history.at(-1)?.checked_ms ?? 0, history: hunt.history,
  } } : { goal };
  const mission = { ...scene, profile: profiles[example.robot], ...task };
  return simulate ? { mission, limits, obstacle } : mission;
}

export function toggleView(views: View[], pose: Start) {
  const rest = views.filter(v => v.x !== pose.x || v.y !== pose.y);
  if (rest.length < views.length || views.length >= 12) return rest;
  let index = 1;
  while (views.some(v => v.id === "v" + index)) index++;
  return [...views, { ...pose, id: "v" + index }];
}

export function visit(hunt: Hunt, view: View, costSeconds: number, clear: boolean) {
  const { id, ...start } = view;
  // Simulated clock includes travel and one second of inspection. No synthetic detections.
  const checked_ms = (hunt.history.at(-1)?.checked_ms ?? 0) + Math.ceil(costSeconds * 1000) + 1000;
  const record = { view_id: id, checked_ms, checked_regions: clear ? [id] : [] };
  return { start, hunt: { ...hunt, history: [...hunt.history, record] } };
}
