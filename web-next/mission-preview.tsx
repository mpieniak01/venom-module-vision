import { useState } from "react";
import { Route } from "lucide-react";
import { type Language, type Translate } from "./messages";
import { api, type Frame, type Transport } from "./stream";
import { MissionRoom } from "./mission-room";
import { MissionReference } from "./mission-reference";
import styles from "./mission-preview.module.css";
import panel from "./vision.module.css";

import { endpoint, readOptions, type ObjectRecord } from "./spatial-objects-contract";
import {
  draftMission, emptyHunt, profiles, toggleView, visit,
  type Example, type Hunt, type Obstacle, type Patch, type Robot, type Start, type View,
} from "./mission-draft";

type Preview = {
  mode: "offline";
  robot: Robot;
  start: Start;
  status: "route" | "blocked" | "search" | "observe_here";
  reason?: "goal_occupied" | "no_corridor" | null;
  route?: { cells: [number, number][]; cost_s: number; distance_m: number; final_heading: number } | null;
  effective_radius_m?: number;
  search?: {
    status: keyof typeof searchLabels;
    view_id?: string | null;
    match?: {
      candidate: { place?: string | null; region: string; bbox?: [number, number, number, number] };
      frame_ref: { source_id: string; captured_ms: number; width: number; height: number };
    } | null;
    checked_regions: string[];
    unseen_regions: string[];
  } | null;
};
type Segment = {
  kind: "line" | "arc" | "pivot";
  start_m: [number, number]; end_m: [number, number]; turn_deg: number; radius_m: number;
};
type Motion = Pick<Preview, "robot" | "mode" | "start" | "effective_radius_m"> & {
  status: "route" | "blocked" | "no_route";
  reason?: "travel_time_exceeds_budget" | "no_motion_candidate" | null;
  strategy: "direct" | "wait" | "detour" | null;
  segments: Segment[];
  view_id?: string | null;
  wait_total_s: number | null;
  detour_total_s: number | null;
  metrics: {
    distance_m: number; total_s: number; wait_s: number; arcs: number; intermediate_stops: number;
    max_stop_distance_m: number; moving_fraction: number;
  } | null;
};
type Replay = {
  start: Start; effective_radius_m: number;
  mode: "offline"; robot: Robot; status: "arrived" | "incomplete" | "halted";
  reason: string; last_index: number;
  plans: { index: number; route: NonNullable<Preview["route"]> }[];
};
type RecordLog = {
  summary: Replay;
  observations: { observed?: Start | null; grid?: string[] | null; captured_ms: number }[];
};
const outcomes = { arrived: "missionArrived", incomplete: "missionWaiting", halted: "missionHalted" } as const;
type Result = { log?: RecordLog; preview?: Preview; motion?: Motion; obstacle?: Obstacle; imported?: Patch };
type Props = { frames?: () => Frame[]; t: Translate; lang: Language; request: Transport["request"]; includeRoom?: boolean; expanded?: boolean };

const searchLabels = {
  observe: "missionObserve",
  found: "missionFound",
  ambiguous: "missionAmbiguous",
  unconfirmed: "missionUnconfirmed",
  incomplete: "missionIncomplete",
  not_found: "missionNotFound",
  limit: "missionLimit",
} as const;
const tools = { A: "missionStart", B: "missionGoal", V: "missionView", T: "missionTemporary", "#": "missionWall", "?": "missionUnknown", ".": "missionFree" } as const;
type Tool = keyof typeof tools;
const arrows = ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"];
const names = { "rider-pi": "Rider-Pi", loona: "Loona" };
const initial: Example = {
  robot: "rider-pi", cell_m: 0.25, start: { x: 1, y: 3, heading: 0 }, goal: { x: 9, y: 3 },
  grid: ["...........", "...........", "...........", ".....#.....", ".....#.....", ".......??..", "..........."],
};

function Trajectory({ segments, cell }: Readonly<{ segments: Segment[]; cell: number }>) {
  const commands = segments.map(segment => {
    const [x, y] = segment.start_m;
    const [u, v] = segment.end_m;
    const move = `M ${x / cell} ${y / cell}`;
    const end = `${u / cell} ${v / cell}`;
    if (segment.kind === "pivot") return "";
    if (segment.kind === "line") return `${move} L ${end}`;
    // Both coordinate systems have positive y down. Turns cover less than 180°.
    const r = segment.radius_m / cell;
    return `${move} A ${r} ${r} 0 0 ${segment.turn_deg > 0 ? 1 : 0} ${end}`;
  });
  return <>
    <path className={styles.trajectory} data-motion-path="" d={commands.join(" ")} />
    {segments.filter(segment => segment.kind === "pivot").map(({ start_m: [x, y] }) =>
      <circle className={styles.pivot} key={x + "," + y} cx={x / cell} cy={y / cell} r={0.19} />)}
  </>;
}

function MotionSummary({ motion, obstacle, t, number }: Readonly<{
  motion: Motion; obstacle?: Obstacle; t: Translate; number: Intl.NumberFormat;
}>) {
  const { strategy, metrics, wait_total_s: waiting, detour_total_s: detour } = motion;
  const labels = { direct: "missionDirect", wait: "missionWait", detour: "missionDetour" } as const;
  const reasons = { travel_time_exceeds_budget: "missionTravelLimit", no_motion_candidate: "missionNoCandidate" } as const;
  const seconds = (value: number) => number.format(value) + " s";
  return <div className={styles.simulation}>
    {strategy && metrics ? <>
      <strong>{t(labels[strategy])} · {seconds(metrics.total_s)} · {number.format(metrics.distance_m)} m</strong>
      <span>{t("missionMoving")} {number.format(metrics.moving_fraction * 100)}% · {t("missionArcs")} {metrics.arcs} · {t("missionStops")} {metrics.intermediate_stops}</span>
      <span>{t("missionBrake")} {number.format(metrics.max_stop_distance_m)} m · {t("missionDelay")} {seconds(metrics.wait_s)}</span>
      {waiting != null && detour != null && <span>{t("missionWait")} {seconds(waiting)} · {t("missionDetour")} {seconds(detour)}</span>}
    </> : t(motion.reason ? reasons[motion.reason] : motion.status === "no_route" ? "missionNoRoute" : "missionBlocked")}
    {motion.view_id && <span>{t("missionView")} {motion.view_id}</span>}
    {obstacle && <span className={styles.temporary}>{t("missionTemporary")} ({obstacle.x}, {obstacle.y}) · {seconds(obstacle.clear_s)}</span>}
  </div>;
}

function Grid({ views, selected, patch, start, route, radius, motion, obstacle, edit, t }: Readonly<{
  views?: View[]; selected?: string | null; motion?: Motion; obstacle?: Obstacle;
  patch: Patch; start: Start; radius?: number; route: Preview["route"]; edit?: (x: number, y: number) => void; t: Translate;
}>) {
  const width = patch.grid[0].length;
  const profile = patch.profile ?? profiles[patch.robot];
  const viewBox = `0 0 ${width} ${patch.grid.length}`;
  const end = route?.cells.at(-1);
  const finish = motion?.segments.at(-1)?.end_m;
  const target = finish ? { x: Math.floor(finish[0] / patch.cell_m), y: Math.floor(finish[1] / patch.cell_m) } : start;
  const goal = patch.goal ?? (end && { x: end[0], y: end[1] }) ?? (motion?.status === "route" ? target : undefined);
  return <div className={styles.viewport}>
    <div className={styles.grid} style={{ gridTemplateColumns: `repeat(${width}, 1fr)`, minWidth: width * (edit ? 24 : 18), maxWidth: width * 38 }}>
      {patch.grid.map((row, y) => [...row].map((cell, x) => {
        const a = start.x === x && start.y === y;
        const b = !views && goal?.x === x && goal.y === y;
        const view = views?.find(v => v.x === x && v.y === y);
        const temporary = obstacle?.x === x && obstacle.y === y;
        const tile = a ? "A" : b ? "B" : view ? "V" : cell as Tool;
        const label = `${x},${y} · ${t(tools[tile])}${a && b ? " / " + t("missionGoal") : ""}`;
        const mark = a && b ? "AB" : b && cell !== "." ? "B" + cell : tile === "." ? "" : tile;
        const key = `${x},${y}`;
        const extra = view ? " " + view.id + arrows[view.heading] : temporary ? " " + t("missionTemporary") : "";
        return edit
          ? <button type="button" className={styles.cell} key={key} data-tile={tile} aria-label={label + extra}
            data-next={view && view.id === selected || undefined} data-temporary={temporary || undefined}
            onClick={() => edit(x, y)}>{view ? (a ? "A·" : "") + view.id : temporary ? mark + "×" : mark}</button>
          : <span className={styles.cell} key={key} data-tile={tile} data-temporary={temporary || undefined}
            title={temporary ? t("missionTemporary") : label}>{mark || (temporary && "×")}</span>;
      }))}
      {route && <svg aria-hidden="true" viewBox={viewBox}>
        <polyline points={route.cells.map(([x, y]) => `${x + 0.5},${y + 0.5}`).join(" ")} />
      </svg>}
      {motion && motion.segments.length > 0 && <svg aria-hidden="true" viewBox={viewBox}>
        <Trajectory segments={motion.segments} cell={patch.cell_m}/>
      </svg>}
      <svg className={styles.footprint} aria-hidden="true" viewBox={viewBox}>
        <g transform={`translate(${start.x + 0.5} ${start.y + 0.5}) rotate(${start.heading * 45})`}>
          <circle r={(radius ?? (profile.radius_m + profile.margin_m)) / patch.cell_m}/>
          <path d="M .27 -.18 L .55 0 L .27 .18 Z" />
        </g>
      </svg>
    </div>
  </div>;
}

export function MissionPreview({ t, lang, request, frames, includeRoom = true, expanded }: Readonly<Props>) {
  const [example, setExample] = useState(initial);
  const [drive, setDrive] = useState<Hunt["reference"]>();
  const [hunt, setHunt] = useState<Hunt>();
  const [angle, setAngle] = useState(0);
  const [block, setBlock] = useState<Obstacle>();
  const [catalog, setCatalog] = useState<ObjectRecord[]>();
  const [cursor, setCursor] = useState<string | null>(null);
  const [tool, setTool] = useState<Tool>("#");
  const [result, setResult] = useState<Result>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<"missionInvalid" | "missionError">();
  const [revision, setRevision] = useState(0);
  const log = result?.log;
  const replay = log?.summary;
  const plan = replay?.plans[revision];
  // A plan at index -1 precedes any observation. Never paint a later grid over that route.
  const sample = plan && log?.observations[plan.index];
  const base = result?.imported ?? example;
  const patch = sample?.grid ? { ...base, grid: sample.grid } : base;
  const preview = result?.preview;
  const motion = result?.motion;
  const pose = sample?.observed ?? replay?.start ?? base.start;
  const start = preview?.start ?? motion?.start ?? pose ?? example.start;
  const route = preview?.route ?? plan?.route;
  const search = preview?.search;
  const match = search?.match;
  const number = new Intl.NumberFormat(lang, { maximumFractionDigits: 2 });

  const selected = hunt?.views.find(v => v.id === search?.view_id);
  const box = match?.candidate.bbox;
  const ready = !hunt || Boolean((hunt.reference ? hunt.selection : hunt.description.trim() || hunt.objectId) && hunt.views.length);

  async function loadCatalog() {
    setPending(true);
    setError(undefined);
    try {
      const url = endpoint + (cursor ? "?cursor=" + encodeURIComponent(cursor) : "");
      const page = await request<{ objects: ObjectRecord[]; next_cursor: string | null }>(url, readOptions());
      setCatalog([...(catalog ?? []), ...page.objects.filter(o => o.state === "active")]);
      setCursor(page.next_cursor);
    } catch {
      setError("missionError");
    } finally {
      setPending(false);
    }
  }

  function change(next: Example, draft = hunt) {
    setHunt(draft && { ...draft, history: [] });
    setExample(next);
    setResult(undefined);
    setError(undefined);
  }

  function edit(x: number, y: number) {
    const free = example.grid[y][x] === ".";
    const blocked = block?.x === x && block.y === y;
    if (tool === "V") {
      if (hunt && free) change(example, { ...hunt, views: toggleView(hunt.views, { x, y, heading: angle }) });
      return;
    }
    if (tool === "T") {
      if (!free || (start.x === x && start.y === y)) return;
      setBlock(blocked ? undefined : { x, y, clear_s: block?.clear_s || 12 });
      change(example);
      return;
    }
    if (blocked && tool !== "B") setBlock(undefined);
    if (tool === "A" || tool === "B") {
      if (tool === "A" && example.grid[y][x] !== ".") return;
      change(tool === "A" ? { ...example, start: { ...start, x, y } } : { ...example, goal: { ...example.goal, x, y } });
    } else {
      if (example.start.x === x && example.start.y === y) return;
      const grid = [...example.grid];
      grid[y] = grid[y].slice(0, x) + tool + grid[y].slice(x + 1);
      change({ ...example, grid }, hunt && {
        ...hunt, views: hunt.views.filter(v => v.x !== x || v.y !== y),
      });
    }
  }

  function advance(view: View, seconds: number, clear: boolean) {
    if (!hunt) return;
    const next = visit(hunt, view, seconds, clear);
    const scene = { ...example, start: next.start };
    setExample(scene);
    setHunt(next.hunt);
    void submit(undefined, draftMission(scene, next.hunt));
  }

  // The disabled fieldset locks the draft and file input until this request settles.
  async function submit(file?: File, draft = draftMission(example, hunt, Boolean(block), block)) {
    setPending(true);
    setError(undefined);
    setResult(undefined);
    try {
      if (file && (!file.size || file.size > 12 * 1024 * 1024)) {
        setError("missionInvalid");
        return;
      }
      const body = file ? JSON.parse(await file.text()) : draft;
      const endpoint = body?.limits ? "motion" : body?.observations
        ? (body.mission?.goal ? "replay" : "explore") : "preview";
      const mission = endpoint === "preview" ? body : body.mission;
      const response = await request<Preview | Motion | Replay | { mode: "offline"; preview: Preview }>(api + "/missions/" + endpoint, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      // Display only files validated by the respective offline contract.
      const data = "preview" in response ? response.preview : response;
      if (response.mode !== "offline" || data.mode !== "offline" || data.robot !== mission.robot) throw new Error("invalid_preview");
      if ("plans" in data) {
        setRevision(Math.max(0, data.plans.length - 1));
        setResult({ log: { summary: data, observations: body.observations }, imported: mission });
        return;
      }
      setResult("segments" in data
        ? { motion: data, imported: file ? mission : undefined, obstacle: body.obstacle }
        : { preview: data, imported: file ? mission : undefined });
    } catch (reason) {
      const invalid = reason instanceof SyntaxError
        || (reason instanceof Error && "status" in reason && reason.status === 422);
      setError(invalid ? "missionInvalid" : "missionError");
    } finally {
      setPending(false);
    }
  }

  return <details className={panel.sources} open={expanded}>
    <summary><span className={panel.mapTitle}><Route size={18}/>{t("missionTitle")}</span></summary>
    {includeRoom && <MissionRoom request={request} t={t}/>}
    <fieldset className={styles.editor} disabled={pending}>
      {replay && (!plan || !pose) ? <p>{t("missionPlayback")}</p> : <Grid patch={patch} start={start} route={route} radius={preview?.effective_radius_m ?? motion?.effective_radius_m ?? replay?.effective_radius_m}
        views={result?.imported ? undefined : hunt?.views} selected={search?.view_id}
        motion={motion} obstacle={result?.imported ? result.obstacle : block} edit={result?.imported ? undefined : edit} t={t}/>}
      <div className={styles.controls}>
        <p>{t("missionOffline")} · {number.format(patch.cell_m)} m / {t("missionCell")}</p>
        {replay && <>
          <strong>{t(outcomes[replay.status])} · {replay.reason}</strong>
          {replay.last_index >= 0 && <p>{t("missionReplayIndex")} · #{replay.last_index + 1}</p>}
          {plan && <label>{t("missionRevision")} <select value={revision}
            onChange={event => setRevision(Number(event.target.value))}>
            {replay.plans.map(({ index }, i) => <option key={index} value={i}>
              {i + 1} / {replay.plans.length} · {index < 0 ? "A" : "#" + (index + 1) + " · " + log?.observations[index].captured_ms + " ms"}
            </option>)}
          </select></label>}
        </>}
        {result?.imported ? <p>{t("missionReadOnly")} · {names[patch.robot]}{(!replay || (pose && plan)) && <> · A {arrows[start.heading]}</>}</p> : <>
          <div className={styles.row}>
            <select aria-label={t("missionTask")} value={hunt ? "find" : "drive"} onChange={event => {
              const find = event.target.value === "find";
              change(example);
              setDrive(undefined);
              setHunt(find ? emptyHunt : undefined);
              setBlock(undefined);
              setTool(find ? "V" : "#");
            }}>
              <option value="drive">A → B</option>
              <option value="find">{t("missionFind")}</option>
            </select>
            <select aria-label={t("missionRobot")} value={example.robot}
              onChange={event => {
                setDrive(undefined);
                change({ ...example, robot: event.target.value as Robot }, hunt && { ...hunt, reference: undefined, selection: undefined });
              }}>
              {Object.entries(names).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
            </select>
            <label>{t("missionHeading")} <select value={example.start.heading}
              onChange={event => change({ ...example, start: { ...example.start, heading: Number(event.target.value) } })}>
              {arrows.map((arrow, i) => <option key={arrow} value={i}>{arrow}</option>)}
            </select></label>
            {!hunt && <label>{t("missionFinal")} <select value={example.goal.heading ?? ""}
              onChange={({ target }) => change({ ...example, goal: {
                ...example.goal, heading: target.value === "" ? undefined : Number(target.value),
              } })}>
              <option value="">{t("missionAny")}</option>
              {arrows.map((arrow, i) => <option key={arrow} value={i}>{arrow}</option>)}
            </select></label>}
            <span>{t("missionExample")}</span>
          </div>
          {frames && <MissionReference key={example.robot + Boolean(hunt)} robot={example.robot} frames={frames}
            t={t} request={request} pending={pending} find={Boolean(hunt)} current={hunt ? hunt.reference : drive}
            change={(reference, selection) => hunt ? change(example, {
                ...hunt, reference, selection, ...(reference ? { description: "", objectId: "" } : {}),
            }) : setDrive(reference)}/>}
          {hunt && <>
            <div className={styles.row}>
              {!hunt.reference && <><input aria-label={t("missionDescription")} placeholder={t("missionDescription")} maxLength={128}
                disabled={Boolean(hunt.objectId)} value={hunt.description}
                onChange={event => change(example, { ...hunt, description: event.target.value })}/>
              {catalog && (catalog.length ? <select aria-label={t("missionCatalog")} value={hunt.objectId}
                onChange={event => change(example, { ...hunt, objectId: event.target.value })}>
                <option value="">{t("missionDescription")}</option>
                {catalog.map(o => <option key={o.object_id} value={o.object_id}>{o.display_name} · {o.display_id}</option>)}
              </select> : <span>{t("missionEmptyCatalog")}</span>)}
              {(!catalog || cursor) && <button type="button" onClick={() => void loadCatalog()}>
                {t(cursor ? "missionMoreObjects" : "missionCatalog")}
              </button>}</>}
              <label>{t("missionAngle")} <select value={angle} onChange={event => setAngle(Number(event.target.value))}>
                {arrows.map((arrow, i) => <option key={arrow} value={i}>{arrow}</option>)}
              </select></label>
            </div>
            <p>{t("missionNoFrames")}</p>
          </>}
          <p>{t(hunt ? "missionViewsHint" : "missionHint")}</p>
          <div className={styles.row}>
            {(Object.keys(tools) as Tool[]).filter(key => hunt ? key !== "B" && key !== "T" : key !== "V").map(key => <button key={key} type="button" aria-pressed={tool === key}
              onClick={() => setTool(key)}>{key} {t(tools[key])}</button>)}
            {block && <label>{t("missionDuration")} <input type="number" min={0.1} max={3600} step={0.1}
              value={block.clear_s || ""} onChange={event => {
                setBlock({ ...block, clear_s: Number(event.target.value) });
                change(example);
              }}/></label>}
          </div>
        </>}
        <div className={styles.row}>
          {!result?.imported && <>
            {!block && <button className={styles.plan} type="button" disabled={!ready} onClick={() => void submit()}>
              {t(hunt ? "missionNext" : "missionPlan")}
            </button>}
            {!hunt && <button type="button" disabled={block && (block.clear_s <= 0 || block.clear_s > 3600)}
              onClick={() => void submit(undefined, draftMission(example, undefined, true, block))}>{t("missionSimulate")}</button>}
            {selected && route && <>
              <button type="button" onClick={() => advance(selected, route.cost_s, true)}>{t("missionInspect")}</button>
              <button type="button" onClick={() => advance(selected, route.cost_s, false)}>{t("missionOccluded")}</button>
            </>}
          </>}
          <button type="button" onClick={() => {
            if (result?.imported) { setResult(undefined); return; }
            setDrive(undefined);
            change(initial);
            setHunt(undefined);
            setTool("#");
            setAngle(0);
            setBlock(undefined);
          }}>
            {t(result?.imported ? "missionBack" : "missionReset")}
          </button>
          <label className={styles.file}>{t("missionFile")}
            <input type="file" accept=".json,application/json" onChange={event => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              if (file) void submit(file);
            }}/>
          </label>
        </div>
        {error && <p role="alert">{t(error)}</p>}
        <div className={styles.row} role="status">
          {pending && t("loading")}
          {motion && <MotionSummary motion={motion} obstacle={result?.obstacle} t={t} number={number}/>}
          {preview?.status === "blocked" && t(preview.reason === "goal_occupied" ? "missionOccupied" : "missionBlocked")}
          {preview?.status === "observe_here" && t("missionHere")}
          {route && <strong>{number.format(route.distance_m)} m · {number.format(route.cost_s)} s · {search?.view_id ?? "B"} {arrows[route.final_heading]}</strong>}
          {search && <>
            <strong>{t(searchLabels[search.status])}
              {search.view_id && <> · {t("missionView")} {search.view_id}</>}
            </strong>
            {match && <span>{match.candidate.place ?? match.candidate.region} · {match.frame_ref.source_id} · {match.frame_ref.captured_ms} ms</span>}
            {match && box && <svg className={styles.box} role="img" aria-label={t("missionBox")}
              viewBox={`0 0 ${match.frame_ref.width} ${match.frame_ref.height}`}>
              <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]}/>
            </svg>}
            <span>{t("missionChecked")} · {search.checked_regions.join(", ") || "—"}</span>
            <span>{t("missionUnseen")} · {search.unseen_regions.join(", ") || "—"}</span>
          </>}
        </div>
      </div>
    </fieldset>
  </details>;
}
