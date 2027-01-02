import { useEffect, useMemo, useRef, useState } from "react";
import type { Language, Translate } from "./messages";
import type { LocationValue } from "./spatial-locations";
import type { RoomContext, RoomOccupancy } from "./room-context";
import { api, type Frame, type Transport } from "./stream";
import { draftMission, emptyHunt, profiles, toggleView, type Obstacle, type Point, type Robot, type View } from "./mission-draft";
import { GridPicker, mask } from "./mission-grid-picker";
import { centreMask, clearanceAt, gridPoint, metricPoint, roomGrid, type RoomGrid } from "./mission-room-grid";
import { MissionRoom } from "./mission-room";
import { MissionPreview } from "./mission-preview";
import { MissionTimeline } from "./mission-timeline";
import { ActiveReplayPreview } from "./active-replay-preview";
import { MissionEvidenceReview } from "./mission-evidence-review";
import { endpoint, readOptions, type ObjectRecord } from "./spatial-objects-contract";
import { spatialReason, spatialText } from "./spatial-workspace-messages";
import styles from "./mission-workspace.module.css";

const words = {
  navigation: ["Plan przejazdu A → B", "Plan a route A → B", "Route A → B planen"],
  noRoom: ["Wybierz pomieszczenie.", "Select a room.", "Raum auswählen."],
  waiting: ["Oczekiwanie na dane wspólnego modelu pokoju.", "Waiting for the shared room model.", "Warten auf das gemeinsame Raummodell."],
  unavailable: ["Brak wspólnej siatki ze skalą i zajętością. Zweryfikuj źródła i rejestrację w modelu pokoju.", "No shared metric occupancy grid. Verify sources and registration in the room model.", "Kein gemeinsames metrisches Belegungsraster. Quellen und Registrierung im Raummodell prüfen."],
  unsupported: ["Siatka przekracza obsługiwane parametry planera offline.", "The grid exceeds the offline planner limits.", "Das Raster überschreitet die Grenzen des Offline-Planers."],
  pose: ["A oznacza hipotetyczny start. Bieżące położenie robotów i ruch pozostają niepotwierdzone.", "A is a hypothetical start. Current robot poses and motion remain unverified.", "A ist ein hypothetischer Start. Roboterpositionen und Fahrt sind unbestätigt."],
  fixedPose: ["Domyślny start G · Rider-Pi i Loona · wybierz start A i cel B.", "Default start G · Rider-Pi and Loona · select start A and goal B.", "Standardstart G · Rider-Pi und Loona · Start A und Ziel B wählen."],
  estimatedFree: ["Przejezdne wg modelu", "Traversable according to model", "Laut Modell befahrbar"],
  restoreStart: ["Przywróć start G", "Restore start G", "Start G wiederherstellen"],
  profile: ["Profil przykładowy · promień z marginesem", "Example profile · radius with margin", "Beispielprofil · Radius mit Sicherheitsabstand"],
  choose: ["Wskaż A oraz B na wspólnej mapie", "Choose A and B on the shared map", "A und B im gemeinsamen Modell wählen"],
  unsafe: ["Nieznane, sprzeczne oraz zajęte pola blokują trasę.", "Unknown, conflicting and occupied cells block the route.", "Unbekannte, widersprüchliche und belegte Felder blockieren die Route."],
  conflict: ["Sprzeczność źródeł", "Source conflict", "Quellenkonflikt"],
  scale: ["Skala planowania", "Planning resolution", "Planungsauflösung"],
  roomRevision: ["Rewizja wspólnego modelu", "Shared model revision", "Revision des gemeinsamen Modells"],
  compare: ["Porównaj oba roboty", "Compare both robots", "Beide Roboter vergleichen"],
  plan: ["Wyznacz trasę", "Plan route", "Route planen"],
  simulate: ["Symuluj ruch offline", "Simulate motion offline", "Fahrt offline simulieren"],
  obstacleClear: ["Czas usunięcia przeszkody (s)", "Time until obstacle clears (s)", "Zeit bis zum Entfernen des Hindernisses (s)"],
  obstacleInvalid: ["Przeszkodę można wskazać na wolnym polu.", "Select a free cell for the obstacle.", "Hindernis auf einem freien Feld auswählen."],
  clearObstacle: ["Usuń przeszkodę", "Remove obstacle", "Hindernis entfernen"],
  search: ["Poszukiwanie obiektu", "Object search", "Objektsuche"],
  searchInfo: ["Wybierz obiekt lub wpisz opis i wskaż planowane punkty obserwacji. Położenie obiektu pozostaje niepotwierdzone.", "Choose an object or enter a description and pick proposed viewpoints. The object's position remains unverified.", "Objekt wählen oder beschreiben und geplante Beobachtungspunkte auswählen. Die Objektposition bleibt unbestätigt."],
  objects: ["Wczytaj obiekty pokoju", "Load room objects", "Raumobjekte laden"],
  more: ["Więcej obiektów", "More objects", "Weitere Objekte"],
  object: ["Cel z katalogu", "Catalog target", "Katalogziel"],
  views: ["Dodaj punkty obserwacji", "Add viewpoints", "Beobachtungspunkte hinzufügen"],
  evaluate: ["Wyznacz obserwację", "Plan a viewpoint", "Beobachtung planen"],
  sourceEvidence: ["Dowody pochodzenia siatki", "Occupancy source evidence", "Quellnachweise der Belegung"],
  trace: ["Odtwórz trasę", "Replay route", "Route wiedergeben"],
  traceStep: ["Krok odtwarzania", "Replay step", "Wiedergabeschritt"],
  centres: ["Pokaż możliwe położenia środka", "Show candidate centre positions", "Mögliche Mittelpunkte anzeigen"],
  centresHint: ["Podświetlenie uwzględnia promień i margines profilu. Trasę i manewry ocenia osobny planner.", "The overlay includes the profile radius and margin. Routes and maneuvers are evaluated by the planner.", "Die Hervorhebung berücksichtigt Radius und Sicherheitsabstand. Routen und Manöver werden vom Planer bewertet."],
  clearance: ["Odległość od przeszkód", "Obstacle clearance", "Abstand zu Hindernissen"],
  reset: ["Usuń A i B", "Clear A and B", "A und B löschen"],
  ready: ["Trasa offline", "Offline route", "Offline-Route"],
  unplanned: ["Ustaw A i B, następnie porównaj roboty.", "Set A and B, then compare the robots.", "A und B festlegen, dann Roboter vergleichen."],
  download: ["Zapisz plan (.json)", "Save plan (.json)", "Plan speichern (.json)"],
  mismatch: ["Plik nie odpowiada bieżącej rewizji wspólnego modelu lub zawiera nieprawidłowe punkty.", "The file does not match the current shared model revision or contains invalid points.", "Die Datei passt nicht zur aktuellen Modellrevision oder enthält ungültige Punkte."],
  diagnostics: ["Narzędzia diagnostyczne offline", "Offline diagnostic tools", "Offline-Diagnosewerkzeuge"],
  synthetic: ["Laboratorium siatki", "Grid laboratory", "Rasterlabor"],
  syntheticInfo: ["Hipoteza testowa na siatce edytowanej ręcznie. Służy do prób planera, wyszukiwania i symulacji.", "A test scenario in a manually edited grid, for planner trials, search and simulation.", "Ein Testszenario im manuell bearbeiteten Raster für Planungsversuche, Suche und Simulation."],
  corridors: ["Korytarze i hipotezy źródłowe", "Source corridors and hypotheses", "Quellkorridore und Hypothesen"],
  corridorInfo: ["Niezależna geometria źródeł i ich własne układy współrzędnych. A/B dotyczą wybranego źródła.", "Independent source geometry and its own coordinate systems. A/B refer to the selected source.", "Unabhängige Quellgeometrie mit eigenen Koordinatensystemen. A/B beziehen sich auf die gewählte Quelle."],
  timeline: ["Ślad jazdy", "Motion trace", "Fahrtaufzeichnung"],
  replay: ["Rekonstrukcja sesji", "Session reconstruction", "Sitzungsrekonstruktion"],
  maintenance: ["Utrzymanie map", "Map maintenance", "Kartenpflege"],
  mobile: ["Dowody mobilne", "Mobile evidence", "Mobile Nachweise"],
} as const;
type W = ReturnType<typeof local>;
function local(lang: Language) {
  const index = { pl: 0, en: 1, de: 2 }[lang];
  return (key: keyof typeof words) => words[key][index];
}

const robots: Robot[] = ["rider-pi", "loona"];
const robotNames = { "rider-pi": "Rider-Pi", loona: "Loona" };
const routeColors = { "rider-pi": "#55dfc2", loona: "#f8bb79" };
const terrainColors = { ".": "#657c88", "#": "#122d42", "?": "#584d69", "!": "#b65a59" };
const arrows = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"];
type Props = { request: Transport["request"]; t: Translate; lang: Language; room: LocationValue };
type NavigationProps = Props & { context: RoomContext | null; occupancy: RoomOccupancy | null };
type Draft = { a?: Point; b?: Point; heading: number; final?: number; obstacle?: Obstacle; search?: { description: string; objectId: string; views: View[] } };
type Route = { cells: [number, number][]; distance_m: number; cost_s: number; final_heading: number };
type Plan = { mode: "offline"; robot: Robot; status: "route" | "blocked" | "search" | "observe_here"; route?: Route | null; reason?: string | null;
  search?: { status: string; view_id?: string | null } | null };
type Motion = { mode: "offline"; robot: Robot; status: "route" | "blocked" | "no_route"; strategy: "direct" | "wait" | "detour" | null;
  metrics: { distance_m: number; total_s: number; wait_s: number; intermediate_stops: number; max_stop_distance_m: number } | null;
  segments: { kind: "line" | "arc" | "pivot"; start_m: [number, number]; end_m: [number, number]; radius_m: number; turn_deg: number }[] };
type Results = Partial<Record<Robot, Plan | Motion | "error">>;
const initial: Draft = { heading: 0 };

function sameSpace(a: RoomContext["shared_space_ref"], b: RoomOccupancy["shared_space_ref"]) {
  return !!a && !!b && a.space_id === b.space_id && a.revision === b.revision && a.sha256 === b.sha256;
}

export function NavigationWorkspace({ context, occupancy, room, ...props }: Readonly<NavigationProps>) {
  const w = local(props.lang);
  const matchesRoom = context?.room.building_id === room.building &&
    context?.room.level_id === room.level && context?.room.room_id === room.room;
  const estimated = context?.readiness.basis === "room_model_estimate" && occupancy?.status === "estimated";
  const matchingOccupancy = matchesRoom && context && occupancy &&
    context.context_revision === occupancy.context_revision && (estimated || sameSpace(context.shared_space_ref, occupancy.shared_space_ref));
  const usable = context?.shared_space_status !== "pending" && occupancy &&
    (estimated || ["qualified", "partial", "conflict"].includes(occupancy.status));
  const rawGrid = matchingOccupancy && usable ? occupancy.grid : null;
  const grid = useMemo(() => rawGrid ? roomGrid(rawGrid, estimated ? 128 : 64) : null, [rawGrid, estimated]);
  // Hold a draft across a short refresh of an identical context. A different
  // room or revision never displays that draft or its previous trajectory.
  const [cached, setCached] = useState<{ grid: RoomGrid; context: RoomContext; sources: RoomOccupancy["sources"] }>();
  const sources = occupancy?.sources;
  useEffect(() => {
    if (grid && context && sources) setCached({ grid, context, sources });
  }, [grid, context, sources]);
  const current = grid && context ? { grid, context, sources: sources ?? [] } : cached;
  const sameRoom = current?.context.room.building_id === room.building &&
    current?.context.room.level_id === room.level && current?.context.room.room_id === room.room;
  let explanation: keyof typeof words = "unavailable";
  if (!room.room) explanation = "noRoom";
  else if (!matchesRoom || !context || (context.shared_space_ref && !occupancy)) explanation = "waiting";
  else if (matchingOccupancy && usable && occupancy.grid) explanation = "unsupported";
  return <section className={styles.workspace} aria-label={w("navigation")}>
    <div className={styles.notice}>
      <strong>{props.t("missionOffline")}</strong>
      <p>{w(estimated ? "fixedPose" : "pose")}</p>
    </div>
    {current && sameRoom && <div hidden={!grid}>
      <RoomPlanner key={JSON.stringify([current.context.context_revision, current.grid.origin, current.grid.cell, current.grid.display])}
        grid={current.grid} context={current.context} sources={current.sources} valid={!!grid} {...props}/>
    </div>}
    {!grid && <div className={styles.notice} role="status">
      <p>{w(explanation)}</p>{context?.readiness.reasons?.map(reason => <p key={reason}><small title={reason}>{spatialReason(props.lang, reason)}</small></p>)}
    </div>}
  </section>;
}

function initialDraft(grid: RoomGrid, context: RoomContext): Draft {
  const pose = context.robots?.find(robot => robot.pose_status === "fixed_start")?.pose;
  if (!pose) return initial;
  const [x, y] = pose.position_xy_m;
  const [endX, endY] = pose.heading_point_xy_m;
  const a = {x: Math.floor((x - grid.origin[0]) / grid.cell), y: Math.floor((y - grid.origin[1]) / grid.cell)};
  if (!gridPoint(grid, a)) return initial;
  const heading = (Math.round(Math.atan2(endY - y, endX - x) / (Math.PI / 4)) + 8) % 8;
  return {a, heading};
}

function validPlan(plan: Plan, robot: Robot, grid: RoomGrid, draft: Draft) {
  if (plan.mode !== "offline" || plan.robot !== robot) return false;
  if (plan.status === "blocked" || plan.status === "search") return !plan.route;
  if (!["route", "observe_here"].includes(plan.status) || !plan.route || !Array.isArray(plan.route.cells)) return false;
  const { cells, distance_m, cost_s, final_heading } = plan.route;
  const first = cells[0], last = cells.at(-1);
  const goal = draft.search ? draft.search.views.find(view => view.id === plan.search?.view_id) : draft.b;
  return !!first && !!last && first[0] === draft.a?.x && first[1] === draft.a?.y &&
    last[0] === goal?.x && last[1] === goal?.y &&
    Number.isFinite(distance_m) && distance_m >= 0 && Number.isFinite(cost_s) && cost_s >= 0 &&
    Number.isInteger(final_heading) && final_heading >= 0 && final_heading < 8 &&
    cells.every(([x, y]) => gridPoint(grid, { x, y }) && grid.planner[y][x] === ".");
}

function validMotion(motion: Motion, robot: Robot) {
  return motion.mode === "offline" && motion.robot === robot &&
    ["route", "blocked", "no_route"].includes(motion.status) && Array.isArray(motion.segments) &&
    motion.segments.every(segment => [...segment.start_m, ...segment.end_m, segment.radius_m, segment.turn_deg].every(Number.isFinite));
}

function RoomPlanner({ grid, context, sources, valid, request, t, lang }: Readonly<Omit<Props, "room"> & { grid: RoomGrid; context: RoomContext; sources: RoomOccupancy["sources"]; valid: boolean }>) {
  const w = local(lang);
  const number = new Intl.NumberFormat(lang, { maximumFractionDigits: 3 });
  const defaultDraft = initialDraft(grid, context);
  const [draft, setDraft] = useState<Draft>(defaultDraft);
  const [tool, setTool] = useState<"a" | "b" | "obstacle" | "view">(defaultDraft.a ? "b" : "a");
  const [robotChoice, setRobotChoice] = useState<Robot | "both">("both");
  const [catalog, setCatalog] = useState<ObjectRecord[]>([]);
  const [catalogCursor, setCatalogCursor] = useState<string | null>(null);
  const [catalogError, setCatalogError] = useState(false);
  const [catalogPending, setCatalogPending] = useState(false);
  const [results, setResults] = useState<Results>({});
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(false);
  const [trace, setTrace] = useState<Robot | null>(null);
  const [traceStep, setTraceStep] = useState(0);
  const [centreOverlay, setCentreOverlay] = useState<Robot | null>(null);
  const active = useRef<AbortController | null>(null);
  const catalogActive = useRef<AbortController | null>(null);
  const importEpoch = useRef(0);
  useEffect(() => () => { active.current?.abort(); catalogActive.current?.abort(); importEpoch.current++; }, []);
  useEffect(() => {
    if (!valid) {
      active.current?.abort();
      active.current = null;
      catalogActive.current?.abort();
      setPending(false);
      setCatalogPending(false);
      importEpoch.current++;
    }
  }, [valid]);
  const space = context.shared_space_ref;
  const identity = JSON.stringify({ room: context.room, revision: context.context_revision, space });
  const canPlan = !!draft.a && (draft.search ? draft.search.views.length > 0 && !!(draft.search.objectId || draft.search.description.trim()) : !!draft.b);
  const selectedRobots = robotChoice === "both" ? robots : [robotChoice];
  const traced = trace && results[trace];
  const traceLength = traced && traced !== "error" ? ("segments" in traced ? traced.segments.length : traced.route?.cells.length ?? 0) : 0;
  const overlay = useMemo(() => centreOverlay ? centreMask(grid, profiles[centreOverlay].radius_m + profiles[centreOverlay].margin_m).reverse() : null, [grid, centreOverlay]);
  const mapY = (y: number) => grid.height - y;
  const displayRows = [...grid.display].reverse();
  function change(next: Draft) {
    active.current?.abort();
    active.current = null;
    importEpoch.current++;
    setPending(false);
    setResults({});
    setError(false);
    setTrace(null);
    setDraft(next);
  }
  function choose(x: number, y: number) {
    if (!valid) return;
    y = grid.height - y - 1;
    const point = { x, y };
    if (!gridPoint(grid, point)) return;
    if (tool === "view" || tool === "obstacle") {
      if (grid.planner[y][x] !== ".") return;
      if (tool === "view" && draft.search) change({ ...draft, search: { ...draft.search, views: toggleView(draft.search.views, { ...point, heading: draft.final ?? draft.heading }) } });
      if (tool === "obstacle") change({ ...draft, obstacle: draft.obstacle?.x === x && draft.obstacle.y === y ? undefined : { ...point, clear_s: draft.obstacle?.clear_s ?? 12 } });
      return;
    }
    change({ ...draft, [tool]: point });
    if (tool === "a") setTool(draft.search ? "view" : "b");
  }
  async function loadCatalog(append = false) {
    if (catalogPending || !valid) return;
    const controller = new AbortController();
    catalogActive.current = controller;
    setCatalogPending(true);
    setCatalogError(false);
    try {
      const query = new URLSearchParams({ ...context.room, state: "active" });
      if (append && catalogCursor) query.set("cursor", catalogCursor);
      const data = await request<{ objects: ObjectRecord[]; next_cursor: string | null }>(endpoint + "?" + query, readOptions(controller.signal));
      if (!controller.signal.aborted) {
        setCatalog(current => [...(append ? current : []), ...data.objects.filter(item => item.state === "active" &&
          item.building_id === context.room.building_id && item.level_id === context.room.level_id && item.room_id === context.room.room_id)]);
        setCatalogCursor(data.next_cursor);
      }
    } catch {
      if (!controller.signal.aborted) setCatalogError(true);
    } finally {
      if (!controller.signal.aborted) setCatalogPending(false);
    }
  }
  async function compare(simulate = false) {
    if (!draft.a || !canPlan || pending || !valid) return;
    const controller = new AbortController();
    active.current?.abort();
    active.current = controller;
    setResults({});
    setTrace(null);
    setPending(true);
    for (const robot of selectedRobots) {
      if (controller.signal.aborted) return;
      let result: Plan | Motion | "error";
      try {
        const body = draftMission({ robot, grid: grid.planner, cell_m: grid.cell,
          start: { ...draft.a, heading: draft.heading }, goal: { ...(draft.b ?? draft.a), heading: draft.final } },
          draft.search && { ...emptyHunt, ...draft.search }, simulate, draft.obstacle);
        const data = await request<Plan | Motion>(api + "/missions/" + (simulate ? "motion" : "preview"), {
          method: "POST", cache: "no-store", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body), signal: controller.signal,
        });
        result = ("segments" in data ? simulate && validMotion(data, robot) : !simulate && validPlan(data, robot, grid, draft)) ? data : "error";
      } catch {
        result = "error";
      }
      if (controller.signal.aborted) return;
      setResults(previous => ({ ...previous, [robot]: result }));
    }
    active.current = null;
    setPending(false);
  }
  function save() {
    const file = new Blob([JSON.stringify({ version: 1, identity, draft, results }, null, 2)], { type: "application/json" });
    const href = URL.createObjectURL(file);
    const link = document.createElement("a");
    link.href = href;
    link.download = "vision-room-plan.json";
    link.click();
    URL.revokeObjectURL(href);
  }
  async function load(file: File) {
    const epoch = ++importEpoch.current;
    try {
      if (file.size > 1_000_000) throw new Error("size");
      const { version, identity: imported, draft: next } = JSON.parse(await file.text());
      if (epoch !== importEpoch.current) return;
      if (version !== 1 || imported !== identity || !next ||
        !gridPoint(grid, next.a) ||
        ((next.b !== undefined || !next.search) && !gridPoint(grid, next.b)) ||
        !Number.isInteger(next.heading) || next.heading < 0 || next.heading > 7 ||
        (next.final !== undefined && (!Number.isInteger(next.final) || next.final < 0 || next.final > 7))) throw new Error("draft");
      if (next.obstacle && (!gridPoint(grid, next.obstacle) || grid.planner[next.obstacle.y][next.obstacle.x] !== "." ||
        !Number.isFinite(next.obstacle.clear_s) || next.obstacle.clear_s <= 0 || next.obstacle.clear_s > 3600)) throw new Error("obstacle");
      if (next.search && (typeof next.search.description !== "string" || typeof next.search.objectId !== "string" ||
        !(next.search.description.trim() || next.search.objectId) || !Array.isArray(next.search.views) ||
        next.search.views.length < 1 || next.search.views.length > 12 || next.search.views.some((view: View) =>
          !gridPoint(grid, view) || grid.planner[view.y][view.x] !== "." || !/^v\d+$/.test(view.id) ||
          !Number.isInteger(view.heading) || view.heading < 0 || view.heading > 7))) throw new Error("search");
      change({ a: next.a, b: next.b, heading: next.heading, final: next.final, obstacle: next.obstacle, search: next.search });
    } catch {
      if (epoch === importEpoch.current) setError(true);
    }
  }
  const coordinates = (point: Point | undefined) => point ? metricPoint(grid, point).map(value => number.format(value) + " m").join(", ") : "—";
  return <>
    <div className={styles.layout}>
      <div className={styles.surface}>
        {space && <p>{w("roomRevision")} {space.space_id} · {space.revision}</p>}
        <p>{w("scale")} {number.format(grid.cell)} m / {t("missionCell")} · {grid.width} × {grid.height} · X → · Y ↑</p>
        <GridPicker w={grid.width} h={grid.height} choose={choose} label={w("choose")} formatCursor={(x, y) => coordinates({ x, y: grid.height - y - 1 })}>
          <path fill={terrainColors["."]} d={mask(displayRows, /\.+/g)}/>
          <path fill={terrainColors["#"]} d={mask(displayRows, /#+/g)}/>
          <path fill={terrainColors["?"]} d={mask(displayRows, /\?+/g)}/>
          <path fill={terrainColors["!"]} d={mask(displayRows, /!+/g)}/>
          {overlay && centreOverlay && <path fill={routeColors[centreOverlay]} opacity=".4" d={mask(overlay, /o+/g)}/>}
          {selectedRobots.map(robot => {
            const result = results[robot];
            if (result && result !== "error" && "segments" in result) return <g key={robot} data-robot-route={robot}>
              {result.segments.slice(0, trace === robot ? traceStep + 1 : undefined).map((segment, i) => {
                const start = [segment.start_m[0] / grid.cell, mapY(segment.start_m[1] / grid.cell)].join(" ");
                const end = [segment.end_m[0] / grid.cell, mapY(segment.end_m[1] / grid.cell)].join(" ");
                const radius = segment.radius_m / grid.cell;
                if (segment.kind === "pivot") return <circle key={i} cx={segment.start_m[0] / grid.cell} cy={mapY(segment.start_m[1] / grid.cell)} r={.15}
                  fill="none" stroke={routeColors[robot]} strokeWidth={.08}/>;
                const path = segment.kind === "line" ? "M " + start + " L " + end :
                  "M " + start + " A " + radius + " " + radius + " 0 0 " + (segment.turn_deg > 0 ? 0 : 1) + " " + end;
                return <path key={i} d={path} className={styles.route} stroke={routeColors[robot]}/>;
              })}
            </g>;
            const route = result === "error" ? null : result?.route;
            return route && <polyline key={robot} className={styles.route} stroke={routeColors[robot]}
              strokeDasharray={robot === "loona" ? "0.35 0.22" : undefined} data-robot-route={robot}
              points={route.cells.slice(0, trace === robot ? traceStep + 1 : undefined).map(([x, y]) => (x + .5) + "," + mapY(y + .5)).join(" ")}/>;
          })}
          {(["a", "b"] as const).filter(key => key === "a" || !draft.search).map(key => {
            const point = draft[key];
            return point && <g key={key} className={styles.marker}>
              <circle cx={point.x + .5} cy={mapY(point.y + .5)} r={.37} fill={key === "a" ? "#55dfc2" : "#f8bb79"} stroke="#0a1623" strokeWidth={.08}/>
              <text x={point.x + .5} y={mapY(point.y + .5) + .15} fill="#071420" fontSize={.46} textAnchor="middle">{key.toUpperCase()}</text>
            </g>;
          })}
          {draft.search?.views.map(view => <g key={view.id} className={styles.marker}>
            <circle cx={view.x + .5} cy={mapY(view.y + .5)} r={.32} fill="#b9a2ff"/>
            <text x={view.x + .5} y={mapY(view.y + .5) + .1} fill="#071420" fontSize={.34} textAnchor="middle">{view.id}</text>
          </g>)}
          {draft.obstacle && <rect x={draft.obstacle.x} y={mapY(draft.obstacle.y + 1)} width="1" height="1" fill="#ba773b" stroke="#fff" strokeWidth=".08" strokeDasharray=".17 .1" opacity=".8"/>}
          {traced && traced !== "error" && trace && traceLength > 0 && (() => {
            const point = "segments" in traced ? traced.segments[traceStep]?.end_m.map(value => value / grid.cell) :
              traced.route?.cells[traceStep]?.map(value => value + .5);
            return point && <circle data-replay-cursor cx={point[0]} cy={mapY(point[1])} r=".28" fill={routeColors[trace]} stroke="#fff" strokeWidth=".07"/>;
          })()}
        </GridPicker>
        {trace && traceLength > 0 && <label>{w("traceStep")} · {robotNames[trace]} · {traceStep + 1}/{traceLength}
          <input type="range" min="0" max={traceLength - 1} value={traceStep} onChange={event => setTraceStep(Number(event.target.value))}/>
        </label>}
        <div className={styles.legend}>
          {([".", "#", "?", "!"] as const).map(tile => <span key={tile}><i className={styles.swatch} style={{ backgroundColor: terrainColors[tile] }}/>{tile === "." ? (context.readiness.basis === "room_model_estimate" ? w("estimatedFree") : t("missionFree")) : tile === "#" ? t("missionWall") : tile === "?" ? t("missionUnknown") : w("conflict")}</span>)}
        </div>
        <small>{w("unsafe")}</small>
        {overlay && <small>{w("centresHint")}</small>}
        <details><summary>{w("sourceEvidence")}</summary>{sources.map(source => <p key={source.reference.map_id + source.reference.revision}>
          <small>{source.reference.map_id} · {source.reference.revision} · {source.status === "included" || source.status === "excluded" || source.status === "no_evidence" ? spatialText(lang, source.status) : t("unknown")} {source.reason && <span title={source.reason}>{spatialReason(lang, source.reason)}</span>}</small>
        </p>)}</details>
      </div>
      <div className={styles.controls}>
        <strong>{w("navigation")}</strong>
        <label>{t("missionRobot")} <select value={robotChoice} onChange={event => {
          setRobotChoice(event.target.value as Robot | "both");
          change(draft);
        }}><option value="both">{t("corridorBoth")}</option>{robots.map(robot => <option key={robot} value={robot}>{robotNames[robot]}</option>)}</select></label>
        <label>{t("missionTask")} <select value={draft.search ? "search" : "drive"} onChange={event => {
          change({ ...draft, search: event.target.value === "search" ? { description: "", objectId: "", views: [] } : undefined });
          setTool("a");
        }}><option value="drive">A → B</option><option value="search">{w("search")}</option></select></label>
        <div className={styles.row}>
          <button type="button" aria-pressed={tool === "a"} onClick={() => setTool("a")}>A {t("missionStart")}</button>
          {draft.search ? <button type="button" aria-pressed={tool === "view"} onClick={() => setTool("view")}>{w("views")}</button> :
            <button type="button" aria-pressed={tool === "b"} onClick={() => setTool("b")}>B {t("missionGoal")}</button>}
          <button type="button" aria-pressed={tool === "obstacle"} onClick={() => setTool("obstacle")}>{t("missionTemporary")}</button>
        </div>
        <p>A · X/Y {coordinates(draft.a)}</p>
        {draft.search ? <>
          <p>{w("searchInfo")}</p>
          <button type="button" disabled={catalogPending} onClick={() => void loadCatalog()}>{w("objects")}</button>
          {catalogError && <p role="alert">{t("missionError")}</p>}
          {(catalog.length > 0 || draft.search.objectId) && <label>{w("object")} <select value={draft.search.objectId} onChange={event => {
            if (draft.search) change({ ...draft, search: { ...draft.search, objectId: event.target.value } });
          }}><option value="">—</option>
            {draft.search.objectId && !catalog.some(item => item.object_id === draft.search?.objectId) && <option value={draft.search.objectId}>{draft.search.objectId}</option>}
            {catalog.map(item => <option key={item.object_id} value={item.object_id}>{item.display_name}</option>)}
          </select></label>}
          {catalogCursor && <button type="button" disabled={catalogPending} onClick={() => void loadCatalog(true)}>{w("more")}</button>}
          <label>{w("search")}<input maxLength={128} value={draft.search.description} disabled={!!draft.search.objectId} onChange={event => {
            if (draft.search) change({ ...draft, search: { ...draft.search, description: event.target.value } });
          }}/></label>
          <small>{t("missionViewsHint")}</small>
          {draft.search.views.map(view => <p key={view.id}>{view.id} · X/Y {coordinates(view)} {arrows[view.heading]}</p>)}
        </> : <p>B · X/Y {coordinates(draft.b)}</p>}
        {tool === "obstacle" && <small>{w("obstacleInvalid")}</small>}
        {draft.obstacle && <><p>{t("missionTemporary")} · X/Y {coordinates(draft.obstacle)}</p>
          <label>{w("obstacleClear")}<input type="number" min="1" max="3600" value={draft.obstacle.clear_s} onChange={event => {
            const clear_s = Math.min(3600, Math.max(1, Number(event.target.value)));
            if (draft.obstacle) change({ ...draft, obstacle: { ...draft.obstacle, clear_s } });
          }}/></label>
          <button type="button" onClick={() => change({ ...draft, obstacle: undefined })}>{w("clearObstacle")}</button>
        </>}
        <label>{t("missionHeading")} <select value={draft.heading} onChange={event => change({ ...draft, heading: Number(event.target.value) })}>
          {arrows.map((arrow, i) => <option key={arrow} value={i}>{arrow}</option>)}
        </select></label>
        <label>{t("missionFinal")} <select value={draft.final ?? ""} onChange={event => change({ ...draft, final: event.target.value === "" ? undefined : Number(event.target.value) })}>
          <option value="">{t("missionAny")}</option>
          {arrows.map((arrow, i) => <option key={arrow} value={i}>{arrow}</option>)}
        </select></label>
        <button type="button" disabled={!canPlan || pending || !!draft.obstacle} onClick={() => void compare()}>
          {draft.search ? w("evaluate") : robotChoice === "both" ? w("compare") : w("plan")}</button>
        <button type="button" disabled={!canPlan || pending} onClick={() => void compare(true)}>{w("simulate")}</button>
        <button type="button" onClick={() => { change({ ...defaultDraft, search: draft.search && { ...draft.search, views: [] } }); setTool(defaultDraft.a ? (draft.search ? "view" : "b") : "a"); }}>{w(defaultDraft.a ? "restoreStart" : "reset")}</button>
        <div className={styles.row}>
          <button type="button" disabled={!canPlan || pending} onClick={save}>{w("download")}</button>
          <label className={styles.file}>{t("missionFile")}<input type="file" accept=".json,application/json" onChange={event => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = "";
            if (file) void load(file);
          }}/></label>
        </div>
        {error && <p role="alert">{w("mismatch")}</p>}
        {pending && <p role="status">{t("loading")}</p>}
      </div>
    </div>
    <div className={styles.results}>
      {selectedRobots.map(robot => {
        const profile = profiles[robot];
        const result = results[robot];
        const radius = profile.radius_m + profile.margin_m;
        const aClearance = draft.a ? clearanceAt(grid, draft.a) : null;
        const bClearance = draft.b && !draft.search ? clearanceAt(grid, draft.b) : null;
        return <article className={styles.result} key={robot} data-robot={robot}>
          <h4 style={{ color: routeColors[robot] }}>{robotNames[robot]}</h4>
          <small>{w("profile")} {number.format(radius)} m</small>
          {aClearance != null && <small>{w("clearance")} A · {number.format(aClearance)} m {aClearance <= radius + 1e-12 && "· " + t("corridorStart")}</small>}
          {bClearance != null && <small>{w("clearance")} B · {number.format(bClearance)} m {bClearance <= radius + 1e-12 && "· " + t("corridorGoal")}</small>}
          <button type="button" aria-pressed={centreOverlay === robot} onClick={() => setCentreOverlay(centreOverlay === robot ? null : robot)}>{w("centres")}</button>
          <div role="status">
            {!result && w("unplanned")}
            {result === "error" && t("missionError")}
            {result && result !== "error" && ("segments" in result ?
              result.metrics ? <><strong>{t(result.strategy === "wait" ? "missionWait" : result.strategy === "detour" ? "missionDetour" : "missionDirect")}</strong>
                <p>{number.format(result.metrics.distance_m)} m · {number.format(result.metrics.total_s)} s</p>
                <p>{t("missionDelay")} {number.format(result.metrics.wait_s)} s · {t("missionStops")} {result.metrics.intermediate_stops}</p>
                <p>{t("missionBrake")} {number.format(result.metrics.max_stop_distance_m)} m</p></> : t("missionNoRoute") :
              result.status === "blocked" ? t(result.reason === "goal_occupied" ? "missionOccupied" : "missionBlocked") :
                result.status === "search" ? t("missionIncomplete") :
                  result.route && <><strong>{w("ready")}</strong>
                    <p>{number.format(result.route.distance_m)} m · {number.format(result.route.cost_s)} s · {result.search?.view_id ?? "B"} {arrows[result.route.final_heading]}</p></>)}
          </div>
          {result && result !== "error" && ("segments" in result ? result.segments.length > 0 : !!result.route?.cells.length) &&
            <button type="button" aria-pressed={trace === robot} onClick={() => { setTrace(trace === robot ? null : robot); setTraceStep(0); }}>{w("trace")}</button>}
        </article>;
      })}
    </div>
  </>;
}

const diagnostics = ["corridors", "synthetic", "timeline", "replay", "maintenance", "mobile"] as const;
export function DiagnosticWorkspace({ request, t, lang, room, frames }: Readonly<Props & { frames?: () => Frame[] }>) {
  const w: W = local(lang);
  const [tool, setTool] = useState<(typeof diagnostics)[number]>("corridors");
  return <section className={styles.workspace} aria-label={w("diagnostics")}>
    <div className={styles.tools} role="group" aria-label={w("diagnostics")}>
      {diagnostics.map(id => <button type="button" key={id} aria-pressed={tool === id} onClick={() => setTool(id)}>{w(id)}</button>)}
    </div>
    {tool === "corridors" && <><p>{w("corridorInfo")}</p><MissionRoom request={request} t={t} room={room} expanded/></>}
    {tool === "synthetic" && <><p>{w("syntheticInfo")}</p><MissionPreview request={request} t={t} lang={lang} frames={frames} includeRoom={false} expanded/></>}
    {tool === "timeline" && <MissionTimeline request={request} t={t} lang={lang} expanded/>}
    {tool === "replay" && <ActiveReplayPreview t={t} expanded/>}
    {tool === "maintenance" && <MissionEvidenceReview key="maintenance" tool="map-maintenance" request={request} t={t} lang={lang}/>}
    {tool === "mobile" && <MissionEvidenceReview key="mobile" tool="mobile-replay" request={request} t={t} lang={lang}/>}
  </section>;
}
