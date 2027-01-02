import { useEffect, useState } from "react";
import type { Translate } from "./messages";
import { LocationFields, LocationProvider, type LocationValue } from "./spatial-locations";
import { api, type Transport } from "./stream";
import { Corridors } from "./mission-corridors";
import { GridPicker, mask } from "./mission-grid-picker";
import styles from "./mission-preview.module.css";

type Props = { t: Translate; request: Transport["request"] };
type RoomProps = Props & { room?: LocationValue; expanded?: boolean };
type Point = [number, number];
type Zone = {
  kind: "h40"; status: "preview"; grid: string[]; origin: Point;
  cells: number; unknown_cells: number; components: number; route_cells: number | null;
};
type Floor = { kind: "quest"; status: "preview"; outline: Point[]; area_m2: number; perimeter_m: number };
type Source = { sha256: string; map_id: string; revision: string; reason: string } &
  (Zone | Floor | { kind: string; status: "rejected" });
type NaturalCalibration = {
  profile_id: string; revision: number; template_id: string;
  map_controls_available?: boolean;
  sources: { source_id: string; plane_id: string; modality?: string; capture_id?: string; status: string; max_error_cm?: number | null; tape_error_cm?: number | null }[];
};
type Evidence = {
  binding_revision: number; sources: Source[]; truncated: boolean;
  natural_calibrations?: NaturalCalibration[];
};

// Connectivity in a raw room label only. Unknown occupancy is never exported as free space.
function connect(grid: string[], a: Point, b: Point) {
  const width = grid[0].length;
  const index = ([x, y]: Point) => y * width + x;
  const previous = new Int32Array(width * grid.length).fill(-1);
  const queue = [index(a)];
  previous[queue[0]] = queue[0];
  for (let i = 0; i < queue.length; i++) {
    const cell = queue[i], x = cell % width, y = Math.floor(cell / width);
    if (cell === index(b)) {
      const path: Point[] = [];
      for (let k = cell; ; k = previous[k]) {
        path.push([k % width, Math.floor(k / width)]);
        if (previous[k] === k) return path.reverse();
      }
    }
    for (const [cx, cy] of [[x+1,y], [x-1,y], [x,y+1], [x,y-1]]) {
      const next = index([cx, cy]);
      if (grid[cy]?.[cx] === grid[a[1]][a[0]] && previous[next] === -1) {
        queue.push(next);
        previous[next] = cell;
      }
    }
  }
  return [];
}

function ZonePreview({ zone, t }: Readonly<{ zone: Zone; t: Translate }>) {
  const { grid, origin } = zone;
  const w = grid[0].length, h = grid.length;
  const [points, setPoints] = useState<Point[]>([]);
  const [outside, setOutside] = useState(false);
  const [a, b] = points;
  const path = b ? connect(grid, a, b) : [];
  function choose(x: number, y: number) {
    const valid = ["o", "+"].includes(grid[y]?.[x]);
    setOutside(!valid);
    setPoints(valid ? (a && !b ? [a, [x, y]] : [[x, y]]) : []);
  }
  const position = ([x,y]: Point) => [origin[0]+x,origin[1]+y].join(", ");
  return <>
    <GridPicker w={w} h={h} choose={choose} label={t("roomPick")}>
      <path d={mask(grid,/o+/g)} fill="#526985"/>
      <path d={mask(grid,/\++/g)} fill="#ac8355"/>
      {path.length > 0 && <polyline points={path.map(([x,y]) => [x+.5,y+.5].join(",")).join(" ")}
        stroke="#ffe199" strokeDasharray="4 2" strokeWidth={2} vectorEffect="non-scaling-stroke" fill="none"/>}
      {points.map(([x,y], i) => <circle key={i} cx={x+.5} cy={y+.5} r={Math.max(w,h)/49} fill={i ? "#ffaf59" : "#b2e3ff"}/>)}
    </GridPicker>
    <p>{t("roomZone")} · {zone.cells} · {t("roomParts")} · {zone.components}</p>
    <p>{t("roomUnknown")} · {zone.unknown_cells} / {zone.cells}</p>
    <p>{t("roomSamples")} · {zone.route_cells ?? "—"}</p>
    <p>{t("roomPick")}</p>
    <output>{outside && t("roomOutside")}{a && "A (" + position(a) + ") "}
      {b && <>B ({position(b)}) · {path.length ? t("roomCheck") + " · " + path.length : t("roomSeparate")}</>}</output>
  </>;
}

function FloorPreview({ floor, t }: Readonly<{ floor: Floor; t: Translate }>) {
  const x = floor.outline.map(p => p[0]), z = floor.outline.map(p => p[1]);
  const left = Math.min(...x), top = Math.min(...z);
  const w = Math.max(...x)-left, h = Math.max(...z)-top, pad = Math.max(w,h)*.04;
  return <>
    <svg role="img" aria-label={t("roomOutline")} viewBox={[left-pad,top-pad,w+2*pad,h+2*pad].join(" ")}>
      <polygon points={floor.outline.map(p => p.join(",")).join(" ")} stroke="#7ed7ee"
        fill="#234457" strokeWidth={2} vectorEffect="non-scaling-stroke"/>
    </svg>
    <p>{t("roomOutline")} · {floor.area_m2.toFixed(2)} m² · {floor.perimeter_m.toFixed(2)} m</p>
  </>;
}

function CalibratedMap({ profile, evidence, room, request, t }: Readonly<Props & {
  profile: NaturalCalibration; evidence: Evidence; room: string;
}>) {
  const maps = evidence.sources.filter(source => source.status === "preview" && ["h40", "quest"].includes(source.kind));
  const [selected, setSelected] = useState("");
  const [points, setPoints] = useState<Record<string, Point>>();
  const [inputs, setInputs] = useState<Record<string, string[]>>({});
  const [result, setResult] = useState<{ status: string; method: string; check?: { max_m: number }; reason: string }>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const ref = { profile_id: profile.profile_id, revision: profile.revision };
  const map = maps.find(item => item.sha256 === selected);
  const names = ["A", "B", "C", "D", "E", "F", "G", "H"];
  const body = (value: object) => ({ method: "POST", cache: "no-store" as const,
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) });
  async function load() {
    setBusy(true); setFailed(false);
    try {
      const data = await request<{ floor_points_m: Record<string, Point> }>(api + "/missions/calibration-measurements", body(ref));
      setPoints(data.floor_points_m);
    } catch { setFailed(true); }
    finally { setBusy(false); }
  }
  const ready = map && points && names.every(id => points[id] && inputs[id]?.length === 2 &&
    inputs[id].every(value => value.trim() !== "" && Number.isFinite(Number(value))));
  async function register() {
    if (!map || !ready) return;
    setBusy(true); setFailed(false); setResult(undefined);
    const controls = names.map(id => ({ point_id: id, xy: inputs[id].map(Number) }));
    try {
      const data = await request<typeof result>(api + "/missions/calibration-map-registration", body({
        ...ref, room: JSON.parse(room), binding_revision: evidence.binding_revision,
        map: { map_id: map.map_id, revision: map.revision, sha256: map.sha256 },
        source_axes: map.kind === "h40" ? "column_row" : "quest_x_minus_z",
        fit: controls.slice(0,4), check: controls.slice(4),
      }));
      setResult(data);
    } catch { setFailed(true); }
    finally { setBusy(false); }
  }
  if (!maps.length || !profile.sources.some(source => source.plane_id === "floor" && source.status === "validated")) return null;
  if (profile.map_controls_available === false || (points && names.some(id => !points[id]))) {
    return <p>Wymiary dywanu są zapisane. Powiązanie z mapą wymaga osobnych punktów kontrolnych mapy.</p>;
  }
  return <details>
    <summary>Powiąż pomiary dywanu z mapą</summary>
    {!points && <button disabled={busy} onClick={() => void load()}>Wczytaj zapisane wymiary</button>}
    {points && <>
      <p>Wskaż te same punkty A–H na mapie. Wymiary z kalibracji zostały pobrane automatycznie.</p>
      <label>Mapa <select value={selected} disabled={busy} onChange={event => {
        setSelected(event.target.value); setInputs({}); setResult(undefined);
      }}><option value="">—</option>{maps.map(item => <option key={item.sha256} value={item.sha256}>{item.map_id} · {item.revision}</option>)}</select></label>
      {map && <div className={styles.roomFields}>
        <p>{map.kind === "h40" ? "Współrzędne mapy: kolumna, wiersz" : "Współrzędne mapy: X, −Z (m)"}</p>
        {names.map(id => <div key={id}>
          <strong>{id}</strong> · {points[id]?.map(value => value.toFixed(3)).join(", ")} m
          {[0, 1].map(axis => <label key={axis}>{id} {axis === 0 ? "X" : "Y"}<input type="number" step="any" value={inputs[id]?.[axis] ?? ""} disabled={busy} onChange={event => {
            const next = [...(inputs[id] ?? ["", ""])]; next[axis] = event.target.value;
            setInputs(previous => ({ ...previous, [id]: next })); setResult(undefined);
          }}/></label>)}
        </div>)}
        <button disabled={busy || !ready} onClick={() => void register()}>{t("registrationCompute")}</button>
      </div>}
    </>}
    {busy && <p role="status">{t("loading")}</p>}
    {failed && <p role="alert">{t("registrationError")}</p>}
    {result && <p role="status">{result.status} · {result.method} · {result.reason}{result.check && ` · ${result.check.max_m.toFixed(3)} m`}. Kwalifikacja mapy wymaga odrębnego odbioru.</p>}
  </details>;
}
function EvidencePanel({ t, request, body }: Readonly<Props & { body: string }>) {
  const [result, setResult] = useState<Evidence | null>();
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setResult(undefined);
    request<Evidence>(api + "/missions/room-evidence", {
      method: "POST", cache: "no-store", headers: {"Content-Type":"application/json"}, body, signal,
    }).then(data => { if (!signal.aborted) setResult(data); })
      .catch(() => { if (!signal.aborted) setResult(null); });
    return () => controller.abort();
  }, [body, request]);
  if (!result) return <p role="status">{t(result === null ? "roomError" : "loading")}</p>;
  return <>
    <p>{t("roomBindings")} #{result.binding_revision} · {t("roomLimit")}</p>
    {!result.sources.length && <p>{t("roomEmpty")}</p>}
    {result.truncated && <p>{t("roomTruncated")}</p>}
    {!!result.natural_calibrations?.length && <div className={styles.roomModels}>
      {result.natural_calibrations.map(profile => <section key={profile.profile_id}>
        <strong>{t("calibrationTab")} · {profile.template_id} · #{profile.revision}</strong>
        {profile.sources.map(source => <p key={`${source.source_id}:${source.plane_id}:${source.modality}:${source.capture_id}`}>
          {source.source_id} · {source.plane_id} · {source.modality ?? "rgb"} · {source.status === "calibrated" ?
            "Skalibrowane z wymiarów" : t(source.status === "validated" ?
            "mapValidated" : source.status === "invalid" ? "mapInvalid" : "roomPending")}
          {typeof source.max_error_cm === "number" && ` · ${source.max_error_cm.toFixed(1)} cm`}
          {typeof source.tape_error_cm === "number" && ` · Błąd długości z miarki ${source.tape_error_cm.toFixed(1)} cm`}
        </p>)}
        <CalibratedMap profile={profile} evidence={result} room={body} request={request} t={t}/>
      </section>)}
    </div>}
    <div className={styles.roomModels}>
      {result.sources.map((s, i) => <section key={i}>
        <strong>{s.kind === "h40" ? "Xiaomi H40" : s.kind === "quest" ? "Quest" : s.map_id}
          {s.reason === "pending_map" && " · " + t("roomPending")}</strong>
        <small>{s.map_id} · {s.revision.slice(0,12)}</small>
        {s.status === "rejected" ? <p>{t("roomError")} · {s.reason}</p> :
          <Corridors request={request} t={t} kind={s.kind} query={{
            room: JSON.parse(body), binding_revision:result.binding_revision, source_index:i,
            map:{map_id:s.map_id,revision:s.revision,sha256:s.sha256}
          }}>
            {s.kind === "h40" ? <ZonePreview zone={s} t={t}/> : <FloorPreview floor={s} t={t}/>}
          </Corridors>}
      </section>)}
    </div>
  </>;
}

function SelectRoom({ request, t, room: controlledRoom }: Readonly<RoomProps>) {
  const [localRoom, setRoom] = useState<LocationValue>({building:"",level:"",room:""});
  const room = controlledRoom ?? localRoom;
  const [epoch, setEpoch] = useState(0);
  const body = JSON.stringify({building_id:room.building, level_id:room.level, room_id:room.room});
  return <>
    <div className={styles.roomFields}>
      {!controlledRoom && <LocationFields autoDefault value={room} onChange={setRoom} t={t}/>}
      {room.room && <button type="button" onClick={() => setEpoch(value => value+1)}>{t("roomRefresh")}</button>}
    </div>
    {room.room && <EvidencePanel key={body+epoch} t={t} request={request} body={body}/>}
  </>;
}

export function MissionRoom({ request, t, room, expanded = false }: Readonly<RoomProps>) {
  const [open, setOpen] = useState(expanded);
  return <div className={styles.room}>
    <button type="button" aria-expanded={open} onClick={() => setOpen(value => !value)}>{t("roomModels")}</button>
    {open && (room ? <SelectRoom request={request} t={t} room={room}/>
      : <LocationProvider request={request}><SelectRoom request={request} t={t}/></LocationProvider>)}
  </div>;
}
