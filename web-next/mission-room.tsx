import { useEffect, useState } from "react";
import type { Translate } from "./messages";
import { LocationFields, LocationProvider, type LocationValue } from "./spatial-locations";
import { api, type Transport } from "./stream";
import { Corridors } from "./mission-corridors";
import { GridPicker, mask } from "./mission-grid-picker";
import styles from "./mission-preview.module.css";

type Props = { t: Translate; request: Transport["request"] };
type Point = [number, number];
type Zone = {
  kind: "h40"; status: "preview"; grid: string[]; origin: Point;
  cells: number; unknown_cells: number; components: number; route_cells: number | null;
};
type Floor = { kind: "quest"; status: "preview"; outline: Point[]; area_m2: number; perimeter_m: number };
type Source = { sha256: string; map_id: string; revision: string; reason: string } &
  (Zone | Floor | { kind: string; status: "rejected" });
type Evidence = { binding_revision: number; sources: Source[]; truncated: boolean };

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

function SelectRoom({ request, t }: Readonly<Props>) {
  const [room, setRoom] = useState<LocationValue>({building:"",level:"",room:""});
  const [epoch, setEpoch] = useState(0);
  const body = JSON.stringify({building_id:room.building, level_id:room.level, room_id:room.room});
  return <>
    <div className={styles.roomFields}>
      <LocationFields autoDefault value={room} onChange={setRoom} t={t}/>
      {room.room && <button type="button" onClick={() => setEpoch(value => value+1)}>{t("roomRefresh")}</button>}
    </div>
    {room.room && <EvidencePanel key={body+epoch} t={t} request={request} body={body}/>}
  </>;
}

export function MissionRoom({ request, t }: Readonly<Props>) {
  const [open, setOpen] = useState(false);
  return <div className={styles.room}>
    <button type="button" aria-expanded={open} onClick={() => setOpen(value => !value)}>{t("roomModels")}</button>
    {open && <LocationProvider request={request}><SelectRoom request={request} t={t}/></LocationProvider>}
  </div>;
}
