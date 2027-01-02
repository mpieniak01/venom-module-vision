"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { Camera, Check, ChevronLeft, ChevronRight, Download, Ruler, ScanLine } from "lucide-react";
import { api, type Frame, type FrameRef, type Transport } from "./stream";
import styles from "./room-calibration.module.css";

const endpoint = api + "/room-calibration";
type Point = [number, number];
type Points = Record<string, Point>;
type MeasurementLine = { id: string; label: string; start: string; end: string; control?: boolean; labelSide?: number };
type Landmark = { id: string; label: string; role: "fit" | "check" };
type Plane = { id: string; label: string; help?: string; landmarks: Landmark[] };
type Measurement = { id: string; label: string; help?: string; plane_id?: string; required?: boolean };
type Template = { id: string; label: string; description?: string; planes: Plane[]; measurements: Measurement[] };
type RoomRef = { building_id: string; level_id: string; room_id: string };
type RoomOption = { room: RoomRef; label: string };
type Tape = { start: Point; end: Point; length_cm: number };
type XiaomiView = { preset_id: number | null; preset_name: string | null; pan_deg: number | null; tilt_deg: number | null; zoom: number | null; orientation_confirmed: boolean; notes: string | null };
type XiaomiInputs = { preset_id: string; preset_name: string; pan_deg: string; tilt_deg: string; zoom: string; orientation_confirmed: boolean; notes: string };
type RobotSource = "rider" | "loona";
type Station = { id: string; source_id: RobotSource; scene_capture_id: string; position: Point; heading: Point; cabinet_distance_cm: number | null; status?: string; position_cm?: Point | null; heading_deg?: number | null };
type CabinetRegion = "drawers" | "right_door";
type Capture = { cabinet_region?: CabinetRegion | null; id: string; source_id: string; device_id?: string; plane_id: string; role: "fit" | "check"; modality?: string; width: number; height: number; frame_ref?: FrameRef; points: Points; tape?: Tape; confirmed?: boolean; station_id?: string | null; xiaomi_view?: XiaomiView | null; capture_metadata?: { device_identity?: string; geometry?: string; adapter_fallback?: boolean; xiaomi_control?: { status?: string; active_preset?: number | string | null; patrol?: boolean | null; human_tracking?: boolean | null; camera_on?: boolean | null } } };
type Result = { cabinet_region?: CabinetRegion | null; source_id: string; plane_id: string; capture_id: string; modality?: string; status: string; reason?: string; validation_kind?: string; fit_count?: number; check_count?: number; median_error_cm?: number | null; max_error_cm?: number | null; tape_error_cm?: number | null; natural_error_cm?: number | null; natural_check_status?: string; support_px?: Point[]; point_errors?: { id: string; cm: number; px: number }[] };
type Session = { id: string; room_id: string; room?: RoomRef | null; template_id: string; revision: number; state: string; measurements: Record<string, number>; rectangle_mode?: boolean; cabinet_flush_confirmed?: boolean; captures: Capture[]; stations?: Station[]; results: Result[]; profile_id?: string; base_profile_id?: string | null };
type Profile = { id: string; room_id: string; room?: RoomRef | null; template_id: string; revision: number; results: Result[] };
type Props = { request: Transport["request"]; frames: RefObject<Frame[]>; roomScope?: {building: string; level: string; room: string}; onDirty?: (value: boolean) => void };

function matchesRoomScope(scope: Props["roomScope"], item: {room?: RoomRef | null}) {
  return !scope || (item.room?.building_id === scope.building && item.room?.level_id === scope.level && item.room?.room_id === scope.room);
}

const sources = [
  { id: "xiaomi", modality: "rgb", label: "Xiaomi", hint: "Zachowaj ustawienie szerokiego kadru i zoom." },
  { id: "rider", modality: "rgb", label: "Rider-Pi", hint: "Ustaw robota nieruchomo, nisko nad dywanem." },
  { id: "loona", modality: "rgb", label: "Loona", hint: "Ustaw robota nieruchomo, tak aby było widać cztery narożniki." },
  { id: "usb", modality: "rgb", label: "USB RGB", hint: "Zachowaj położenie kamery i tryb obrazu." },
  { id: "rgbd", modality: "rgb", label: "USB RGB-D · RGB", hint: "Zachowaj położenie urządzenia i tryb obrazu." },
  { id: "rgbd", modality: "ir", label: "USB RGB-D · IR", hint: "Sprawdź widoczność punktów i kresek miarki w obrazie IR." },
  { id: "quest", modality: "rgb", label: "Quest", hint: "Zarejestruj stabilny obraz tej samej płaszczyzny." },
];
const steps = [{ id: 1, label: "Scena Xiaomi" }, { id: 0, label: "Wymiary" }, { id: 2, label: "Ustawienie robotów" }, { id: 3, label: "Wynik i zapis" }];
function sourceLabel(id: string, modality = "rgb") { return sources.find(item => item.id === id && item.modality === modality)?.label ?? `${id} · ${modality.toUpperCase()}`; }
function captureResolution(capture: Capture) {
  const native = capture.capture_metadata?.geometry === "xiaomi_native_snapshot";
  return `${capture.width} × ${capture.height} px${native ? " · natywne ujęcie" : ""}${native && capture.capture_metadata?.adapter_fallback ? " · tryb zapasowy" : ""}`;
}

function send(method: "POST" | "PATCH", value: object): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) };
}

function useImage(request: Props["request"], path?: string) {
  const [image, setImage] = useState<{ path: string; data?: string; failed?: boolean }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    void request<{ image: string }>(path, { signal: controller.signal, cache: "no-store" }).then(value => {
      if (!controller.signal.aborted) setImage({ path, data: value.image });
    }).catch(() => {
      if (!controller.signal.aborted) setImage({ path, failed: true });
    });
    return () => controller.abort();
  }, [path, request]);
  return image?.path === path ? image : undefined;
}

function Picture({ image, width, height, points, selected, segment, measurementLines = [], activeMeasurement, support, direction, onPick, description }: Readonly<{
  image?: string; width: number; height: number; points: Points; selected?: string; segment?: string[];
  measurementLines?: MeasurementLine[]; activeMeasurement?: string;
  support?: Point[]; direction?: [Point, Point]; onPick?: (point: Point) => void; description: string;
}>) {
  const [keyboard, setKeyboard] = useState<{ selected?: string; point: Point }>();
  const cursor: Point = keyboard && keyboard.selected === selected ? keyboard.point : points[selected ?? ""] ?? [width / 2, height / 2];
  const radius = Math.max(width, height) * 0.012;
  const a = segment?.[0] && points[segment[0]], b = segment?.[1] && points[segment[1]];
  const sortedLines = [...measurementLines].sort((first, second) => Number(first.id === activeMeasurement) - Number(second.id === activeMeasurement));
  return <svg className={`${styles.picture} ${onPick ? styles.pickable : ""}`} viewBox={`0 0 ${width} ${height}`}
    style={{ aspectRatio: `${width} / ${height}` }} role="img" aria-label={description}
    tabIndex={onPick ? 0 : undefined}
    aria-description={onPick ? "Strzałki przesuwają cel o piksel, z Shift o dziesięć. Enter lub spacja zatwierdza punkt." : undefined}
    onKeyDown={onPick ? event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault(); onPick(cursor); setKeyboard(undefined); return;
      }
      const offsets: Record<string, Point> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
      const offset = offsets[event.key];
      if (!offset) return;
      event.preventDefault();
      const step = event.shiftKey ? 10 : 1;
      setKeyboard({ selected, point: [Math.max(0, Math.min(width - 1, cursor[0] + offset[0] * step)), Math.max(0, Math.min(height - 1, cursor[1] + offset[1] * step))] });
    } : undefined}
    onBlur={() => setKeyboard(undefined)}
    onClick={onPick ? event => {
      const svg = event.currentTarget;
      const matrix = svg.getScreenCTM();
      if (!matrix) return;
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      setKeyboard(undefined);
      if (point.x >= 0 && point.x < width && point.y >= 0 && point.y < height) onPick([Math.min(width - 0.1, Math.round(point.x * 10) / 10), Math.min(height - 0.1, Math.round(point.y * 10) / 10)]);
    } : undefined}>
    {image && <image href={image} width={width} height={height}/>}
    {onPick && keyboard && keyboard.selected === selected && <circle cx={cursor[0]} cy={cursor[1]} r={radius * 1.3} fill="none" stroke="#ffd166" strokeWidth={radius / 3} pointerEvents="none"/>}
    {support && support.length >= 3 && <polygon points={support.map(point => point.join(",")).join(" ")} fill="rgba(80,224,195,.15)" stroke="#50e0c3" strokeWidth={radius / 3}/>}
    {sortedLines.map(line => {
      const start = points[line.start], end = points[line.end];
      if (!start || !end) return null;
      const active = line.id === activeMeasurement;
      const color = active ? "#ffd166" : line.control ? "#91c5ff" : "#b0f4e3";
      const dx = end[0] - start[0], dy = end[1] - start[1], length = Math.hypot(dx, dy) || 1;
      const offset = radius * 2.0 * (line.labelSide ?? 1);
      const labelX = Math.max(radius * 2.7, Math.min(width - radius * 2.7, (start[0] + end[0]) / 2 - dy / length * offset));
      const labelY = Math.max(radius * 1.5, Math.min(height - radius, (start[1] + end[1]) / 2 + dx / length * offset));
      return <g key={line.id} data-measurement={line.id} data-active={active} pointerEvents="none">
        <line x1={start[0]} y1={start[1]} x2={end[0]} y2={end[1]} stroke="#071420" strokeWidth={radius * (active ? .9 : .65)}/>
        <line x1={start[0]} y1={start[1]} x2={end[0]} y2={end[1]} stroke={color} strokeWidth={radius * (active ? .55 : .32)} strokeDasharray={line.control ? `${radius * 1.4} ${radius * .65}` : undefined}/>
        <text x={labelX} y={labelY} textAnchor="middle" dominantBaseline="middle" fontSize={radius * 1.8} fontWeight={700} fill={color} stroke="#071420" strokeWidth={radius * .42} paintOrder="stroke">{line.label}</text>
      </g>;
    })}
    {a && b && <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#ffd166" strokeWidth={radius / 2} strokeDasharray={`${radius} ${radius / 2}`}/>}
    {direction && <g pointerEvents="none" data-direction="true">
      <line x1={direction[0][0]} y1={direction[0][1]} x2={direction[1][0]} y2={direction[1][1]} stroke="#071420" strokeWidth={radius * .85}/>
      <line x1={direction[0][0]} y1={direction[0][1]} x2={direction[1][0]} y2={direction[1][1]} stroke="#ff9b54" strokeWidth={radius * .5}/>
      <path d="M -1 -0.65 L 0 0 L -1 .65 Z" fill="#ff9b54" transform={`translate(${direction[1].join(" ")}) rotate(${Math.atan2(direction[1][1] - direction[0][1], direction[1][0] - direction[0][0]) * 180 / Math.PI}) scale(${radius * 1.8})`}/>
    </g>}
    {Object.entries(points).map(([id, [x, y]]) => <g key={id} className={styles.marker} data-point={id}>
      {id === "P" ? <>
        <circle cx={x} cy={y} r={radius * 1.13} stroke="#071420" strokeWidth={radius * .62} fill="none"/>
        <circle cx={x} cy={y} r={radius * 1.13} stroke="#ff9b54" strokeWidth={radius * .34} fill="none"/>
        <circle cx={x} cy={y} r={radius * .36} fill="#ff9b54"/>
        <text x={x - radius * 1.4} y={Math.min(height - radius, y + radius * 2.8)} textAnchor="end" fontSize={radius * 1.9} fontWeight={700} fill="#ff9b54" stroke="#071420" strokeWidth={radius * .42} paintOrder="stroke">P · przód robota</text>
      </> : id === "K" ? <text x={x + radius * 1.4} y={Math.max(radius * 1.8, y - radius)} fontSize={radius * 1.9} fontWeight={700} fill="#ff9b54" stroke="#071420" strokeWidth={radius / 3} paintOrder="stroke">K</text> : <>
        <circle cx={x} cy={y} r={radius * .78} stroke="#102237" strokeWidth={radius / 3} fill={selected === id || segment?.includes(id) || measurementLines.some(line => line.id === activeMeasurement && [line.start, line.end].includes(id)) ? "#ffd166" : /^(E|G|CE|CF)$/.test(id) ? "#73b5ff" : "#50e0c3"}/>
        <text x={x + radius * 1.4} y={Math.max(radius * 1.8, y - radius)} fontSize={radius * 1.9} fill="#fff" stroke="#071420" strokeWidth={radius / 3} paintOrder="stroke">{id}</text>
      </>}
    </g>)}
  </svg>;
}

function measuredCm(value: number) { return `${value.toLocaleString("pl-PL", { maximumFractionDigits: 2 })} cm`; }

function measurementLines(plane: string, region?: CabinetRegion | null, doorWidth?: number): MeasurementLine[] {
  if (plane === "floor") return [
    { id: "AB", label: "AB", start: "A", end: "B", labelSide: -1 },
    { id: "AD", label: "AD", start: "A", end: "D" },
    { id: "EG", label: "EG", start: "E", end: "G", control: true },
  ];
  return [
    { id: region === "right_door" ? "cabinet_door_width" : "cabinet_width", label: region === "right_door" && doorWidth !== undefined ? measuredCm(doorWidth) : "CA–CB", start: "CA", end: "CB" },
    { id: "cabinet_height", label: "CA–CD", start: "CA", end: "CD", labelSide: -1 },
    { id: "cabinet_seam_height", label: "CA–CE", start: "CA", end: "CE", labelSide: 1, control: true },
  ];
}

const dimensionLabels: Record<string, string> = { AB: "Szerokość A–B", AD: "Długość A–D", EG: "Odcinek kontrolny E–G", cabinet_width: "Szerokość szuflad CA–CB", cabinet_door_width: "Szerokość prawych drzwiczek CA–CB", cabinet_height: "Wysokość CA–CD", cabinet_seam_height: "Wysokość szczeliny CA–CE", cabinet_base_height: "Dolna krawędź nad podłogą" };
function corners(points: Points): Points { return Object.fromEntries(Object.entries(points).filter(([id]) => /^C?[A-D]$/.test(id))); }
function landmarkPoints(points: Points, landmarks: Landmark[]): Points { return Object.fromEntries(Object.entries(points).filter(([id]) => landmarks.some(landmark => landmark.id === id))); }
function captureLandmarks(plane: Plane, region?: CabinetRegion | null): Landmark[] {
  if (plane.id !== "cabinet" || region !== "right_door") return plane.landmarks;
  return [...plane.landmarks.filter(item => item.role === "fit"), { id: "CE", label: "Styk szczeliny szuflad z lewym brzegiem drzwiczek", role: "check" }];
}
function controlMeasurement(plane: string) { return plane === "floor" ? "EG" : "cabinet_seam_height"; }
function dimensionCount(measurements: Record<string, number>) { return Object.keys(measurements).filter(id => id in dimensionLabels).length; }
const emptyView: XiaomiInputs = { preset_id: "", preset_name: "", pan_deg: "", tilt_deg: "", zoom: "", orientation_confirmed: false, notes: "" };
function xiaomiView(inputs: XiaomiInputs): XiaomiView {
  const numeric = (value: string) => value.trim() ? decimal(value) : null;
  const preset_id = numeric(inputs.preset_id), pan_deg = numeric(inputs.pan_deg), tilt_deg = numeric(inputs.tilt_deg), zoom = numeric(inputs.zoom);
  if ([preset_id, pan_deg, tilt_deg, zoom].some(value => value !== null && !Number.isFinite(value)) ||
    (preset_id !== null && (!Number.isInteger(preset_id) || preset_id < 0)) || (zoom !== null && zoom <= 0)) throw Error("Sprawdź numer presetu, kąty i zoom Xiaomi.");
  return { preset_id, preset_name: inputs.preset_name.trim() || null, pan_deg, tilt_deg, zoom, orientation_confirmed: inputs.orientation_confirmed, notes: inputs.notes.trim() || null };
}
function xiaomiInputs(view?: XiaomiView | null): XiaomiInputs {
  if (!view) return emptyView;
  return { preset_id: String(view.preset_id ?? ""), preset_name: view.preset_name ?? "", pan_deg: String(view.pan_deg ?? ""), tilt_deg: String(view.tilt_deg ?? ""), zoom: String(view.zoom ?? ""), orientation_confirmed: view.orientation_confirmed, notes: view.notes ?? "" };
}
function XiaomiViewForm({ value, onChange }: Readonly<{ value: XiaomiInputs; onChange: (value: XiaomiInputs) => void }>) {
  return <div className={styles.guideForm}>
    <h3>Ustawienie Xiaomi</h3>
    <p>Ustaw szeroki kadr w podglądzie Xiaomi. Wpisz znane ustawienia kamery ręcznie. Pola mogą pozostać puste, jeśli aplikacja ich nie pokazuje.</p>
    <div className={styles.fields}>
      {([["preset_id", "Numer presetu"], ["preset_name", "Nazwa presetu"], ["pan_deg", "Obrót w poziomie (°)"], ["tilt_deg", "Pochylenie (°)"], ["zoom", "Zoom (×)"]] as const).map(([id, label]) =>
        <label key={id}>{label}<input inputMode={id === "preset_name" ? "text" : "decimal"} value={value[id]} placeholder="Nieznane" onChange={event => onChange({ ...value, [id]: event.target.value })}/></label>)}
    </div>
    <label>Uwagi do ustawienia kamery<input value={value.notes} placeholder="np. szeroki kadr, bez ruchu" onChange={event => onChange({ ...value, notes: event.target.value })}/></label>
    <label className={styles.checkbox}><input type="checkbox" checked={value.orientation_confirmed} onChange={event => onChange({ ...value, orientation_confirmed: event.target.checked })}/> Potwierdzam, że kamera Xiaomi jest ustawiona stabilnie, a cały prostokąt dywanu jest widoczny.</label>
    <small>Potwierdzenie będzie zapisane z zatrzymanym ujęciem. Wymagane do wskazania miejsca robota.</small>
  </div>;
}

function stationStatus(station: Station) {
  const labels: Record<string, string> = { awaiting_scene_calibration: "Scena wymaga kalibracji", awaiting_distance: "Brak odległości do szafki", awaiting_cabinet_capture: "Brak zdjęcia szafki", awaiting_cabinet_calibration: "Zdjęcie szafki wymaga kalibracji", complete: "Ustawienie kompletne" };
  return labels[station.status ?? ""] ?? (station.cabinet_distance_cm === null ? labels.awaiting_distance : "Ustawienie zapisane");
}
function guideScene(capture: Capture) {
  const control = capture.capture_metadata?.xiaomi_control;
  const unstable = control?.status === "reported" && (control.patrol === true || control.human_tracking === true || control.camera_on === false);
  return capture.source_id === "xiaomi" && capture.plane_id === "floor" && capture.confirmed && capture.xiaomi_view?.orientation_confirmed && !unstable;
}
function floorPolygon(points: Points) { return ["A", "B", "C", "D"].flatMap(id => points[id] ? [points[id]] : []); }
function insideFloor(point: Point, polygon: Point[]) {
  if (polygon.length !== 4) return false;
  const sides = polygon.map(([x, y], i) => {
    const next = polygon[(i + 1) % polygon.length];
    return (next[0] - x) * (point[1] - y) - (next[1] - y) * (point[0] - x);
  });
  return sides.every(side => side > 0) || sides.every(side => side < 0);
}
function floorCenter(polygon: Point[]): Point | undefined {
  if (polygon.length !== 4) return undefined;
  const [a, b, c, d] = polygon;
  const ac = [c[0] - a[0], c[1] - a[1]], bd = [d[0] - b[0], d[1] - b[1]];
  const divisor = ac[0] * bd[1] - ac[1] * bd[0];
  if (Math.abs(divisor) < 1e-8) return undefined;
  const t = ((b[0] - a[0]) * bd[1] - (b[1] - a[1]) * bd[0]) / divisor;
  const point: Point = [a[0] + t * ac[0], a[1] + t * ac[1]];
  return insideFloor(point, polygon) ? point : undefined;
}
function floorClearance(point: Point, polygon: Point[]) {
  return Math.min(...polygon.map(([x, y], i) => {
    const next = polygon[(i + 1) % polygon.length];
    return Math.abs((next[0] - x) * (y - point[1]) - (x - point[0]) * (next[1] - y)) / (Math.hypot(next[0] - x, next[1] - y) || 1);
  }));
}
type Homogeneous = [number, number, number];
function cross(a: Homogeneous, b: Homogeneous): Homogeneous {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function headingSuggestion(position: Point, polygon: Point[]): Point | undefined {
  if (!insideFloor(position, polygon)) return undefined;
  const [a, b, c, d] = polygon.map(([x, y]): Homogeneous => [x, y, 1]);
  // The floor direction A→B shares the vanishing point of AB and DC, including at infinity.
  const vanishing = cross(cross(a, b), cross(d, c));
  const destination = cross(cross([...position, 1], vanishing), cross(b, c));
  if (destination[2] === 0) return undefined;
  const edge: Point = [destination[0] / destination[2], destination[1] / destination[2]];
  const point: Point = [position[0] + (edge[0] - position[0]) * .78, position[1] + (edge[1] - position[1]) * .78];
  return insideFloor(point, polygon) && Math.hypot(position[0] - point[0], position[1] - point[1]) >= 8 ? point : undefined;
}
function stationSuggestion(points: Points) {
  const polygon = floorPolygon(points);
  const center = floorCenter(polygon);
  if (!center) return undefined;
  const minimumClearance = floorClearance(center, polygon) * .35;
  const preferred = ["G", "E"].find(id => points[id] && insideFloor(points[id], polygon) && floorClearance(points[id], polygon) >= minimumClearance);
  const position = preferred ? points[preferred] : center;
  const heading = headingSuggestion(position, polygon);
  if (!heading) return undefined;
  return { position, heading, label: preferred ? `${preferred} – koniec ciemnego paska na dywanie` : "środek jasnego prostokąta (przecięcie przekątnych)" };
}

function sceneStations(session: Session, capture?: Capture) {
  return capture?.source_id === "xiaomi" && capture.plane_id === "floor"
    ? (session.stations ?? []).filter(item => item.scene_capture_id === capture.id)
    : [];
}
function selectedSceneStation(session: Session, capture: Capture | undefined, robot: RobotSource | "", stationId: string): Station | undefined {
  const stations = sceneStations(session, capture).filter(item => !robot || item.source_id === robot);
  return stations.find(item => item.id === stationId) ?? stations[0];
}
function stationOverlay(points: Points, stored?: Station) {
  return stored ? { position: stored.position, heading: stored.heading, label: `Zapisane stanowisko referencyjne · ${sourceLabel(stored.source_id)}` } : stationSuggestion(points);
}
function StationCoordinates({ station }: Readonly<{ station: Station }>) {
  const position = station.position_cm;
  const heading = station.heading_deg;
  return <>
    {position?.length === 2 && position.every(Number.isFinite) && <p>Położenie P w układzie dywanu (X, Y) · {measuredCm(position[0])} / {measuredCm(position[1])}</p>}
    {typeof heading === "number" && Number.isFinite(heading) && heading >= 0 && heading < 360 && <p>Kierunek P → K względem osi A→B · {heading.toLocaleString("pl-PL", { maximumFractionDigits: 2 })}°</p>}
  </>;
}
function MeasurementPhoto({ request, session, plane, capture, measurement, stored }: Readonly<{ request: Props["request"]; session: Session; plane: Plane; capture?: Capture; measurement?: string; stored?: Station }>) {
  const image = useImage(request, capture ? `${endpoint}/sessions/${session.id}/captures/${capture.id}/image` : undefined);
  if (!capture) return <p className={styles.note}>Wykonaj świeże ujęcie w etapie Scena Xiaomi lub Ustawienie robotów, aby zobaczyć odcinki na rzeczywistym zdjęciu.</p>;
  const points = landmarkPoints(capture.points, captureLandmarks(plane, capture.cabinet_region));
  const station = capture.source_id === "xiaomi" && plane.id === "floor" ? stationOverlay(points, stored) : undefined;
  return <figure className={styles.reference}>
    {image?.data ? <Picture image={image.data} width={capture.width} height={capture.height} points={{ ...points, ...(station ? { P: station.position, K: station.heading } : {}) }} measurementLines={measurementLines(plane.id, capture.cabinet_region, session.measurements.cabinet_door_width)} activeMeasurement={measurement} direction={station ? [station.position, station.heading] : undefined} description="Nowe zdjęcie z odcinkiem do zmierzenia"/>
      : <p role="status">{image?.failed ? "Brak zachowanego zdjęcia." : "Wczytywanie zdjęcia…"}</p>}
    <figcaption>Zielone linie wyznaczają wymiary, niebieska odcinek kontrolny, żółta aktualnie wybrany pomiar. {station && <>{station.label}. {stored ? "Strzałka P → K pokazuje zapisany kierunek robota." : "Pomarańczowy P wyznacza proponowane miejsce przodu robota. K proponuje kierunek czarnej linii wychodzącej z G, prostopadle do frontu szafki."} </>}Punkty zaproponowane automatycznie należy sprawdzić przed zapisaniem.</figcaption>
  </figure>;
}

function decimal(value: string) { return Number(value.trim().replace(",", ".")); }
function inputValues(session: Session) { return Object.fromEntries(Object.entries(session.measurements).map(([id, value]) => [id, String(value)])); }
function numberCm(value?: number | null) { return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(2)} cm` : "—"; }
const statusNames: Record<string, string> = { draft: "Szkic", provisional: "Wstępny", calibrated: "Skalibrowane z wymiarów", validated: "Sprawdzone", committed: "Zapisany", solved: "Obliczony", stale: "Wymaga ponownej kontroli", invalid: "Nie przeszedł kontroli", failed: "Nie przeszedł kontroli", blocked: "Brak danych" };
function statusName(value: string) { return statusNames[value] ?? value; }
function resultStatus(result: Result) {
  if (result.status !== "validated") return statusName(result.status);
  if (result.validation_kind === "rectangle_natural_tape") return "Sprawdzone odcinkiem i miarką";
  if (result.validation_kind === "rectangle_natural") return "Sprawdzone odcinkiem";
  if (result.validation_kind === "rectangle_tape") return "Sprawdzone miarką";
  return statusName(result.status);
}
const reasons: Record<string, string> = {
  station_scene_orientation_unconfirmed: "Potwierdź stabilne ustawienie Xiaomi i wykonaj nowe zdjęcie dywanu.",
  station_scene_unstable: "Xiaomi zgłasza aktywny patrol lub śledzenie. Wyłącz ruch kamery i wykonaj nowe zdjęcie.",
  station_outside_floor_surface: "Wskaż przód robota i kierunek wewnątrz prostokąta dywanu.",
  station_scene_in_use: "Usuń najpierw powiązane zdjęcia robotów i ustawienia robota.",
  station_in_use: "Usuń najpierw zdjęcia robota powiązane z tym ustawieniem.",
  station_calibration_incomplete: "Uzupełnij odległości, wymiary i potwierdzone zdjęcia robotów, następnie oblicz kalibrację.",
  station_device_mismatch: "Wybrane zdjęcie pochodzi z innego urządzenia. Sprawdź aktywny podgląd robota.",
  unconfirmed_points: "Potwierdź narożniki na obrazie.", missing_fit_points: "Potrzebne są wszystkie cztery narożniki.", missing_check_points: "Wykonaj nowe ujęcie kontrolne z miarką.",
  check_error_exceeded: "Błąd punktów kontrolnych przekracza limit. Sprawdź oznaczenia i zmierzone odległości.", measurement_precision_insufficient: "Dokładność pomiaru jest niewystarczająca. Sprawdź dokładność miarki i odczyty.",
  tape_outside_fit_surface: "Miarka powinna leżeć w obszarze kwalifikowanej powierzchni.", tape_not_independent: "Połóż miarkę w niezależnym miejscu, z dala od odcinka użytego do dopasowania.", tape_error_exceeded: "Błąd odcinka miarki przekracza limit. Sprawdź obie wskazane kreski i wpisaną długość.",
  missing_independent_tape: "Dopasowanie jest wstępne. Wykonaj ujęcie kontrolne z miarką.", points_passed_awaiting_independent_capture: "Potrzebne jest jeszcze osobne poprawne ujęcie kontrolne z miarką.",
  local_plane_calibrated: "Kalibracja z dwóch wymiarów prostokąta gotowa do zapisania.",
  local_plane_validated: "Dodatkowa kontrola odległości zaliczona.", natural_error_exceeded: "Błąd odcinka kontrolnego przekracza limit. Sprawdź zmierzoną długość i położenie dodatkowych punktów.", natural_points_outside_fit_surface: "Punkty kontrolne leżą poza prostokątem. Sprawdź ich położenie.", natural_measurement_inconsistent: "Odcinek kontrolny jest niespójny z wymiarami prostokąta. Sprawdź odczyty.", invalid_homography: "Punkty nie wyznaczają wiarygodnej transformacji płaszczyzny.",
  live_capture_unavailable: "Brak aktualnego obrazu tej kamery. Włącz jej podgląd w Vision, odczekaj na świeży kadr i spróbuj ponownie.", ambiguous_live_capture: "Dostępnych jest kilka strumieni tej kamery. Pozostaw jeden aktywny podgląd.",
  duplicate_capture: "Ta klatka jest już w sesji. Odczekaj na nowe ujęcie i zmień ustawienie kamery lub miarki zgodnie z instrukcją.", invalid_room_calibration_request: "Sprawdź zakresy i jednostki wpisanych danych.", verification_requires_new_capture: "Wybierz nowe ujęcie kontrolne, którego jeszcze nie było w zapisanym profilu.",
  missing_measurements: "Brakuje długości lub szerokości prostokąta. Wróć do etapu Wymiary.",
  inconsistent_floor_lengths: "Odcinki dywanu są geometrycznie niespójne. Sprawdź odczyty narożników.",
  nonrectangular_floor_requires_BD: "Dywan nie tworzy prostokąta. Zmierz również przekątną B–D.",
  inconsistent_floor_diagonal: "Przekątna B–D jest niespójna z pozostałymi odcinkami. Sprawdź pomiary.",
  inconsistent_cabinet_diagonal: "Przekątna szafki jest niespójna z szerokością i wysokością. Sprawdź pomiary.",
  cabinet_coplanarity_unconfirmed: "Potwierdź jedną wspólną płaszczyznę frontów szafki w etapie Wymiary.",
  insufficient_fit_coverage: "Narożniki zajmują za małą część kadru. Zbliż kamerę i obejmij cały wzór.",
  insufficient_check_coverage: "Punkty kontrolne obejmują za mało powierzchni. Sprawdź ich położenie.",
  invalid_landmark_order: "Sprawdź kolejność narożników i czy oznaczono właściwe punkty.",
  nonindependent_landmarks: "Co najmniej dwa zmierzone punkty mają niemal identyczne położenie. Sprawdź współrzędne.",
  nonindependent_image_landmarks: "Punkty na zdjęciu są za blisko siebie. Wskaż je dokładniej.",
  profile_revision_conflict: "W międzyczasie zmieniono kalibrację. Wróć do listy i otwórz zapisane pomiary.",
};
function reasonMessage(value?: string) {
  if (!value) return "";
  const code = Object.keys(reasons).find(key => value.includes(key));
  return code ? reasons[code] : value.replaceAll("_", " ");
}

function CaptureEditor({ request, session, capture, plane, measurement, stored, onSelectStation, busy, allowDoor, dirty, onDirty, onDiscard, onSave }: Readonly<{ request: Props["request"]; session: Session; capture: Capture; plane: Plane; measurement?: string; stored?: Station; onSelectStation: (station: Station) => void; busy: boolean; allowDoor: boolean; dirty: boolean; onDirty: () => void; onDiscard: () => void; onSave: (id: string, points: Points, tape?: Tape, region?: CabinetRegion) => void }>) {
  const [region, setRegion] = useState<CabinetRegion>(capture.cabinet_region ?? "drawers");
  const landmarks = captureLandmarks(plane, region);
  const fitLandmarks = landmarks.filter(item => item.role === "fit");
  const checkLandmarks = landmarks.filter(item => item.role === "check");
  const hasControl = !!session.measurements[controlMeasurement(plane.id)];
  const [points, setPoints] = useState<Points>(landmarkPoints(capture.points ?? {}, landmarks));
  const [selected, setSelected] = useState(fitLandmarks.find(item => !capture.points?.[item.id])?.id ??
    (hasControl ? checkLandmarks.find(item => !capture.points?.[item.id])?.id : undefined) ?? fitLandmarks[0]?.id ?? "");
  const [start, setStart] = useState<Point | undefined>(capture.tape?.start);
  const [end, setEnd] = useState<Point | undefined>(capture.tape?.end);
  const [length, setLength] = useState(capture.tape ? String(capture.tape.length_cm) : "");
  const [showTape, setShowTape] = useState(!!capture.tape);
  const readOnly = !!session.profile_id;
  const control = capture.capture_metadata?.xiaomi_control;
  const result = session.results.find(item => item.capture_id === capture.id);
  const image = useImage(request, `${endpoint}/sessions/${session.id}/captures/${capture.id}/image`);
  const overlay: Points = { ...points, ...(start ? { M1: start } : {}), ...(end ? { M2: end } : {}) };
  const lines = measurementLines(plane.id, region, session.measurements.cabinet_door_width);
  const activeLine = lines.find(line => line.id === measurement)?.id ?? lines[0]?.id;
  const stations = sceneStations(session, capture);
  const displayedStation = capture.source_id === "xiaomi" && plane.id === "floor" ? stationOverlay(points, stored) : undefined;
  const tape = start && end && length.trim() && decimal(length) >= 5 && decimal(length) <= 1000 && Math.hypot(start[0] - end[0], start[1] - end[1]) >= 8 ? { start, end, length_cm: decimal(length) } : undefined;
  const incompleteTape = !!(start || end || length.trim()) && !tape;
  function pick(point: Point) {
    if (busy) return;
    onDirty();
    if (selected === "M1") { setStart(point); setSelected("M2"); return; }
    if (selected === "M2") { setEnd(point); return; }
    const next = { ...points, [selected]: point };
    setPoints(next);
    const missing = fitLandmarks.find(item => !next[item.id]) ?? (hasControl ? checkLandmarks.find(item => !next[item.id]) : undefined);
    if (missing) setSelected(missing.id);
    else if (showTape && !start) setSelected("M1");
  }
  const current = overlay[selected];
  return <section className={styles.editor} aria-label="Potwierdzenie punktów na ujęciu">
    <div className={styles.subhead}><h3>{readOnly ? "Zapisane punkty ujęcia" : "Potwierdź punkty na zatrzymanym obrazie"}</h3><span>{dirty ? "Niezapisane zmiany" : capture.confirmed ? "Zapisane" : "Do potwierdzenia"}</span></div>
    <p><strong>{captureResolution(capture)}</strong></p>
    {capture.source_id === "xiaomi" && <div className={styles.note}><strong>{capture.xiaomi_view?.orientation_confirmed ? "Ustawienie kamery potwierdzone przez operatora" : "Brak potwierdzenia położenia kamery"}</strong><p>{control?.status === "reported" ? `Xiaomi zgłasza preset ${control.active_preset ?? "nieznany"} · patrol ${control.patrol === true ? "włączony" : control.patrol === false ? "wyłączony" : "nieznany"} · śledzenie ${control.human_tracking === true ? "włączone" : control.human_tracking === false ? "wyłączone" : "nieznane"}. Kąty kamery: niezmierzone.` : "Brak odczytu stanu sterowania Xiaomi. Znane ustawienia można podać ręcznie przed wykonaniem ujęcia."}</p></div>}
    {plane.id === "cabinet" && <label>Widoczny front szafki<select value={region} disabled={readOnly || busy} onChange={event => {
      onDirty(); setRegion(event.target.value as CabinetRegion); setPoints({}); setSelected("CA"); setStart(undefined); setEnd(undefined); setLength("");
    }}><option value="drawers">Szuflady</option>{(allowDoor || region === "right_door") && <option value="right_door">Prawe drzwiczki · ta sama wysokość</option>}</select></label>}
    {!readOnly && <p>Sprawdź, czy cztery znaczniki leżą na narożnikach prostokąta. Aby poprawić punkt, wybierz jego literę i kliknij właściwe miejsce na zdjęciu.</p>}
    {hasControl && <p>Sprawdź dokładnie {checkLandmarks.length === 1 ? "punkt kontroli" : "oba punkty kontroli"} {checkLandmarks.map(item => item.id).join(" i ")}, również te oznaczone automatycznie. Jeśli ich nie widać, usuń je i zapisz same narożniki.</p>}
    <div className={styles.pointButtons}>
      {landmarks.filter(item => item.role === "fit" || hasControl || points[item.id]).map(item => <button key={item.id} type="button" title={item.label} aria-pressed={selected === item.id} data-present={!!points[item.id]} onClick={() => setSelected(item.id)}>{item.id}{points[item.id] && <Check size={12}/>}<small>{item.role === "fit" ? "narożnik" : "kontrola · opc."}</small></button>)}
      {showTape && (["M1", "M2"] as const).map(id => <button key={id} type="button" aria-pressed={selected === id} data-present={!!overlay[id]} onClick={() => setSelected(id)}>{id}<small>miarka</small></button>)}
    </div>
    <p className={styles.selection}>Wskazywany punkt <strong>{selected}</strong> {landmarks.find(item => item.id === selected)?.label}</p>
    {image?.data ? <Picture image={image.data} width={capture.width} height={capture.height} points={{ ...overlay, ...(displayedStation ? { P: displayedStation.position, K: displayedStation.heading } : {}) }} selected={selected} support={result?.status === "validated" || result?.status === "calibrated" ? result.support_px : undefined} segment={start && end ? ["M1", "M2"] : undefined} measurementLines={lines} activeMeasurement={activeLine} direction={displayedStation ? [displayedStation.position, displayedStation.heading] : undefined} description={readOnly ? `Zapisany kadr ${capture.source_id}` : `Zatrzymany kadr ${capture.source_id}, kliknij punkt ${selected}`} onPick={readOnly || busy ? undefined : pick}/>
      : <p role="status">{image?.failed ? "Brak dostępu do zachowanego obrazu." : "Wczytywanie zatrzymanego obrazu…"}</p>}
    {current && !readOnly && <div className={styles.row}><button type="button" disabled={busy} onClick={() => {
      onDirty();
      if (selected === "M1") setStart(undefined);
      else if (selected === "M2") setEnd(undefined);
      else setPoints(previous => Object.fromEntries(Object.entries(previous).filter(([id]) => id !== selected)));
    }}>Usuń oznaczenie {selected}</button></div>}
    {!readOnly && checkLandmarks.some(item => points[item.id]) && <button type="button" disabled={busy} onClick={() => {
      onDirty(); setPoints(previous => landmarkPoints(previous, fitLandmarks)); setSelected(fitLandmarks[0]?.id ?? "");
    }}>Pomiń punkty kontroli</button>}
    {!readOnly && <button type="button" aria-expanded={showTape} disabled={busy} onClick={() => {
      onDirty();
      if (showTape) { setStart(undefined); setEnd(undefined); setLength(""); setSelected(landmarks[0]?.id ?? ""); }
      else setSelected("M1");
      setShowTape(!showTape);
    }}>{showTape ? "Pomiń miarkę" : "Dodaj miarkę (opcjonalnie)"}</button>}
    {showTape && <><label className={styles.tape}>Miarka · odległość pomiędzy kreskami M1 i M2 <span><input inputMode="decimal" value={length} readOnly={readOnly || busy} onChange={event => { onDirty(); setLength(event.target.value); }} placeholder="np. 50"/> cm</span></label>
      <p>Miarka powinna leżeć wewnątrz prostokąta. Kliknij dwie widoczne kreski i wpisz odległość między nimi w cm.</p>
      {!readOnly && incompleteTape && <p className={styles.note}>Odcinek powinien mieć 5–1000 cm. Wskaż dwie kreski oddalone od siebie na obrazie przynajmniej o 8 px.</p>}</>}
    <div className={styles.row}>{!readOnly && <button type="button" className={styles.primary} disabled={busy || !image?.data || !fitLandmarks.every(item => points[item.id]) || incompleteTape} onClick={() => onSave(capture.id, points, tape, plane.id === "cabinet" ? region : undefined)}><Check size={16}/> Potwierdź i zapisz punkty</button>}<small>{Object.keys(corners(points)).length} / 4 narożniki{hasControl && ` · ${checkLandmarks.filter(item => points[item.id]).length}/${checkLandmarks.length} punkty kontroli`}</small></div>
    {dirty && <div className={styles.note}><p>Zapisz poprawki lub je odrzuć przed zmianą ujęcia i obliczeniem kalibracji.</p><button type="button" disabled={busy} onClick={onDiscard}>Odrzuć niezapisane zmiany</button></div>}
    {(stations.length > 1 || (!stored && stations.length > 0)) && <label>Zapisane ustawienie robota<select value={stored?.id ?? ""} onChange={event => {
      const station = stations.find(item => item.id === event.target.value);
      if (station) onSelectStation(station);
    }}>{!stored && <option value="" disabled>Sugerowane ustawienie</option>}{stations.map((item, index) => <option key={item.id} value={item.id}>{sourceLabel(item.source_id)} · pozycja {index + 1}</option>)}</select></label>}
    {image?.data && displayedStation && <div className={styles.note}><p><strong>{stored ? displayedStation.label : `Sugerowany P · ${displayedStation.label}`}.</strong> {stored ? "P i K pokazują zachowane stanowisko referencyjne robota." : "Ustaw środek przedniej krawędzi robota w P, a K wskaż wzdłuż czarnej linii wychodzącej z G, prostopadle do frontu szafki. Sprawdź oba punkty w etapie ustawienia robotów."}</p>{readOnly && stored && <StationCoordinates station={stored}/>}</div>}
  </section>;
}

type StationInput = Omit<Station, "id" | "status" | "position_cm" | "heading_deg"> & { id?: string };
type StationActions = {
  onFormDirty: (value: boolean) => void;
  onSave: (value: StationInput, selected: (id: string) => void) => void;
  onDelete: (station: Station) => void;
  onAcquire: (station: Station) => void;
  onSelectCapture: (id: string) => void;
};
function StationForm({ request, session, station, scenes, available, busy, onSave, onDelete, onAcquire, onSelectCapture, selected, onFormDirty }: Readonly<StationActions & {
  request: Props["request"]; session: Session; station?: Station; scenes: Capture[]; available: string[]; busy: boolean; selected: (id: string) => void;
}>) {
  const [robot, setRobot] = useState<RobotSource>(station?.source_id ?? (available.includes("rider") ? "rider" : available.includes("loona") ? "loona" : "rider"));
  const [sceneId, setSceneId] = useState(station?.scene_capture_id ?? scenes[0]?.id ?? "");
  const scene = scenes.find(item => item.id === sceneId) ?? session.captures.find(item => item.id === sceneId);
  const suggested = scene ? stationSuggestion(scene.points) : undefined;
  const [position, setPosition] = useState<Point | undefined>(station?.position ?? suggested?.position);
  const [heading, setHeading] = useState<Point | undefined>(station?.heading ?? suggested?.heading);
  const [target, setTarget] = useState<"position" | "heading">("position");
  const [distance, setDistance] = useState(String(station?.cabinet_distance_cm ?? ""));
  const [pickError, setPickError] = useState("");
  const linked = session.captures.filter(item => item.station_id === station?.id && station);
  const saved = !!session.profile_id;
  const placementLocked = linked.length > 0 || saved;
  const distanceValue = distance.trim() ? decimal(distance) : null;
  const dirty = !station || station.source_id !== robot || station.scene_capture_id !== sceneId ||
    JSON.stringify(station.position) !== JSON.stringify(position) || JSON.stringify(station.heading) !== JSON.stringify(heading) ||
    station.cabinet_distance_cm !== distanceValue;
  const formSnapshot = JSON.stringify([robot, sceneId, position, heading, distance.trim()]);
  const initialSnapshot = useRef(formSnapshot);
  const unsaved = !saved && (station ? dirty : formSnapshot !== initialSnapshot.current);
  useEffect(() => onFormDirty(unsaved), [onFormDirty, unsaved]);
  useEffect(() => () => onFormDirty(false), [onFormDirty]);
  const image = useImage(request, scene ? `${endpoint}/sessions/${session.id}/captures/${scene.id}/image` : undefined);
  const polygon = scene ? floorPolygon(scene.points) : [];
  const markers: Points = { ...corners(scene?.points ?? {}), ...(position ? { P: position } : {}), ...(heading ? { K: heading } : {}) };
  const validDistance = distanceValue === null || (Number.isFinite(distanceValue) && distanceValue > 0 && distanceValue <= 10000);
  const validPlacement = !!position && !!heading && insideFloor(position, polygon) && insideFloor(heading, polygon) && Math.hypot(position[0] - heading[0], position[1] - heading[1]) >= 8;
  const canCapture = !!station && !dirty && !!scene && !!guideScene(scene);
  function choose(point: Point) {
    if (!insideFloor(point, polygon)) { setPickError("Wskaż miejsce wewnątrz jasnego prostokąta dywanu."); return; }
    if (target === "heading" && position && Math.hypot(point[0] - position[0], point[1] - position[1]) < 8) { setPickError("Wskaż punkt K dalej od P, na linii kierunku ku szafce."); return; }
    setPickError("");
    if (target === "position") { setPosition(point); setHeading(headingSuggestion(point, polygon)); setTarget("heading"); } else setHeading(point);
  }
  return <section className={styles.guideForm} aria-label="Ustawienie robota">
    <div className={styles.fields}>
      <label>Robot<select value={robot} disabled={placementLocked || busy} onChange={event => setRobot(event.target.value as RobotSource)}>
        {(["rider", "loona"] as const).map(id => <option key={id} value={id}>{sourceLabel(id)} · {available.includes(id) ? "jest obraz" : "brak obrazu"}</option>)}
      </select></label>
      <label>Zdjęcie sceny Xiaomi<select value={sceneId} disabled={placementLocked || busy} onChange={event => {
        const nextScene = scenes.find(item => item.id === event.target.value);
        const next = nextScene ? stationSuggestion(nextScene.points) : undefined;
        setSceneId(event.target.value); setPosition(next?.position); setHeading(next?.heading); setTarget("position"); setPickError("");
      }}>
        {!scene && <option value="">Wybierz zdjęcie</option>}{scene && !scenes.includes(scene) && <option value={scene.id}>Zapisane zdjęcie · wymaga ponownego potwierdzenia</option>}
        {scenes.map((item, index) => <option key={item.id} value={item.id}>Dywan · ujęcie {index + 1}{item.xiaomi_view?.preset_name ? ` · ${item.xiaomi_view.preset_name}` : ""}</option>)}
      </select></label>
    </div>
    {scene && <>
      <p>{saved ? "P pokazuje zapisany rzut środka przedniej krawędzi robota na podłogę. K wyznacza zapisany kierunek." : "Wskaż na zdjęciu punkt P, w którym będzie środek przedniej krawędzi robota rzutowany na podłogę. Wskaż punkt K wzdłuż czarnej linii wychodzącej z G, prostopadle do frontu szafki. Oba punkty muszą leżeć na dywanie."}</p>
      {!placementLocked && <div className={styles.row}>
        <button type="button" aria-pressed={target === "position"} onClick={() => setTarget("position")}>P · przód robota {position && "✓"}</button>
        <button type="button" aria-pressed={target === "heading"} disabled={!position} onClick={() => setTarget("heading")}>K · kierunek wzdłuż linii {heading && "✓"}</button>
        {suggested && <button type="button" onClick={() => { setPosition(suggested.position); setHeading(suggested.heading); setTarget("heading"); setPickError(""); }}>Użyj sugerowanego punktu</button>}
      </div>}
      {image?.data ? <Picture image={image.data} width={scene.width} height={scene.height} points={{ ...markers, ...(scene.points.E ? { E: scene.points.E } : {}), ...(scene.points.G ? { G: scene.points.G } : {}) }} selected={target === "position" ? "P" : "K"} measurementLines={measurementLines("floor")} support={polygon} direction={position && heading ? [position, heading] : undefined} onPick={placementLocked ? undefined : choose} description="Zdjęcie Xiaomi do wyznaczenia przodu robota i kierunku na szafkę"/>
        : <p role="status">{image?.failed ? "Brak zachowanego zdjęcia Xiaomi." : "Wczytywanie zdjęcia sceny…"}</p>}
      {suggested && !placementLocked && <small>Proponowany punkt P · {suggested.label}. K proponuje kierunek równoległy do A→B w płaszczyźnie podłogi. Sprawdź go względem czarnej linii wychodzącej z G i frontu szafki. Popraw P lub K zgodnie z rzeczywistym ustawieniem.</small>}
      {pickError && <p role="alert" className={styles.error}>{pickError}</p>}
    </>}
    {saved && station ? <div className={styles.note}><strong>Stanowisko referencyjne</strong>{scene?.points.G && station.position[0] === scene.points.G[0] && station.position[1] === scene.points.G[1] && <p>P · punkt G</p>}<StationCoordinates station={station}/></div> : <div className={styles.note}><strong>Ustaw robota ręcznie</strong><p>Umieść środek przodu robota dokładnie w miejscu P, skieruj przód wzdłuż strzałki P → K. Przy nowym ustawieniu sprawdź czarną linię wychodzącą z G i prostopadłość do frontu szafki. Zmierz po podłodze prostą odległość od P prostopadle do płaszczyzny frontu szafki. Po ustawieniu zachowaj tę samą pozycję do wykonania zdjęcia.</p></div>}
    <label>Odległość od P do frontu szafki (cm)<input inputMode="decimal" readOnly={saved} value={distance} placeholder="Można wpisać po zdjęciu" onChange={event => setDistance(event.target.value)}/></label>
    {!validDistance && <p className={styles.note}>Wpisz dodatnią odległość w cm.</p>}
    {placementLocked && !saved && <small>Położenie jest powiązane ze zdjęciami. Aby je zmienić, najpierw usuń powiązane ujęcia lub dodaj nowe ustawienie.</small>}
    {station && <p role="status"><strong>{stationStatus(station)}</strong></p>}
    <div className={styles.row}>
      {!saved && <button type="button" className={styles.primary} disabled={busy || !scene || !validPlacement || !validDistance || !dirty} onClick={() => onSave({ ...(station ? { id: station.id } : {}), source_id: robot, scene_capture_id: sceneId, position: position!, heading: heading!, cabinet_distance_cm: distanceValue }, selected)}>{station ? "Zapisz poprawki ustawienia" : "Zapisz ustawienie robota"}</button>}
      {!saved && station && <button type="button" className={styles.danger} disabled={busy || !!linked.length} onClick={() => onDelete(station)}>Usuń ustawienie</button>}
    </div>
    <h3>Zdjęcie referencyjne robota</h3>
    <p>{saved ? "Zachowane zdjęcia kamery robota powiązane z tym stanowiskiem." : <>{available.includes(robot) ? `Podgląd ${sourceLabel(robot)} dostępny w Vision.` : `Brak obrazu ${sourceLabel(robot)} w aktualnym podglądzie. Włącz jego transmisję w zakładce Na żywo i wróć tutaj.`} Uchwyć cały prostokątny front szafki i potwierdź cztery narożniki na zatrzymanym obrazie.</>}</p>
    {(!session.measurements.cabinet_width || !session.measurements.cabinet_height) && <p className={styles.note}>Po wykonaniu zdjęcia uzupełnij wspólną szerokość i wysokość szafki w panelu pomiarów.</p>}
    {!saved && <button type="button" className={styles.primary} disabled={busy || !canCapture || !available.includes(robot)} onClick={() => station && onAcquire(station)}><Camera size={17}/> Zrób zdjęcie referencyjne</button>}
    {linked.map((item, index) => <button type="button" key={item.id} disabled={busy} onClick={() => onSelectCapture(item.id)}>Zdjęcie {index + 1} · {item.confirmed ? "potwierdzone" : "oznacz narożniki"}</button>)}
  </section>;
}
function StationPanel({ session, activeCapture, formDirty, ...props }: Readonly<StationActions & { request: Props["request"]; session: Session; available: string[]; busy: boolean; activeCapture?: Capture; formDirty: boolean }>) {
  const stations = session.stations ?? [];
  const [selectedId, setSelectedId] = useState(activeCapture?.station_id ?? stations[0]?.id ?? "");
  const station = stations.find(item => item.id === selectedId);
  const scenes = session.captures.filter(guideScene);
  function chooseStation(id: string) {
    if (id !== selectedId && (!formDirty || window.confirm("Odrzucić niezapisane zmiany ustawienia robota?"))) setSelectedId(id);
  }
  return <section className={styles.box}>
    <h3>{session.profile_id ? "Zapisane stanowiska referencyjne robotów" : "Ustaw Ridera lub Loonę"}</h3>
    {!scenes.length && <p className={styles.note}>Najpierw w etapie Scena Xiaomi zatrzymaj obraz dywanu, potwierdź ustawienie kamery i zapisz cztery narożniki.</p>}
    {!!stations.length && <div className={styles.row}>
      {stations.map((item, index) => <button type="button" key={item.id} disabled={props.busy} aria-pressed={item.id === selectedId} onClick={() => chooseStation(item.id)}>{sourceLabel(item.source_id)} · pozycja {index + 1}</button>)}
      {!session.profile_id && <button type="button" disabled={props.busy} aria-pressed={!station} onClick={() => chooseStation("")}>Dodaj ustawienie</button>}
    </div>}
    {(scenes.length > 0 || station) && <StationForm key={station?.id ?? "new"} {...props} session={session} station={station} scenes={scenes} selected={setSelectedId}/>}
  </section>;
}

export function RoomCalibration({ request, frames, roomScope, onDirty }: Readonly<Props>) {
  const [templates, setTemplates] = useState<Template[]>([]);
  const [rooms, setRooms] = useState<RoomOption[]>([]);
  const [drafts, setDrafts] = useState<Session[]>([]);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [templateId, setTemplateId] = useState("");
  const [session, setSession] = useState<Session>();
  const [values, setValues] = useState<Record<string, string>>({});
  const [roomId, setRoomId] = useState("salon");
  const [roomIndex, setRoomIndex] = useState(0);
  const [stage, setStage] = useState(0);
  const [planeId, setPlaneId] = useState("");
  const [measurement, setMeasurement] = useState<string>();
  const [sourceIndex, setSourceIndex] = useState(0);
  const [captureId, setCaptureId] = useState("");
  const [view, setView] = useState<XiaomiInputs>(emptyView);
  const [available, setAvailable] = useState<string[]>([]);
  const [xiaomiDevices, setXiaomiDevices] = useState<string[]>([]);
  const [xiaomiDevice, setXiaomiDevice] = useState("");
  const [referenceRobot, setReferenceRobot] = useState<RobotSource | "">("");
  const [referenceStationId, setReferenceStationId] = useState("");
  const [busy, setBusy] = useState(false);
  const [editorDirty, setEditorDirty] = useState(false);
  const [stationDirty, setStationDirty] = useState(false);
  const [editorVersion, setEditorVersion] = useState(0);
  const navigationBusy = busy || editorDirty;
  const [error, setError] = useState("");
  const [loaded, setLoaded] = useState(false);
  const lock = useRef(false);
  const template = templates.find(item => item.id === (session?.template_id ?? templateId));
  const plane = template?.planes.find(item => item.id === planeId) ?? template?.planes[0];
  const source = sources[sourceIndex];
  const capture = session?.captures.find(item => item.id === captureId);
  const capturePlane = template?.planes.find(item => item.id === capture?.plane_id);
  const saved = !!session?.profile_id;
  const activeDrafts = drafts.filter(item => !item.profile_id);
  const latestProfiles = profiles.filter(profile => !profiles.some(other => sameCalibration(profile, other) && other.revision > profile.revision));
  const allDimensions = template?.measurements.filter(item => item.id in dimensionLabels) ?? [];
  const allowDoor = allDimensions.some(item => item.id === "cabinet_door_width");
  const displayDimensions: Measurement[] = allowDoor ? allDimensions : [...allDimensions, {
    id: "cabinet_door_width", label: dimensionLabels.cabinet_door_width, required: false, plane_id: "cabinet",
  }];
  const sceneReady = session?.captures.some(guideScene);
  const freshCaptures = session?.captures.filter(item => item.source_id === "xiaomi" ? item.xiaomi_view?.orientation_confirmed : item.station_id || !["rider", "loona"].includes(item.source_id)) ?? [];
  const dimensionsDirty = !!session && !saved && allDimensions.some(({id}) =>
    (values[id]?.trim() ? decimal(values[id]) : undefined) !== session.measurements[id]);
  const viewDirty = !!session && !saved && JSON.stringify(view) !== JSON.stringify(xiaomiInputs(session.captures.filter(item => item.source_id === "xiaomi" && item.xiaomi_view).at(-1)?.xiaomi_view));
  const unsaved = editorDirty || dimensionsDirty || stationDirty || viewDirty || busy;
  useEffect(() => onDirty?.(unsaved), [unsaved, onDirty]);
  useEffect(() => () => onDirty?.(false), [onDirty]);
  useEffect(() => {
    function update() {
      const current = [...new Set((frames.current ?? []).filter(frame => frame.origin === "upload" && frame.images?.rgb).map(frame => frame.source_id))].sort();
      setAvailable(previous => previous.join(",") === current.join(",") ? previous : current);
      const devices = [...new Set((frames.current ?? []).filter(frame => frame.source_id === "xiaomi" && frame.origin === "upload" && frame.images?.rgb && frame.frame_ref).map(frame => frame.frame_ref!.device_id))].sort();
      setXiaomiDevices(previous => previous.join(",") === devices.join(",") ? previous : devices);
    }
    update();
    const timer = setInterval(update, 1000);
    return () => clearInterval(timer);
  }, [frames]);

  function sameCalibration(a: Pick<Profile, "room_id" | "room" | "template_id">, b: Pick<Profile, "room_id" | "room" | "template_id">) {
    return a.room_id === b.room_id && a.template_id === b.template_id &&
      a.room?.building_id === b.room?.building_id && a.room?.level_id === b.room?.level_id;
  }
  function roomLabel(item: Pick<Session, "room_id" | "room">) {
    return rooms.find(option => option.room.room_id === item.room_id && (!item.room || (
      option.room.building_id === item.room.building_id && option.room.level_id === item.room.level_id
    )))?.label ?? item.room_id;
  }

  async function act(action: () => Promise<void>) {
    if (lock.current) return;
    lock.current = true; setBusy(true); setError("");
    try { await action(); } catch (issue) {
      const message = issue instanceof Error ? issue.message : "Operacja nie powiodła się. Sprawdź dane i spróbuj ponownie.";
      setError(reasonMessage(message));
    } finally { lock.current = false; setBusy(false); }
  }

  useEffect(() => {
    const controller = new AbortController();
    const options = { cache: "no-store" as const, signal: controller.signal };
    void Promise.all([
      request<{ templates: Template[]; rooms?: RoomOption[] }>(endpoint + "/templates", options),
      request<{ sessions: Session[] }>(endpoint + "/sessions", options),
      request<{ profiles: Profile[] }>(endpoint + "/profiles", options),
    ]).then(([catalog, saved, published]) => {
      if (controller.signal.aborted) return;
      setTemplates(catalog.templates); setTemplateId(catalog.templates[0]?.id ?? "");
      const availableRooms = (catalog.rooms ?? []).filter(option => matchesRoomScope(roomScope, option));
      setRooms(availableRooms);
      const salon = availableRooms.findIndex(item => /salon/i.test(item.label));
      setRoomIndex(Math.max(0, salon));
      const matchesScope = (item: {room?: RoomRef | null}) => matchesRoomScope(roomScope, item);
      setDrafts(saved.sessions.filter(matchesScope)); setProfiles(published.profiles.filter(matchesScope)); setLoaded(true);
    }).catch(() => { if (!controller.signal.aborted) { setError("Nie udało się odczytać sesji kalibracji. Odśwież panel."); setLoaded(true); } });
    return () => controller.abort();
  }, [request, roomScope?.building, roomScope?.level, roomScope?.room]);

  function open(next: Session) {
    const recentScene = next.captures.filter(item => item.source_id === "xiaomi" && item.plane_id === "floor").at(-1);
    setSession(next); setValues(inputValues(next));
    setCaptureId(!next.profile_id && !next.stations?.length ? recentScene?.id ?? "" : ""); setMeasurement(undefined); setReferenceRobot(""); setReferenceStationId("");
    setView(xiaomiInputs(next.captures.filter(item => item.source_id === "xiaomi" && item.xiaomi_view).at(-1)?.xiaomi_view));
    setStage(next.profile_id ? 3 : next.stations?.length ? 2 : 1); setPlaneId("floor"); setSourceIndex(0);
  }
  async function resume(id: string) {
    let next = await request<Session>(`${endpoint}/sessions/${id}`);
    if (!next.profile_id && !next.rectangle_mode) next = await request<Session>(`${endpoint}/sessions/${id}/measurements`, send("PATCH", { rectangle_mode: true }));
    setDrafts(previous => [next, ...previous.filter(item => item.id !== next.id)]);
    open(next);
  }
  async function deleteSession(item: Session) {
    if (item.profile_id || !window.confirm("Usunąć ten szkic razem z jego ujęciami?")) return;
    await request<{ deleted: string }>(`${endpoint}/sessions/${item.id}`, { method: "DELETE" });
    setDrafts(previous => previous.filter(previous => previous.id !== item.id));
    if (session?.id === item.id) setSession(undefined);
  }
  async function deleteCapture(id: string) {
    if (!session || saved || !window.confirm("Usunąć to ujęcie?")) return;
    const updated = await request<Session>(`${endpoint}/sessions/${session.id}/captures/${id}`, { method: "DELETE" });
    setSession(updated);
    setDrafts(previous => [updated, ...previous.filter(item => item.id !== updated.id)]);
    if (captureId === id) setCaptureId("");
  }
  async function patchSession(path: string, method: "POST" | "PATCH", body: object) {
    if (!session) throw Error("Brak sesji.");
    const next = await request<Session>(`${endpoint}/sessions/${session.id}/${path}`, send(method, body));
    setSession(next);
    setDrafts(previous => [next, ...previous.filter(item => item.id !== next.id)]);
    return next;
  }
  async function storeDimensions() {
      const measured = Object.fromEntries(allDimensions.filter(field => values[field.id]?.trim()).map(field => [field.id, decimal(values[field.id])]));
      if (Object.values(measured).some(value => !Number.isFinite(value))) throw Error("Wpisz poprawne liczby w centymetrach.");
      for (const field of allDimensions) {
        const value = measured[field.id];
        if (value === undefined) continue;
        if (value > 10000 || value < 0 || (value === 0 && field.id !== "cabinet_base_height")) throw Error(`Wpisz poprawny dodatni wymiar „${dimensionLabels[field.id]}” w cm.`);
      }
      const remove = allDimensions.map(field => field.id).filter(id => session?.measurements[id] !== undefined && measured[id] === undefined);
      if (!remove.length && Object.entries(measured).every(([id, value]) => session?.measurements[id] === value)) return;
      const updated = await patchSession("measurements", "PATCH", { values: measured, ...(remove.length ? { remove } : {}), rectangle_mode: true });
      setValues(inputValues(updated));
  }
  function saveDimensions(next?: number) {
    if (next !== undefined && next !== stage && stationDirty && !window.confirm("Odrzucić niezapisane zmiany ustawienia robota?")) return;
    void act(async () => {
      await storeDimensions();
      if (next !== undefined) setStage(next);
    });
  }
  function clearDimensions() {
    if (!session || saved || !window.confirm("Usunąć wszystkie zapisane wymiary z tego szkicu?")) return;
    void act(async () => {
      const updated = await patchSession("measurements", "PATCH", { values: {}, remove: Object.keys(session.measurements), rectangle_mode: true });
      setValues(inputValues(updated));
    });
  }
  async function captureFrame(station?: Station) {
    if (!plane && !station) return;
    const chosenSource = station?.source_id ?? source.id;
    const modality = station ? "rgb" : source.modality;
    const chosenPlane = station ? "cabinet" : plane!.id;
    const candidates = modality === "rgb" ? (frames.current ?? []).filter(frame => frame.source_id === chosenSource && frame.origin === "upload" && frame.images?.rgb) : [];
    const distinct = new Map<string, Frame>();
    for (const frame of candidates) {
      const key = frame.frame_ref?.session_id ?? frame.session_id;
      const previous = distinct.get(key);
      if (!previous || frame.sequence >= previous.sequence) distinct.set(key, frame);
    }
    let nativeFrame: FrameRef | undefined;
    if (chosenSource === "xiaomi") {
      const byDevice = new Map<string, Frame>();
      for (const candidate of candidates) {
        if (!candidate.frame_ref) continue;
        const previous = byDevice.get(candidate.frame_ref.device_id);
        if (!previous || previous.sequence <= candidate.sequence) byDevice.set(candidate.frame_ref.device_id, candidate);
      }
      const chosenDevice = byDevice.size === 1 ? byDevice.keys().next().value : xiaomiDevice;
      if (byDevice.size > 1 && (!chosenDevice || !byDevice.has(chosenDevice))) throw Error("Wybierz urządzenie Xiaomi z dostępnych kamer.");
      nativeFrame = chosenDevice ? byDevice.get(chosenDevice)?.frame_ref : undefined;
    }
    if (chosenSource !== "xiaomi" && distinct.size > 1) throw Error("Włącz tylko jedno aktywne ujęcie dla wybranej kamery w podglądzie Vision.");
    const frame_ref = distinct.values().next().value?.frame_ref as FrameRef | undefined;
    const next = await patchSession("captures", "POST", { source_id: chosenSource, modality, plane_id: chosenPlane, role: "fit", ...(chosenSource === "xiaomi" ? (nativeFrame ? { frame_ref: nativeFrame } : {}) : (frame_ref ? { frame_ref } : {})), ...(station ? { station_id: station.id } : {}), ...(chosenSource === "xiaomi" ? { native_resolution: true, xiaomi_view: xiaomiView(view) } : {}) });
    const added = next.captures.find(item => !session?.captures.some(previous => previous.id === item.id));
    if (added) {
      setCaptureId(added.id); setPlaneId(added.plane_id); setMeasurement(undefined);
      if (added.source_id === "xiaomi") setView(xiaomiInputs(added.xiaomi_view));
    }
  }
  function acquire(station?: Station) {
    void act(() => captureFrame(station));
  }
  function acquireAtSuggestedPoint(scene: Capture, robot: RobotSource) {
    void act(async () => {
      const suggested = stationSuggestion(scene.points);
      if (!guideScene(scene) || !session) throw Error("Potwierdź cztery narożniki dywanu przed zdjęciem robota.");
      let station = selectedSceneStation(session, scene, robot, referenceStationId);
      if (!station && !suggested) throw Error("Wskaż ustawienie robota na dywanie.");
      await storeDimensions();
      if (!station && suggested) {
        const next = await patchSession("stations", "PATCH", { source_id: robot, scene_capture_id: scene.id, position: suggested.position, heading: suggested.heading, cabinet_distance_cm: null });
        station = next.stations?.find(item => !session.stations?.some(previous => previous.id === item.id));
      }
      if (!station) throw Error("Nie udało się zapisać ustawienia robota.");
      await captureFrame(station);
      setStage(2);
    });
  }
  function saveStation(value: StationInput, selected: (id: string) => void) {
    void act(async () => {
      const next = await patchSession("stations", "PATCH", value);
      const station = next.stations?.find(item => item.id === value.id) ?? next.stations?.find(item => !session?.stations?.some(previous => previous.id === item.id));
      if (station) selected(station.id);
    });
  }
  function deleteStation(station: Station) {
    if (!session || saved || !window.confirm("Usunąć to ustawienie robota?")) return;
    void act(async () => {
      const next = await request<Session>(`${endpoint}/sessions/${session.id}/stations/${station.id}`, { method: "DELETE" });
      setSession(next); setDrafts(previous => [next, ...previous.filter(item => item.id !== next.id)]);
    });
  }
  async function exportMeasurements(profile: Profile) {
    const data = await request<unknown>(api + "/missions/calibration-measurements", send("POST", { profile_id: profile.id, revision: profile.revision }));
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    const link = document.createElement("a"); link.href = url; link.download = `pomiary-${profile.room_id}.json`; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function createSession(id: string, room: string, reference?: RoomRef | null) {
    const existing = activeDrafts.find(item => sameCalibration(item, { template_id: id, room_id: room, room: reference }));
    if (existing) { await resume(existing.id); return; }
    const created = await request<Session>(endpoint + "/sessions", send("POST", { template_id: id, room_id: room, rectangle_mode: true, ...(reference ? { room: reference } : {}) }));
    setDrafts(previous => [created, ...previous]); open(created);
  }

  function renderDimensions(target: Plane) {
    const photo = freshCaptures.find(item => item.id === captureId && item.plane_id === target.id) ?? freshCaptures.filter(item => item.plane_id === target.id).at(-1);
    const stored = selectedSceneStation(session!, photo, referenceRobot, referenceStationId);
    const suggested = photo?.source_id === "xiaomi" && target.id === "floor" ? stationSuggestion(photo.points) : undefined;
    const rightDoor = photo?.cabinet_region === "right_door";
    const fields = displayDimensions.filter(item => item.plane_id === target.id || !item.plane_id);
    const required = fields.filter(item => item.required !== false || (rightDoor && item.id === "cabinet_door_width"));
    if (!photo && stage !== 0) return null;
    return <section className={styles.box}>
      <h3>{target.label} · wspólne wymiary w cm</h3>
      <p className={styles.note}>{required.filter(field => values[field.id]?.trim()).length}/{required.length} wymaganych wymiarów. {target.id === "cabinet" ? "Wysokość jest wspólna dla szuflad i prawych drzwiczek. Obie szerokości zapisz osobno." : "Zmierz dwa boki raz, dla wszystkich kamer."}</p>
      <MeasurementPhoto request={request} session={session!} plane={target} capture={photo} measurement={measurement ?? fields[0]?.id} stored={stored}/>
      {!saved && target.id === "floor" && photo?.source_id === "xiaomi" && (suggested || sceneStations(session!, photo).length > 0) && <section className={styles.guideForm} aria-label="Zdjęcie robota w punkcie P">
        <h3>Robot w punkcie P</h3>
        <label>Wybierz robota<select value={referenceRobot} disabled={navigationBusy} onChange={event => { setReferenceRobot(event.target.value as RobotSource | ""); setReferenceStationId(""); }}>
          <option value="">Wybierz urządzenie</option>
          {(["rider", "loona"] as const).map(id => <option key={id} value={id}>{sourceLabel(id)} · {available.includes(id) ? "jest obraz" : "brak obrazu"}</option>)}
        </select></label>
        <p>Ustaw przód robota{referenceRobot && " (" + sourceLabel(referenceRobot) + ")"} w pomarańczowym punkcie P i skieruj go wzdłuż strzałki P → K. Przy nowym ustawieniu sprawdź czarną linię wychodzącą z G, prostopadle do frontu szafki. Przycisk zapisze zdjęcie z kamery robota i jego ustawienie.</p>
        {!guideScene(photo) && <small>Najpierw potwierdź narożniki dywanu i ustawienie Xiaomi.</small>}
        {referenceRobot && !available.includes(referenceRobot) && <small>Włącz podgląd {sourceLabel(referenceRobot)} w Vision (Na żywo), a następnie wróć do tego formularza.</small>}
        <button type="button" className={styles.primary} disabled={navigationBusy || !referenceRobot || !available.includes(referenceRobot) || !guideScene(photo) || (!suggested && !stored)} onClick={() => referenceRobot && acquireAtSuggestedPoint(photo, referenceRobot)}><Camera size={17}/> Zrób zdjęcie referencyjne robota{referenceRobot && " · " + sourceLabel(referenceRobot)}</button>
      </section>}
      <div className={styles.measurements}>{fields.map(field => {
        const doorField = field.id === "cabinet_door_width";
        const readOnly = saved || editorDirty || (doorField && !allowDoor);
        return <div key={field.id} className={styles.listItem}>
          <label className={measurement === field.id ? styles.activeField : undefined}>
            <span><strong>{dimensionLabels[field.id]}</strong>{doorField ? <small>{rightDoor ? "Wymiar prawego frontu" : "Dla ujęć prawych drzwiczek"}</small> : field.required === false && <small>Zalecane · opcjonalne</small>}</span><span className={styles.unit}><input value={values[field.id] ?? ""} readOnly={readOnly} inputMode="decimal" placeholder="cm" onFocus={() => {
              setMeasurement(field.id);
              if (doorField || field.id === "cabinet_width") {
                const matching = freshCaptures.find(item => item.plane_id === "cabinet" && (item.cabinet_region === "right_door") === doorField);
                if (matching && !editorDirty) setCaptureId(matching.id);
              }
            }} onChange={event => setValues(previous => ({ ...previous, [field.id]: event.target.value }))}/> cm</span>
            {doorField && !saved && !allowDoor && <small>Edycja dostępna po restarcie API.</small>}
          </label>{!readOnly && <button type="button" className={styles.danger} disabled={navigationBusy || !values[field.id]?.trim()} aria-label={`Wyczyść ${dimensionLabels[field.id]}`} onClick={() => setValues(previous => ({ ...previous, [field.id]: "" }))}>Wyczyść</button>}
        </div>;
      })}</div>
      {!saved && <button type="button" disabled={navigationBusy} onClick={() => saveDimensions()}>Zapisz wymiary</button>}
    </section>;
  }
  function renderCaptureList() {
    return <section className={styles.box}><h3>Ujęcia w sesji · {session!.captures.length}</h3>
      {!session!.captures.length && <p>Zacznij od Xiaomi. Ustaw szeroki kadr i zatrzymaj obraz dywanu.</p>}
      {session!.captures.map(item => <div key={item.id} className={styles.listItem}>
        <button type="button" disabled={navigationBusy} aria-pressed={captureId === item.id} className={styles.sessionButton} onClick={() => { setCaptureId(item.id); setPlaneId(item.plane_id); setMeasurement(undefined); }}><strong>{sourceLabel(item.source_id, item.modality)} · {template?.planes.find(itemPlane => itemPlane.id === item.plane_id)?.label ?? item.plane_id}{item.cabinet_region === "right_door" && " · prawe drzwiczki"}</strong><small>{captureResolution(item)}{item.capture_metadata?.device_identity === "packet_device" && item.device_id && " · urządzenie " + item.device_id}</small><small>{Object.keys(corners(item.points ?? {})).length}/4 narożniki · {item.confirmed ? "potwierdzone" : "do sprawdzenia"}{item.source_id === "xiaomi" && !item.xiaomi_view?.orientation_confirmed && " · brak potwierdzenia kamery"}{item.station_id && " · ustawienie robota"}</small></button>
        {!saved && <button type="button" className={styles.danger} disabled={navigationBusy || !!session!.stations?.some(station => station.scene_capture_id === item.id)} onClick={() => void act(() => deleteCapture(item.id))}>Usuń ujęcie</button>}
      </div>)}
      <p className={styles.note}>Powtórz ujęcie, jeśli kamera lub robot zmieniły położenie. Zdjęcia sceny powiązane z robotem można usunąć po usunięciu jego ustawienia.</p>
    </section>;
  }
  function renderSelectedCapture() {
    return capture && capturePlane && <CaptureEditor key={`${capture.id}-${capture.confirmed}-${editorVersion}`} request={request} session={session!} capture={capture} plane={capturePlane} measurement={measurement} stored={selectedSceneStation(session!, capture, referenceRobot, referenceStationId)} onSelectStation={station => { setReferenceRobot(station.source_id); setReferenceStationId(station.id); }} busy={busy} allowDoor={allowDoor} dirty={editorDirty} onDirty={() => setEditorDirty(true)} onDiscard={() => { setEditorDirty(false); setEditorVersion(version => version + 1); }} onSave={(id, points, tape, region) => void act(async () => { await patchSession("correspondences", "PATCH", { capture_id: id, points, ...(tape ? { tape } : {}), ...(region ? { cabinet_region: region } : {}) }); setEditorDirty(false); })}/>;
  }
  function calculate() {
    if (editorDirty) return;
    if (stationDirty && !window.confirm("Odrzucić niezapisane zmiany ustawienia robota?")) return;
    if (saved) { setStage(3); return; }
    void act(async () => { await storeDimensions(); await patchSession("solve", "POST", {}); await patchSession("validate", "POST", {}); setStage(3); });
  }

  return <section className={styles.wizard} aria-label="Kalibracja pomieszczenia">
    <header className={styles.header}><div><h2><Ruler size={21}/> Kalibracja pomieszczenia</h2><p>Zacznij od świeżego zdjęcia Xiaomi. Zmierz prostokąt dywanu, a następnie ustaw roboty w wybranym punkcie i wykonaj zdjęcia szafki.</p></div>{session && <div className={styles.row}><button type="button" disabled={navigationBusy} onClick={() => { if (unsaved && !window.confirm("Odrzucić niezapisane zmiany kalibracji?")) return; setSession(undefined); setCaptureId(""); }}>Lista sesji</button>{!saved && <button type="button" className={styles.danger} disabled={navigationBusy} onClick={() => void act(() => deleteSession(session))}>Usuń szkic</button>}</div>}</header>
    {error && <p role="alert" className={styles.error}>{error}</p>}
    {!loaded && <p role="status">Wczytywanie kalibracji…</p>}
    {loaded && !session && <div className={styles.layout}>
      <section className={styles.box}><h3>Rozpocznij sesję</h3><label>Pomieszczenie{rooms.length ? <select disabled={!!roomScope} value={roomIndex} onChange={event => setRoomIndex(Number(event.target.value))}>{rooms.map((item, index) => <option key={`${item.room.building_id}-${item.room.level_id}-${item.room.room_id}`} value={index}>{item.label}</option>)}</select> : <input disabled={!!roomScope} value={roomScope?.room ?? roomId} onChange={event => setRoomId(event.target.value)} />}</label>
        <label>Wzorzec<select value={templateId} onChange={event => setTemplateId(event.target.value)}>{templates.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
        <p>Wystarczą dwa wymiary wybranej powierzchni. Możesz skalibrować tylko dywan albo tylko szafkę.</p>
        <button type="button" className={styles.primary} disabled={navigationBusy || !templateId || (!!roomScope && !rooms.length) || (!rooms.length && !roomId.trim())} onClick={() => void act(() => createSession(templateId, rooms[roomIndex]?.room.room_id ?? roomId.trim(), rooms[roomIndex]?.room))}>Nowa sesja <ChevronRight size={17}/></button>
      </section>
      <section className={styles.box}><h3>Szkice</h3>{!activeDrafts.length && <p>Nie ma otwartych szkiców.</p>}
        {activeDrafts.map(item => <div key={item.id} className={styles.listItem}><button type="button" disabled={navigationBusy} className={styles.sessionButton} onClick={() => void act(() => resume(item.id))}><strong>{roomLabel(item)} · Szkic</strong><small>{dimensionCount(item.measurements)} wymiary · {item.captures.length} ujęć</small></button><button type="button" className={styles.danger} disabled={navigationBusy} onClick={() => void act(() => deleteSession(item))}>Usuń szkic</button></div>)}
        {latestProfiles.length > 0 && <><h3>Zapisane pomiary</h3>{latestProfiles.map(profile => {
          const recorded = drafts.find(item => item.profile_id === profile.id);
          return <div key={profile.id} className={styles.profile}><strong>{roomLabel(profile)}</strong><small>{profile.results.filter(item => item.status === "calibrated" || item.status === "validated").length} skalibrowanych ujęć · {profile.results.filter(item => item.status === "validated").length} sprawdzonych</small>{recorded && <button type="button" disabled={navigationBusy} onClick={() => void act(() => resume(recorded.id))}>Zobacz wyniki</button>}<button type="button" disabled={navigationBusy} onClick={() => void act(() => exportMeasurements(profile))}><Download size={15}/> Pobierz pomiary do map</button><button type="button" disabled={navigationBusy} onClick={() => void act(() => createSession(profile.template_id, profile.room_id, profile.room))}>Popraw pomiary lub ujęcia</button></div>;
        })}</>}
      </section>
    </div>}
    {session && template && <>
      <nav className={styles.steps} aria-label="Etapy kalibracji">{steps.map(({ id, label }, index) => <button key={label} type="button" disabled={navigationBusy} aria-current={stage === id ? "step" : undefined} onClick={() => { if (id === stage) return; if (saved) setStage(id); else if (id === 3) calculate(); else saveDimensions(id); }}><b>{index + 1}</b>{label}</button>)}</nav>
      {editorDirty && <p role="status" className={styles.note}>Najpierw zapisz lub odrzuć niezapisane zmiany ujęcia.</p>}
      <div className={styles.summary}><strong>{roomLabel(session)}</strong><span>{statusName(session.state)} · {dimensionCount(session.measurements)} wymiary · {session.captures.length} ujęć</span></div>
      {stage === 0 && plane && <>
        <div className={styles.row} role="group" aria-label="Płaszczyzna pomiaru">{template.planes.map(item => <button key={item.id} type="button" aria-pressed={plane.id === item.id} onClick={() => { setPlaneId(item.id); setMeasurement(undefined); }}>{item.label}</button>)}</div>
        {renderDimensions(plane)}
        <div className={styles.row}>{!saved && <button type="button" className={styles.danger} disabled={navigationBusy || (!Object.keys(session.measurements).length && !allDimensions.some(field => values[field.id]?.trim()))} onClick={clearDimensions}>Usuń wszystkie wymiary</button>}<button type="button" className={styles.primary} disabled={navigationBusy} onClick={() => saved ? setStage(1) : saveDimensions(1)}>{saved ? "Zobacz ujęcia" : "Zapisz i wykonaj ujęcia"} <ChevronRight size={17}/></button></div>
      </>}
      {stage === 1 && plane && <>
        <div className={styles.layout}>
          <section className={styles.box}><h3><Camera size={18}/> Zdjęcie sceny Xiaomi</h3><label>Kamera<select value={sourceIndex} onChange={event => setSourceIndex(Number(event.target.value))}>{sources.map((item, index) => ["rider", "loona"].includes(item.id) ? null : <option key={`${item.id}-${item.modality}`} value={index}>{item.label}</option>)}</select></label><p>{source.hint} {source.id === "xiaomi" ? "Zdjęcie w natywnej rozdzielczości jest pobierane bezpośrednio z kamery. Podgląd na żywo pomaga ustawić kadr." : available.includes(source.id) ? "Podgląd dostępny w Vision." : "Włącz podgląd kamery w zakładce Na żywo, a następnie wróć tutaj."}</p>
            <label>Płaszczyzna<select value={plane.id} onChange={event => setPlaneId(event.target.value)}>{template.planes.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
            {source.id === "xiaomi" && xiaomiDevices.length > 1 && <label>Urządzenie Xiaomi<select disabled={navigationBusy} value={xiaomiDevices.includes(xiaomiDevice) ? xiaomiDevice : ""} onChange={event => setXiaomiDevice(event.target.value)}><option value="">Wybierz kamerę</option>{xiaomiDevices.map(id => <option key={id} value={id}>{id}</option>)}</select></label>}
            <p>Najpierw wykonaj ujęcie całego prostokąta dywanu. Zdjęcie frontu szafki z Xiaomi jest opcjonalne, możesz je wykonać później.</p>
            {source.id === "xiaomi" && !saved && <XiaomiViewForm value={view} onChange={setView}/>}
            <button type="button" className={styles.primary} disabled={navigationBusy || saved || (source.id === "xiaomi" && ((plane.id === "floor" && !view.orientation_confirmed) || (xiaomiDevices.length > 1 && !xiaomiDevices.includes(xiaomiDevice))))} onClick={() => acquire()}><Camera size={17}/> Wykonaj ujęcie</button>
            {sceneReady && <p className={styles.note}>Scena Xiaomi jest gotowa do wskazania miejsca robota.</p>}
          </section>
          {renderCaptureList()}
        </div>
        {renderSelectedCapture()}
        {renderDimensions(capturePlane ?? plane)}
        <div className={styles.row}><button type="button" className={styles.primary} disabled={navigationBusy || !sceneReady} onClick={() => saved ? setStage(2) : saveDimensions(2)}>Przejdź do ustawienia robotów <ChevronRight size={17}/></button><button type="button" disabled={navigationBusy || !session.captures.some(item => item.confirmed)} onClick={calculate}><ScanLine size={17}/> {saved ? "Zobacz wynik" : "Oblicz i sprawdź kalibrację"}</button></div>
      </>}
      {stage === 2 && <>
        <div className={styles.layout}>
          <StationPanel request={request} session={session} activeCapture={capture} available={available} busy={navigationBusy} onSave={saveStation} onDelete={deleteStation} onAcquire={acquire} onSelectCapture={setCaptureId} onFormDirty={setStationDirty} formDirty={stationDirty}/>
          {renderCaptureList()}
        </div>
        {renderSelectedCapture()}
        {template.planes.find(item => item.id === "cabinet") && renderDimensions(template.planes.find(item => item.id === "cabinet")!)}
        <div className={styles.row}><button type="button" onClick={() => {
          const scene = session.captures.filter(guideScene).at(-1);
          if (scene) { setCaptureId(scene.id); setPlaneId("floor"); setMeasurement(undefined); setReferenceRobot(""); setReferenceStationId(""); }
          if (saved) setStage(1); else saveDimensions(1);
        }} disabled={navigationBusy}><ChevronLeft size={17}/> Zdjęcie dywanu · kolejny robot</button><button type="button" className={styles.primary} disabled={navigationBusy || !session.captures.some(item => item.confirmed)} onClick={calculate}><ScanLine size={17}/> {saved ? "Zobacz wynik" : "Oblicz i sprawdź kalibrację"}</button></div>
      </>}
      {stage === 3 && <section className={styles.box}>
        <h3>Jakość kalibracji</h3><p>Na podstawie dwóch wymiarów i czterech narożników obliczamy skalę i geometrię prostokąta w obrazie. Pokazujemy błędy dodatkowego odcinka kontrolnego i miarki, jeśli je dodano.</p>
        {typeof session.measurements.cabinet_door_width === "number" && <p className={styles.note}><strong>Szerokość prawych drzwiczek:</strong> {measuredCm(session.measurements.cabinet_door_width)}.</p>}
        {!session.results.length && <p>Brak obliczonych wyników. Uzupełnij ujęcia lub ponownie oblicz kalibrację.</p>}
        <div className={styles.results}>{session.results.map(result => <article key={result.capture_id} className={styles.result}><div className={styles.subhead}><strong>{sourceLabel(result.source_id, result.modality)} · {template.planes.find(plane => plane.id === result.plane_id)?.label ?? result.plane_id}{result.cabinet_region === "right_door" && " · prawe drzwiczki"}</strong><span className={styles.status} data-status={result.status}>{resultStatus(result)}</span></div><small>{(result.modality ?? "rgb").toUpperCase()}</small><dl><div><dt>Dopasowane narożniki</dt><dd>{result.fit_count ?? 0}/4</dd></div>{result.cabinet_region === "right_door" && typeof session.measurements.cabinet_door_width === "number" && <div><dt>Szerokość drzwiczek</dt><dd>{measuredCm(session.measurements.cabinet_door_width)}</dd></div>}{typeof result.natural_error_cm === "number" && <div><dt>Błąd odcinka kontrolnego</dt><dd>{numberCm(result.natural_error_cm)}</dd></div>}{typeof result.tape_error_cm === "number" && <div><dt>Błąd miarki</dt><dd>{numberCm(result.tape_error_cm)}</dd></div>}</dl>{result.reason && <p>{reasonMessage(result.reason)}</p>}{result.natural_check_status === "missing_points" && <p>Odcinek kontrolny został zmierzony. Wskaż {result.cabinet_region === "right_door" ? "jego punkt" : "oba jego punkty"} na zdjęciu, aby go sprawdzić.</p>}<button type="button" onClick={() => { setCaptureId(result.capture_id); setStage(1); }}>{saved ? "Zobacz ujęcie" : "Sprawdź lub popraw ujęcie"}</button></article>)}</div>
        {!!session.stations?.length && <div className={styles.note}>{session.stations.map(item => <p key={item.id}>{sourceLabel(item.source_id)} · {stationStatus(item)}{item.cabinet_distance_cm !== null && ` · odległość do szafki ${item.cabinet_distance_cm} cm`}</p>)}<button type="button" onClick={() => setStage(2)}>Zobacz ustawienia robotów</button></div>}
        <div className={styles.row}><button type="button" disabled={navigationBusy} onClick={() => setStage(1)}><ChevronLeft size={17}/> {saved ? "Zobacz ujęcia" : "Uzupełnij ujęcia"}</button><button type="button" disabled={navigationBusy || saved} onClick={() => void act(async () => { await patchSession("solve", "POST", {}); await patchSession("validate", "POST", {}); })}>Oblicz ponownie</button><button type="button" className={styles.primary} disabled={navigationBusy || !session.results.some(item => item.status === "validated" || item.status === "calibrated") || saved || !!session.stations?.some(item => item.status !== "complete")} onClick={() => void act(async () => {
          await patchSession("commit", "POST", {}); const published = await request<{ profiles: Profile[] }>(endpoint + "/profiles"); setProfiles(published.profiles.filter(item => matchesRoomScope(roomScope, item)));
        })}><Check size={16}/> Zapisz profil i dowody</button></div>
        {session.profile_id && <div className={styles.note}><strong>Profil zapisany.</strong><p>Zapisane pomiary i zdjęcia możesz później poprawić lub uzupełnić.</p>{profiles.find(item => item.id === session.profile_id) && <button type="button" disabled={navigationBusy} onClick={() => void act(() => exportMeasurements(profiles.find(item => item.id === session.profile_id)!))}><Download size={16}/> Pobierz pomiary do map</button>}<button type="button" disabled={navigationBusy} onClick={() => void act(() => createSession(session.template_id, session.room_id, session.room))}>Popraw pomiary lub ujęcia</button></div>}
      </section>}
    </>}
    {busy && <p role="status">Przetwarzanie…</p>}
  </section>;
}
