import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Map, RefreshCw } from "lucide-react";
import { api, type Transport } from "./stream";
import { type Language, type Translate } from "./messages";
import styles from "./vision.module.css";
import { OrbitPreview } from "./spatial-orbit";
import { SpatialScans, type MapRef, type ScanPose } from "./spatial-scans";
import { SpatialRegistration } from "./spatial-registration";
import { EnvironmentQualification } from "./environment-qualification";
import { SpatialSpaces } from "./spatial-spaces";
import { SpatialWorld } from "./spatial-world";
import { SpatialObjects } from "./spatial-objects";
import { LocationManager, LocationProvider, type LocationValue } from "./spatial-locations";

import { RoomMapContext, RoomMapControls, referenceMaps, roomMaps, useRoomMapBindings } from "./room-map-bindings";
import type { RoomContext, RoomOccupancy, RoomRef } from "./room-context";
import { SharedOccupancy } from "./spatial-room-occupancy";
import { ReferenceLayoutView, layoutForSource, type ReferenceLayout, type ReferenceViewMode } from "./spatial-reference-layout";
import { MeasurementCatalogue } from "./spatial-measurement-catalogue";
import { ReconstructionHistory } from "./spatial-reconstruction-history";
import { ModelCaptureStatus, useVisualVariant } from "./spatial-model-status";
import { spatialText } from "./spatial-workspace-messages";
import { byDate, dateLabel, CatalogueSortField, LayerInventory, type CatalogueSort, type LayerSummary } from "./spatial-catalogue";
import roomStyles from "./spatial-workspace.module.css";

type Status = "pending" | "validated" | "invalid";
type Point = [number, number, number];
export type Frame = {
  id: string;
  unit: "m" | "cell" | "unknown";
  handedness: "left" | "right" | "unknown";
  axes: [string, string, string];
};
type MapSource = { source_id: string; producer?: unknown; captured_ms?: number | null; metadata?: { producer?: unknown } };
export type Summary = {
  map_id: string;
  revision: string;
  sha256: string;
  status: Status;
  frame: Frame;
  layer_count: number;
  layer_summaries?: LayerSummary[];
  created_ms?: number;
  room?: string | null;
  building?: string | null;
  level?: string | null;
  sources?: MapSource[];
};
export type Layer = {
  layer_id: string;
  source_id: string;
  source_revision: string;
  frame_id: string;
  status: Status;
  semantic?: string | null;
  metadata?: {adapter?: unknown; rooms?: unknown};
} & (
  | { kind: "grid"; width: number; height: number; origin: [number, number] | null;
      step: number | null; cells: number[]; raw_cells_base64?: string | null; legend?: Record<string, string> | null }
  | { kind: "polygon" | "points" | "pointcloud"; vertices: Point[] }
  | { kind: "mesh"; vertices: Point[]; triangles: Point[] }
);
export type MapRecord = {
  sha256: string;
  document: Omit<Summary, "sha256" | "layer_count" | "sources"> & {
    schema_version: 1; layers: Layer[]; sources: (MapSource & { revision: string })[];
  };
};
type Bounds = [number, number, number, number];
type ReadResult<T> = { request: Transport["request"]; attempt: number } &
  ({ failed: false; value: T } | { failed: true });
const axesOptions = [[0, 1], [0, 2], [1, 2]] as const;
const WIDTH = 640;
const HEIGHT = 400;
const PAD = 18;
const PREVIEW_LIMIT = 20_000;
const mapPath = api + "/maps";
const statusValues = ["pending", "validated", "invalid"];
const identifier = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$/;

function displayId(id: string) {
  return id.length > 28 ? id.slice(0, 12) + "…" + id.slice(-8) : id;
}

function mapSourceLabel(source: MapSource, t: Translate) {
  const id = source.source_id.toLowerCase();
  const producer = source.metadata?.producer ?? source.producer;
  if (id === "h40" || id.startsWith("h40-")) return t("mapSourceVacuum");
  if (id === "quest" || id.startsWith("quest-")) {
    if (producer === "native-scene-poc" || id.includes("native")) return "Meta Quest 3 · " + t("mapSourceNative");
    if (producer === "webxr-scene" || producer === "quest-webxr-dev-cdp" || id.includes("webxr")) return "Meta Quest 3 · WebXR";
    return "Meta Quest 3";
  }
  if (["usb", "rgbd", "vision-rgbd-reconstruction"].includes(id) || id.startsWith("usb-")) return "USB RGB-D";
  if (id.startsWith("xiaomi") || id.includes("c500")) return "Xiaomi C500 Pro";
  if (id.startsWith("rider")) return "Rider-Pi";
  if (id.startsWith("loona")) return "Loona";
  return source.source_id;
}

function sourcesLabel(item: Pick<Summary, "map_id" | "sources">, t: Translate) {
  if (!item.sources?.length) {
    const inferred = mapSourceLabel({ source_id: item.map_id }, t);
    return inferred === item.map_id ? t("mapSourceUnknown") : inferred;
  }
  return [...new Set(item.sources.map(source => mapSourceLabel(source, t)))].join(" / ");
}

function mapKey(item: Pick<Summary, "map_id" | "revision">) {
  return JSON.stringify([item.map_id, item.revision]);
}

function validIdentifier(value: unknown): value is string {
  return typeof value === "string" && identifier.test(value);
}

function validLabel(value: unknown) {
  return typeof value === "string" && [...value].length <= 128 && /\S/.test(value);
}

function validCoordinate(value: number) {
  return Number.isFinite(value) && Math.abs(value) <= 1e9;
}

function validFrame(frame: Frame) {
  if (!validIdentifier(frame.id) || !["m", "cell", "unknown"].includes(frame.unit)
    || !["left", "right", "unknown"].includes(frame.handedness)
    || !Array.isArray(frame.axes) || frame.axes.length !== 3
    || !frame.axes.every(validLabel)) return false;
  const basis = frame.axes.map(axis => axis.trim().toLowerCase().replace(/^[+-]+/, ""));
  return basis.every(Boolean) && new Set(basis).size === 3;
}

export function validSummary(item: Summary) {
  return validIdentifier(item.map_id) && validIdentifier(item.revision) &&
    typeof item.sha256 === "string" && /^[a-f0-9]{64}$/.test(item.sha256) && statusValues.includes(item.status) &&
    validFrame(item.frame) && Number.isInteger(item.layer_count) && item.layer_count >= 1 && item.layer_count <= 512 &&
    (item.sources === undefined || (Array.isArray(item.sources) && item.sources.length > 0 && item.sources.length <= 64 &&
      item.sources.every(source => source && validIdentifier(source.source_id))));
}

function rawCells(layer: Extract<Layer, {kind: "grid"}>): Uint8Array | undefined {
  const raw = layer.raw_cells_base64;
  if (typeof raw !== "string" || raw.length > 4 * Math.ceil(layer.cells.length / 3)) return;
  try {
    const bytes = atob(raw);
    if (bytes.length !== layer.cells.length) return;
    return Uint8Array.from(bytes, value => value.charCodeAt(0));
  } catch { return; }
}

function validLayer(layer: Layer, frame: Frame) {
  if (
    !validIdentifier(layer.layer_id) || !validIdentifier(layer.source_id) ||
    !validIdentifier(layer.source_revision) || layer.frame_id !== frame.id ||
    !statusValues.includes(layer.status) ||
    (layer.semantic != null && !validLabel(layer.semantic)) ||
    (layer.status === "validated" && (frame.unit !== "m" || frame.handedness === "unknown"))
  ) return false;
  if (layer.kind === "grid") {
    return Number.isInteger(layer.width) && layer.width > 0 && layer.width <= 2048 &&
      Number.isInteger(layer.height) && layer.height > 0 && layer.height <= 2048 &&
      Array.isArray(layer.cells) && layer.cells.length === layer.width * layer.height &&
      layer.cells.every(cell => cell === -1 || cell === 0 || cell === 1) &&
      (layer.origin === null || (Array.isArray(layer.origin) && layer.origin.length === 2 && layer.origin.every(validCoordinate))) &&
      (layer.step === null || (Number.isFinite(layer.step) && layer.step > 0 && layer.step <= 1e9)) &&
      (layer.status !== "validated" || (layer.origin !== null && layer.step !== null));
  }
  if (!["polygon", "mesh", "points", "pointcloud"].includes(layer.kind) ||
    !Array.isArray(layer.vertices) || !layer.vertices.length ||
    layer.vertices.length > 250_000 ||
    !layer.vertices.every(point => Array.isArray(point) && point.length === 3 && point.every(validCoordinate))) return false;
  if (layer.kind === "polygon") {
    const distinct = new Set<string>();
    for (const point of layer.vertices) {
      distinct.add(JSON.stringify(point));
      if (distinct.size === 3) return true;
    }
    return false;
  }
  return layer.kind !== "mesh" ||
    (layer.vertices.length >= 3 && Array.isArray(layer.triangles) && layer.triangles.length > 0 && layer.triangles.length <= 500_000 &&
      layer.triangles.every(face => Array.isArray(face) && face.length === 3 &&
        new Set(face).size === 3 && face.every(index => Number.isInteger(index) && index >= 0 && index < layer.vertices.length)));
}

function sourceKey(sourceId: string, revision: string) {
  return JSON.stringify([sourceId, revision]);
}

export function validRecord(record: MapRecord, summary: Summary) {
  const doc = record.document;
  if (!Array.isArray(doc.sources) || doc.sources.length < 1 || doc.sources.length > 64 ||
    !doc.sources.every(source => validIdentifier(source.source_id) && validIdentifier(source.revision))) return false;
  const sources = new Set(doc.sources.map(source => sourceKey(source.source_id, source.revision)));
  return sources.size === doc.sources.length && record.sha256 === summary.sha256 && doc.schema_version === 1 &&
    mapKey(doc) === mapKey(summary) && doc.status === summary.status &&
    validFrame(doc.frame) && doc.frame.id === summary.frame.id &&
    doc.frame.unit === summary.frame.unit && doc.frame.handedness === summary.frame.handedness &&
    doc.frame.axes.every((axis, index) => axis === summary.frame.axes[index]) &&
    Array.isArray(doc.layers) && doc.layers.length === summary.layer_count &&
    doc.layers.every(layer => validLayer(layer, doc.frame) &&
      sources.has(sourceKey(layer.source_id, layer.source_revision)) &&
      (doc.status !== "validated" || layer.status === "validated")) &&
    new Set(doc.layers.map(layer => layer.layer_id)).size === doc.layers.length;
}

function qualification(t: Translate, status: Status) {
  return t(status === "validated" ? "mapValidated" : status === "invalid" ? "mapInvalid" : "mapPending");
}

function boundsFor(layer: Layer, a: number, b: number): Bounds {
  if (layer.kind === "grid") {
    const origin = layer.origin && layer.step !== null ? layer.origin : [0, 0];
    const step = layer.origin && layer.step !== null ? layer.step : 1;
    return [origin[0], origin[1], origin[0] + layer.width * step, origin[1] + layer.height * step];
  }
  const bounds: Bounds = [Infinity, Infinity, -Infinity, -Infinity];
  for (const point of layer.vertices) {
    bounds[0] = Math.min(bounds[0], point[a]);
    bounds[1] = Math.min(bounds[1], point[b]);
    bounds[2] = Math.max(bounds[2], point[a]);
    bounds[3] = Math.max(bounds[3], point[b]);
  }
  return bounds;
}

const gridColors = [[78, 93, 109], [179, 212, 204], [248, 154, 105]];
const rawColors = Array.from({length: 256}, (_, value) => value === 0 ? [78, 93, 109] :
  [56 + value * 131 % 192, 56 + value * 73 % 192, 56 + value * 197 % 192]);

function drawGrid(ctx: CanvasRenderingContext2D, layer: Extract<Layer, {kind: "grid"}>,
  x: number, y: number, width: number, height: number, raw?: Uint8Array) {
  const raster = document.createElement("canvas");
  raster.width = layer.width;
  raster.height = layer.height;
  const pixels = raster.getContext("2d");
  if (!pixels) return;
  const image = pixels.createImageData(layer.width, layer.height);
  layer.cells.forEach((value, i) => {
    const rgb = raw ? rawColors[raw[i]] : gridColors[value + 1];
    const offset = i * 4;
    image.data[offset] = rgb[0];
    image.data[offset + 1] = rgb[1];
    image.data[offset + 2] = rgb[2];
    image.data[offset + 3] = 255;
  });
  pixels.putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(raster, x, y, width, height);
}

function drawLayer(ctx: CanvasRenderingContext2D, layer: Layer, a: number, b: number,
  bounds: Bounds, raw?: Uint8Array) {
  ctx.clearRect(0, 0, WIDTH, HEIGHT);
  if (layer.kind === "grid") {
    // The raster's aspect ratio comes from its dimensions, even when adding a
    // small measured step to a large origin loses floating-point precision.
    const scale = Math.min((WIDTH - 2 * PAD) / layer.width, (HEIGHT - 2 * PAD) / layer.height);
    const width = layer.width * scale;
    const height = layer.height * scale;
    drawGrid(ctx, layer, (WIDTH - width) / 2, (HEIGHT - height) / 2, width, height, raw);
    return;
  }
  const [minX, minY, maxX, maxY] = bounds;
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const scale = Math.min(spanX ? (WIDTH - 2 * PAD) / spanX : Infinity,
    spanY ? (HEIGHT - 2 * PAD) / spanY : Infinity);
  const safeScale = Number.isFinite(scale) ? scale : 1;
  const left = (WIDTH - spanX * safeScale) / 2;
  const top = (HEIGHT - spanY * safeScale) / 2;
  const position = (point: Point) => [left + (point[a] - minX) * safeScale,
    top + (point[b] - minY) * safeScale] as const;
  const line = (vertices: Point[], stride = 1) => {
    ctx.moveTo(...position(vertices[0]));
    for (let i = stride; i < vertices.length; i += stride) ctx.lineTo(...position(vertices[i]));
    if (stride > 1) ctx.lineTo(...position(vertices[vertices.length - 1]));
    ctx.closePath();
  };
  if (layer.kind === "mesh") {
    const stride = Math.ceil(layer.triangles.length / PREVIEW_LIMIT);
    ctx.strokeStyle = "#50e0c3";
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    for (let i = 0; i < layer.triangles.length; i += stride)
      line(layer.triangles[i].map(index => layer.vertices[index]));
    ctx.stroke();
  } else if (layer.kind === "polygon") {
    ctx.fillStyle = "#50e0c330";
    ctx.strokeStyle = "#50e0c3";
    ctx.lineWidth = 2;
    ctx.beginPath();
    line(layer.vertices, Math.ceil(layer.vertices.length / PREVIEW_LIMIT));
    ctx.fill();
    ctx.stroke();
  } else {
    const stride = Math.ceil(layer.vertices.length / PREVIEW_LIMIT);
    ctx.fillStyle = "#50e0c3";
    for (let i = 0; i < layer.vertices.length; i += stride) {
      const [x, y] = position(layer.vertices[i]);
      ctx.fillRect(x - 1, y - 1, 3, 3);
    }
  }
}

function LayerPreview({ layer, frame, t }: Readonly<{ layer: Layer; frame: Frame; t: Translate }>) {
  const [projection, setProjection] = useState(0);
  const [showRaw, setShowRaw] = useState(false);
  const raw = useMemo(() => layer.kind === "grid" ? rawCells(layer) : undefined, [layer]);
  const codes = useMemo(() => showRaw && raw ? Array.from(new Set(raw)).sort((a, b) => a - b) : [], [showRaw, raw]);
  const [a, b] = axesOptions[projection];
  const canvas = useRef<HTMLCanvasElement>(null);
  const bounds = useMemo(() => boundsFor(layer, a, b), [layer, a, b]);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (ctx) drawLayer(ctx, layer, a, b, bounds, showRaw ? raw : undefined);
  }, [layer, a, b, bounds, showRaw, raw]);
  const nativeGrid = layer.kind === "grid" && (layer.origin === null || layer.step === null);
  const axisLabels = nativeGrid ? [t("mapColumn"), t("mapRow")] : [frame.axes[a], frame.axes[b]];
  const count = layer.kind === "grid" ? layer.cells.length :
    layer.kind === "mesh" ? layer.triangles.length : layer.vertices.length;
  const sampled = layer.kind !== "grid" && count > PREVIEW_LIMIT;
  return (
    <div className={styles.mapPreview}>
      <details className={styles.sources}>
        <summary>{t("mapTechnical")} · {t("mapLayer")}</summary>
        <div className={styles.mapDetails}>
          <span>{t("mapSource")} <b>{layer.source_id} / {layer.source_revision}</b></span>
          <span>{t("mapQualification")} <b>{qualification(t, layer.status)}</b></span>
          {layer.semantic && <span>{t("mapSemantic")} <b>{layer.semantic}</b></span>}
          <span>{layer.kind === "grid" ? layer.width + " × " + layer.height :
            count.toLocaleString() + " " + t(layer.kind === "mesh" ? "mapTriangles" : "mapVertices")}</span>
        </div>
      </details>
      {layer.kind !== "grid" && (
        <label>{t("mapProjection")}
          <select aria-label={t("mapProjection")} value={projection} onChange={event => setProjection(Number(event.target.value))}>
            {axesOptions.map(([x, y], i) => <option key={i} value={i}>{frame.axes[x]} / {frame.axes[y]}</option>)}
          </select>
        </label>
      )}
      <p>{t("mapHorizontal")} {axisLabels[0]} → · {t("mapVertical")} {axisLabels[1]} ↓
        {nativeGrid ? " · " + t("mapLocalIndices") : " · " + frame.unit}</p>
      <canvas ref={canvas} width={WIDTH} height={HEIGHT} className={styles.mapCanvas}
        data-map-kind={layer.kind} role="img" aria-label={t("mapPreview") + " " + layer.layer_id} />
      <p data-map-bounds>{axisLabels[0]} [{bounds[0]} … {bounds[2]}] · {axisLabels[1]} [{bounds[1]} … {bounds[3]}]</p>
      {raw && <div className={styles.scanActions}>
        <button aria-pressed={!showRaw} onClick={() => setShowRaw(false)}>{t("mapNormalized")}</button>
        <button aria-pressed={showRaw} onClick={() => setShowRaw(true)}>{t("mapRawCodes")}</button>
      </div>}
      {showRaw && layer.kind === "grid" && raw && <>
        <p>{t("mapRawHelp")}</p>
        <div className={styles.mapLegend}>{codes.map(code => <span key={code}><i style={{ background: "rgb(" + rawColors[code].join(",") + ")" }} />
          {code}{typeof layer.legend?.[String(code)] === "string" && " · " + layer.legend[String(code)]}</span>)}</div>
      </>}
      {layer.kind === "grid" && !(showRaw && raw) && <div className={styles.mapLegend}>
        {(["mapCellUnknown", "mapCellFree", "mapCellOccupied"] as const).map((label, index) => (
          <span key={label}><i style={{ background: "rgb(" + gridColors[index].join(",") + ")" }} />{t(label)}</span>
        ))}
      </div>}
      {sampled && <p>{t("mapSampled")}</p>}
      {nativeGrid && <p>{t("mapGridUncalibrated")}</p>}
    </div>
  );
}

function RevisionView({ summary, staged, request, t, pose, overview = false, preliminaryAccepted = false, renderControls, workspace }: Readonly<{
  summary?: Summary; staged?: { url: string; ref: MapRef }; pose?: ScanPose; request: Transport["request"]; t: Translate; overview?: boolean; preliminaryAccepted?: boolean; renderControls?: (record: MapRecord) => ReactNode;
  workspace?: {controls: ReactNode; lang: Language; layout?: ReferenceLayout};
}>) {
  const [result, setResult] = useState<ReadResult<MapRecord>>();
  const [attempt, setAttempt] = useState(0);
  const current = result?.request === request && result.attempt === attempt ? result : undefined;
  const record = current?.failed === false ? current.value : undefined;
  const [selectedLayer, setSelectedLayer] = useState("");
  const [selectedView, setView3D] = useState<boolean>();
  const [hiddenLayers, setHiddenLayers] = useState<string[]>([]);
  const [nativeView, setNativeView] = useState(false);
  const geometry = useMemo(() => record?.document.layers.filter(layer => layer.kind !== "grid") ?? [], [record]);
  useEffect(() => {
    const controller = new AbortController();
    const path = staged?.url ?? (summary && mapPath + "/" + encodeURIComponent(summary.map_id) + "/" + encodeURIComponent(summary.revision));
    if (!path) return;
    request<MapRecord>(path, { signal: controller.signal, method: "GET", cache: "no-store", redirect: "error" })
      .then(result => {
        const expected = summary ?? (staged && { ...staged.ref, frame: result.document.frame,
          status: result.document.status, layer_count: result.document.layers.length });
        if (!expected || !validSummary(expected) || !validRecord(result, expected)) throw new Error("map_document");
        if (!controller.signal.aborted) setResult({ request, attempt, failed: false, value: result });
      })
      .catch(() => {
        if (!controller.signal.aborted) setResult({ request, attempt, failed: true });
      });
    return () => controller.abort();
  }, [request, summary, staged, attempt]);
  if (current?.failed) return <>{workspace?.controls}<div role="alert" className={styles.alert}>
    {t("mapReadFailed")} <button onClick={() => setAttempt(n => n + 1)}>{t("retry")}</button>
  </div></>;
  if (!record) return <>{workspace?.controls}<p role="status">{t("loading")}</p></>;
  const { document: doc } = record;
  const layer = doc.layers.find(item => item.layer_id === selectedLayer) ?? doc.layers[0];
  const view3D = selectedView ?? (overview && geometry.length === doc.layers.length);
  if (workspace) {
    const text = (key: Parameters<typeof spatialText>[1]) => spatialText(workspace.lang, key);
    const combined = geometry.length > 0 && (view3D || !selectedLayer);
    const layout = !view3D && !nativeView ? workspace.layout : undefined;
    return <div className={roomStyles.viewer} data-map-mode="source">
      <div className={roomStyles.viewport}>
        <strong>{sourcesLabel(doc, t)} · {doc.revision}</strong>
        {doc.sources.some(source => (source.metadata?.producer ?? source.producer) === "quest-webxr-dev-cdp") &&
          <p>{t("mapTestMaterial")}</p>}
        {!layout && <p className={roomStyles.warning}>{text("sourceWarning")}</p>}
        {layout ? <ReferenceLayoutView layout={layout} lang={workspace.lang}/> : combined ? <OrbitPreview layers={geometry} frame={doc.frame} t={t} compact plan={!view3D}
          hiddenLayers={hiddenLayers} pose={pose} /> : <LayerPreview key={layer.layer_id} layer={layer} frame={doc.frame} t={t}/>}
      </div>
      <aside className={roomStyles.sidebar}>
        {workspace.controls}
        {workspace.layout && !view3D && <button aria-pressed={nativeView} onClick={() => setNativeView(value => !value)}>{text(nativeView ? "referenceAlignment" : "sourceGeometry")}</button>}
        <div className={styles.scanActions}>
          <button aria-pressed={!view3D} onClick={() => setView3D(false)}>{t("mapView2D")}</button>
          <button aria-pressed={view3D} disabled={!geometry.length} onClick={() => setView3D(true)}>{t("mapView3D")}</button>
        </div>
        <strong>{text("sourceLocal")} · {qualification(t, doc.status)}</strong>
        {preliminaryAccepted && doc.status === "pending" && <small>{t("mapPreliminaryAccepted")}</small>}
        {!layout && doc.layers.length > 1 && <label>{t("mapLayer")}
          <select aria-label={t("mapLayer")} value={combined ? "" : layer.layer_id} disabled={view3D} onChange={event => setSelectedLayer(event.target.value)}>
            {!!geometry.length && <option value="">{text("geometry")}</option>}
            {doc.layers.map(item => <option key={item.layer_id} value={item.layer_id}>{item.layer_id} · {item.kind}</option>)}
          </select>
        </label>}
        {!layout && combined && <fieldset className={roomStyles.layers}><legend>{t("mapShowLayers")}</legend>
          {geometry.map(item => <label key={item.layer_id}><input type="checkbox" checked={!hiddenLayers.includes(item.layer_id)} onChange={event =>
            setHiddenLayers(previous => event.target.checked ? previous.filter(id => id !== item.layer_id) : [...previous, item.layer_id])}/>
            <span>{item.semantic || item.layer_id} · {item.kind}</span></label>)}
        </fieldset>}
        {!geometry.length && <small>{t("mapNo3D")}</small>}
        {renderControls?.(record)}
        <details><summary>{t("mapTechnical")}</summary><div className={roomStyles.meta}>
          <span>{doc.map_id} / {doc.revision}</span><span>SHA-256 {record.sha256}</span>
          <span>{t("mapFrame")} {doc.frame.id} · {doc.frame.unit}</span>
          <span>{t("mapAxes")} {doc.frame.axes.join(" / ")}</span>
          <span>{t("mapHandedness")} {doc.frame.handedness}</span>
        </div></details>
      </aside>
    </div>;
  }
  return (
    <div className={styles.mapPreview}>
      <div className={styles.mapDetails}>
        {!overview && <><strong title={doc.map_id}>{displayId(doc.map_id)}</strong>
          <span>{t("mapSource")} <b>{sourcesLabel(doc, t)}</b></span></>}
        {preliminaryAccepted && doc.status === "pending"
          ? <span className={styles.mapAccepted}>{t("mapPreliminaryAccepted")}</span>
          : <span><b>{qualification(t, doc.status)}</b></span>}
        {overview && doc.sources.some(source => (source.metadata?.producer ?? source.producer) === "quest-webxr-dev-cdp") &&
          <strong>{t("mapTestMaterial")}</strong>}
      </div>
      <details className={styles.sources}>
        <summary>{t("mapTechnical")}</summary>
        <div className={styles.mapDetails}>
          <span>{t("mapIdentifier")} <b>{doc.map_id}</b></span>
          <span>{t("mapRevision")} <b>{doc.revision}</b></span>
          <span>{t("mapFrame")} <b>{doc.frame.id}</b></span>
          <span>SHA-256 <b>{record.sha256}</b></span>
          {preliminaryAccepted && doc.status === "pending" && <span>{t("mapQualification")} <b>{qualification(t, doc.status)}</b></span>}
          <span>{t("mapUnit")} <b>{doc.frame.unit}</b></span>
          <span>{t("mapHandedness")} <b>{doc.frame.handedness}</b></span>
          <span>{t("mapAxes")} <b>{doc.frame.axes.join(" / ")}</b></span>
        </div>
      </details>
      <div className={styles.scanActions}>
        <button aria-pressed={!view3D} onClick={() => setView3D(false)}>{t("mapView2D")}</button>
        <button aria-pressed={view3D} disabled={!geometry.length} onClick={() => setView3D(true)}>{t("mapView3D")}</button>
      </div>
      {staged && <LayerInventory layers={doc.layers} count={doc.layers.length} t={t}/>}
      {renderControls?.(record)}
      {!overview && geometry.length === 0 && <p>{t("mapNo3D")}</p>}
      {view3D ? <OrbitPreview layers={geometry} frame={doc.frame} t={t} pose={pose} compact={overview} /> : <>
      {doc.layers.length > 1 && <label>{t("mapLayer")}
        <select aria-label={t("mapLayer")} value={layer.layer_id} onChange={event => setSelectedLayer(event.target.value)}>
          {doc.layers.map(item => <option key={item.layer_id} value={item.layer_id}>{item.layer_id} · {item.kind}</option>)}
        </select>
      </label>}
      <LayerPreview key={layer.layer_id} layer={layer} frame={doc.frame} t={t} />
      </>}
    </div>
  );
}

function StagedPreview({ url, refValue, request, t, pose }: Readonly<{
  url: string; refValue: MapRef; pose?: ScanPose; request: Transport["request"]; t: Translate;
}>) {
  const {map_id, revision, sha256} = refValue;
  const staged = useMemo(() => ({url, ref: {map_id, revision, sha256}}), [url, map_id, revision, sha256]);
  return <RevisionView staged={staged} request={request} t={t} pose={pose} />;
}

function MapCatalog({ request, uuid, t, lang, initialSelection, initialObject, editor, onEdit, onDirty, onCamera, onSelect, room, onRoom, filter, setFilter, workspace, onOpenMap, bindingRevision }: Readonly<Transport & {
  t: Translate; lang:Language; initialSelection: string; initialObject?:string;editor:boolean;
  room: LocationValue; onRoom: (value: LocationValue) => void; filter: boolean; setFilter: (value: boolean) => void;
  onSelect: (map?: Summary, objectId?: string) => void; onEdit:(map:Summary)=>void;onDirty:(dirty:boolean)=>void;onCamera?:(source:string,device:string | undefined,id:string,map?:MapRef)=>void;
  workspace?: boolean; onOpenMap?: (map: Summary) => void; bindingRevision?: number;
}>) {
  const [result, setResult] = useState<ReadResult<Summary[]>>();
  const [sort, setSort] = useState<CatalogueSort>("newest");
  const bindings = useRoomMapBindings(request, true, bindingRevision);
  const [attempt, setAttempt] = useState(0);
  const loaded = result?.request === request && result.attempt === attempt ? result : undefined;
  const failed = loaded?.failed === true;
  const maps = loaded?.failed === false ? loaded.value : undefined;
  function refresh() {
    bindings.reload();
    setAttempt(n => n + 1);
  }
  useEffect(() => {
    const controller = new AbortController();
    request<{ maps: Summary[] }>(mapPath, { signal: controller.signal, method: "GET", cache: "no-store", redirect: "error" })
      .then(result => {
        if (!Array.isArray(result.maps) || !result.maps.every(validSummary)) throw new Error("map_catalog");
        if (!controller.signal.aborted) setResult({ request, attempt, failed: false, value: result.maps });
      })
      .catch(() => {
        if (!controller.signal.aborted) setResult({ request, attempt, failed: true });
      });
    return () => controller.abort();
  }, [request, attempt]);
  const references = referenceMaps(bindings, maps ?? []);
  const bound = room.room ? roomMaps(bindings, room, references) : references;
  const preferred = workspace && room.room && maps ? [...bound, ...maps.filter(item => !bound.includes(item) &&
    item.building === room.building && item.level === room.level && item.room === room.room)] : bound;
  const ordered = maps && [...preferred, ...references.filter(item => !preferred.includes(item)),
    ...maps.filter(item => !references.includes(item) && !preferred.includes(item))];
  const visible = ordered && filter ? bindings.snapshot && (workspace ? preferred : roomMaps(bindings, room, ordered)) : ordered;
  const catalogueRows = visible && [...visible].sort((a, b) => byDate(a.created_ms, b.created_ms, sort));
  const preliminaryAccepted = (item: Summary) => item.status === "pending" && references.includes(item);
  const ready = !!bindings.snapshot || bindings.failed;
  const current = initialSelection ? visible?.find(item => mapKey(item) === initialSelection) : visible?.[0];
  if (editor && ordered && (ready || initialSelection || initialObject)) return <SpatialObjects maps={ordered} request={request} uuid={uuid} t={t} lang={lang}
    initialObject={initialObject} selectedMap={initialSelection ? ordered.find(item => mapKey(item) === initialSelection) : preferred.find(item => item.frame.unit === "m") ?? preferred[0]}
    preliminaryMaps={references.filter(preliminaryAccepted)}
    onDirty={onDirty} onCamera={onCamera} onMapChange={onSelect} initialRoom={filter || workspace ? room.room : ""} workspaceRoom={workspace ? room : undefined}/>;
  return (
    <div className={styles.mapPreview}>
      <div className={styles.bar}>
        <button onClick={refresh} disabled={bindings.busy || (!failed && !maps)}><RefreshCw size={16} />{t("mapRefresh")}</button>
      </div>
      {failed && <p role="alert">{t("mapReadFailed")}</p>}
      {!failed && !maps && <p role="status">{t("loading")}</p>}
      {maps?.length === 0 && <p role="status">{t("mapEmpty")}</p>}
      {maps && maps.length > 0 && <RoomMapContext room={room} onRoom={onRoom} filter={filter} setFilter={setFilter} state={bindings} t={t} showLocation={!workspace}/>}
      {visible && filter && visible.length === 0 && <p role="status">{t("mapRoomEmpty")}</p>}
      {visible && initialSelection && !current && (!filter || visible.length > 0) && <p role="status">{t("mapSelectionMissing")}</p>}
      {workspace && catalogueRows && <div className={roomStyles.sourceTable} data-map-catalogue>
        <h3>{t("catalogueMapHistory")} ({catalogueRows.length})</h3>
        <CatalogueSortField t={t} value={sort} onChange={setSort}/>
        {catalogueRows.map(item => <article key={mapKey(item)} className={roomStyles.sourceRow}>
          <div><strong>{sourcesLabel(item, t)} · {item.revision}</strong>
            <small>{t("catalogueCreated")}: {dateLabel(item.created_ms, t, lang)}</small>
            {item.sources?.filter(source => source.captured_ms).map(source => <small key={source.source_id}>{mapSourceLabel(source, t)} · {t("catalogueCapture")}: {dateLabel(source.captured_ms, t, lang)}</small>)}
            <small title={item.map_id}>{displayId(item.map_id)} · {item.frame.unit} · {qualification(t, item.status)}</small>
            <LayerInventory layers={item.layer_summaries} count={item.layer_count} t={t}/>
            <details><summary>{t("mapTechnical")}</summary>
              <small>{[item.building, item.level, item.room].filter(Boolean).join(" / ") || (room.room && bound.includes(item) ? room.room : t("workspaceUnassigned"))}</small>
              {item.layer_summaries?.map(layer => <small key={layer.layer_id}>{layer.source_id} / {layer.source_revision} · {layer.layer_id} · {layer.semantic ?? layer.kind}</small>)}
            </details>
            {preliminaryAccepted(item) && <small>{t("mapPreliminaryAccepted")}</small>}
          </div>
          <button onClick={() => onOpenMap?.(item)}>{spatialText(lang, "openMap")}</button>
        </article>)}
      </div>}
      {!workspace && !!visible?.length && <label>{t("mapIdentifier")}
          <select aria-label={t("mapIdentifier")} value={current ? mapKey(current) : ""} onChange={event => onSelect(visible.find(item => mapKey(item) === event.target.value))}>
            {!current && <option value="">{t("locationSelect")}</option>}
            {visible.map(item => <option key={mapKey(item)} value={mapKey(item)}>
              {sourcesLabel(item, t)} · {displayId(item.map_id)}{(maps ?? []).filter(other => other.map_id === item.map_id).length > 1 ? " / " + item.revision : ""}
              {item.created_ms ? " · " + new Date(item.created_ms).toLocaleDateString() : ""}
              {preliminaryAccepted(item) ? " · " + t("mapPreliminaryAccepted") : ""}
            </option>)}
          </select>
        </label>}
      {!workspace && current && <>
        <button onClick={()=>onEdit(current)}>{t("objectEdit")}</button>
        <RevisionView overview key={JSON.stringify([mapKey(current), current.sha256])} summary={current} request={request} t={t} preliminaryAccepted={preliminaryAccepted(current)} renderControls={record => <RoomMapControls record={record} room={room} state={bindings} t={t} />}/>
      </>}
    </div>
  );
}

type SpatialMapProps = Readonly<Transport & {
  t:Translate;lang?:Language;objectId?:string;onCamera?:(source:string,device:string | undefined,id:string,map?:MapRef)=>void;active?:boolean;
}>;
type SourceTab = "catalog" | "maps" | "scans" | "registration" | "spaces" | "locations" | "world" | "calibration" | "mission";
type WorkspaceSection = "map" | "objects" | "sources" | "reconstructions" | "scanning" | "settings";
export type SpatialMapWorkspace = Readonly<{
  section: WorkspaceSection; room: LocationValue; onRoom: (value: LocationValue) => void;
  onSection: (section: WorkspaceSection) => void; context: RoomContext | null; occupancy: RoomOccupancy | null;
  requestOccupancy: (enabled: boolean) => void; refreshContext: () => void;
  visualRefreshEpoch?: number;
  onDirty?: (dirty: boolean) => void; canLeave?: () => boolean; calibration?: ReactNode; diagnostics?: ReactNode; onNavigate?: () => void;
}>;

export function SpatialMaps(props: SpatialMapProps & {workspace?: SpatialMapWorkspace}) {
  return props.workspace ? <WorkspaceSpatialMaps {...props} workspace={props.workspace}/> : <LegacySpatialMaps {...props}/>;
}

function LegacySpatialMaps({ request, uuid, t, lang = "pl", objectId, onCamera, active = false }: SpatialMapProps) {
  const [open, setOpen] = useState(Boolean(objectId));
  const [tab, setTab] = useState<"maps" | "scans" | "registration" | "spaces" | "objects" | "locations" | "world">(objectId?"objects":"maps");
  const [selection, setSelection] = useState("");
  const [targetObject,setTargetObject] = useState(objectId);
  const [dirty,setDirty] = useState(false);
  const [room, setRoom] = useState<LocationValue>({building: "", level: "", room: ""});
  const [filter, setFilter] = useState(false);
  const [routeEpoch, setRouteEpoch] = useState(0);
  const routeGuard = useRef({dirty, t, href: ""});
  routeGuard.current = { ...routeGuard.current, dirty, t };
  const markDirty=useCallback((value:boolean)=>setDirty(value),[]);
  const section=useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    if (active && section.current) {
      section.current.open = true;
      setOpen(true);
    }
  }, [active]);
  function navigate(next: typeof tab, selected = selection, object?: string, push = true) {
    if ((tab === "objects" || tab === "locations") && next !== tab && dirty && !window.confirm(t("objectDraft"))) return;
    setSelection(selected);
    setTargetObject(object);
    setTab(next);
    if (!push) return;
    const url = new URL(window.location.href);
    for (const param of ["map", "revision", "object", "view", "source", "device"]) url.searchParams.delete(param);
    if (selected) {
      const [mapId, revision] = JSON.parse(selected);
      url.searchParams.set("map", mapId);
      url.searchParams.set("revision", revision);
    }
    if (object) url.searchParams.set("object", object);
    url.searchParams.set("view", next);
    if (url.href !== window.location.href) window.history.pushState(null, "", url);
    routeGuard.current.href = url.href;
  }
  function switchTab(next: typeof tab) {navigate(next, selection, next === "objects" ? targetObject : undefined);}
  useEffect(()=>{
    if(!objectId)return;
    const target=section.current;
    if(target)target.open=true;
    setOpen(true);setTab("objects");setTargetObject(objectId);
  },[objectId]);
  useEffect(()=>{
    function readRoute(event?: Event) {
      const guard = routeGuard.current;
      const params = new URLSearchParams(window.location.search);
      const view = params.get("view");
      const id = params.get("object") ?? undefined;
      const map = params.get("map"), revision = params.get("revision");
      if (view === "live" || view === "library" || view === "calibration" ||
          (event && !view && !id && !(map && revision))) return;
      if (event && guard.href === window.location.href) return;
      if (event && guard.dirty && !window.confirm(guard.t("objectDraft"))) {
        window.history.pushState(null, "", guard.href);
        return;
      }
      guard.href = window.location.href;
      if (event) setRouteEpoch(value => value + 1);
      const next = id ? "objects" : view === "maps" || view === "objects" || view === "scans" ||
        view === "registration" || view === "spaces" || view === "locations" || view === "world" ? view : map && revision ? "objects" : "maps";
      setTargetObject(id);
      setSelection(map && revision ? mapKey({map_id: map, revision}) : "");
      setTab(next);
      if (id || (map && revision) || view) {
        setOpen(true);
        if (section.current) section.current.open = true;
      }
    }
    readRoute();
    window.addEventListener("popstate", readRoute);
    window.addEventListener("vision-route", readRoute);
    return () => {
      window.removeEventListener("popstate", readRoute);
      window.removeEventListener("vision-route", readRoute);
    };
  },[]);
  function openMap(ref: MapRef) {setFilter(false);navigate("maps", mapKey(ref));}
  function editMap(ref: Summary) {
    if (!selection) {
      const current = new URL(window.location.href);
      current.searchParams.set("map", ref.map_id);
      current.searchParams.set("revision", ref.revision);
      current.searchParams.set("view", "maps");
      window.history.replaceState(null, "", current);
    }
    navigate("objects", mapKey(ref));
  }
  function selectMap(map?: Summary, id?: string) {navigate(tab, map ? mapKey(map) : "", id);}
  return (
    <details ref={section} className={styles.sources} onToggle={event=>{
      if(!event.currentTarget.open&&dirty&&!window.confirm(t("objectDraft"))){event.currentTarget.open=true;return;}
      setOpen(event.currentTarget.open);
    }}>
      <summary><span className={styles.mapTitle}><Map size={18}/>{t("mapTitle")}</span></summary>
      {open && <LocationProvider request={request}>
        <nav className={styles.scanActions}>
          <button aria-pressed={tab === "maps"} onClick={() => switchTab("maps")}>{t("mapSaved")}</button>
          <button aria-pressed={tab === "world"} onClick={() => switchTab("world")}>{t("worldTitle")}</button>
          <button aria-pressed={tab === "objects"} onClick={() => switchTab("objects")}>{t("objectCatalog")}</button>
          <button aria-pressed={tab === "scans"} onClick={() => switchTab("scans")}>{t("scanTitle")}</button>
          <button aria-pressed={tab === "registration"} onClick={() => switchTab("registration")}>{t("registrationTitle")}</button>
          <button aria-pressed={tab === "spaces"} onClick={() => switchTab("spaces")}>{t("spaceTitle")}</button>
          <button aria-pressed={tab === "locations"} onClick={() => switchTab("locations")}>{t("locationTitle")}</button>
        </nav>
        {(tab === "maps"||tab==="objects") && <MapCatalog key={routeEpoch} request={request} uuid={uuid} t={t} lang={lang}
          initialSelection={selection} initialObject={targetObject} editor={tab==="objects"} onEdit={editMap}
          onDirty={markDirty} onCamera={onCamera} onSelect={selectMap}
          room={room} onRoom={setRoom} filter={filter} setFilter={setFilter} />}
        {tab === "scans" && <SpatialScans request={request} uuid={uuid} t={t} onOpenMap={openMap}
          renderPreview={(url, ref, pose) => <StagedPreview key={ref.sha256} url={url} refValue={ref} request={request} t={t} pose={pose} />} />}
        {tab === "registration" && <>
          <EnvironmentQualification request={request} t={t} />
          <SpatialRegistration request={request} t={t} validateMap={validSummary} renderMap={summary => <RevisionView key={summary.sha256} summary={summary} request={request} t={t} />} />
        </>}
        {tab === "spaces" && <SpatialSpaces request={request} t={t} onOpenMap={openMap} />}
        {tab === "world" && <SpatialWorld request={request} t={t} validateMap={validSummary}
          renderMap={summary => <RevisionView key={JSON.stringify([mapKey(summary), summary.sha256])} summary={summary} request={request} t={t}/>} />}
        {tab === "locations" && <LocationManager uuid={uuid} t={t} onDirty={markDirty} />}
      </LocationProvider>}
    </details>
  );
}

const catalogueTabs: SourceTab[] = ["catalog", "maps"];
const settingTabs: SourceTab[] = ["registration", "calibration", "spaces", "locations", "world", "mission"];
const sourceTabs: SourceTab[] = [...catalogueTabs, ...settingTabs, "scans"];

function readWorkspaceRoute() {
  const params = new URLSearchParams(typeof window === "undefined" ? "" : window.location.search);
  const map = params.get("map"), revision = params.get("revision");
  const legacyView = params.get("view");
  const tab = params.get("sourceTab") ?? (params.get("section") === "diagnostics" ? "mission" : legacyView === "maps" ? null : legacyView);
  return {
    selection: map && revision ? mapKey({map_id: map, revision}) : "",
    object: params.get("object") ?? undefined,
    tab: sourceTabs.find(value => value === tab) ?? "catalog" as SourceTab,
    shared: params.get("model") === "shared",
    scan: params.get("scan") ?? undefined,
  };
}

function RoomMapViewer({request, t, lang, workspace, selection, preferShared, active, onSelect, onEdit, onSources, onHistory}: Readonly<{
  request: Transport["request"]; t: Translate; lang: Language; workspace: SpatialMapWorkspace;
  selection: string; preferShared: boolean; active: boolean;
  onSelect: (map?: Summary, shared?: boolean) => void; onEdit: (map: Summary) => void; onSources: () => void; onHistory: (id?: string) => void;
}>) {
  const {context, room, occupancy, requestOccupancy, refreshContext} = workspace;
  const [modelMode, setModelMode] = useState<ReferenceViewMode>("passability");
  const [outside, setOutside] = useState<{selection: string; request: Transport["request"]; value?: Summary; failed?: boolean} | null>(null);
  const [attempt, setAttempt] = useState(0);
  const refs = context?.source_refs.filter(item => validSummary(item.summary) && item.reference.sha256 === item.summary.sha256 &&
    mapKey(item.reference) === mapKey(item.summary)) ?? [];
  const exact = refs.find(item => mapKey(item.reference) === selection);
  const cachedExact = useRef<{request: Transport["request"]; summary: Summary} | null>(null);
  if (exact) cachedExact.current = {request, summary: exact.summary};
  const previousExact = cachedExact.current?.request === request && mapKey(cachedExact.current.summary) === selection ? cachedExact.current.summary : undefined;
  const needsOutside = !!selection && !exact && !previousExact && active;
  useEffect(() => {
    if (!needsOutside) return;
    const controller = new AbortController();
    request<{maps: Summary[]}>(mapPath, {signal: controller.signal, cache: "no-store"})
      .then(result => {
        if (!Array.isArray(result.maps) || !result.maps.every(validSummary)) throw new Error("map_catalog");
        if (!controller.signal.aborted) setOutside({selection, request, value: result.maps.find(item => mapKey(item) === selection)});
      }).catch(() => { if (!controller.signal.aborted) setOutside({selection, request, failed: true}); });
    return () => controller.abort();
  }, [needsOutside, request, selection, attempt]);
  const preferred = refs.find(item => item.preferred && item.summary.status !== "invalid" && item.summary.frame.unit === "m") ??
    refs.find(item => item.preferred && item.summary.status !== "invalid") ?? refs.find(item => item.summary.status !== "invalid") ?? refs[0];
  const cachedDefault = useRef<{request: Transport["request"]; summary?: Summary; shared: boolean} | null>(null);
  if (context) cachedDefault.current = {request, summary: preferred?.summary,
    shared: Boolean(context.reference_layout || (context.readiness.shared_geometry && context.shared_space_ref)) || !preferred};
  const previousDefault = cachedDefault.current?.request === request ? cachedDefault.current : null;
  const currentOutside = outside?.request === request && outside.selection === selection ? outside : null;
  const selected = selection ? exact?.summary ?? previousExact ?? currentOutside?.value : previousDefault?.summary;
  const shared = !selection && (preferShared || (previousDefault?.shared ?? true));
  const visual = useVisualVariant(request, room, context, active && shared, lang, workspace.visualRefreshEpoch);
  const needsOccupancy = !context?.reference_layout || modelMode === "passability";
  const bindings = useRoomMapBindings(request, active && !shared && !!selected, context?.binding_revision);
  const text = (key: Parameters<typeof spatialText>[1]) => spatialText(lang, key);
  useEffect(() => {
    const enabled = active && shared && needsOccupancy && (!!context?.shared_space_ref || !!context?.readiness.offline_planning);
    requestOccupancy(enabled);
    return () => { if (enabled) requestOccupancy(false); };
  }, [active, shared, needsOccupancy, context?.readiness.offline_planning, context?.shared_space_ref?.space_id, context?.shared_space_ref?.revision, requestOccupancy]);
  function refresh() {
    setOutside(null);
    cachedExact.current = null;
    setAttempt(value => value + 1);
    if (!shared) bindings.reload();
    refreshContext();
  }
  const controls = <>
    <label>{text("selectRevision")}
      <select aria-label={text("selectRevision")} value={shared ? "shared" : selected ? mapKey(selected) : ""} onChange={event => {
        if (event.target.value === "shared") onSelect(undefined, true);
        else onSelect(refs.find(item => mapKey(item.reference) === event.target.value)?.summary ??
          (selected && mapKey(selected) === event.target.value ? selected : undefined));
      }}>
        <option value="shared">{text("shared")} · {text(context?.shared_space_status ?? "pending")}</option>
        {!selected && !shared && <option value="">{t("locationSelect")}</option>}
        {[...refs].sort((a,b) => byDate(a.summary.created_ms,b.summary.created_ms)).map(item => <option key={mapKey(item.reference)} value={mapKey(item.reference)}>{sourcesLabel(item.summary, t)} · {displayId(item.reference.map_id)} / {item.reference.revision} · {dateLabel(item.summary.created_ms,t,lang)} · {text(item.registration_status)}</option>)}
        {selected && !refs.some(item => mapKey(item.reference) === mapKey(selected)) && <option value={mapKey(selected)}>{sourcesLabel(selected, t)} · {displayId(selected.map_id)} / {selected.revision}</option>}
      </select>
    </label>
    <button onClick={onSources}>{text("sourceCatalogue")}</button>
    {!shared && <button onClick={refresh}>{t("mapRefresh")}</button>}
  </>;
  if (shared) return <>
    {active && context?.reference_layout && <ModelCaptureStatus request={request} room={room} context={context} t={t} lang={lang} refreshEpoch={workspace.visualRefreshEpoch} onHistory={() => onHistory(context.reference_layout?.quest_supplement?.operation_id)}/>}
    <SharedOccupancy context={context} occupancy={occupancy} controls={controls} t={t} lang={lang} refresh={refreshContext} mode={modelMode} onMode={setModelMode} active={active}
      visualLayout={visual.layout} visualNote={visual.note} onNavigate={workspace.onNavigate}
      onOpenSource={ref => { const item = refs.find(candidate => mapKey(candidate.reference) === mapKey(ref) && candidate.reference.sha256 === ref.sha256); if (item) onSelect(item.summary); }} onHistory={onHistory}/>
  </>;
  if (!selected) return <div className={roomStyles.viewer}><div className={roomStyles.viewport}>
    {currentOutside ? <p role="alert">{t(currentOutside.failed ? "mapReadFailed" : "mapSelectionMissing")} <button onClick={refresh}>{t("retry")}</button></p> : <p role="status">{t("loading")}</p>}
  </div><aside className={roomStyles.sidebar}>{controls}</aside></div>;
  return <RevisionView key={`${mapKey(selected)}/${selected.sha256}`} summary={selected} request={request} t={t}
    preliminaryAccepted={refs.some(item => item.preferred && item.reference.sha256 === selected.sha256)}
    workspace={{lang, layout: layoutForSource(context, selected), controls: <>{controls}<button onClick={() => onEdit(selected)}>{t("objectEdit")}</button></>}}
    renderControls={record => <><RoomMapControls record={record} room={room} state={bindings} t={t}/>
      {(bindings.failed || bindings.error) && <p role="alert">{t(bindings.error === "conflict" ? "mapBindingConflict" : "mapBindingFailed")}
        <button onClick={bindings.reload}>{t("retry")}</button></p>}
    </>}/>;
}

function CalibrationProfileCard({profile, lang, current}: Readonly<{profile: RoomContext["camera_profiles"][number]; lang: Language; current: boolean}>) {
  const text = (key: Parameters<typeof spatialText>[1]) => spatialText(lang, key);
  return <article className={roomStyles.sourceCard}>
    <strong>{text(current ? "calibrationCurrent" : "calibration")}</strong>
    <p>{profile.template_id}</p><small>{profile.id} / {profile.revision}</small>
    <p>{profile.status} · {text(profile.scope_status)}</p>
    {profile.results.map((result, index) => <small key={index}>{result.source_id} · {result.modality} · {result.status}</small>)}
  </article>;
}
function SourceOverview({context, lang, t, onOpen}: Readonly<{context: RoomContext | null; lang: Language; t: Translate; onOpen: (map: Summary) => void}>) {
  const text = (key: Parameters<typeof spatialText>[1]) => spatialText(lang, key);
  const profiles = context?.camera_profiles ?? [];
  const scoped = profiles.filter(profile => profile.scope_status === "scoped");
  // The context already scopes profiles to the selected room; revisions are per template.
  const current = scoped.filter(profile => !scoped.some(other => other.template_id === profile.template_id && other.revision > profile.revision));
  const history = profiles.filter(profile => !current.includes(profile)).sort((a, b) => b.revision - a.revision);
  return <section>
    <h3>{text("sources")}</h3>
    {context && context.source_refs.length === 0 && <p>{text("emptyRoom")}</p>}
    <div className={roomStyles.sourceCards}>
      {[...(context?.source_refs ?? [])].sort((a,b) => byDate(a.summary.created_ms,b.summary.created_ms)).map(item => <article key={mapKey(item.reference)} className={roomStyles.sourceCard}>
        <strong>{sourcesLabel(item.summary, t)}</strong>
        <small title={item.reference.map_id}>{displayId(item.reference.map_id)} / {item.reference.revision}</small>
        <small>{t("catalogueCreated")}: {dateLabel(item.summary.created_ms,t,lang)}</small>
        <LayerInventory layers={item.summary.layer_summaries ?? item.layers} count={item.summary.layer_count} t={t}/>
        <p>{item.summary.frame.unit} · {qualification(t, item.summary.status)} · {text(item.registration_status)}</p>
        {item.preferred && <small>{text("preferred")}</small>}
        <details><summary>{text("provenance")}</summary><div className={roomStyles.meta}>
          <span>SHA-256 {item.reference.sha256}</span>
          {item.bindings?.map(binding => <span key={`${binding.zone_layer_id}/${binding.zone_id}`}>{binding.zone_layer_id ? `${binding.zone_layer_id}${binding.zone_id ? ` / ${binding.zone_id}` : ""}` : t("mapWhole")}</span>)}
          {item.layers?.map(layer => <div key={layer.layer_id} className={roomStyles.meta}>
            <b>{layer.layer_id} · {layer.semantic}</b>
            <small>{layer.status} · {text(layer.registration_status)}{!layer.room_assigned && ` · ${text("areaUnassigned")}`}</small>
            <small>{layer.frame_id} · {layer.source_id} / {layer.source_revision}</small>
          </div>)}
        </div></details>
        <button onClick={() => onOpen(item.summary)}>{text("openMap")}</button>
      </article>)}
      {context?.robots.map(robot => <article key={robot.source_id} className={roomStyles.sourceCard}>
        <strong>{robot.source_id === "rider" ? "Rider-Pi" : "Loona"}</strong><p>{robot.source_id === "rider" && context.reference_layout ? text("referenceRobot") : `${text("robotPose")} · ${t("unknown")}`}</p>
      </article>)}
      {current.map(profile => <CalibrationProfileCard key={profile.id} profile={profile} lang={lang} current/>)}
    </div>
    {!!history.length && <details><summary>{text("calibrationHistory")} ({history.length})</summary>
      <div className={roomStyles.sourceCards}>{history.map(profile => <CalibrationProfileCard key={profile.id} profile={profile} lang={lang} current={false}/>)}</div>
    </details>}
  </section>;
}

function WorkspaceSpatialMaps({request, uuid, t, lang = "pl", objectId, onCamera, active = true, workspace}: SpatialMapProps & {workspace: SpatialMapWorkspace}) {
  const [route, setRoute] = useState(readWorkspaceRoute);
  const [filter, setFilter] = useState(false);
  const [routeEpoch, setRouteEpoch] = useState(0);
  const dirty = useRef(false);
  const localHref = useRef(typeof window === "undefined" ? "" : window.location.href);
  const markDirty = useCallback((value: boolean) => { dirty.current = value; workspace.onDirty?.(value); }, [workspace.onDirty]);
  const {section, room} = workspace;
  const text = (key: Parameters<typeof spatialText>[1]) => spatialText(lang, key);
  const [initialMap, setInitialMap] = useState(section === "map");
  useEffect(() => { if (section === "map") setInitialMap(true); }, [section]);
  useEffect(() => {
    function sync() {
      if (localHref.current === window.location.href) return;
      localHref.current = window.location.href;
      dirty.current = false;
      setRoute(readWorkspaceRoute());
      setRouteEpoch(value => value + 1);
    }
    window.addEventListener("popstate", sync);
    window.addEventListener("vision-route", sync);
    sync();
    return () => { window.removeEventListener("popstate", sync); window.removeEventListener("vision-route", sync); };
  }, [section, room.building, room.level, room.room]);
  useEffect(() => { if (objectId) setRoute(previous => ({...previous, object: objectId})); }, [objectId]);
  function navigate(next: WorkspaceSection, selected = route.selection, object?: string, tab = route.tab, shared = false, scan?: string, targetRoom?: RoomRef) {
    const changesRoom = targetRoom && (room.building !== targetRoom.building_id || room.level !== targetRoom.level_id || room.room !== targetRoom.room_id);
    if (changesRoom || next !== section || selected !== route.selection || object !== route.object || ((next === "sources" || next === "settings") && route.tab !== tab)) {
      if (workspace.canLeave ? !workspace.canLeave() : dirty.current && !window.confirm(t("objectDraft"))) return;
      markDirty(false);
    }
    const url = new URL(window.location.href);
    for (const param of ["map", "revision", "object", "source", "device", "model", "sourceTab", "scan"]) url.searchParams.delete(param);
    if (selected) {
      const [mapId, revision] = JSON.parse(selected);
      url.searchParams.set("map", mapId);
      url.searchParams.set("revision", revision);
    }
    if (object) url.searchParams.set("object", object);
    if (shared) url.searchParams.set("model", "shared");
    if (scan) url.searchParams.set("scan", scan);
    if (targetRoom) {
      url.searchParams.set("building",targetRoom.building_id);
      url.searchParams.set("level",targetRoom.level_id);
      url.searchParams.set("room",targetRoom.room_id);
    }
    if (next === "sources" || next === "settings") url.searchParams.set("sourceTab", tab);
    url.searchParams.set("view", "maps");
    url.searchParams.set("section", next);
    if (url.href !== window.location.href) window.history.pushState(null, "", url);
    localHref.current = url.href;
    setRoute({selection: selected, object, tab, shared, scan});
    if (next !== section) workspace.onSection(next);
    window.dispatchEvent(new Event("vision-route"));
  }
  const openMap = (ref: MapRef | Summary, targetRoom?: RoomRef) => navigate("map", mapKey(ref), undefined, undefined, false, undefined, targetRoom);
  const editMap = (ref: Summary) => navigate("objects", mapKey(ref));
  const selectMap = (map?: Summary, id?: string) => navigate(section, map ? mapKey(map) : "", id);
  const roomKey = JSON.stringify([room.building, room.level, room.room]);
  const label = (tab: SourceTab) => tab === "catalog" ? {pl:"Pomiary i sesje",en:"Captures and sessions",de:"Aufnahmen und Sitzungen"}[lang] : tab === "maps" ? text("sourceCatalogue") : tab === "calibration" ? text("calibration") :
    t(tab === "mission" ? "workspaceMissionDiagnostics" : tab === "scans" ? "scanTitle" : tab === "registration" ? "registrationTitle" : tab === "spaces" ? "spaceTitle" : tab === "locations" ? "locationTitle" : "worldTitle");
  const currentTab = section === "settings" ? (settingTabs.includes(route.tab) ? route.tab : "registration") : catalogueTabs.includes(route.tab) ? route.tab : "catalog";
  const openSession = (id?: string, targetRoom?: RoomRef) => navigate("scanning", "", undefined, "catalog", false, id, targetRoom);
  const openMeasurements = (id?: string) => navigate("sources", "", undefined, "catalog", false, id);
  const openHistory = (id?: string) => navigate("reconstructions", "", undefined, "catalog", false, id);
  const renderPreview = (url: string, ref: MapRef, pose?: ScanPose) => <StagedPreview key={ref.sha256} url={url} refValue={ref} request={request} t={t} pose={pose}/>;
  return <>
    {initialMap && <div hidden={section !== "map" || !active}>
      <RoomMapViewer key={roomKey} request={request} t={t} lang={lang} workspace={workspace} selection={route.selection} preferShared={route.shared}
        active={active && section === "map"} onSelect={(map, shared) => navigate("map", map ? mapKey(map) : "", undefined, route.tab, shared)}
        onEdit={editMap} onSources={() => navigate("sources", route.selection, undefined, "maps")} onHistory={openHistory}/>
    </div>}
    {active && section === "objects" && <MapCatalog key={`${roomKey}/${routeEpoch}`} request={request} uuid={uuid} t={t} lang={lang}
      initialSelection={route.selection} initialObject={route.object} editor onEdit={editMap} onDirty={markDirty} onCamera={onCamera} onSelect={selectMap}
      room={room} onRoom={workspace.onRoom} filter={filter} setFilter={setFilter} workspace bindingRevision={workspace.context?.binding_revision}/>}
    {active && section === "sources" && <>
      <nav className={styles.scanActions} aria-label={text("sources")}>
        {catalogueTabs.map(tab => <button key={tab} aria-pressed={currentTab === tab} onClick={() => navigate("sources", route.selection, undefined, tab)}>{label(tab)}</button>)}
      </nav>
      {currentTab === "catalog" && <MeasurementCatalogue request={request} room={room} context={workspace.context} t={t} lang={lang} initialSession={route.scan}
        onOpenSession={openSession} onOpenMap={openMap} renderPreview={renderPreview} onOpenMaps={() => navigate("sources", route.selection, undefined, "maps")}/>}
      {currentTab === "maps" && <><SourceOverview context={workspace.context} lang={lang} t={t} onOpen={openMap}/>
        <MapCatalog key={roomKey} request={request} uuid={uuid} t={t} lang={lang} initialSelection={route.selection} editor={false}
          onEdit={editMap} onDirty={markDirty} onCamera={onCamera} onSelect={selectMap} room={room} onRoom={workspace.onRoom}
          filter={filter} setFilter={setFilter} workspace onOpenMap={openMap} bindingRevision={workspace.context?.binding_revision}/></>}
    </>}
    {active && section === "scanning" && <SpatialScans key={roomKey + "/" + (route.scan ?? "")} mode="active" initialSession={route.scan} workspaceRoom={room} request={request} uuid={uuid} t={t} onOpenMap={openMap}
      onOpenHistory={openHistory} onOpenMeasurements={openMeasurements} renderPreview={renderPreview}/>}
    {active && section === "reconstructions" && <ReconstructionHistory request={request} t={t} lang={lang} room={room} context={workspace.context} initialSession={route.scan}
      onOpenSession={openSession} onOpenMap={openMap} renderPreview={renderPreview} onVisualVariantChanged={workspace.refreshContext}/>}
    {active && section === "settings" && <>
      <nav className={styles.scanActions} aria-label={t("workspaceSettings")}>
        {settingTabs.filter(tab => (tab !== "calibration" || workspace.calibration !== undefined) && (tab !== "mission" || workspace.diagnostics !== undefined)).map(tab =>
          <button key={tab} aria-pressed={currentTab === tab} onClick={() => navigate("settings", route.selection, undefined, tab)}>{label(tab)}</button>)}
      </nav>
      {currentTab === "calibration" && workspace.calibration}
      {currentTab === "mission" && workspace.diagnostics}
      {currentTab === "registration" && <><EnvironmentQualification request={request} t={t}/><SpatialRegistration request={request} t={t} validateMap={validSummary}
        renderMap={summary => <RevisionView key={summary.sha256} summary={summary} request={request} t={t}/>}/></>}
      {currentTab === "spaces" && <SpatialSpaces request={request} t={t} onOpenMap={openMap}/>}
      {currentTab === "world" && <SpatialWorld request={request} t={t} validateMap={validSummary}
        renderMap={summary => <RevisionView key={`${mapKey(summary)}/${summary.sha256}`} summary={summary} request={request} t={t}/>}/>}
      {currentTab === "locations" && <LocationManager uuid={uuid} t={t} onDirty={markDirty}/>}
    </>}
  </>;
}
