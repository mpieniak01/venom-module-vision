import type { Translate } from "./messages";

export type CatalogueSort = "newest" | "oldest";
export type LayerSummary = { layer_id: string; kind: string; semantic?: string | null; source_id?: string; source_revision?: string; status?: string };
type Message = Parameters<Translate>[0];

export function dateLabel(value: number | null | undefined, t: Translate, lang?: string) {
  return typeof value === "number" && Number.isFinite(value) && value > 0 && !Number.isNaN(new Date(value).getTime())
    ? new Date(value).toLocaleString(lang)
    : t("catalogueUnknownDate");
}

export function byDate(a: number | undefined, b: number | undefined, sort: CatalogueSort = "newest") {
  const valid = (value: number | undefined): value is number => typeof value === "number" && Number.isFinite(value) && value > 0;
  if (!valid(a)) return valid(b) ? 1 : 0;
  if (!valid(b)) return -1;
  return sort === "newest" ? b - a : a - b;
}

export function CatalogueSortField({t, value, onChange}: Readonly<{t: Translate; value: CatalogueSort; onChange: (value: CatalogueSort) => void}>) {
  return <label>{t("catalogueSort")} <select aria-label={t("catalogueSort")} value={value} onChange={event => onChange(event.target.value === "oldest" ? "oldest" : "newest")}>
    <option value="newest">{t("catalogueNewest")}</option>
    <option value="oldest">{t("catalogueOldest")}</option>
  </select></label>;
}

const kinds: Record<string, Message> = {grid: "catalogueGrid", points: "cataloguePoints", pointcloud: "catalogueCloud", mesh: "catalogueMesh", polygon: "cataloguePolygon"};
const semantics: Record<string, Message> = {wall: "catalogueWall", wallface: "catalogueWall", floor: "catalogueFloor", ceiling: "catalogueCeiling", door: "catalogueDoor", doorframe: "catalogueDoor", window: "catalogueWindow", windowframe: "catalogueWindow", room_centers: "catalogueRoomCenters", robot: "catalogueRobot", dock: "catalogueDock", route: "catalogueRoute"};

export function LayerInventory({layers, count, t}: Readonly<{layers?: LayerSummary[]; count: number; t: Translate}>) {
  const groups = new Map<string, number>();
  for (const layer of layers ?? []) {
    const kind = Object.hasOwn(kinds, layer.kind) ? kinds[layer.kind] : undefined;
    const semantic = layer.semantic && Object.hasOwn(semantics, layer.semantic) ? semantics[layer.semantic] : undefined;
    const label = [kind ? t(kind) : layer.kind, semantic ? t(semantic) : layer.semantic && layer.semantic !== "other" ? layer.semantic : ""].filter(Boolean).join(" · ");
    groups.set(label, (groups.get(label) ?? 0) + 1);
  }
  return <div><b>{t("scanInputLayers")}: {count}</b>
    <small style={{display:"block"}}>{groups.size ? [...groups].map(([label, total]) => total + " × " + label).join(" / ") : t("catalogueLayerMissing")}</small>
  </div>;
}
import {useEffect, useState} from "react";
import type {Language} from "./messages";
import type {MapReference, RoomContext, RoomRef} from "./room-context";
import {roomQuery} from "./room-context";
import type {LocationValue} from "./spatial-locations";
import type {ScanAttempt} from "./spatial-scan-coverage";
import type {ScanBundle} from "./spatial-comprehensive-scan";
import {api, type Transport} from "./stream";

export type CatalogueProps = {
  request: Transport["request"]; t: Translate; lang: Language; room: LocationValue;
  context: RoomContext | null; onOpenSession: (id: string, room?: RoomRef) => void; onOpenMap: (ref: MapReference, room?: RoomRef) => void;
  renderPreview?: (url: string, ref: MapReference) => React.ReactNode; initialSession?: string;
};
export type CatalogueSource = {source: "quest" | "h40" | "usb"; status: string; capture_status?: string; error?: string | null;
  map?: MapReference | null; input_map?: MapReference | null; layer_count?: number | null; point_count?: number | null;
  sample_count?: number | null; bundle?: ScanBundle | null};
export type CatalogueSession = {session_id: string; parent_session_id?: string | null; label: string; status: string;
  created_ms: number; updated_ms: number; building_id?: string | null; level_id?: string | null; room_id?: string | null; sources: CatalogueSource[]};
export function catalogueRoom(value: {building_id?: string | null; level_id?: string | null; room_id?: string | null}): RoomRef | undefined {
  const {building_id,level_id,room_id}=value;
  return building_id && level_id && room_id ? {building_id,level_id,room_id} : undefined;
}
export type CatalogueAttempt = ScanAttempt & {trajectory_samples?: number | null; bytes_total?: number; bytes_received?: number};
export type ResultArtifact = {kind: string; sha256: string; size_bytes: number; available: boolean};
type CaptureRef = {capture_id: string; manifest_sha256: string; reason?: string; contribution?: string};
export type HistoryResult = {result_id: string; session_id: string; operation_id: string; room: {building_id: string; level_id: string; room_id: string};
  saved_ms: number; status: string; algorithm?: string; group_id?: string; group_sha256?: string; capture_id?: string; capture_sha256?: string;
  map_ref?: MapReference; scene_map_ref?: MapReference; counts?: {points?: number; triangles?: number; colored_vertices?: number};
  observations?: {accepted: number; rejected: number}; qualification?: {geometry?: string; color?: string; shared_space?: string; navigation?: string; reasons?: string[]};
  texture?: {area_fraction?: number; textured_area_m2?: number; total_area_m2?: number; depth_supported_area_m2?: number; scene_visibility_only_area_m2?: number};
  artifacts: ResultArtifact[]; accepted_captures: CaptureRef[]; rejected_captures: CaptureRef[]};
export type HistoryData = {schema_version: 1; sessions: CatalogueSession[]; attempts: CatalogueAttempt[];
  results: HistoryResult[]; offset: number; limit: number; total: number; damaged: number;
  active_result?: HistoryResult | null; statuses?: string[]};
const idPattern = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/;
const shaPattern = /^[a-f0-9]{64}$/;
const operationPattern = /^[A-Za-z0-9_-]{1,64}$/;
const validId = (value:unknown) => typeof value === "string" && idPattern.test(value);
const validDigest = (value:unknown) => typeof value === "string" && shaPattern.test(value);
const validOperation = (value:unknown) => typeof value === "string" && operationPattern.test(value);
export function validMapRef(ref?: MapReference | null): ref is MapReference {
  return Boolean(ref && validId(ref.map_id) && validId(ref.revision) && validDigest(ref.sha256));
}
export function mapEqual(a?: MapReference | null, b?: MapReference | null) {
  return validMapRef(a) && validMapRef(b) && a.map_id === b.map_id && a.revision === b.revision && a.sha256 === b.sha256;
}
export function activeResult(result: HistoryResult, context: RoomContext | null) {
  const supp = context?.reference_layout?.quest_supplement, group = supp?.group_model;
  return Boolean(group && supp && result.operation_id === supp.operation_id && result.group_id === group.group_id &&
    result.result_id === group.result_id && mapEqual(result.map_ref, group.map_ref) &&
    result.room.room_id === context?.room.room_id && result.room.building_id === context?.room.building_id && result.room.level_id === context?.room.level_id);
}
export function currentActiveResult(data: HistoryData | undefined, context: RoomContext | null) {
  return data?.active_result && activeResult(data.active_result, context) ? data.active_result :
    data?.results.find(result => activeResult(result, context));
}
function validHistoryResult(result: HistoryResult) {
  return Boolean(result?.room && validDigest(result.result_id) && validOperation(result.operation_id) && Array.isArray(result.artifacts) &&
    Array.isArray(result.accepted_captures) && Array.isArray(result.rejected_captures));
}
export function resultBase(result: HistoryResult) {
  const encode = encodeURIComponent;
  return api + "/reconstruction/" + (result.group_id
    ? "operations/" + encode(result.operation_id) + "/groups/" + encode(result.group_id)
    : "captures/" + encode(result.capture_id ?? "" ));
}
export const resultPath = (result: HistoryResult) => resultBase(result) + "/results/" + encodeURIComponent(result.result_id);
export function captureMs(attempt?: CatalogueAttempt) {
  const value = attempt?.started_at ? Date.parse(attempt.started_at) : NaN;
  return Number.isFinite(value) ? value : undefined;
}
export const readCatalogue = (signal: AbortSignal): RequestInit => ({method: "GET", signal, cache: "no-store", redirect: "error"});
export const sessionPath = (id: string) => api + "/scans/" + encodeURIComponent(id);
export function bytesLabel(value: number | undefined) {
  return typeof value === "number" && Number.isFinite(value) ? (value / (1024 * 1024)).toFixed(1) + " MiB" : "—";
}
type HistoryOptions = {context?: RoomContext | null; sort?: CatalogueSort; status?: string; usage?: string;
  result_id?: string; operation_id?: string; enabled?: boolean};
export function useCatalogueHistory(request: Transport["request"], room: LocationValue, allRooms: boolean, revision?: string, offset = 0, options: HistoryOptions = {}) {
  const scope = allRooms ? "scope=all" : room.building && room.level && room.room ? "scope=room&" + roomQuery(room).toString() : "";
  const query = new URLSearchParams(scope);
  query.set("offset", String(offset)); query.set("limit", "250");
  const active = options.context?.reference_layout?.quest_supplement;
  const model = active?.group_model;
  const activeRoom = options.context?.room;
  if (active && model && activeRoom && validMapRef(model.map_ref) && validOperation(active.operation_id) &&
      validDigest(model.result_id) && validDigest(model.group_id) && validId(activeRoom.building_id) && validId(activeRoom.level_id) && validId(activeRoom.room_id)) {
    for (const [name,value] of Object.entries({active_operation_id:active.operation_id, active_group_id:model.group_id,
      active_result_id:model.result_id, active_map_id:model.map_ref.map_id, active_map_revision:model.map_ref.revision,
      active_map_sha256:model.map_ref.sha256, active_building_id:activeRoom.building_id,
      active_level_id:activeRoom.level_id, active_room_id:activeRoom.room_id})) query.set(name,value);
  }
  if (options.usage) query.set("usage",options.usage);
  if (options.sort) query.set("sort",options.sort);
  if (options.status) query.set("status",options.status);
  if (options.result_id) query.set("result_id",options.result_id);
  if (options.operation_id) query.set("operation_id",options.operation_id);
  const key = query.toString();
  const enabled = Boolean(scope) && options.enabled !== false;
  const [epoch, setEpoch] = useState(0);
  const [record, setRecord] = useState<{key: string; request: Transport["request"]; data?: HistoryData; error?: boolean}>();
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    request<HistoryData>(api + "/reconstruction/history?" + key, readCatalogue(controller.signal)).then(data => {
      if (data.schema_version !== 1 || !Array.isArray(data.sessions) || !Array.isArray(data.attempts) || !Array.isArray(data.results) ||
          !data.results.every(validHistoryResult) || (data.active_result != null && !validHistoryResult(data.active_result))) throw new Error("reconstruction_history");
      if (!controller.signal.aborted) setRecord({key, request, data});
    }).catch(() => {if (!controller.signal.aborted) setRecord({key, request, error:true});});
    return () => controller.abort();
  }, [request, key, enabled, revision, epoch]);
  const exact = enabled && record?.key === key && record.request === request ? record : undefined;
  return {data: exact?.data, error: exact?.error, enabled, reload: () => setEpoch(value => value + 1)};
}
export const catalogueText = {
  pl: {scope:"Zakres", room:"To pomieszczenie", all:"Wszystkie", source:"Źródło", layer:"Dane", status:"Stan zapisu", usage:"Wykorzystanie w bieżącym modelu", used:"Wykorzystane", unused:"Poza bieżącym modelem", unknown:"Nieustalone", saved:"Zapis wyniku", active:"Aktywny zapisany model", archived:"Wynik archiwalny", missing:"Brak pliku", duplicate:"Identyczna zawartość SHA", from:"Od daty", to:"Do daty", collected:"Zebrane", noRoom:"Wybierz pomieszczenie.", history:"Historia rekonstrukcji", modelNote:"Podgląd archiwum nie zmienia zapisanego modelu pokoju.", returnActive:"Wróć do aktywnego modelu", rebuild:"Przelicz z zapisanych danych", previousPage:"Poprzednia strona", nextPage:"Następna strona", damaged:"Nieczytelne wyniki w wybranym zakresie", profile:"Profile kamer", mapCatalogue:"Katalog rewizji", series:"Seria", finished:"Koniec pomiaru", stored:"Dane zweryfikowane", useNote:"Wykorzystanie ustalane z dokładnych referencji SHA."},
  en: {scope:"Scope", room:"This room", all:"All", source:"Source", layer:"Data", status:"Storage status", usage:"Use in current room model", used:"Used", unused:"Outside current model", unknown:"Unknown", saved:"Result saved", active:"Active saved model", archived:"Archived result", missing:"File unavailable", duplicate:"Identical SHA content", from:"From date", to:"To date", collected:"Collected", noRoom:"Select a room.", history:"Reconstruction history", modelNote:"Previewing archives keeps the saved room model selected.", returnActive:"Return to active model", rebuild:"Rebuild from saved data", previousPage:"Previous page", nextPage:"Next page", damaged:"Unreadable results in the selected scope", profile:"Camera profiles", mapCatalogue:"Revision catalogue", series:"Series", finished:"Capture ended", stored:"Verified data", useNote:"Usage follows exact SHA references."},
  de: {scope:"Bereich", room:"Dieser Raum", all:"Alle", source:"Quelle", layer:"Daten", status:"Speicherstatus", usage:"Nutzung im aktuellen Raummodell", used:"Verwendet", unused:"Außerhalb des aktuellen Modells", unknown:"Unbekannt", saved:"Ergebnis gespeichert", active:"Aktiv gespeichertes Modell", archived:"Archiviertes Ergebnis", missing:"Datei nicht verfügbar", duplicate:"Identischer SHA-Inhalt", from:"Ab Datum", to:"Bis Datum", collected:"Erfasst", noRoom:"Raum auswählen.", history:"Rekonstruktionsverlauf", modelNote:"Bei Archivvorschau bleibt das gespeicherte Raummodell ausgewählt.", returnActive:"Zum aktiven Modell", rebuild:"Aus gespeicherten Daten berechnen", previousPage:"Vorherige Seite", nextPage:"Nächste Seite", damaged:"Nicht lesbare Ergebnisse im ausgewählten Bereich", profile:"Kameraprofile", mapCatalogue:"Revisionskatalog", series:"Serie", finished:"Aufnahme beendet", stored:"Verifizierte Daten", useNote:"Nutzung anhand exakter SHA-Referenzen."},
} as const;

const catalogueStatuses: Record<string, Message> = {
  open:"scanOpen", finalizing:"scanFinalizing", finished:"scanFinished", cancelled:"scanCancelled",
  waiting:"scanWaiting", ready:"scanReady", published:"scanPublished", unavailable:"scanUnavailable",
  failed:"scanFailed", uploading:"scanBundleReceiving"
};
export function catalogueStatus(value: string, t: Translate, lang: Language) {
  if (value === "committed") return {pl:"Zapisany zweryfikowany",en:"Saved and verified",de:"Gespeichert und verifiziert"}[lang];
  if (value === "open") return {pl:"Otwarta sesja",en:"Open session",de:"Offene Sitzung"}[lang];
  return Object.hasOwn(catalogueStatuses,value) ? t(catalogueStatuses[value]) : value;
}
export function reconstructionStatus(value: string, t: Translate) {
  if (value === "pending") return t("scanReconstructPending");
  if (value === "unavailable") return t("scanReconstructUnavailable");
  if (value === "not_built") return t("scanReconstructMissing");
  return value;
}
