"use client";

import { useEffect, useState, type ReactNode } from "react";
import { RefreshCw } from "lucide-react";
import type { Translate } from "./messages";
import type { Summary } from "./spatial-maps";
import { readOptions, refKey, sameMap, type MapRef, type Placement } from "./spatial-objects-contract";
import { api, type FrameRef, type Transport } from "./stream";
import styles from "./vision.module.css";

type Room = { building_id?: string; level_id?: string; room_id: string; name?: string | null };
type Source = { source_id: string; name: string; motion: string; streams: string[];
  availability: "unknown"; synchronization: "unknown"; world_pose_available: false };
type Point = [number, number];
type Calibration = {
  profile_id: string; revision: number | string; room: Room; source_id: string; plane_id: string;
  cabinet_region: string | null; image_sha256: string | null; width: number | null; height: number | null; capture_id: string;
  support_px: Point[]; coordinate_frame: string | null; points: { pixel: Point; plane_xy_m: Point }[];
  natural_error_cm: number | null; validation_kind: string | null; calibration_status: string | null;
  projection_status: "local" | "unavailable"; sample_basis: "support_centroid" | null; role?: string | null; modality?: string | null;
  frame_ref?: FrameRef | null;
  map_position_available: false; world_pose_available: false; fusion_allowed: false; position_error_bound_m: null;
};
type Binding = { map: MapRef; room: Room; zone_layer_id: string | null; zone_id: string | null;
  status: "exact" | "mismatch" | "missing" | "unavailable"; active: boolean };
type EvidenceObject = {
  object_id: string; name: string; revision: number; status: "catalog_only" | "confirmed" | "recent" | "conflict";
  assigned_room: Room | string | null; observed_room: Room | null; last_seen_room: Room | string | null;
  confirmed_at: number | null; observed_at: number | null; captured_ms: number | null; capture_clock: string | null;
  source_id: string | null; source_name: string | null; room_conflict: boolean; room_candidates: Room[];
  placement: Placement | null; placement_map: MapRef | null; placement_status: "local" | "pending" | "map_mismatch" | "map_unavailable" | "none";
  observation_evidence_status: "stored" | "unavailable" | "none";
  observation_evidence: { frame_ref: FrameRef; observation_id: string; geometry_status?: string } | null;
};
type Snapshot = {
  schema_version: 1; basis: "stored_evidence"; status: "complete" | "partial";
  issues: string[]; truncated: string[]; active_map: MapRef | null; maps: Summary[]; bindings_revision: number | null;
  bindings: Binding[]; rooms: Room[]; sources: Source[]; calibrations: Calibration[]; objects: EvidenceObject[];
  world_fusion_available: false;
};
type Result = { request: Transport["request"]; attempt: number; value?: Snapshot; failed: boolean };

function isString(value: unknown): value is string { return typeof value === "string"; }
function finite(value: unknown): value is number { return typeof value === "number" && Number.isFinite(value); }
function validPoint(point: Point) { return Array.isArray(point) && point.length === 2 && point.every(finite); }
function validRef(ref: MapRef) {
  return !!ref && isString(ref.map_id) && isString(ref.revision) && /^[a-f0-9]{64}$/.test(ref.sha256);
}
function validRoom(room: Room) {
  return !!room && [room.building_id, room.level_id, room.room_id].every(isString);
}
function validSnapshot(data: Snapshot, validateMap: (summary: Summary) => boolean) {
  return data?.schema_version === 1 && data.basis === "stored_evidence" && data.world_fusion_available === false &&
    ["complete", "partial"].includes(data.status) && (data.active_map === null || validRef(data.active_map)) &&
    Array.isArray(data.issues) && data.issues.every(isString) && Array.isArray(data.truncated) && data.truncated.every(isString) &&
    Array.isArray(data.maps) && data.maps.every(validateMap) &&
    Array.isArray(data.rooms) && data.rooms.every(validRoom) && Array.isArray(data.bindings) &&
    data.bindings.every(row => validRef(row.map) && validRoom(row.room) && ["exact", "mismatch", "missing", "unavailable"].includes(row.status)) &&
    Array.isArray(data.sources) && data.sources.every(row => isString(row.source_id) && isString(row.name) &&
      Array.isArray(row.streams) && row.streams.every(isString) && row.availability === "unknown" && row.synchronization === "unknown" && row.world_pose_available === false) &&
    Array.isArray(data.calibrations) && data.calibrations.every(row =>
      [row.profile_id, row.source_id, row.plane_id, row.capture_id].every(isString) && isString(row.room?.room_id) &&
      (row.projection_status === "unavailable" ? row.coordinate_frame === null && row.points.length === 0 && row.support_px.length === 0 :
        row.projection_status === "local" && isString(row.coordinate_frame) && isString(row.image_sha256) &&
        finite(row.width) && row.width > 0 && finite(row.height) && row.height > 0) &&
      Array.isArray(row.support_px) && row.support_px.every(validPoint) &&
      Array.isArray(row.points) && row.points.every(sample => validPoint(sample.pixel) && validPoint(sample.plane_xy_m)) &&
      row.world_pose_available === false && row.map_position_available === false && row.fusion_allowed === false && row.position_error_bound_m === null) &&
    Array.isArray(data.objects) && data.objects.every(row => isString(row.object_id) && isString(row.name) &&
      ["catalog_only", "confirmed", "recent", "conflict"].includes(row.status) &&
      ["local", "pending", "map_mismatch", "map_unavailable", "none"].includes(row.placement_status) &&
      (!row.placement || validRef(row.placement.map)) && (!row.placement_map || validRef(row.placement_map)) && (!row.observation_evidence ||
        !!row.observation_evidence.frame_ref && isString(row.observation_evidence.frame_ref.sha256)) &&
      Array.isArray(row.room_candidates) && row.room_candidates.every(validRoom));
}

function roomName(room: Room | string | null, rooms: Room[], fallback: string) {
  if (!room) return fallback;
  if (typeof room === "string") return room;
  const identity = [room.building_id, room.level_id, room.room_id].filter(Boolean).join("/");
  const label = room.name ?? rooms.find(item => [item.building_id, item.level_id, item.room_id].join("/") === identity)?.name;
  return label ? `${label} (${identity})` : identity;
}
function numberText(value: number) { return Number(value.toFixed(4)).toString(); }
function timestamp(ms: number | null, fallback: string) {
  const date = finite(ms) ? new Date(ms) : null;
  return date && Number.isFinite(date.getTime()) ? <time dateTime={date.toISOString()}>{date.toLocaleString()}</time> : fallback;
}
function RefDetails({ reference, t }: { reference: MapRef; t: Translate }) {
  return <div className={styles.worldReference}>{reference.map_id} · {t("mapRevision")} {reference.revision}
    <small>SHA-256 {reference.sha256}</small></div>;
}
function Details({ label, children }: { label: string; children: ReactNode }) {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}
function Plane({ item, rooms, t }: { item: Calibration; rooms: Room[]; t: Translate }) {
  return <article className={styles.scanSource} data-world-plane={item.capture_id} data-projection-status={item.projection_status}>
    <strong>{item.source_id} · {item.plane_id}{item.cabinet_region ? ` · ${item.cabinet_region}` : ""}</strong>
    <span>{roomName(item.room, rooms, t("unknown"))} · {item.calibration_status ?? t("unknown")} · {item.validation_kind ?? t("unknown")} · {item.modality?.toUpperCase()} {item.role}</span>
    <dl className={styles.worldDetails}>
      <Details label={t("mapFrame")}>{item.coordinate_frame ?? t("unknown")}</Details>
      <Details label={t("worldNaturalError")}>{finite(item.natural_error_cm) ? `${numberText(item.natural_error_cm)} cm` : t("unknown")}</Details>
      <Details label={t("worldWorldPose")}>{t("unknown")}</Details>
      <Details label={t("worldErrorBound")}>{t("unknown")}</Details>
    </dl>
    {item.projection_status === "unavailable" && <p>{t("worldProjectionUnavailable")}</p>}
    {item.support_px.length > 2 && item.width && item.height && <svg className={styles.worldSupport} viewBox={`0 0 ${item.width} ${item.height}`} role="img" aria-label={t("worldSupport")}>
      <rect width={item.width} height={item.height} fill="#071420" />
      <polygon points={item.support_px.map(point => point.join(",")).join(" ")} fill="#124657" stroke="#5bd0c5" vectorEffect="non-scaling-stroke" strokeWidth="1.5" />
      {item.points.map(({ pixel }, index) => <circle key={index} cx={pixel[0]} cy={pixel[1]} r={Math.min(item.width ?? 0, item.height ?? 0) * 0.012} fill="#f2bf57" />)}
    </svg>}
    {item.width && item.height && <span>{t("worldSupport")} · {item.width} × {item.height}</span>}
    {!!item.points.length && <div><strong>{t("worldPlaneSamples")}</strong>{item.sample_basis === "support_centroid" && <p>{t("worldSampleCentroid")}</p>}<ul className={styles.worldSamples}>{item.points.map(({ pixel, plane_xy_m }, index) =>
      <li key={index}>({pixel.map(numberText).join(", ")}) → ({plane_xy_m.map(numberText).join(", ")})</li>)}</ul></div>}
    <details><summary>{t("mapTechnical")}</summary><div className={styles.worldReference}>{item.profile_id} · {t("mapRevision")} {item.revision}<small>{item.capture_id}</small><small>SHA-256 {item.image_sha256 ?? t("unknown")}</small>
      {item.frame_ref && <small>{item.frame_ref.source_id} / {item.frame_ref.device_id} / {item.frame_ref.session_id} / {item.frame_ref.epoch} / {item.frame_ref.sequence}</small>}
    </div></details>
  </article>;
}

function ObjectEvidence({ item, rooms, t }: { item: EvidenceObject; rooms: Room[]; t: Translate }) {
  const statusLabel = { catalog_only: "worldCatalogOnly", confirmed: "objectConfirmed", recent: "worldRecent", conflict: "worldConflict" } as const;
  const placementLabel = { local: "worldLocal", pending: "worldPending", map_mismatch: "worldMismatch", map_unavailable: "worldUnavailable", none: "worldNone" } as const;
  const frame = item.observation_evidence?.frame_ref;
  return <article className={styles.scanSource} data-world-object={item.object_id}>
    <strong>{item.name} · {t(statusLabel[item.status])}</strong>
    <dl className={styles.worldDetails}>
      <Details label={t("memoryAssigned")}>{roomName(item.assigned_room, rooms, t("memoryNoRoom"))}</Details>
      <Details label={t("memoryObservedRoom")}>{roomName(item.observed_room ?? item.last_seen_room, rooms, t("memoryUnknownRoom"))}</Details>
      <Details label={t("mapSource")}>{item.source_name ?? item.source_id ?? t("unknown")}</Details>
      <Details label={t("memoryConfirmationTime")}>{timestamp(item.confirmed_at, t("unknown"))}</Details>
      <Details label={t("memoryCaptureTime")}>{timestamp(item.observed_at, t("unknown"))}</Details>
      {item.capture_clock === "session_relative" && finite(item.captured_ms) && <Details label={t("memorySessionClock")}>{item.captured_ms} ms</Details>}
      <Details label={t("worldPlacement")}>{t(placementLabel[item.placement_status])}</Details>
      {item.observation_evidence_status !== "stored" && <Details label={t("worldObservation")}>{t(item.observation_evidence_status === "unavailable" ? "worldUnavailable" : "worldNone")}</Details>}
    </dl>
    {item.room_conflict && <p>{t("memoryRoomConflict")}</p>}
    {!!item.room_candidates.length && <details><summary>{t("memoryRoomCandidates")}</summary><ul className={styles.worldSamples}>{item.room_candidates.map(room => <li key={roomName(room, [], "")}>{roomName(room, rooms, t("unknown"))}</li>)}</ul></details>}
    {item.placement_map && <div><RefDetails reference={item.placement_map} t={t}/>{item.placement && <>
      <small>{t("mapFrame")} {item.placement.frame_id} · {item.placement.unit} · {item.placement.axes.join(" / ")}</small>
      <PlacementEvidence value={item.placement} t={t}/>
    </>}</div>}
    {frame && <details><summary>{t("worldObservation")}</summary><div className={styles.worldReference}>{item.observation_evidence?.observation_id}
      <span>{frame.source_id} / {frame.device_id} / {frame.session_id} / {frame.epoch} / {frame.sequence}</span><small>SHA-256 {frame.sha256}</small></div></details>}
  </article>;
}

function PlacementEvidence({ value, t }: { value: Placement; t: Translate }) {
  const { geometry } = value;
  const points = geometry.kind === "point" ? [geometry.point] : geometry.kind === "oriented_box" ? [geometry.center] : [];
  return <dl className={styles.worldDetails}>
    <Details label={t("worldLocalCoordinates")}>
      {points.length ? points.map(point => `(${point.map(numberText).join(", ")})`).join(" / ") :
        geometry.kind === "polygon" ? `${geometry.vertices.length} ${t("mapVertices")}` :
        geometry.kind === "mesh_reference" ? geometry.layer_id : t("unknown")}
    </Details>
    <Details label={t("worldErrorBound")}>{finite(value.error_bound_m) ? `${numberText(value.error_bound_m)} m` : t("unknown")}</Details>
  </dl>;
}

export function SpatialWorld({ request, t, validateMap, renderMap }: Readonly<{
  request: Transport["request"]; t: Translate; validateMap: (summary: Summary) => boolean; renderMap: (summary: Summary) => ReactNode;
}>) {
  const [result, setResult] = useState<Result>();
  const [attempt, setAttempt] = useState(0);
  const [selected, setSelected] = useState("");
  const current = result?.request === request ? result : undefined;
  const value = current?.value;
  const busy = current?.attempt !== attempt;
  useEffect(() => setSelected(""), [request]);
  useEffect(() => {
    const abort = new AbortController();
    void request<Snapshot>(`${api}/perception/world-context?limit=50`, readOptions(abort.signal)).then(data => {
      if (!validSnapshot(data, validateMap)) throw new Error("world_context");
      if (!abort.signal.aborted) setResult(previous => ({ request, attempt, failed: false, value: {
        ...data, maps: data.maps.map(map => previous?.request === request && previous.value?.maps.find(old => JSON.stringify(old) === JSON.stringify(map)) || map),
      } }));
    }).catch(() => {
      if (!abort.signal.aborted) setResult(previous => ({ request, attempt, failed: true, value: previous?.request === request ? previous.value : undefined }));
    });
    return () => abort.abort();
  }, [request, attempt, validateMap]);
  const map = value?.maps.find(item => selected && refKey(item) === selected) ??
    (!selected ? value?.maps.find(item => value.active_map && sameMap(item, value.active_map)) ?? value?.maps[0] : undefined);
  const mapSelectedObjects = value?.objects.filter(item => map && item.placement && sameMap(map, item.placement.map));
  const bindingLabel = { exact: "worldExact", mismatch: "worldMismatch", missing: "worldMissing", unavailable: "worldUnavailable" } as const;
  const empty = <p>{t("worldEmpty")}</p>;
  return <section className={styles.scanPane} data-world-context>
    <div className={styles.bar}><strong>{t("worldEvidence")}</strong><button onClick={() => setAttempt(n => n + 1)} disabled={busy}><RefreshCw size={16}/>{t("worldRefresh")}</button></div>
    <p>{t("worldNoLive")}</p>
    <p>{t("worldNoFusion")}</p>
    {busy && <p role="status">{t("loading")}</p>}
    {!busy && current?.failed && <p role="alert">{t(value ? "worldStale" : "worldReadFailed")}</p>}
    {value && <>
      <p data-world-status={value.status}>{t(value.status === "partial" ? "worldPartial" : "worldComplete")}</p>
      {!!value.issues.length && <p>{t("worldIssues")} · {value.issues.join(", ")}</p>}
      {!!value.truncated.length && <p>{t("worldTruncated")} · {value.truncated.join(", ")}</p>}
      <section className={styles.worldSection}>
        <h3>{t("worldMaps")} ({value.maps.length})</h3>
        <span>{t("worldActiveMap")}</span>{value.active_map ? <RefDetails reference={value.active_map} t={t}/> : <span>{t("unknown")}</span>}
        {!!value.maps.length && <label>{t("mapIdentifier")}<select aria-label={t("mapIdentifier")} value={map ? refKey(map) : ""} onChange={event => setSelected(event.target.value)}>
          {!map && <option value="">{t("locationSelect")}</option>}
          {value.maps.map(item => <option key={refKey(item)} value={refKey(item)}>{item.map_id} · {item.revision} · {item.sha256.slice(0, 8)}</option>)}
        </select></label>}
        {!value.maps.length && empty}
        {selected && !map && <p role="status">{t("mapSelectionMissing")}</p>}
        {map && <><RefDetails reference={map} t={t}/>{renderMap(map)}
          <div>{t("worldObjects")} · {t("objectMapScope")} ({mapSelectedObjects?.length ?? 0})</div>
          {mapSelectedObjects?.map(item => <span key={item.object_id}>{item.name} ({item.placement_status === "local" ? t("worldLocal") : t("worldPending")})</span>)}</>}
      </section>
      <section className={styles.worldSection}>
        <h3>{t("worldBindings")} ({value.bindings.length})</h3>
        <span>{t("worldBindingRevision")} · {value.bindings_revision ?? t("unknown")}</span>
        {!value.bindings.length && empty}
        {value.bindings.map((item, index) => <article key={index} className={styles.scanSource} data-world-binding={item.status}>
          <strong>{roomName(item.room, value.rooms, t("unknown"))} · {t(bindingLabel[item.status])}</strong>
          <RefDetails reference={item.map} t={t}/>{item.active && <span>{t("worldActiveMap")}</span>}
          {item.zone_layer_id && <small>{item.zone_layer_id} / {item.zone_id}</small>}
        </article>)}
        {!!value.rooms.length && <details><summary>{t("worldRooms")} ({value.rooms.length})</summary>
          <ul className={styles.worldSamples}>{value.rooms.map(room => <li key={JSON.stringify([room.building_id, room.level_id, room.room_id])}>{roomName(room, [], t("unknown"))}</li>)}</ul>
        </details>}
      </section>
      <section className={styles.worldSection}>
        <h3>{t("worldSources")} ({value.sources.length})</h3>
        {!value.sources.length && empty}<div className={styles.worldGrid}>{value.sources.map(item => <article className={styles.scanSource} key={item.source_id}>
          <strong>{item.name} · {item.source_id}</strong><small>{item.streams.join(" / ")}</small>
          <dl className={styles.worldDetails}><Details label={t("worldAvailability")}>{t("unknown")}</Details><Details label={t("worldSynchronization")}>{t("unknown")}</Details><Details label={t("worldWorldPose")}>{t("unknown")}</Details></dl>
        </article>)}</div>
      </section>
      <section className={styles.worldSection}>
        <h3>{t("worldPlane")} ({value.calibrations.length})</h3><p>{t("worldPlaneNotice")}</p>
        {!value.calibrations.length && empty}<div className={styles.worldGrid}>{value.calibrations.map(item => <Plane key={`${item.profile_id}/${item.revision}/${item.capture_id}`} item={item} rooms={value.rooms} t={t}/>)}</div>
      </section>
      <section className={styles.worldSection}>
        <h3>{t("worldObjects")} ({value.objects.length})</h3>
        {!value.objects.length && empty}<div className={styles.worldGrid}>{value.objects.map(item => <ObjectEvidence key={item.object_id} item={item} rooms={value.rooms} t={t}/>)}</div>
      </section>
    </>}
  </section>;
}
