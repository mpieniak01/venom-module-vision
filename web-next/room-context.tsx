import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Transport } from "./stream";
import type { Summary } from "./spatial-maps";
import type { LocationValue } from "./spatial-locations";

export type RoomRef = {building_id: string; level_id: string; room_id: string};
export type MapReference = {map_id: string; revision: string; sha256: string};
export type SpaceReference = {space_id: string; revision: string; sha256: string};
export type RoomMapBinding = {map: MapReference; room: RoomRef; zone_layer_id: string | null; zone_id: string | null};
export type FixedStart = {point_id: string; position_xy_m: [number, number]; heading_point_xy_m: [number, number]};
type RegistrationStatus = "reference" | "registered" | "pending" | "invalid" | "unregistered";
export type RoomContext = {
  schema_version: number;
  reference_layout?: import("./spatial-reference-layout").ReferenceLayout;
  context_revision: string;
  room: RoomRef;
  locations?: import("./spatial-locations").LocationCatalogue;
  binding_revision: number;
  bindings: RoomMapBinding[];
  source_refs: {reference: MapReference; summary: Summary; binding: RoomMapBinding | null; preferred: boolean;
    bindings?: RoomMapBinding[]; registration_status: RegistrationStatus;
    layers?: {layer_id: string; kind: string; semantic: string; frame_id: string; source_id: string; source_revision: string;
      data_sha256: string; status: string; room_assigned: boolean; registration_status: RegistrationStatus; vertical_reference: string}[]}[];
  coordinate_frame?: {target: MapReference; frame_id: string; unit: string; axes: string[]; target_axes: string[]; vertical_reference: string} | null;
  semantic_objects?: {status: string; revision: string | null; count: number | null; truncated: boolean;
    objects: {object_id: string; revision: number; display_name: string; category_id: string;
      placement: {map: MapReference; frame_id: string; placement_id: string; status: string} | null}[]};
  shared_space_ref: SpaceReference | null;
  shared_space_status: "qualified" | "partial" | "pending" | "conflict" | "estimated";
  shared_space_candidates: (SpaceReference & {status: "qualified" | "pending"})[];
  registrations: {registration_id: string; sha256: string; status: string; reason: string | null; source: MapReference; target: MapReference}[];
  camera_profiles: {id: string; revision: number; room: RoomRef | null; room_id: string; template_id: string; status: string;
    created_at: string; previous_profile_id: string | null; results: {source_id: string; status: string; modality: string}[];
    scope_status: "scoped" | "unverified"; sha256: string}[];
  robots: ({source_id: "rider" | "loona"} & ({pose: null; pose_status: "unknown"} | {pose: FixedStart; pose_status: "fixed_start"}))[];
  readiness: {shared_geometry: boolean; occupancy: boolean; robot_navigation: boolean; reasons: string[]; offline_planning?: boolean; basis?: "room_model_estimate"};
};
export type RoomOccupancy = {
  context_revision: string;
  shared_space_ref: SpaceReference | null;
  status: "qualified" | "partial" | "pending" | "conflict" | "unavailable" | "estimated";
  grid: {origin_xy_m: [number, number]; cell_m: number; width: number; height: number; cells: number[];
    evidence_free?: number[]; evidence_occupied?: number[]; legend: Record<string, string>} | null;
  sources: {reference: MapReference; status: string; reason?: string | null; registration_status?: RegistrationStatus;
    layer_ids?: string[]; registration_id?: string | null; zone_layer_id?: string | null; zone_id?: string | null;
    free_mask_base64?: string; occupied_mask_base64?: string}[];
  reason: string | null;
};

export function roomQuery(room: LocationValue) {
  return new URLSearchParams({building_id: room.building, level_id: room.level, room_id: room.room});
}

export function isRoomContextMutation(path: string, method?: string) {
  if (!method || !["POST", "PUT", "PATCH", "DELETE"].includes(method.toUpperCase())) return false;
  const endpoint = path.split("?")[0];
  if (endpoint.startsWith(`${api}/room-calibration/`)) return /\/(commit|verify)$/.test(endpoint);
  if (endpoint.startsWith(`${api}/reconstruction/`)) return endpoint.endsWith("/build");
  return ["locations", "maps", "room-map-bindings", "spaces", "registrations", "scans", "objects", "observations"]
    .some(segment => endpoint === `${api}/${segment}` || endpoint.startsWith(`${api}/${segment}/`));
}

export function useRoomContext(request: Transport["request"], room: LocationValue, active: boolean, wantOccupancy: boolean) {
  const key = room.building && room.level && room.room ? roomQuery(room).toString() : "";
  const [epoch, setEpoch] = useState(0);
  const [record, setRecord] = useState<{key: string; epoch: number; value?: RoomContext; failed?: boolean}>();
  const [gridRecord, setGridRecord] = useState<{key: string; value?: RoomOccupancy; failed?: boolean}>();
  const lastFetch = useRef(0);
  const channel = useRef<BroadcastChannel | null>(null);
  const refreshContext = useCallback(() => {
    setGridRecord(previous => previous?.failed ? undefined : previous);
    setEpoch(value => value + 1);
  }, []);
  const wrappedRequest = useCallback(async <T,>(path: string, init?: RequestInit): Promise<T> => {
    const result = await request<T>(path, init);
    if (isRoomContextMutation(path, init?.method)) {
      refreshContext();
      channel.current?.postMessage("changed");
    }
    return result;
  }, [request, refreshContext]);

  useEffect(() => {
    if (typeof BroadcastChannel === "undefined") return;
    const connection = new BroadcastChannel("venom-vision-room-context");
    channel.current = connection;
    connection.onmessage = event => {if (event.data === "changed") refreshContext();};
    return () => {channel.current = null; connection.close();};
  }, [refreshContext]);

  useEffect(() => {
    if (!active || !key) return;
    const controller = new AbortController();
    lastFetch.current = Date.now();
    request<RoomContext>(`${api}/rooms/context?${key}`, {signal: controller.signal, cache: "no-store"})
      .then(value => {
        if (!controller.signal.aborted) {
          const responseKey = roomQuery({building: value.room.building_id, level: value.room.level_id, room: value.room.room_id}).toString();
          if (responseKey !== key || !value.context_revision) throw new Error("room_context_mismatch");
          setRecord({key, epoch, value});
        }
      }).catch(() => {
        if (!controller.signal.aborted) setRecord(previous => ({key, epoch, failed: true, value: previous?.key === key ? previous.value : undefined}));
      });
    return () => controller.abort();
  }, [active, key, epoch, request]);

  useEffect(() => {
    if (!active || !key) return;
    function revalidate() {
      if (document.visibilityState === "visible" && Date.now() - lastFetch.current > 30_000) refreshContext();
    }
    window.addEventListener("focus", revalidate);
    document.addEventListener("visibilitychange", revalidate);
    return () => {
      window.removeEventListener("focus", revalidate);
      document.removeEventListener("visibilitychange", revalidate);
    };
  }, [active, key, refreshContext]);

  const current = record?.key === key && record.epoch === epoch ? record : undefined;
  const context = record?.key === key ? record.value ?? null : null;
  const revision = context?.context_revision;
  const gridKey = revision ? `${key}&context_revision=${encodeURIComponent(revision)}` : "";
  useEffect(() => {
    if (!active || !wantOccupancy || !gridKey || gridRecord?.key === gridKey) return;
    const controller = new AbortController();
    request<RoomOccupancy>(`${api}/rooms/occupancy?${gridKey}`, {signal: controller.signal, cache: "no-store"})
      .then(value => {
        if (!controller.signal.aborted) {
          if (value.context_revision !== revision) throw new Error("room_occupancy_mismatch");
          setGridRecord({key: gridKey, value});
        }
      }).catch(() => {
        if (!controller.signal.aborted) setGridRecord({key: gridKey, failed: true});
      });
    return () => controller.abort();
  }, [active, wantOccupancy, gridKey, gridRecord?.key, request, revision]);
  const occupancy = gridKey && gridRecord?.key === gridKey ? gridRecord.value ?? null : null;
  return {context, occupancy, loading: active && !!key && !current, failed: !!current?.failed,
    occupancyLoading: active && wantOccupancy && !!gridKey && gridRecord?.key !== gridKey,
    occupancyFailed: !!gridKey && gridRecord?.key === gridKey && !!gridRecord.failed,
    refreshContext, visualRefreshEpoch: epoch, request: wrappedRequest};
}
