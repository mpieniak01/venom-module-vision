import { useEffect, useRef, useState } from "react";
import { api, type Transport } from "./stream";
import type { Translate } from "./messages";
import type { MapRecord, Summary } from "./spatial-maps";
import { mapRef, sameMap } from "./spatial-objects-contract";
import { LocationFields, useLocationNames, type LocationValue } from "./spatial-locations";
import styles from "./vision.module.css";

type Binding = {
  map: Pick<Summary, "map_id" | "revision" | "sha256">;
  room: {building_id: string; level_id: string; room_id: string};
  zone_layer_id: string | null;
  zone_id: string | null;
};
type Snapshot = {revision: number; bindings: Binding[]};
type Zone = Pick<Binding, "zone_layer_id" | "zone_id"> & {label: string};
const path = api + "/room-map-bindings";
const key = (zone: Pick<Binding, "zone_layer_id" | "zone_id">) => JSON.stringify([zone.zone_layer_id, zone.zone_id]);
const sameRoom = (binding: Binding, room: LocationValue) =>
  binding.room.building_id === room.building && binding.room.level_id === room.level && binding.room.room_id === room.room;

function zones(record: MapRecord, t: Translate): Zone[] {
  const values: Zone[] = [{zone_layer_id: null, zone_id: null, label: t("mapWhole")}];
  for (const layer of record.document.layers) {
    if (layer.kind === "polygon") values.push({zone_layer_id: layer.layer_id, zone_id: null, label: layer.semantic || layer.layer_id});
    if (layer.kind !== "grid" || layer.metadata?.adapter !== "xiaomi.h40" || !Array.isArray(layer.metadata.rooms)) continue;
    for (const room of layer.metadata.rooms) {
      if (typeof room?.id !== "string" || !room.id) continue;
      values.push({zone_layer_id: layer.layer_id, zone_id: room.id, label: typeof room.name === "string" && room.name ? room.name : room.id});
    }
  }
  return values;
}

export function useRoomMapBindings(request: Transport["request"], enabled: boolean, bindingRevision?: number) {
  const [result, setResult] = useState<{request: Transport["request"]; data?: Snapshot}>();
  const [attempt, setAttempt] = useState(0);
  const [pending, setPending] = useState<Transport["request"]>();
  const [failure, setFailure] = useState<{request: Transport["request"]; reason: "conflict" | "failed"}>();
  const requestRef = useRef(request);
  requestRef.current = request;
  const mutation = useRef<{request: Transport["request"]} | undefined>(undefined);
  const reading = useRef<AbortController | undefined>(undefined);
  const knownRevision = useRef<{request: Transport["request"]; revision?: number}>({request, revision: bindingRevision});
  if (knownRevision.current.request !== request || bindingRevision !== undefined) {
    knownRevision.current = {request, revision: bindingRevision};
  }
  const expectedRevision = knownRevision.current.revision;
  const current = result?.request === request ? result : undefined;
  const snapshot = current?.data;
  const stale = snapshot !== undefined && expectedRevision !== undefined && snapshot.revision < expectedRevision;
  const busy = pending === request || stale;
  const error = failure?.request === request ? failure.reason : undefined;
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    reading.current = controller;
    request<Snapshot>(path, {cache: "no-store", signal: controller.signal})
      .then(data => {
        if (controller.signal.aborted) return;
        if (expectedRevision !== undefined && data.revision < expectedRevision) throw new Error("binding_revision");
        setResult(previous => previous?.request === request && previous.data &&
          previous.data.revision > data.revision ? previous : {request, data});
      })
      .catch(() => {
        if (!controller.signal.aborted) setResult(previous => previous?.request === request && previous.data &&
          previous.data.revision >= (expectedRevision ?? 0) ? previous : {request});
      });
    return () => controller.abort();
  }, [request, attempt, enabled, expectedRevision]);
  function reload() {
    setResult(undefined);
    setFailure(undefined);
    setAttempt(value => value + 1);
  }
  async function save(bindings: Binding[]) {
    if (!snapshot || busy || error || mutation.current?.request === request) return;
    reading.current?.abort();
    const operation = {request};
    mutation.current = operation;
    setPending(() => request);
    try {
      const data = await request<Snapshot>(path, {method: "PUT", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({expected_revision: snapshot.revision, bindings}), signal: AbortSignal.timeout(10000)});
      if (requestRef.current === request && mutation.current === operation) {
        setResult(previous => previous?.request === request && previous.data &&
          previous.data.revision > data.revision ? previous : {request, data});
      }
    } catch (error) {
      if (requestRef.current === request && mutation.current === operation) {
        setFailure({request, reason: typeof error === "object" && error !== null && "status" in error && error.status === 409 ? "conflict" : "failed"});
      }
    } finally {
      if (mutation.current === operation) {
        mutation.current = undefined;
        setPending(undefined);
      }
    }
  }
  return {snapshot, failed: current !== undefined && !current.data, error, busy, reload, save};
}

type BindingsState = ReturnType<typeof useRoomMapBindings>;

export function RoomMapContext({room, onRoom, filter, setFilter, state, t, showLocation = true}: Readonly<{
  room: LocationValue; onRoom: (value: LocationValue) => void; filter: boolean;
  setFilter: (filter: boolean) => void; state: BindingsState; t: Translate; showLocation?: boolean;
}>) {
  return <section className={styles.scanPane}>
    <div className={styles.scanActions}>
      {showLocation && <LocationFields value={room} onChange={onRoom} t={t} autoDefault disabled={state.busy}/>}
      <label><input type="checkbox" checked={filter} onChange={event => setFilter(event.target.checked)}
        disabled={state.busy || (!filter && (!state.snapshot || !room.room))}/>{t("mapRoomOnly")}</label>
    </div>
    {(state.error || state.failed) && <p role="alert">{t(state.error === "conflict" ? "mapBindingConflict" : "mapBindingFailed")}
      {" "}<button onClick={state.reload}>{t("retry")}</button></p>}
  </section>;
}

export function roomMaps(state: BindingsState, room: LocationValue, maps: Summary[]) {
  return maps.filter(map => state.snapshot?.bindings.some(binding => sameMap(binding.map, map) && sameRoom(binding, room)));
}

export function referenceMaps(state: BindingsState, maps: Summary[]) {
  return maps.filter(map => map.status !== "invalid" &&
    state.snapshot?.bindings.some(binding => sameMap(binding.map, map)));
}

export function RoomMapControls({record, room, state, t}: Readonly<{
  record: MapRecord; room: LocationValue; state: BindingsState; t: Translate;
}>) {
  const [selection, setSelection] = useState(key({zone_layer_id: null, zone_id: null}));
  const locationName = useLocationNames();
  const all = state.snapshot?.bindings ?? [];
  const ref = mapRef({...record.document, sha256: record.sha256});
  const existing = all.filter(binding => sameMap(binding.map, ref));
  const options = zones(record, t);
  const zone = options.find(item => key(item) === selection);
  const locked = !state.snapshot || !!state.error || state.busy;
  const conflict = existing.some(binding => key(binding) !== selection &&
    (binding.zone_layer_id === null || zone?.zone_layer_id === null));
  const matching = existing.find(binding => key(binding) === selection);
  const canBind = !locked && !!zone && !!room.building && !!room.level && !!room.room &&
    !conflict && !(matching && sameRoom(matching, room));
  function bind() {
    if (!canBind || !zone) return;
    void state.save([...all.filter(binding => !sameMap(binding.map, ref) || key(binding) !== selection), {
      map: ref, room: {building_id: room.building, level_id: room.level, room_id: room.room},
      zone_layer_id: zone.zone_layer_id, zone_id: zone.zone_id,
    }]);
  }
  return <section className={styles.scanPane}>
    <div className={styles.scanActions}>
      <label>{t("mapBindingZone")} <select value={selection} onChange={event => setSelection(event.target.value)} disabled={locked}>
        {options.map(item => <option key={key(item)} value={key(item)}>{item.label}</option>)}
      </select></label>
      <button onClick={bind} disabled={!canBind}>{t("mapBindRoom")}</button>
    </div>
    {conflict && <small>{t("mapBindingMixed")}</small>}
    {state.snapshot && !existing.length && <small>{t("mapUnassigned")}</small>}
    {existing.map(binding => <div key={key(binding)} className={styles.scanActions}>
      <span>{options.find(item => key(item) === key(binding))?.label ?? binding.zone_id ?? binding.zone_layer_id} · {
        locationName(binding.room.building_id, binding.room.level_id, binding.room.room_id)}</span>
      <button disabled={locked} onClick={() => void state.save(all.filter(item => item !== binding))}>{t("mapUnbindRoom")}</button>
    </div>)}
  </section>;
}
