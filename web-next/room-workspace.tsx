import { useCallback, useEffect, useRef, useState } from "react";
import { Map, Box, Scan, Route, Settings, Database, History, Plus } from "lucide-react";
import { api, type Frame, type Transport } from "./stream";
import { type Language, type Translate } from "./messages";
import { LocationFields, LocationProvider, type LocationValue } from "./spatial-locations";
import { SpatialMaps } from "./spatial-maps";
import { DiagnosticWorkspace, NavigationWorkspace } from "./mission-workspace";
import { RoomCalibration } from "./room-calibration";
import { UsbCamera } from "./usb-camera";
import { useRoomContext, type RoomRef } from "./room-context";
import styles from "./room-workspace.module.css";

type Section = "map" | "sources" | "reconstructions" | "scanning" | "navigation" | "objects" | "settings";
const emptyRoom: LocationValue = {building: "", level: "", room: ""};
const sections = [
  {id: "map", label: "workspaceMap", Icon: Map},
  {id: "sources", label: "workspaceSources", Icon: Database},
  {id: "reconstructions", label: "workspaceReconstructions", Icon: History},
  {id: "scanning", label: "workspaceScanning", Icon: Scan},
  {id: "navigation", label: "workspaceNavigation", Icon: Route},
  {id: "objects", label: "workspaceObjects", Icon: Box},
] as const;
const hasRoom = (room: LocationValue) => !!(room.building && room.level && room.room);
const statusMessage = {qualified: "workspaceQualified", partial: "workspacePartial", pending: "workspacePending", conflict: "workspaceConflict", estimated: "workspaceModelReady"} as const;
function fromRef(room: RoomRef): LocationValue {
  return {building: room.building_id, level: room.level_id, room: room.room_id};
}
function routeRoom(params: URLSearchParams): LocationValue {
  return {building: params.get("building") ?? "", level: params.get("level") ?? "", room: params.get("room") ?? ""};
}
const settingsTabs = ["registration", "spaces", "locations", "world", "calibration", "mission"];
function routeSection(params: URLSearchParams): Section {
  const view = params.get("view");
  const section = params.get("section");
  const sourceTab = params.get("sourceTab");
  if (view === "objects" || params.has("object")) return "objects";
  if (view === "scans" || (section === "sources" && sourceTab === "scans")) return "scanning";
  if (section === "diagnostics" || settingsTabs.includes(view ?? "") || (section === "sources" && settingsTabs.includes(sourceTab ?? ""))) return "settings";
  if (section === "settings") return "settings";
  if (sections.some(item => item.id === section)) return section as Section;
  return "map";
}
function normalizeLegacyRoute(url: URL, next: Section) {
  const params = url.searchParams;
  if (next === "settings") {
    const view = params.get("view");
    const sourceTab = params.get("sourceTab");
    const tab = params.get("section") === "diagnostics" ? "mission" : settingsTabs.includes(sourceTab ?? "") ? sourceTab : settingsTabs.includes(view ?? "") ? view : "registration";
    if (tab) params.set("sourceTab", tab);
  }
  if (next === "scanning" && params.get("sourceTab") === "scans") params.delete("sourceTab");
  if (["scanning", "settings"].includes(next)) {
    params.set("view", "maps");
    params.set("section", next);
  }
}
function writeRoom(url: URL, room: LocationValue) {
  for (const field of ["building", "level", "room"] as const) {
    if (room[field]) url.searchParams.set(field, room[field]);
    else url.searchParams.delete(field);
  }
}

export function CalibrationTools({request, t, frames, room, onDirty}: Readonly<{
  request: Transport["request"]; t: Translate; frames: React.RefObject<Frame[]>; room?: LocationValue; onDirty?: (value: boolean) => void;
}>) {
  const [mode, setMode] = useState<"room" | "usb">("room");
  const [allRooms, setAllRooms] = useState(false);
  const [dirty, setDirty] = useState(false);
  const markDirty = useCallback((value: boolean) => {setDirty(value); onDirty?.(value);}, [onDirty]);
  function choose(next: typeof mode) {
    if (next === mode) return;
    if (dirty && !window.confirm(t("objectDraft"))) return;
    setMode(next);
    markDirty(false);
  }
  function toggleScope() {
    if (dirty && !window.confirm(t("objectDraft"))) return;
    markDirty(false);
    setAllRooms(value => !value);
  }
  const scope = !allRooms && room && hasRoom(room) ? room : undefined;
  return <section className={styles.calibration}>
    <div className={styles.tabs} role="group" aria-label={t("calibrationTab")}>
      <button aria-pressed={mode === "room"} onClick={() => choose("room")}>{t("workspaceNatural")}</button>
      <button aria-pressed={mode === "usb"} onClick={() => choose("usb")}>{t("workspaceUsb")}</button>
    </div>
    {mode === "room" ? <>
      {room && hasRoom(room) && <button type="button" onClick={toggleScope}>{t(allRooms ? "workspaceRoomCalibrations" : "workspaceAllCalibrations")}</button>}
      <RoomCalibration key={scope ? "scoped" : "global"} request={request} frames={frames} roomScope={scope} onDirty={markDirty}/>
    </> : <UsbCamera request={request} t={t}/>}
  </section>;
}

type Props = Transport & {
  t: Translate; lang: Language; active: boolean; missionFrames: React.RefObject<Frame[]>; calibrationFrames: React.RefObject<Frame[]>;
  onCamera: (source: string, device: string | undefined, id: string, map?: {map_id: string; revision: string}) => void;
  onDirty: (value: boolean) => void;
};

export function RoomWorkspace({request, uuid, t, lang, active, missionFrames, calibrationFrames, onCamera, onDirty}: Readonly<Props>) {
  const [mounted, setMounted] = useState(active);
  const [room, setRoom] = useState<LocationValue>(emptyRoom);
  const [section, setSection] = useState<Section>("map");
  const [resolution, setResolution] = useState<"initial" | "loading" | "ready" | "unassigned" | "ambiguous" | "failed">("initial");
  const [allowDefault, setAllowDefault] = useState(true);
  const [spatialOccupancy, setSpatialOccupancy] = useState(false);
  const [navigationSeen, setNavigationSeen] = useState(false);
  const dirty = useRef(false);
  const dirtyHref = useRef("");
  const markDirty = useCallback((value: boolean) => {
    dirty.current = value;
    if (value) dirtyHref.current = window.location.href;
    onDirty(value);
  }, [onDirty]);
  const canLeave = useCallback(() => !dirty.current || window.confirm(t("objectDraft")), [t]);
  useEffect(() => {
    if (!active) return;
    function guard(event: PopStateEvent) {
      if (!dirty.current) return;
      if (!canLeave()) {
        window.history.pushState(null, "", dirtyHref.current);
        event.stopImmediatePropagation();
      } else markDirty(false);
    }
    window.addEventListener("popstate", guard, true);
    return () => window.removeEventListener("popstate", guard, true);
  }, [active, canLeave, markDirty]);
  const spatialVisible = section !== "navigation";
  const state = useRoomContext(request, room, active && resolution !== "loading", section === "navigation" || (spatialVisible && spatialOccupancy));
  useEffect(() => {if (active) setMounted(true);}, [active]);
  useEffect(() => {if (section === "navigation") setNavigationSeen(true);}, [section]);
  useEffect(() => {
    if (!active) return;
    let controller: AbortController | undefined;
    function readRoute() {
      controller?.abort();
      const url = new URL(window.location.href);
      const params = url.searchParams;
      if (params.get("view") === "live" || params.get("view") === "library") return;
      setAllowDefault(params.get("view") !== "calibration");
      const next = routeSection(params);
      setSection(next);
      const originalHref = url.href;
      normalizeLegacyRoute(url, next);
      if (originalHref !== url.href) window.history.replaceState(null, "", url);
      const selected = routeRoom(params);
      if (selected.building || selected.level || selected.room) {setRoom(selected); setResolution("ready"); return;}
      const map = params.get("map"), revision = params.get("revision");
      if (!map || !revision) {setRoom(emptyRoom); setResolution("ready"); return;}
      setRoom(emptyRoom);
      setResolution("loading");
      controller = new AbortController();
      const signal = controller.signal;
      const query = new URLSearchParams({map_id: map, revision});
      request<{room: RoomRef | null; ambiguous: boolean}>(`${api}/rooms/resolve?${query}`, {signal, cache: "no-store"})
        .then(result => {
          if (signal.aborted) return;
          if (result.room && !result.ambiguous) {
            const resolved = fromRef(result.room);
            setRoom(resolved); setResolution("ready");
            writeRoom(url, resolved);
            window.history.replaceState(null, "", url);
          } else setResolution(result.ambiguous ? "ambiguous" : "unassigned");
        }).catch(() => {if (!signal.aborted) setResolution("failed");});
    }
    readRoute();
    window.addEventListener("popstate", readRoute);
    window.addEventListener("vision-route", readRoute);
    return () => {controller?.abort(); window.removeEventListener("popstate", readRoute); window.removeEventListener("vision-route", readRoute);};
  }, [active, request]);
  const defaultRoom = useCallback((next: LocationValue) => {
    setRoom(next);
    const url = new URL(window.location.href);
    writeRoom(url, next);
    window.history.replaceState(null, "", url);
  }, []);
  function changeRoom(next: LocationValue) {
    if (!canLeave()) return;
    markDirty(false);
    setRoom(next); setResolution("ready"); setSpatialOccupancy(false);
    const url = new URL(window.location.href);
    writeRoom(url, next);
    for (const param of ["map", "revision", "object", "model", "scan"]) url.searchParams.delete(param);
    url.searchParams.set("view", "maps");
    url.searchParams.set("section", section);
    window.history.pushState(null, "", url);
    window.dispatchEvent(new Event("vision-route"));
  }
  function changeSection(next: Section) {
    if (next === section || !canLeave()) return;
    markDirty(false);
    setSection(next);
    const url = new URL(window.location.href);
    url.searchParams.set("view", "maps");
    url.searchParams.set("section", next);
    for (const param of ["map", "revision", "object", "model", "sourceTab", "scan", "source", "device"]) url.searchParams.delete(param);
    if (next === "settings") url.searchParams.set("sourceTab", "registration");
    window.history.pushState(null, "", url);
    window.dispatchEvent(new Event("vision-route"));
  }
  const building = state.context?.locations?.buildings.find(item => item.id === room.building);
  const level = building?.levels.find(item => item.id === room.level);
  const roomName = level?.rooms.find(item => item.id === room.room)?.name;
  if (!mounted && !active) return null;
  return <div hidden={!active} className={styles.workspace} data-room-workspace>
    <LocationProvider request={state.request} roomCatalogue={state.context?.locations}>
      <header className={styles.header} data-room-context>
        <div className={styles.headerTop}>
          <div>{building && level && <small className={styles.breadcrumb}>{building.name} / {level.name}</small>}<h2>{roomName || t("workspaceRooms")}</h2><p>{t("workspaceIntro")}</p></div>
          <div className={styles.headerActions}>
            <button type="button" aria-pressed={section === "settings"} onClick={() => changeSection("settings")}><Settings size={16}/>{t("workspaceSettings")}</button>
            <button type="button" className={styles.primary} onClick={() => changeSection("scanning")}><Plus size={16}/>{t("workspaceNewCapture")}</button>
          </div>
        </div>
        <div className={styles.locationFields}>
          <LocationFields value={room} onChange={changeRoom} onDefault={defaultRoom} autoDefault={allowDefault && resolution === "ready"} disabled={resolution === "loading"} t={t}/>
          <button disabled={!hasRoom(room) || state.loading} onClick={state.refreshContext}>{t("roomRefresh")}</button>
        </div>
        <div className={styles.status} aria-live="polite">
          {(resolution === "loading" || state.loading) && <span>{t("loading")}</span>}
          {resolution === "ambiguous" && <span>{t("workspaceAmbiguous")}</span>}
          {resolution === "unassigned" && <span>{t("workspaceUnassigned")}</span>}
          {(resolution === "failed" || state.failed) && <span role="alert">{t("roomError")}</span>}
          {!hasRoom(room) && resolution === "ready" && <span>{t("workspaceSelectRoom")}</span>}
          {state.context && <><span data-room-status={state.context.shared_space_status}>{t(statusMessage[state.context.shared_space_status])}</span><span>{t("workspaceSourceCount")} {state.context.source_refs.length}</span><span>{t(state.context.readiness.offline_planning ? "workspaceFixedStart" : state.context.reference_layout ? "workspaceRobotReference" : "workspaceRobotUnknown")}</span></>}
          {state.occupancyFailed && <span role="alert">{t("roomError")}</span>}
        </div>
      </header>
      <nav className={styles.tabs} aria-label={t("workspaceRooms")}>
        {sections.map(({id, label, Icon}) => <button key={id} type="button" aria-pressed={section === id} onClick={() => changeSection(id)}><Icon size={17}/>{t(label)}</button>)}
      </nav>
      <div hidden={!spatialVisible}>
        <SpatialMaps request={state.request} uuid={uuid} t={t} lang={lang} active={active && spatialVisible} onCamera={onCamera}
          workspace={{section: spatialVisible ? section : "map", room, onRoom: changeRoom, onSection: setSection, onNavigate: () => changeSection("navigation"), context: state.context,
            occupancy: state.occupancy, requestOccupancy: setSpatialOccupancy, refreshContext: state.refreshContext, visualRefreshEpoch: state.visualRefreshEpoch, onDirty: markDirty, canLeave,
            calibration: <CalibrationTools key={JSON.stringify(room)} request={state.request} t={t} frames={calibrationFrames} room={room} onDirty={markDirty}/>,
            diagnostics: <DiagnosticWorkspace request={state.request} t={t} lang={lang} room={room} frames={() => missionFrames.current}/>}}/>
      </div>
      {(navigationSeen || section === "navigation") && <div hidden={!active || section !== "navigation"}><NavigationWorkspace request={state.request} t={t} lang={lang} room={room} context={state.context} occupancy={state.occupancy}/></div>}
    </LocationProvider>
  </div>;
}
