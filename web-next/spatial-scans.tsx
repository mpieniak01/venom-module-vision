import { LocationFields, useLocationNames, type LocationValue } from "./spatial-locations";
import { UsbCamera } from "./usb-camera";
import { useEffect, useRef, useState } from "react";
import { type Translate } from "./messages";
import { api, type Transport } from "./stream";
import styles from "./vision.module.css";

const path = api + "/scans";
const sourceIds = ["h40", "quest", "usb"] as const;
type SourceId = typeof sourceIds[number];
export type ScanPose = { frame_id?: string; tracking: string; kind?: string; position_m?: number[]; orientation?: number[] };
export type MapRef = { map_id: string; revision: string; sha256: string };
type Stage = "waiting" | "unavailable" | "failed" | "ready" | "published";
type SessionState = "open" | "finalizing" | "finished" | "cancelled";
type Source = {
  source: SourceId; status: Stage; error: string | null;
  map: MapRef | null; input_map: MapRef | null;
  layer_count: number | null; sample_count: number | null; point_count: number | null;
  input_kind: "map" | "reconstruction" | "evidence"; capture_available: boolean;
  contribution?: "geometry" | "observation";
  capabilities?: string[];
  capture_status?: string;
  progress?: { seq: number; status: string; accepted_count?: number; rejected_count?: number;
    frame_id?: string; reason?: string; pose?: Omit<ScanPose, "frame_id"> };
  transfer?: { received_bytes: number; next_seq: number; expires_ms?: number };
  evidence?: { observations: unknown[] } | null;
};
type Session = {
  schema_version: 1; session_id: string; label: string; status: SessionState;
  created_ms: number; updated_ms: number; sources: Source[]; building_id?: string | null; level_id?: string | null; room_id?: string | null;
};
type Request = Transport["request"];
type Message = Parameters<Translate>[0];
const sourceLabels = { h40: "scanH40", quest: "scanQuest", usb: "scanUsb" } as const;
const stages = { waiting: "scanWaiting", unavailable: "scanUnavailable", failed: "scanFailed",
  ready: "scanReady", published: "scanPublished" } as const;
const states = { open: "scanOpen", finalizing: "scanFinalizing", finished: "scanFinished", cancelled: "scanCancelled" } as const;
const idPattern = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/;
const sessionPattern = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
function validRef(ref: MapRef | null) {
  return ref === null || (ref && idPattern.test(ref.map_id) && idPattern.test(ref.revision) && /^[a-f0-9]{64}$/.test(ref.sha256));
}
function validSession(session: Session): boolean {
  return Boolean(session && session.schema_version === 1 && sessionPattern.test(session.session_id)
    && typeof session.label === "string" && Object.prototype.hasOwnProperty.call(states, session.status)
    && Array.isArray(session.sources) && session.sources.length >= 1 && session.sources.length <= 3
    && new Set(session.sources.map(source => source.source)).size === session.sources.length
    && session.sources.every(source => sourceIds.includes(source.source) && Object.prototype.hasOwnProperty.call(stages, source.status)
      && validRef(source.map) && validRef(source.input_map)
      && [source.layer_count, source.sample_count, source.point_count].every(count => count === null || (Number.isSafeInteger(count) && count >= 0))
      && typeof source.capture_available === "boolean" && (source.error === null || typeof source.error === "string")
      && (source.input_kind === (source.source === "usb" ? "reconstruction" : "map")
        || (source.input_kind === "evidence" && source.contribution === "observation"))
      && (source.capabilities === undefined || (Array.isArray(source.capabilities) && source.capabilities.every(item => typeof item === "string")))));
}
const sessionPath = (id: string) => path + "/" + encodeURIComponent(id);
const read = (signal: AbortSignal): RequestInit => ({ method: "GET", signal, cache: "no-store", redirect: "error" });
const post = (signal: AbortSignal, body?: BodyInit, contentType = "application/json"): RequestInit => ({
  method: "POST", signal, redirect: "error", body, headers: { "Content-Type": contentType },
});
function errorMessage(error: unknown): Message {
  if (error instanceof Error && error.message === "h40_read") return "scanH40Error";
  const status = (error as { status?: number } | null)?.status;
  if (status === 403 || status === 401) return "scanAccessError";
  if (status === 409 || status === 404) return "scanStateError";
  if (status === 422 || status === 415) return "scanRejectedError";
  if (status === 413) return "scanFileSize";
  return "scanActionError";
}
type Mutate = (operation: (signal: AbortSignal) => Promise<Session>, id?: string) => Promise<boolean>;
type Device = { entity_id: string; name: string };

type QuestPairRequest = { request_id: string; device: "native" | "web"; created_ms: number; expires_ms: number };

function QuestPairRequests({ session, request, t }: Readonly<{ session: Session; request: Request; t: Translate }>) {
  const [pending, setPending] = useState<QuestPairRequest[]>([]);
  const [approved, setApproved] = useState(false);
  const [failure, setFailure] = useState(false);
  const [listFailure, setListFailure] = useState<Message>();
  const [busy, setBusy] = useState(false);
  const approval = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const result = await request<{ requests: QuestPairRequest[] }>(path + "/quest-pairing/requests", read(controller.signal));
        if (!controller.signal.aborted) {
          setPending(result.requests.filter(item =>
            /^[a-f0-9]{32}$/.test(item.request_id) && ["native", "web"].includes(item.device) &&
            Number.isFinite(item.created_ms) && Number.isFinite(item.expires_ms) && item.expires_ms > item.created_ms));
          setListFailure(undefined);
        }
      } catch (error) {
        if (!controller.signal.aborted) { setPending([]); setListFailure(errorMessage(error)); }
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(() => void refresh(), 2500);
      }
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); approval.current?.abort(); };
  }, [request]);
  async function act(item: QuestPairRequest, action: "approve" | "dismiss") {
    if (busy) return;
    const controller = new AbortController();
    approval.current = controller;
    setBusy(true);
    setFailure(false);
    try {
      const result = await request<{status: string}>(path + "/quest-pairing/" + action,
        post(controller.signal, JSON.stringify(action === "approve" ? { request_id: item.request_id, session_id: session.session_id } : { request_id: item.request_id })));
      if (result.status !== (action === "approve" ? "approved" : "dismissed")) throw new Error("quest_pairing");
      if (!controller.signal.aborted) {
        setPending(items => items.filter(value => value.request_id !== item.request_id));
        if (action === "approve") setApproved(true);
      }
    } catch {
      if (!controller.signal.aborted) setFailure(true);
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  return <section aria-label={t("scanQuestPairing")}>
    {approved && <p role="status">{t("scanQuestApproved")}</p>}
      {!approved && !listFailure && !pending.length && <p role="status">{t("scanQuestWaiting")}</p>}
      {pending.map(item => <div key={item.request_id} className={styles.scanActions}>
        <span>{t(item.device === "native" ? "scanQuestNative" : "scanQuestWeb")} · {new Date(item.created_ms).toLocaleTimeString()} · <strong>{item.request_id.slice(0, 8).toUpperCase()}</strong></span>
        <button disabled={busy} onClick={() => void act(item, "approve")}>{t("scanQuestApprove")}</button>
        <button disabled={busy} onClick={() => void act(item, "dismiss")}>{t("scanQuestDismiss")}</button>
      </div>)}
      {listFailure && <p role="alert">{t(listFailure)}</p>}
      {failure && <p role="alert">{t("scanActionError")}</p>}
  </section>;
}

function SourceEditor({ session, source, request, mutate, busy, onOpenMap, onPreview, t }: Readonly<{
  session: Session; source: Source; request: Request; mutate: Mutate; busy: boolean;
  onOpenMap: (ref: MapRef) => void; onPreview: (source: SourceId) => void; t: Translate;
}>) {
  const [file, setFile] = useState<File>();
  const [pairing, setPairing] = useState<{ token: string; expires_ms: number }>();
  const [pairingError, setPairingError] = useState(false);
  const [pairingBusy, setPairingBusy] = useState(false);
  const pairingController = useRef<AbortController | null>(null);
  useEffect(() => () => pairingController.current?.abort(), []);
  useEffect(() => {
    if (!pairing) return;
    const timeout = setTimeout(() => setPairing(undefined), Math.max(0, pairing.expires_ms - Date.now()));
    return () => clearTimeout(timeout);
  }, [pairing]);
  const [fileError, setFileError] = useState(false);
  const [devices, setDevices] = useState<Device[]>();
  const [deviceId, setDeviceId] = useState("");
  const [deviceError, setDeviceError] = useState(false);
  const [loadingDevices, setLoadingDevices] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const editable = session.status === "open";
  const url = sessionPath(session.session_id);
  const mapUploadUrl = url + "/map?source=" + source.source;
  async function pairQuest() {
    pairingController.current?.abort();
    const current = new AbortController();
    pairingController.current = current;
    setPairingBusy(true); setPairingError(false); setPairing(undefined);
    try {
      const result = await request<{ token: string; expires_ms: number }>(url + "/transfer-token",
        post(current.signal, JSON.stringify({ source: source.source })));
      if (typeof result.token !== "string" || !Number.isFinite(result.expires_ms) || result.expires_ms <= Date.now()) throw Error("token");
      if (!current.signal.aborted) setPairing(result);
    } catch { if (!current.signal.aborted) setPairingError(true); }
    finally { if (!current.signal.aborted) setPairingBusy(false); }
  }
  const uploadPath = source.input_kind === "reconstruction" ? url + "/reconstruction" : mapUploadUrl;
  const maxBytes = (source.input_kind === "reconstruction" ? 128 : 32) * 1024 * 1024;
  const contentType = source.input_kind === "reconstruction" ? "application/x-ndjson" : "application/json";
  function upload() {
    if (!file || !file.size || file.size > maxBytes) { setFileError(true); return; }
    void mutate(signal => request<Session>(uploadPath, post(signal, file, contentType)), session.session_id);
  }
  async function loadDevices() {
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    setLoadingDevices(true); setDeviceError(false); setDevices(undefined); setDeviceId("");
    try {
      const result = await request<Device[]>("/api/v1/smart-home/devices", read(current.signal));
      if (!Array.isArray(result)) throw new Error("devices");
      const vacuums = result.filter(device => typeof device?.entity_id === "string"
        && device.entity_id.startsWith("vacuum.") && typeof device.name === "string");
      if (!current.signal.aborted) { setDevices(vacuums); setDeviceId(vacuums[0]?.entity_id ?? ""); }
    } catch { if (!current.signal.aborted) setDeviceError(true); }
    finally { if (!current.signal.aborted) setLoadingDevices(false); }
  }
  function importH40() {
    if (!deviceId) return;
    void mutate(async signal => {
      let body: string;
      try {
        const document = await request<unknown>("/api/v1/smart-home/devices/" + encodeURIComponent(deviceId) + "/map/spatial", read(signal));
        body = JSON.stringify(document);
        if (!body || typeof document !== "object" || document === null) throw new Error("map");
      } catch { throw new Error("h40_read"); }
      return request<Session>(mapUploadUrl, post(signal, body));
    }, session.session_id);
  }
  return <section className={styles.scanSource} data-scan-source={source.source}>
    <h3>{t(sourceLabels[source.source])}</h3>
    <p data-scan-stage={source.status}>{t(stages[source.status])}</p>
    {source.contribution && <p>{t(source.contribution === "observation" ? "scanObservation" : "scanGeometry")}</p>}
    {source.capture_status && <p data-capture-status={source.capture_status}>{t("scanCaptureStatus")} <b>{source.capture_status}</b></p>}
    <div className={styles.mapDetails}>
      {(source.layer_count !== null || source.sample_count !== null || source.point_count !== null || source.input_map || source.progress || source.transfer || source.evidence) && <details>
        <summary>{t("mapTechnical")}</summary>
        {Number.isSafeInteger(source.progress?.accepted_count) && <p>{t("scanAccepted")} <b>{source.progress?.accepted_count}</b></p>}
        {Number.isSafeInteger(source.progress?.rejected_count) && <p>{t("scanRejected")} <b>{source.progress?.rejected_count}</b></p>}
        {Number.isSafeInteger(source.transfer?.received_bytes) && <p>{t("scanTransferBytes")} <b>{source.transfer?.received_bytes}</b></p>}
        {Array.isArray(source.evidence?.observations) && <p>{t("scanObservation")} <b>{source.evidence.observations.length}</b></p>}
        {source.layer_count !== null && <p>{t("scanInputLayers")} <b>{source.layer_count}</b></p>}
        {source.sample_count !== null && <p>{t("scanSamples")} <b>{source.sample_count}</b></p>}
        {source.point_count !== null && <p>{t("scanPoints")} <b>{source.point_count}</b></p>}
        {source.input_map && <p>{t("mapRevision")} <b>{source.input_map.map_id} / {source.input_map.revision}</b></p>}
      </details>}
      {(source.status === "ready" || source.status === "published") && <span>{t("scanCoverageUnknown")}</span>}
    </div>
    {source.progress?.reason && <p>{source.progress.reason}</p>}
    {source.progress?.pose?.tracking && <p>{t("scanTracking")} <b>{source.progress.pose.tracking}</b>
      {source.progress.pose.tracking === "tracked" && Array.isArray(source.progress.pose.position_m) &&
        source.progress.pose.position_m.length === 3 && source.progress.pose.position_m.every(Number.isFinite) &&
        <span> · {source.progress.frame_id} · {source.progress.pose.position_m.map(value => value.toFixed(2)).join(", ")} m</span>}</p>}
    {source.error && source.status === "failed" && <p role="alert">{t("scanRejectedError")}</p>}
    {editable && <>
      {source.source === "quest" && <>
        <p>{t("scanQuestHelp")}</p>
        {source.capabilities?.includes("chunk_transfer") && <>
          <a href={"/xr?session=" + encodeURIComponent(session.session_id)}>{t("scanOpenXR")}</a>
          {source.status !== "ready" && source.status !== "published" && <QuestPairRequests key={session.session_id} session={session} request={request} t={t} />}
          <details>
          <summary>{t("scanQuestAdvanced")}</summary>
          <div className={styles.scanActions}>
            <button disabled={busy || pairingBusy} onClick={() => void pairQuest()}>{t("scanPair")}</button>
            {pairing && <label>{t("scanPairToken")} <input readOnly value={pairing.token} onFocus={event => event.target.select()} /></label>}
          </div>
          {pairing && <p>{t("scanPairUntil")} {new Date(pairing.expires_ms).toLocaleTimeString()}</p>}
          {pairingError && <p role="alert">{t("scanActionError")}</p>}
          </details>
        </>}
      </>}
      {source.source === "usb" && <p>{t(source.contribution === "observation" ? "scanUsbObservationHelp" : "scanUsbHelp")}</p>}
      {source.source === "h40" && source.input_kind === "map" && <>
        <button disabled={busy || loadingDevices} onClick={() => void loadDevices()}>{t("scanChooseVacuum")}</button>
        {deviceError && <p role="alert">{t("scanH40Error")}</p>}
        {devices && (devices.length ? <div className={styles.scanActions}>
          <label>{t("scanDevice")} <select value={deviceId} disabled={busy} onChange={event => setDeviceId(event.target.value)}>
            {devices.map(device => <option key={device.entity_id} value={device.entity_id}>{device.name}</option>)}
          </select></label>
          <button disabled={busy || !deviceId} onClick={importH40}>{t("scanImportH40")}</button>
        </div> : <p>{t("scanNoVacuum")}</p>)}
      </>}
      <button disabled={busy || !source.capture_available} onClick={() => void mutate(signal => request<Session>(
        url + "/capture", post(signal, JSON.stringify({ source: source.source }))), session.session_id)}>{t("scanCapture")}</button>
      {!source.capture_available && <p>{t("scanUnavailable")}</p>}
      {source.input_kind !== "evidence" && <><label className={styles.scanFile}>{t(source.input_kind === "reconstruction" ? "scanManualReconstruction" : "scanManualMap")}
        <input type="file" accept={source.input_kind === "reconstruction" ? ".jsonl,.ndjson,application/x-ndjson" : ".json,application/json"}
          disabled={busy} onChange={event => { setFile(event.target.files?.[0]); setFileError(false); }} />
      </label>
      {fileError && <p role="alert">{t("scanFileSize")}</p>}
      <button disabled={busy || !file} onClick={upload}>{t("scanUpload")}</button></>}
    </>}
    {source.map && source.status === "ready" && source.capabilities?.some(capability => capability === "map_upload" || capability === "reconstruction_upload") && <button onClick={() => onPreview(source.source)}>{t("scanPreview")}</button>}
    {source.status === "published" && source.map && <button onClick={() => onOpenMap(source.map!)}>{t("scanOpenMap")}</button>}
  </section>;
}

export function SpatialScans({ request, uuid, t, onOpenMap, renderPreview, workspaceRoom }: Readonly<{
  request: Request; uuid: Transport["uuid"]; t: Translate; onOpenMap: (ref: MapRef) => void;
  renderPreview?: (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode; workspaceRoom?: LocationValue;
}>) {
  const locationName = useLocationNames();
  const [label, setLabel] = useState("");
  const [building, setBuilding] = useState("");
  const [level, setLevel] = useState("");
  const [room, setRoom] = useState("");
  const [scanKind, setScanKind] = useState<"scene" | "object" | "observation">("scene");
  const [usbContribution, setUsbContribution] = useState<"geometry" | "observation">("geometry");
  const [preview, setPreview] = useState<{ id: string; source: SourceId }>();
  const [selectedSources, setSelectedSources] = useState<SourceId[]>([]);
  const [draftId, setDraftId] = useState("");
  const [defaultEpoch, setDefaultEpoch] = useState(0);
  const [sessions, setSessions] = useState<{ request: Request; value?: Session[]; failed?: boolean }>();
  const [detail, setDetail] = useState<{ request: Request; id: string; value?: Session; failed?: boolean }>();
  const [selected, setSelected] = useState("");
  const [epoch, setEpoch] = useState(0);
  const [action, setAction] = useState<{ request: Request; busy: boolean; error?: Message }>();
  const [confirm, setConfirm] = useState("");
  const [roomOnly, setRoomOnly] = useState(true);
  const operation = useRef<AbortController | null>(null);
  const list = sessions?.request === request ? sessions : undefined;
  const roomScoped = !!workspaceRoom?.room && !!workspaceRoom.building && !!workspaceRoom.level;
  const visibleSessions = roomScoped && roomOnly ? list?.value?.filter(item => item.room_id === workspaceRoom.room &&
    item.level_id === workspaceRoom.level && item.building_id === workspaceRoom.building) : list?.value;
  const selectedId = visibleSessions?.find(session => session.session_id === selected)?.session_id ?? visibleSessions?.[0]?.session_id;
  const current = detail?.request === request && detail.id === selectedId ? detail : undefined;
  const session = current?.value;
  const busy = action?.request === request && action.busy;
  const blocked = session?.status === "finalizing" && session.sources.some(source => source.error === "map_revision_conflict");
  useEffect(() => {
    const controller = new AbortController();
    request<{ sessions: Session[] }>(path, read(controller.signal)).then(result => {
      if (!Array.isArray(result.sessions) || !result.sessions.every(validSession)) throw new Error("scan_list");
      if (!controller.signal.aborted) setSessions({ request, value: result.sessions });
    }).catch(() => {
      if (!controller.signal.aborted) setSessions({ request, failed: true });
    });
    return () => controller.abort();
  }, [request, epoch]);
  useEffect(() => {
    if (!selectedId) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      if (!controller.signal.aborted && !operation.current && !document.hidden) {
        try {
          const result = await request<Session>(sessionPath(selectedId!), read(controller.signal));
          if (!validSession(result) || result.session_id !== selectedId) throw new Error("scan_session");
          if (!controller.signal.aborted && !operation.current) setDetail(previous => {
            if (previous?.request === request && previous.id === selectedId && previous.value &&
                previous.value.updated_ms > result.updated_ms) return previous;
            return { request, id: selectedId!, value: result };
          });
          if (result.status === "finished" || result.status === "cancelled") return;
        } catch {
          if (!controller.signal.aborted) setDetail(previous =>
            previous?.request === request && previous.id === selectedId
              ? { ...previous, failed: true } : { request, id: selectedId!, failed: true });
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(() => void refresh(), 2500);
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [request, selectedId, epoch]);
  useEffect(() => () => { operation.current?.abort(); operation.current = null; }, [request]);
  const mutate: Mutate = async (execute, id) => {
    if (operation.current) return false;
    const controller = new AbortController();
    operation.current = controller;
    setAction({ request, busy: true });
    try {
      const value = await execute(controller.signal);
      if (!validSession(value) || (id && value.session_id !== id)) throw new Error("scan_result");
      if (controller.signal.aborted) return false;
      setSelected(value.session_id);
      setSessions(previous => {
        const old = previous?.request === request ? previous.value ?? [] : [];
        return { request, value: [value, ...old.filter(item => item.session_id !== value.session_id)] };
      });
      setDetail({ request, id: value.session_id, value });
      setAction({ request, busy: false });
      return true;
    } catch (error) {
      if (!controller.signal.aborted) setAction({ request, busy: false, error: errorMessage(error) });
      return false;
    } finally {
      if (operation.current === controller) operation.current = null;
      if (!controller.signal.aborted) setEpoch(value => value + 1);
    }
  };
  async function create() {
    if (!label.trim() || !selectedSources.length) return;
    const id = draftId || uuid();
    const location = workspaceRoom ?? {building, level, room};
    setDraftId(id);
    if (await mutate(signal => request<Session>(path, post(signal, JSON.stringify({
      session_id: id, label: label.trim(), sources: selectedSources,
      ...(location.building.trim() && { building_id: location.building.trim() }),
      ...(scanKind !== "scene" && { scan_kind: scanKind }),
      ...(location.level.trim() && { level_id: location.level.trim() }),
      ...(location.room && { room_id: location.room }),
      ...(selectedSources.includes("usb") && usbContribution === "observation" && { contributions: { usb: "observation" } }),
    }))), id)) { setLabel(""); setBuilding(""); setLevel(""); setRoom(""); setDefaultEpoch(value => value + 1); setUsbContribution("geometry"); setScanKind("scene"); setSelectedSources([]); setDraftId(""); setConfirm(""); }
  }
  function sessionAction(command: "finish" | "cancel") {
    if (!session) return;
    setConfirm("");
    void mutate(signal => request<Session>(sessionPath(session.session_id) + "/" + command, post(signal)), session.session_id);
  }
  const previewSource = session?.session_id === preview?.id ? session?.sources.find(source => source.source === preview?.source) : undefined;
  return <div className={styles.scanPane}>
    <p>{t("scanIntro")}</p>
    {(selectedSources.includes("usb") || session?.sources.some(source => source.source === "usb")) && <UsbCamera request={request} t={t} />}
    <section className={styles.scanSource}>
      <h3>{t("scanNew")}</h3>
      <label>{t("scanLabel")} <input value={label} maxLength={128} disabled={busy}
        onChange={event => { setLabel(event.target.value); setDraftId(""); }} /></label>
      {workspaceRoom ? <p>{t("objectRoom")} · {locationName(workspaceRoom.building, workspaceRoom.level, workspaceRoom.room) || t("locationSelect")}</p> : <LocationFields key={defaultEpoch} autoDefault={!draftId} t={t} disabled={busy} value={{building, level, room}} onChange={value => {
        setBuilding(value.building); setLevel(value.level); setRoom(value.room); setDraftId("");
      }}/>}
      <label>{t("scanKind")} <select value={scanKind} disabled={busy} onChange={event => {
        setScanKind(event.target.value === "object" ? "object" : event.target.value === "observation" ? "observation" : "scene"); setDraftId("");
      }}><option value="scene">{t("scanKindScene")}</option><option value="object">{t("scanKindObject")}</option><option value="observation">{t("scanKindObservation")}</option></select></label>
      <fieldset className={styles.scanChoices}><legend>{t("scanSources")}</legend>
        {sourceIds.map(source => <label key={source}>
          <input type="checkbox" checked={selectedSources.includes(source)} disabled={busy} onChange={event => {
            setDraftId("");
            setSelectedSources(previous => event.target.checked ? [...previous, source] : previous.filter(item => item !== source));
          }} />{t(sourceLabels[source])}
        </label>)}
      </fieldset>
      {selectedSources.includes("usb") && <label>{t("scanContribution")} <select value={usbContribution} disabled={busy} onChange={event => {
        setUsbContribution(event.target.value === "observation" ? "observation" : "geometry"); setDraftId("");
      }}><option value="geometry">{t("scanGeometry")}</option><option value="observation">{t("scanObservation")}</option></select></label>}
      <p>{t("scanRobots")}</p>
      <button disabled={busy || !label.trim() || !selectedSources.length} onClick={() => void create()}>{t("scanCreate")}</button>
    </section>
    <div className={styles.scanActions}>
      <h3>{t("scanExisting")}</h3>
      {roomScoped && <label><input type="checkbox" checked={roomOnly} disabled={busy} onChange={event => setRoomOnly(event.target.checked)}/>{t("mapRoomOnly")}</label>}
      <button disabled={busy} onClick={() => setEpoch(value => value + 1)}>{t("scanRefresh")}</button>
    </div>
    {action?.request === request && action.error && <p role="alert">{t(action.error)}</p>}
    {busy && <p role="status">{t("scanBusy")}</p>}
    {list?.failed && <p role="alert">{t("scanReadError")}</p>}
    {!list && <p role="status">{t("loading")}</p>}
    {visibleSessions?.length === 0 && <p>{t("scanEmpty")}</p>}
    {selectedId && <label>{t("scanSelect")} <select disabled={busy} value={selectedId} onChange={event => {
      setSelected(event.target.value); setConfirm("");
    }}>
      {visibleSessions?.map(item => <option key={item.session_id} value={item.session_id}>{item.label} · {t(states[item.status])}</option>)}
    </select></label>}
    {selectedId && !current && <p role="status">{t("loading")}</p>}
    {current?.failed && <p role="alert">{t("scanReadError")}</p>}
    {session && <section className={styles.scanPane} data-scan-session={session.status}>
      <div className={styles.scanActions}><h3>{session.label}</h3><span>{t(states[session.status])}</span></div>
      {(session.building_id || session.level_id || session.room_id) && <div className={styles.mapDetails}>{locationName(session.building_id, session.level_id, session.room_id)}</div>}
      <div className={styles.scanWorkspace}><div className={styles.scanPane}>
      {session.sources.map(source => <SourceEditor key={session.session_id + source.source} session={session}
        source={source} request={request} mutate={mutate} busy={Boolean(busy)} onOpenMap={onOpenMap} onPreview={source => setPreview({ id: session.session_id, source })} t={t} />)}
      </div>
      {previewSource?.map && previewSource.status === "ready" && renderPreview &&
        <section className={styles.scanPreviewPanel}><h3>{t("scanPreview")} · {t(sourceLabels[previewSource.source])}</h3>
          {renderPreview(sessionPath(session.session_id) + "/preview?source=" + previewSource.source, previewSource.map, previewSource.progress?.pose && { ...previewSource.progress.pose, frame_id: previewSource.progress.frame_id })}
        </section>}
      </div>
      {session.status === "open" && !session.sources.every(source => source.status === "ready") && <p>{t("scanNeedSources")}</p>}
      {blocked && <p role="alert">{t("scanPublicationConflict")}</p>}
      {(session.status === "open" || blocked) && <div className={styles.scanActions}>
        {session.status === "open" && <button disabled={busy || !session.sources.every(source => source.status === "ready")} onClick={() => sessionAction("finish")}>{t("scanFinish")}</button>}
        {confirm === session.session_id ? <>
          <button disabled={busy} onClick={() => sessionAction("cancel")}>{t("scanConfirmCancel")}</button>
          <button disabled={busy} onClick={() => setConfirm("")}>{t("scanKeep")}</button>
        </> : <button disabled={busy} onClick={() => setConfirm(session.session_id)}>{t("scanCancel")}</button>}
      </div>}
      {session.status === "finalizing" && !blocked && <button disabled={busy} onClick={() => sessionAction("finish")}>{t("scanResumeFinish")}</button>}
    </section>}
  </div>;
}
