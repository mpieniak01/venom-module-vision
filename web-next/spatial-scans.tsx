import { useEffect, useRef, useState } from "react";
import { type Translate } from "./messages";
import { api, type Transport } from "./stream";
import styles from "./vision.module.css";

const path = api + "/scans";
const sourceIds = ["h40", "quest", "usb"] as const;
type SourceId = typeof sourceIds[number];
export type MapRef = { map_id: string; revision: string; sha256: string };
type Stage = "waiting" | "unavailable" | "failed" | "ready" | "published";
type SessionState = "open" | "finalizing" | "finished" | "cancelled";
type Source = {
  source: SourceId; status: Stage; error: string | null;
  map: MapRef | null; input_map: MapRef | null;
  layer_count: number | null; sample_count: number | null; point_count: number | null;
  input_kind: "map" | "reconstruction" | "evidence"; capture_available: boolean;
};
type Session = {
  schema_version: 1; session_id: string; label: string; status: SessionState;
  created_ms: number; updated_ms: number; sources: Source[];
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
      && (source.source === "usb" ? ["reconstruction", "evidence"].includes(source.input_kind) : source.input_kind === "map")));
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

function SourceEditor({ session, source, request, mutate, busy, onOpenMap, t }: Readonly<{
  session: Session; source: Source; request: Request; mutate: Mutate; busy: boolean;
  onOpenMap: (ref: MapRef) => void; t: Translate;
}>) {
  const [file, setFile] = useState<File>();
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
  const uploadPath = source.input_kind === "reconstruction" ? url + "/reconstruction" : mapUploadUrl;
  const maxBytes = (source.input_kind === "reconstruction" ? 128 : 32) * 1024 * 1024;
  const contentType = source.input_kind === "reconstruction" ? "application/x-ndjson" : "application/json";
  function upload() {
    if (source.input_kind === "evidence" || !file || !file.size || file.size > maxBytes) { setFileError(true); return; }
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
    <div className={styles.mapDetails}>
      {source.layer_count !== null && <span>{t("scanInputLayers")} <b>{source.layer_count}</b></span>}
      {source.sample_count !== null && <span>{t("scanSamples")} <b>{source.sample_count}</b></span>}
      {source.point_count !== null && <span>{t("scanPoints")} <b>{source.point_count}</b></span>}
      {(source.status === "ready" || source.status === "published") && <span>{t("scanCoverageUnknown")}</span>}
      {source.input_map && <span>{t("mapRevision")} <b>{source.input_map.map_id} / {source.input_map.revision}</b></span>}
    </div>
    {source.error && source.status === "failed" && <p role="alert">{t("scanRejectedError")}</p>}
    {editable && source.input_kind === "evidence" && <p>{t("scanUsbObservationHelp")}</p>}
    {editable && source.input_kind !== "evidence" && <>
      {source.source === "quest" && <p>{t("scanQuestHelp")}</p>}
      {source.source === "usb" && <p>{t("scanUsbHelp")}</p>}
      {source.source === "h40" && <>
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
      <label className={styles.scanFile}>{t(source.input_kind === "reconstruction" ? "scanManualReconstruction" : "scanManualMap")}
        <input type="file" accept={source.input_kind === "reconstruction" ? ".jsonl,.ndjson,application/x-ndjson" : ".json,application/json"}
          disabled={busy} onChange={event => { setFile(event.target.files?.[0]); setFileError(false); }} />
      </label>
      {fileError && <p role="alert">{t("scanFileSize")}</p>}
      <button disabled={busy || !file} onClick={upload}>{t("scanUpload")}</button>
    </>}
    {source.status === "published" && source.map && <button onClick={() => onOpenMap(source.map!)}>{t("scanOpenMap")}</button>}
  </section>;
}

export function SpatialScans({ request, uuid, t, onOpenMap }: Readonly<{
  request: Request; uuid: Transport["uuid"]; t: Translate; onOpenMap: (ref: MapRef) => void;
}>) {
  const [label, setLabel] = useState("");
  const [selectedSources, setSelectedSources] = useState<SourceId[]>([]);
  const [draftId, setDraftId] = useState("");
  const [sessions, setSessions] = useState<{ request: Request; value?: Session[]; failed?: boolean }>();
  const [detail, setDetail] = useState<{ request: Request; id: string; value?: Session; failed?: boolean }>();
  const [selected, setSelected] = useState("");
  const [epoch, setEpoch] = useState(0);
  const [action, setAction] = useState<{ request: Request; busy: boolean; error?: Message }>();
  const [confirm, setConfirm] = useState("");
  const operation = useRef<AbortController | null>(null);
  const list = sessions?.request === request ? sessions : undefined;
  const selectedId = list?.value?.find(session => session.session_id === selected)?.session_id ?? list?.value?.[0]?.session_id;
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
    request<Session>(sessionPath(selectedId), read(controller.signal)).then(result => {
      if (!validSession(result) || result.session_id !== selectedId) throw new Error("scan_session");
      if (!controller.signal.aborted) setDetail({ request, id: selectedId, value: result });
    }).catch(() => {
      if (!controller.signal.aborted) setDetail({ request, id: selectedId, failed: true });
    });
    return () => controller.abort();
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
    setDraftId(id);
    if (await mutate(signal => request<Session>(path, post(signal, JSON.stringify({
      session_id: id, label: label.trim(), sources: selectedSources,
    }))), id)) { setLabel(""); setSelectedSources([]); setDraftId(""); setConfirm(""); }
  }
  function sessionAction(command: "finish" | "cancel") {
    if (!session) return;
    setConfirm("");
    void mutate(signal => request<Session>(sessionPath(session.session_id) + "/" + command, post(signal)), session.session_id);
  }
  return <div className={styles.scanPane}>
    <p>{t("scanIntro")}</p>
    <section className={styles.scanSource}>
      <h3>{t("scanNew")}</h3>
      <label>{t("scanLabel")} <input value={label} maxLength={128} disabled={busy}
        onChange={event => { setLabel(event.target.value); setDraftId(""); }} /></label>
      <fieldset className={styles.scanChoices}><legend>{t("scanSources")}</legend>
        {sourceIds.map(source => <label key={source}>
          <input type="checkbox" checked={selectedSources.includes(source)} disabled={busy} onChange={event => {
            setDraftId("");
            setSelectedSources(previous => event.target.checked ? [...previous, source] : previous.filter(item => item !== source));
          }} />{t(sourceLabels[source])}
        </label>)}
      </fieldset>
      <p>{t("scanRobots")}</p>
      <button disabled={busy || !label.trim() || !selectedSources.length} onClick={() => void create()}>{t("scanCreate")}</button>
    </section>
    <div className={styles.scanActions}>
      <h3>{t("scanExisting")}</h3>
      <button disabled={busy} onClick={() => setEpoch(value => value + 1)}>{t("scanRefresh")}</button>
    </div>
    {action?.request === request && action.error && <p role="alert">{t(action.error)}</p>}
    {busy && <p role="status">{t("scanBusy")}</p>}
    {list?.failed && <p role="alert">{t("scanReadError")}</p>}
    {!list && <p role="status">{t("loading")}</p>}
    {list?.value?.length === 0 && <p>{t("scanEmpty")}</p>}
    {selectedId && <label>{t("scanSelect")} <select disabled={busy} value={selectedId} onChange={event => {
      setSelected(event.target.value); setConfirm("");
    }}>
      {list?.value?.map(item => <option key={item.session_id} value={item.session_id}>{item.label} · {t(states[item.status])}</option>)}
    </select></label>}
    {selectedId && !current && <p role="status">{t("loading")}</p>}
    {current?.failed && <p role="alert">{t("scanReadError")}</p>}
    {session && <section className={styles.scanPane} data-scan-session={session.status}>
      <div className={styles.scanActions}><h3>{session.label}</h3><span>{t(states[session.status])}</span></div>
      {session.sources.map(source => <SourceEditor key={session.session_id + source.source} session={session}
        source={source} request={request} mutate={mutate} busy={Boolean(busy)} onOpenMap={onOpenMap} t={t} />)}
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
