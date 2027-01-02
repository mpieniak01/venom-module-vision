import { LocationFields, useLocationNames, type LocationValue } from "./spatial-locations";
import { UsbCamera } from "./usb-camera";
import { ComprehensiveScan, RawArtifacts, validBundle, type ScanBundle } from "./spatial-comprehensive-scan";
import { latestCaptureAttempt, validAttempts, type ScanAttempt } from "./spatial-scan-coverage";
import { OperationCoverage } from "./spatial-operation-coverage";
import { Fragment, useEffect, useRef, useState } from "react";
import { type Translate, type Language } from "./messages";
import { api, type Transport } from "./stream";
import styles from "./vision.module.css";
import roomStyles from "./spatial-workspace.module.css";
import { byDate, dateLabel, CatalogueSortField, type CatalogueSort } from "./spatial-catalogue";

import { ReferenceTexturedModel, type ReferenceLayout } from "./spatial-reference-layout";

const path = api + "/scans";
const sourceIds = ["h40", "quest", "usb"] as const;
type SourceId = typeof sourceIds[number];
export type ScanPose = { frame_id?: string; tracking: string; kind?: string; position_m?: number[]; orientation?: number[] };
export type MapRef = { map_id: string; revision: string; sha256: string };
type Stage = "waiting" | "unavailable" | "failed" | "ready" | "published";
type SessionState = "open" | "finalizing" | "finished" | "cancelled";
type ScanProfile = "standard" | "quest_comprehensive";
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
  bundle?: ScanBundle | null;
};
type Session = {
  schema_version: 1; session_id: string; label: string; status: SessionState;
  created_ms: number; updated_ms: number; sources: Source[]; building_id?: string | null; level_id?: string | null; room_id?: string | null;
  scan_profile?: ScanProfile;
  parent_session_id?: string | null;
  attempts?: ScanAttempt[];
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
    && (session.parent_session_id == null || (sessionPattern.test(session.parent_session_id) && session.parent_session_id !== session.session_id))
    && (session.scan_profile === undefined || ["standard", "quest_comprehensive"].includes(session.scan_profile))
    && Array.isArray(session.sources) && session.sources.length >= 1 && session.sources.length <= 3
    && new Set(session.sources.map(source => source.source)).size === session.sources.length
    && session.sources.every(source => sourceIds.includes(source.source) && Object.prototype.hasOwnProperty.call(stages, source.status)
      && validRef(source.map) && validRef(source.input_map)
      && (!source.bundle || validBundle(source.bundle))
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
    let running = false;
    async function refresh() {
      if (running || controller.signal.aborted || document.hidden) return;
      running = true;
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
        running = false;
        if (!controller.signal.aborted && !document.hidden) timer = setTimeout(() => void refresh(), 6000);
      }
    }
    function visible() {
      clearTimeout(timer);
      if (!document.hidden) void refresh();
    }
    document.addEventListener("visibilitychange", visible);
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); document.removeEventListener("visibilitychange", visible); approval.current?.abort(); };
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

function SourceEditor({ session, source, request, mutate, busy, onOpenMap, onPreview, renderPreview, onSelectAttempt, detailMode, t }: Readonly<{
  session: Session; source: Source; request: Request; mutate: Mutate; busy: boolean;
  onOpenMap: (ref: MapRef) => void; onPreview: (source: SourceId) => void; t: Translate;
  onSelectAttempt: (id: string) => void;
  detailMode?: "active" | "legacy";
  renderPreview?: (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode;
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
  const comprehensive = session.scan_profile === "quest_comprehensive" && source.source === "quest";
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
    <p data-scan-stage={source.status}>{t(stages[source.status])}{source.layer_count !== null && <> · {t("scanInputLayers")}: {source.layer_count}</>}</p>
    {comprehensive && <ComprehensiveScan sessionId={session.session_id} bundle={source.bundle ?? undefined} request={request} t={t} renderPreview={renderPreview}
      attempts={validAttempts(session.attempts) ? session.attempts : undefined} layerCount={source.layer_count} busy={busy} onSelectAttempt={onSelectAttempt} detailMode={detailMode}/>}
    {source.contribution && <p>{t(source.contribution === "observation" ? "scanObservation" : "scanGeometry")}</p>}
    {source.capture_status && <p data-capture-status={source.capture_status}>{t("scanCaptureStatus")} <b>{source.capture_status}</b></p>}
    <div className={styles.mapDetails}>
      {(source.layer_count !== null || source.sample_count !== null || source.point_count !== null || source.input_map || source.progress || source.transfer || source.evidence) && <details>
        <summary>{t("mapTechnical")}</summary>
        {Number.isSafeInteger(source.progress?.accepted_count) && <p>{t("scanAccepted")} <b>{source.progress?.accepted_count}</b></p>}
        {Number.isSafeInteger(source.progress?.rejected_count) && <p>{t("scanRejected")} <b>{source.progress?.rejected_count}</b></p>}
        {Number.isSafeInteger(source.transfer?.received_bytes) && <p>{t("scanTransferBytes")} <b>{source.transfer?.received_bytes}</b></p>}
        {Array.isArray(source.evidence?.observations) && <p>{t("scanObservation")} <b>{source.evidence.observations.length}</b></p>}
        {source.sample_count !== null && <p>{t("scanSamples")} <b>{source.sample_count}</b></p>}
        {source.point_count !== null && <p>{t("scanPoints")} <b>{source.point_count}</b></p>}
        {source.input_map && <p>{t("mapRevision")} <b>{source.input_map.map_id} / {source.input_map.revision}</b></p>}
      </details>}
      {!comprehensive && (source.status === "ready" || source.status === "published") && <span>{t("scanCoverageUnknown")}</span>}
    </div>
    {source.progress?.reason && <p>{source.progress.reason}</p>}
    {source.progress?.pose?.tracking && <p>{t("scanTracking")} <b>{source.progress.pose.tracking}</b>
      {source.progress.pose.tracking === "tracked" && Array.isArray(source.progress.pose.position_m) &&
        source.progress.pose.position_m.length === 3 && source.progress.pose.position_m.every(Number.isFinite) &&
        <span> · {source.progress.frame_id} · {source.progress.pose.position_m.map(value => value.toFixed(2)).join(", ")} m</span>}</p>}
    {source.error && source.status === "failed" && <p role="alert">{t("scanRejectedError")}</p>}
    {editable && <>
      {source.source === "quest" && <>
        <p>{t(comprehensive ? "scanQuestComprehensiveHelp" : "scanQuestHelp")}</p>
        {comprehensive && <details><summary>{t("scanQuestUsbInstructions")}</summary><p>{t("scanQuestUsbHelp")}</p>
          <label>{t("scanSessionId")} <input readOnly value={session.parent_session_id ?? session.session_id} onFocus={event => event.target.select()} /></label>
        </details>}
        {source.capabilities?.includes("chunk_transfer") && <>
          {!comprehensive && <a href={"/xr?session=" + encodeURIComponent(session.session_id)}>{t("scanOpenXR")}</a>}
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
      {!comprehensive && <><button disabled={busy || !source.capture_available} onClick={() => void mutate(signal => request<Session>(
        url + "/capture", post(signal, JSON.stringify({ source: source.source }))), session.session_id)}>{t("scanCapture")}</button>
      {!source.capture_available && <p>{t("scanUnavailable")}</p>}
      {source.input_kind !== "evidence" && <><label className={styles.scanFile}>{t(source.input_kind === "reconstruction" ? "scanManualReconstruction" : "scanManualMap")}
        <input type="file" accept={source.input_kind === "reconstruction" ? ".jsonl,.ndjson,application/x-ndjson" : ".json,application/json"}
          disabled={busy} onChange={event => { setFile(event.target.files?.[0]); setFileError(false); }} />
      </label>
      {fileError && <p role="alert">{t("scanFileSize")}</p>}
      <button disabled={busy || !file} onClick={upload}>{t("scanUpload")}</button></>}</>}
    </>}
    {source.map && source.status === "ready" && source.capabilities?.some(capability => capability === "map_upload" || capability === "reconstruction_upload") && <button onClick={() => onPreview(source.source)}>{t("scanPreview")}</button>}
    {source.status === "published" && source.map && <button onClick={() => onOpenMap(source.map!)}>{t("scanOpenMap")}</button>}
  </section>;
}

function sessionOperations(sessions: Session[], sort: CatalogueSort) {
  const groups = new Map<string, Session[]>();
  for (const session of sessions) {
    const id = session.parent_session_id ?? session.session_id;
    groups.set(id, [...(groups.get(id) ?? []), session]);
  }
  return [...groups.entries()].map(([id, members]) => {
    const latest = [...members].sort((a,b) => byDate(a.created_ms,b.created_ms))[0];
    const root = members.find(item => item.session_id === id) ?? latest;
    return {root, latest, count: members.length, members: [...members].sort((a,b) => byDate(a.created_ms,b.created_ms,sort))};
  }).sort((a,b) => byDate(a.latest.created_ms,b.latest.created_ms,sort));
}

function sessionSources(session: Session, t: Translate) {
  return session.sources.map(source => [t(sourceLabels[source.source]), t(stages[source.status]),
    source.layer_count !== null ? t("scanInputLayers") + ": " + source.layer_count : ""].filter(Boolean).join(" · ")).join(" / ");
}

export function ScanCatalogueOverview({request, room, t, lang, onOpen, onOpenMap, renderPreview, referenceLayout, initialSession}: Readonly<{
  request: Request; room: LocationValue; t: Translate; lang: Language; onOpen: (id: string) => void;
  onOpenMap: (ref: MapRef) => void;
  renderPreview: (url: string, ref: MapRef) => React.ReactNode;
  referenceLayout?: ReferenceLayout | null;
  initialSession?: string;
}>) {
  const [sort, setSort] = useState<CatalogueSort>("newest");
  const [epoch, setEpoch] = useState(0);
  const [result, setResult] = useState<{sessions?: Session[]; failed?: boolean}>();
  const [selectedId, setSelectedId] = useState(initialSession ?? "");
  const [detail, setDetail] = useState<{id: string; value?: Session; failed?: boolean}>();
  const [geometry, setGeometry] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    request<{sessions: Session[]}>(path, read(controller.signal)).then(value => {
      if (!Array.isArray(value.sessions) || !value.sessions.every(validSession)) throw new Error("scan_catalogue");
      if (!controller.signal.aborted) setResult({sessions: value.sessions});
    }).catch(() => { if (!controller.signal.aborted) setResult({failed: true}); });
    return () => controller.abort();
  }, [request, epoch]);
  const sessions = (result?.sessions ?? []).filter(item => !room.room || (item.room_id === room.room &&
    item.building_id === room.building && item.level_id === room.level));
  const groups = sessionOperations(sessions, sort);
  const selected = sessions.find(item => item.session_id === selectedId) ?? groups[0]?.latest;
  const activeId = selected?.session_id;
  useEffect(() => {
    if (!activeId) return;
    const controller = new AbortController();
    request<Session>(sessionPath(activeId), read(controller.signal)).then(value => {
      if (!validSession(value) || value.session_id !== activeId) throw new Error("scan_detail");
      if (!controller.signal.aborted) setDetail({id: activeId, value});
    }).catch(() => { if (!controller.signal.aborted) setDetail({id: activeId, failed: true}); });
    return () => controller.abort();
  }, [request, activeId, epoch]);
  const current = detail?.id === activeId ? detail : undefined;
  const attempts = validAttempts(detail?.value?.attempts) ? detail.value.attempts : [];
  function captureTime(session: Session) {
    const started = attempts.find(attempt => attempt.session_id === session.session_id)?.started_at;
    return started && Number.isFinite(Date.parse(started)) ? Date.parse(started) : session.created_ms;
  }
  const captureDate = (session: Session) => dateLabel(captureTime(session), t, lang);
  const supplement = referenceLayout?.quest_supplement;
  const modelGroup = groups.find(group => group.root.session_id === supplement?.operation_id);
  const modelSession = (ref: MapRef | undefined) => ref && modelGroup?.members.find(item => item.sources.some(source => source.map?.sha256 === ref?.sha256 && source.map?.map_id === ref?.map_id && source.map?.revision === ref?.revision));
  const modelStart = modelSession(supplement?.root.map);
  const modelEnd = modelSession(supplement?.latest.map);
  return <section className={roomStyles.sourceTable} data-scan-catalogue>
    {referenceLayout && supplement?.group_model && <section className={styles.scanSource} data-catalogue-textured-model>
      <h3>{t("catalogueRoomModel")}</h3>
      {modelStart && modelEnd && <small>{t("catalogueModelCaptureRange")}: {captureDate(modelStart)} – {captureDate(modelEnd)}</small>}
      <ReferenceTexturedModel layout={referenceLayout} lang={lang}/>
    </section>}
    <h3>{t("catalogueSessionHistory")} ({groups.length})</h3>
    <p>{t("catalogueSessionHelp")}</p>
    <div className={styles.scanActions}><CatalogueSortField t={t} value={sort} onChange={setSort}/>
      <button onClick={() => setEpoch(value => value + 1)}>{t("scanRefresh")}</button></div>
    {!result && <p role="status">{t("loading")}</p>}
    {result?.failed && <p role="alert">{t("scanReadError")}</p>}
    {result?.sessions && !groups.length && <p>{t("scanEmpty")}</p>}
    {groups.map(({root, latest, count, members}) => <section className={styles.scanSource} key={root.session_id}>
      <strong>{root.label} · {t(states[root.status])}</strong>
      <small>{t("catalogueLatestCapture")}: {captureDate([...members].sort((a,b) => byDate(captureTime(a),captureTime(b)))[0] ?? latest)} · {t("scanCoverageAttempts")}: {count}</small>
      <div className={roomStyles.sourceTable}>
        {[...members].sort((a,b) => byDate(captureTime(a),captureTime(b),sort)).map(item => {
          const attempt = attempts.find(value => value.session_id === item.session_id);
          const rgb = attempt?.modality_counts?.rgb?.verified;
          const depth = attempt?.modality_counts?.depth?.verified;
          return <Fragment key={item.session_id}><div className={roomStyles.sourceRow} data-scan-attempt-row={item.session_id}>
            <div>
              <strong>{captureDate(item)}</strong>
              <div>{sessionSources(item,t)}</div>
              {(rgb != null || depth != null) && <small>{t("catalogueVerifiedSamples")} · {t("scanModalityRgb")}: {rgb ?? "—"} · {t("scanModalityDepth")}: {depth ?? "—"}</small>}
            </div>
            <button aria-pressed={activeId === item.session_id} onClick={() => {setSelectedId(item.session_id); setGeometry("");}}>{t("catalogueCapturedData")}</button>
          </div>
          {activeId === item.session_id && <section className={styles.scanSource} data-catalogue-capture={activeId}>
            <div className={styles.scanActions}><strong>{t("catalogueCapturedData")} · {captureDate(item)}</strong>
              <button onClick={() => onOpen(item.session_id)}>{t("catalogueOpenSession")}</button></div>
            {!current && <p role="status">{t("loading")}</p>}
            {current?.failed && <p role="alert">{t("scanReadError")}</p>}
            {current?.value?.sources.map(source => <section key={source.source} className={styles.scanSource}>
              <strong>{t(sourceLabels[source.source])} · {t(stages[source.status])}</strong>
              {source.bundle?.status === "committed" && <RawArtifacts key={source.bundle.capture_id} bundle={source.bundle} sessionId={item.session_id} t={t} expanded/>}
              {source.map && source.status === "ready" && <>
                <button aria-expanded={geometry === source.source} onClick={() => setGeometry(value => value === source.source ? "" : source.source)}>{t(geometry === source.source ? "catalogueHideGeometry" : "cataloguePreviewGeometry")}</button>
                {geometry === source.source && renderPreview(sessionPath(item.session_id) + "/preview?source=" + source.source, source.map)}
              </>}
              {source.map && source.status === "published" && <button onClick={() => onOpenMap(source.map!)}>{t("scanOpenMap")}</button>}
            </section>)}
          </section>}
          </Fragment>;
        })}
      </div>
    </section>)}
  </section>;
}

export function SpatialScans({ request, uuid, t, onOpenMap, renderPreview, workspaceRoom, initialSession, mode = "legacy", onOpenHistory, onOpenMeasurements }: Readonly<{
  request: Request; uuid: Transport["uuid"]; t: Translate; onOpenMap: (ref: MapRef) => void;
  renderPreview?: (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode; workspaceRoom?: LocationValue; initialSession?: string;
  mode?: "active" | "legacy";
  onOpenHistory?: (sessionId?: string) => void;
  onOpenMeasurements?: (sessionId?: string) => void;
}>) {
  const locationName = useLocationNames();
  const [label, setLabel] = useState("");
  const [building, setBuilding] = useState("");
  const [level, setLevel] = useState("");
  const [room, setRoom] = useState("");
  const [scanKind, setScanKind] = useState<"scene" | "object" | "observation">("scene");
  const [scanProfile, setScanProfile] = useState<ScanProfile>("standard");
  const [usbContribution, setUsbContribution] = useState<"geometry" | "observation">("geometry");
  const [preview, setPreview] = useState<{ id: string; source: SourceId }>();
  const [selectedSources, setSelectedSources] = useState<SourceId[]>([]);
  const [draftId, setDraftId] = useState("");
  const [defaultEpoch, setDefaultEpoch] = useState(0);
  const [sessions, setSessions] = useState<{ request: Request; value?: Session[]; failed?: boolean }>();
  const [detail, setDetail] = useState<{ request: Request; id: string; value?: Session; failed?: boolean }>();
  const [selected, setSelected] = useState(initialSession ?? "");
  const [sort, setSort] = useState<CatalogueSort>("newest");
  const [autoPickOperation, setAutoPickOperation] = useState("");
  const [epoch, setEpoch] = useState(0);
  const [action, setAction] = useState<{ request: Request; busy: boolean; error?: Message }>();
  const [confirm, setConfirm] = useState("");
  const [roomOnly, setRoomOnly] = useState(true);
  const operation = useRef<AbortController | null>(null);
  const list = sessions?.request === request ? sessions : undefined;
  const roomScoped = !!workspaceRoom?.room && !!workspaceRoom.building && !!workspaceRoom.level;
  const scopedSessions = roomScoped && roomOnly ? list?.value?.filter(item => item.room_id === workspaceRoom.room &&
    item.level_id === workspaceRoom.level && item.building_id === workspaceRoom.building) : list?.value;
  const lastSession = detail?.request === request ? detail.value : undefined;
  const lastRootId = lastSession?.parent_session_id ?? lastSession?.session_id;
  const scopedGroups = scopedSessions && sessionOperations(scopedSessions, sort);
  const selectedMember = scopedSessions?.find(item => item.session_id === selected);
  const selectedRoot = selectedMember?.parent_session_id ?? selectedMember?.session_id ??
    (selected ? lastRootId : undefined);
  const recentAttempts = validAttempts(lastSession?.attempts) ? lastSession.attempts : [];
  const isActive = (item: Session) => {
    const attempt = recentAttempts.find(value => value.session_id === item.session_id && value.updated_ms >= item.updated_ms);
    if (attempt) return attempt.status === "open" || attempt.status === "finalizing" || attempt.transfer_status === "uploading";
    return item.status === "open" || item.status === "finalizing" || item.sources.some(source => source.bundle?.status === "uploading");
  };
  // A just-finished or explicitly deep-linked operation can remain selected.
  // Closed unrelated operations belong in the catalogue, never the active list.
  const operationGroups = mode === "legacy" ? scopedGroups : scopedGroups?.filter(group =>
    group.members.some(isActive) || group.root.session_id === selectedRoot);
  const visibleSessions = operationGroups?.flatMap(group => group.members);
  const operations = operationGroups?.map(group => group.root);

  const knownAttempt = operations?.some(item => item.session_id === lastRootId) && validAttempts(lastSession?.attempts) &&
    lastSession.attempts.find(attempt => attempt.session_id === selected);
  const selectedSession = visibleSessions?.find(item => item.session_id === selected);
  const selectedId = selectedSession?.session_id ?? (knownAttempt ? selected : operations?.[0]?.session_id);
  const operationId = selectedSession?.parent_session_id ?? selectedSession?.session_id ?? (knownAttempt ? lastRootId : selectedId);
  const current = detail?.request === request && detail.id === selectedId ? detail : undefined;
  const session = current?.value;
  useEffect(() => {
    if (mode === "active" || !session || session.scan_profile !== "quest_comprehensive" || (selected && autoPickOperation !== session.session_id)) return;
    const latest = validAttempts(session.attempts) ? latestCaptureAttempt(session.attempts) : undefined;
    setSelected(latest?.session_id ?? session.session_id);
    setAutoPickOperation("");
  }, [session, selected, autoPickOperation, mode]);
  const busy = action?.request === request && action.busy;
  const blocked = session?.status === "finalizing" && session.sources.some(source => source.error === "map_revision_conflict");
  const location = workspaceRoom ?? {building, level, room};
  const canCreate = Boolean(label.trim() && selectedSources.length && (scanProfile === "standard" ||
    (location.building && location.level && location.room && selectedSources.includes("quest"))));
  const canFinish = Boolean(session?.sources.every(source => source.status === "ready" &&
    (session.scan_profile !== "quest_comprehensive" || source.source !== "quest" || source.bundle?.status === "committed")));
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
    let running = false;
    let done = false;
    let lastUpdated: number | undefined;
    let delay = 4000;
    async function refresh() {
      if (controller.signal.aborted || running || done || document.hidden) return;
      running = true;
      if (!operation.current) {
        try {
          const result = await request<Session>(sessionPath(selectedId!), read(controller.signal));
          if (!validSession(result) || result.session_id !== selectedId) throw new Error("scan_session");
          if (!controller.signal.aborted && !operation.current) {
            setDetail(previous => {
              if (previous?.request === request && previous.id === selectedId && previous.value &&
                  previous.value.updated_ms > result.updated_ms) return previous;
              return { request, id: selectedId!, value: result };
            });
            if (mode === "active") {
              // Keep the selected operation visible when another client completes it.
              // Reuse attempt summaries already present in the detail response.
              const attempts = validAttempts(result.attempts) ? result.attempts : [];
              setSelected(previous => previous || result.session_id);
              setSessions(previous => {
                if (previous?.request !== request || !previous.value) return previous;
                return { request, value: previous.value.map(item => {
                  if (item.session_id === result.session_id && item.updated_ms <= result.updated_ms) return result;
                  const attempt = attempts.find(value => value.session_id === item.session_id);
                  if (attempt && item.updated_ms <= attempt.updated_ms &&
                      Object.prototype.hasOwnProperty.call(states, attempt.status)) {
                    return { ...item, status: attempt.status as SessionState, updated_ms: attempt.updated_ms };
                  }
                  return item;
                }) };
              });
            }
          }
          const transferring = result.sources.some(source => source.bundle?.status === "uploading") ||
            (validAttempts(result.attempts) && result.attempts.some(attempt => attempt.transfer_status === "uploading"));
          const otherActiveAttempts = validAttempts(result.attempts) && result.attempts.some(attempt =>
            attempt.status === "open" || attempt.status === "finalizing");
          done = (result.status === "finished" || result.status === "cancelled") &&
            !transferring && !otherActiveAttempts;
          delay = transferring || lastUpdated !== result.updated_ms ? 3000 : Math.min(delay * 2, 15000);
          lastUpdated = result.updated_ms;
        } catch {
          if (!controller.signal.aborted) setDetail(previous =>
            previous?.request === request && previous.id === selectedId
              ? { ...previous, failed: true } : { request, id: selectedId!, failed: true });
        }
      }
      running = false;
      if (!controller.signal.aborted && !done && !document.hidden) timer = setTimeout(() => void refresh(), delay);
    }
    function visible() {
      clearTimeout(timer);
      if (!document.hidden) void refresh();
    }
    document.addEventListener("visibilitychange", visible);
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); document.removeEventListener("visibilitychange", visible); };
  }, [request, selectedId, epoch, mode]);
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
    if (!canCreate) return;
    const id = draftId || uuid();
    setDraftId(id);
    if (await mutate(signal => request<Session>(path, post(signal, JSON.stringify({
      session_id: id, label: label.trim(), sources: selectedSources,
      ...(location.building.trim() && { building_id: location.building.trim() }),
      ...(scanKind !== "scene" && { scan_kind: scanKind }),
      ...(scanProfile !== "standard" && { scan_profile: scanProfile }),
      ...(location.level.trim() && { level_id: location.level.trim() }),
      ...(location.room && { room_id: location.room }),
      ...(selectedSources.includes("usb") && usbContribution === "observation" && { contributions: { usb: "observation" } }),
    }))), id)) { setLabel(""); setBuilding(""); setLevel(""); setRoom(""); setDefaultEpoch(value => value + 1); setUsbContribution("geometry"); setScanKind("scene"); setScanProfile("standard"); setSelectedSources([]); setDraftId(""); setConfirm(""); }
  }
  function chooseProfile(profile: ScanProfile) {
    setScanProfile(profile);
    setDraftId("");
    if (profile === "quest_comprehensive") {
      setScanKind("scene");
      setLabel(previous => previous.trim() ? previous : t("scanComprehensive"));
      setSelectedSources(previous => [...new Set<SourceId>([...previous, "quest"])]);
    }
  }
  function sessionAction(command: "finish" | "cancel") {
    if (!session) return;
    setConfirm("");
    void mutate(signal => request<Session>(sessionPath(session.session_id) + "/" + command, post(signal)), session.session_id);
  }
  const previewSource = session?.session_id === preview?.id ? session?.sources.find(source => source.source === preview?.source) : undefined;
  const form = <section className={styles.scanSource} data-new-scan>
      <h3>{t("scanNew")}</h3>
      <div className={styles.scanActions}>
        <button aria-pressed={scanProfile === "quest_comprehensive"} disabled={busy} onClick={() => chooseProfile("quest_comprehensive")}>{t("scanComprehensive")}</button>
        <button aria-pressed={scanProfile === "standard"} disabled={busy} onClick={() => chooseProfile("standard")}>{t("scanStandard")}</button>
      </div>
      {scanProfile === "quest_comprehensive" && <p>{t("scanComprehensiveDescription")}</p>}
      <label>{t("scanLabel")} <input value={label} maxLength={128} disabled={busy}
        onChange={event => { setLabel(event.target.value); setDraftId(""); }} /></label>
      {workspaceRoom ? <p>{t("objectRoom")} · {locationName(workspaceRoom.building, workspaceRoom.level, workspaceRoom.room) || t("locationSelect")}</p> : <LocationFields key={defaultEpoch} autoDefault={!draftId} t={t} disabled={busy} value={{building, level, room}} onChange={value => {
        setBuilding(value.building); setLevel(value.level); setRoom(value.room); setDraftId("");
      }}/>}
      <label>{t("scanKind")} <select value={scanKind} disabled={busy || scanProfile === "quest_comprehensive"} onChange={event => {
        setScanKind(event.target.value === "object" ? "object" : event.target.value === "observation" ? "observation" : "scene"); setDraftId("");
      }}><option value="scene">{t("scanKindScene")}</option><option value="object">{t("scanKindObject")}</option><option value="observation">{t("scanKindObservation")}</option></select></label>
      <fieldset className={styles.scanChoices}><legend>{t("scanSources")}</legend>
        {sourceIds.map(source => <label key={source}>
          <input type="checkbox" checked={selectedSources.includes(source)} disabled={busy || (scanProfile === "quest_comprehensive" && source === "quest")} onChange={event => {
            setDraftId("");
            setSelectedSources(previous => event.target.checked ? [...previous, source] : previous.filter(item => item !== source));
          }} />{t(sourceLabels[source])}
        </label>)}
      </fieldset>
      {selectedSources.includes("usb") && <label>{t("scanContribution")} <select value={usbContribution} disabled={busy} onChange={event => {
        setUsbContribution(event.target.value === "observation" ? "observation" : "geometry"); setDraftId("");
      }}><option value="geometry">{t("scanGeometry")}</option><option value="observation">{t("scanObservation")}</option></select></label>}
      <p>{t("scanRobots")}</p>
      {scanProfile === "quest_comprehensive" && (!location.building || !location.level || !location.room) && <p>{t("scanComprehensiveRoomRequired")}</p>}
      <button disabled={busy || !canCreate} onClick={() => void create()}>{t("scanCreate")}</button>
    </section>;
  const activePane = <>
    <div className={styles.scanActions}>
      <h3>{t(mode === "active" ? "scanActiveOperations" : "scanExisting")}</h3>
      {roomScoped && <label><input type="checkbox" checked={roomOnly} disabled={busy} onChange={event => setRoomOnly(event.target.checked)}/>{t("mapRoomOnly")}</label>}
      <button disabled={busy} onClick={() => setEpoch(value => value + 1)}>{t("scanRefresh")}</button>
      {mode === "active" && onOpenMeasurements && <button type="button" onClick={() => onOpenMeasurements(selectedId)}>{t("workspaceSources")}</button>}
      {mode === "active" && onOpenHistory && <button type="button" onClick={() => onOpenHistory(operationId ?? selectedId)}>{t("workspaceReconstructions")}</button>}
    </div>
    {action?.request === request && action.error && <p role="alert">{t(action.error)}</p>}
    {busy && <p role="status">{t("scanBusy")}</p>}
    {list?.failed && <p role="alert">{t("scanReadError")}</p>}
    {!list && <p role="status">{t("loading")}</p>}
    {visibleSessions?.length === 0 && <p>{t(mode === "active" ? "scanActiveEmpty" : "scanEmpty")}</p>}
    {selectedId && <CatalogueSortField t={t} value={sort} onChange={setSort}/>}
    {selectedId && <label>{t("scanSelect")} <select aria-label={t("scanSelect")} disabled={busy} value={operationId ?? selectedId} onChange={event => {
      setSelected(event.target.value); setAutoPickOperation(mode === "legacy" ? event.target.value : ""); setConfirm("");
    }}>
      {operationGroups?.map(({root, latest}) => <option key={root.session_id} value={root.session_id}>{root.label} · {dateLabel(latest.created_ms,t)} · {sessionSources(latest,t)}</option>)}
    </select></label>}
    {selectedId && !current && <p role="status">{t("loading")}</p>}
    {current?.failed && <p role="alert">{t("scanReadError")}</p>}
    {lastRootId === operationId && lastSession?.scan_profile === "quest_comprehensive" && validAttempts(lastSession.attempts) &&
      <OperationCoverage attempts={lastSession.attempts} sessionId={selectedId ?? lastSession.session_id} request={request} t={t} renderPreview={renderPreview} view={mode === "active" ? "progress" : "all"}
        onOpenResults={mode === "active" && onOpenHistory ? () => onOpenHistory(operationId) : undefined}
        onSelect={id => { setSelected(id); setAutoPickOperation(""); setConfirm(""); if (!visibleSessions?.some(item => item.session_id === id)) setEpoch(value => value + 1); }} />}
    {session && <section className={styles.scanPane} data-scan-session={session.status}>
      <div className={styles.scanActions}><h3>{session.label}</h3><span>{t(states[session.status])}</span>
        {mode === "active" && session.parent_session_id && <button type="button" onClick={() => {
          setSelected(session.parent_session_id!); setAutoPickOperation(""); setConfirm("");
        }}>{t("scanActiveOperationRoot")}</button>}
      </div>
      <p>{t("catalogueCreated")}: {dateLabel(session.created_ms,t)} · {t("catalogueLastUpdate")}: {dateLabel(session.updated_ms,t)}</p>
      {session.scan_profile === "quest_comprehensive" && <strong>{t("scanComprehensive")}</strong>}
      {(session.building_id || session.level_id || session.room_id) && <div className={styles.mapDetails}>{locationName(session.building_id, session.level_id, session.room_id)}</div>}
      <div className={styles.scanWorkspace}><div className={styles.scanPane}>
      {session.sources.map(source => <SourceEditor key={session.session_id + source.source} session={session}
        source={source} request={request} mutate={mutate} busy={Boolean(busy)} onOpenMap={onOpenMap} onPreview={source => setPreview({ id: session.session_id, source })} renderPreview={renderPreview} t={t} detailMode={mode}
        onSelectAttempt={id => { setSelected(id); setAutoPickOperation(""); setConfirm(""); if (!visibleSessions?.some(item => item.session_id === id)) setEpoch(value => value + 1); }} />)}
      </div>
      {previewSource?.map && previewSource.status === "ready" && renderPreview &&
        <section className={styles.scanPreviewPanel}><h3>{t("scanPreview")} · {t(sourceLabels[previewSource.source])}</h3>
          {renderPreview(sessionPath(session.session_id) + "/preview?source=" + previewSource.source, previewSource.map, previewSource.progress?.pose && { ...previewSource.progress.pose, frame_id: previewSource.progress.frame_id })}
        </section>}
      </div>
      {session.status === "open" && !canFinish && <p>{t(session.scan_profile === "quest_comprehensive" ? "scanBundleNeedSources" : "scanNeedSources")}</p>}
      {blocked && <p role="alert">{t("scanPublicationConflict")}</p>}
      {(session.status === "open" || blocked) && <div className={styles.scanActions}>
        {session.status === "open" && <button disabled={busy || !canFinish} onClick={() => sessionAction("finish")}>{t("scanFinish")}</button>}
        {confirm === session.session_id ? <>
          <button disabled={busy} onClick={() => sessionAction("cancel")}>{t("scanConfirmCancel")}</button>
          <button disabled={busy} onClick={() => setConfirm("")}>{t("scanKeep")}</button>
        </> : <button disabled={busy} onClick={() => setConfirm(session.session_id)}>{t("scanCancel")}</button>}
      </div>}
      {session.status === "finalizing" && !blocked && <button disabled={busy} onClick={() => sessionAction("finish")}>{t("scanResumeFinish")}</button>}
    </section>}
  </>;
  return <div className={styles.scanPane} data-scan-workspace={mode}>
    <p>{t("scanIntro")}</p>
    {(selectedSources.includes("usb") || session?.sources.some(source => source.source === "usb")) && <UsbCamera request={request} t={t} />}
    {mode === "active" ? <>{activePane}{form}</> : <>{form}{activePane}</>}
  </div>;
}
