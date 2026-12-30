"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ManualObjectLink, ObjectName } from "./object-presentation";
import { useLive } from "./live";
import { useCameraStatus } from "./camera-status";
import type { CameraState } from "./native-cameras";
import { type Translate } from "./messages";
import { api, type Transport } from "./stream";
import styles from "./vision.module.css";

const path = api + "/usb-rgb-ir";
const calibration = path + "/calibration";
type Request = Transport["request"];
export type UsbStatus = {
  state: string;
  session_id: string | null;
  capture_status?: string;
  managed?: boolean;
  streams?: { kind: string; width: number; height: number; subtype: string }[];
  statistics?: {
    fps: number; valid_pairs: number; rejected_pairs: number;
    skew_p50_ms: number | null; skew_p95_ms: number | null;
  };
  alignment_id?: string | null;
  alignment_from_sequence?: number | null;
  common_support?: { fraction: number; polygon: number[][] };
};
type Optical = {
  session_id: string | null;
  fit_poses: number;
  rgb_coverage: number[];
  ir_coverage: number[];
  coverage_ready: boolean;
  quality: Record<string, unknown>;
  rms_px: number | null;
  checks: { distance_m: number; estimated_distance_m: number; rgb_rms_px: number; ir_rms_px: number; epipolar_rms_px: number }[];
  saved?: string;
};
type Profile = { profile_id: string; fit_poses: number; rms_px: number };
type Station = { qualification: string; candidate_id?: string; fit_rms_px: number; check_rms_px: number; position_error_m: number; angle_error_deg: number };
const noPairs: import("./live").Pair[] = [];

function post(body: unknown): RequestInit {
  return {
    method: "POST", cache: "no-store", redirect: "error",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    signal: AbortSignal.timeout(20000),
  };
}
export async function startUsbCapture(request: Request, mode = "shared", profile = "preview") {
  return request<UsbStatus>(path + "/start", post({ mode, profile, fps: 10, ttl_seconds: 300 }));
}

type UsbPreviewState = CameraState & { connected?: boolean | null };
const initialPreview: CameraState = { available: null, enabled: null, streaming: false, frame_age_seconds: null };

export function useUsbPreview(request: Request, revision: number) {
  const [state, setState] = useState(initialPreview);
  const [checking, setChecking] = useState(true);
  const eventVersion = useRef(0);
  const mutating = useRef(false);
  const update = useCallback((value: UsbPreviewState) => {
    if (!value || typeof value !== "object") return;
    const next: CameraState = {
      available: value.available ?? value.connected ?? null,
      enabled: typeof value.enabled === "boolean" ? value.enabled : null,
      streaming: value.streaming === true,
      frame_age_seconds: value.frame_age_seconds ?? null,
      reason: typeof value.reason === "string" ? value.reason : undefined,
      capture_active: value.capture_active,
      requested_enabled: value.requested_enabled,
    };
    setState(old => old.available === next.available && old.enabled === next.enabled && old.streaming === next.streaming && old.reason === next.reason && old.capture_active === next.capture_active && old.requested_enabled === next.requested_enabled ? old : next);
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    const version = eventVersion.current;
    setChecking(true);
    void request<UsbPreviewState>(path + "/devices" + (revision > 0 ? "?refresh=true" : ""), {
      cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(9000)]),
    }).then(value => {
      if (!controller.signal.aborted && !mutating.current && eventVersion.current === version) update(value);
    }).catch(() => { /* Keep the last confirmed discovery result. */ }).finally(() => {
      if (!controller.signal.aborted) setChecking(false);
    });
    return () => controller.abort();
  }, [request, revision, update]);
  const updateEvent = useCallback((value: UsbPreviewState, source: "event" | "cache") => {
    if (source === "cache" && mutating.current) return;
    eventVersion.current++;
    update(value);
  }, [update]);
  const stale = useCallback(() => {
    if (!mutating.current) update({ ...initialPreview, reason: "status_stale" });
  }, [update]);
  useCameraStatus(request, path + "/ws", path + "/devices", updateEvent, true, stale, eventVersion, stale, false);
  async function setEnabled(enabled: boolean) {
    const version = ++eventVersion.current;
    mutating.current = true;
    try {
      const value = await request<UsbPreviewState>(path + "/preview", post({ enabled }));
      if (eventVersion.current === version) update(value);
    } finally {
      eventVersion.current++;
      mutating.current = false;
    }
  }
  return { ...state, checking, setEnabled };
}

function download(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function format(value: number | null | undefined) {
  return value == null ? "—" : value.toFixed(2);
}
function Coverage({ label, cells }: Readonly<{ label: string; cells: number[] }>) {
  return <div><p>{label} · {cells.length}/9</p><div className={styles.usbCoverage} aria-label={label + " " + cells.length + "/9"}>
    {Array.from({ length: 9 }, (_, i) => <span key={i} data-covered={cells.includes(i)} />)}
  </div></div>;
}

export function UsbCamera({ request, t }: Readonly<{ request: Request; t: Translate }>) {
  const [open, setOpen] = useState(false);
  return <details className={styles.sources} data-usb-camera onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>{t("usbTitle")}</summary>
    {open && <CameraControls request={request} t={t} />}
  </details>;
}
function CameraControls({ request, t }: Readonly<{ request: Request; t: Translate }>) {
  const [status, setStatus] = useState<UsbStatus>();
  const [optical, setOptical] = useState<Optical>();
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [mode, setMode] = useState("shared");
  const [square, setSquare] = useState(22);
  const [distance, setDistance] = useState("0.50");
  const [selected, setSelected] = useState("");
  const [survey, setSurvey] = useState("");
  const [station, setStation] = useState<Station>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  const operation = useRef(false);
  const session = status?.session_id;
  const running = status?.state === "running";
  const active = running || status?.state === "starting" || status?.state === "stopping";
  const { frames } = useLive(request, noPairs, 0, true, false);
  const frame = running ? frames.find(item => item.id === "operator-rgbd" && item.frame.session_id === session)?.frame : undefined;
  const aligned = !!(frame && status?.alignment_id && status.alignment_from_sequence != null && frame.sequence >= status.alignment_from_sequence);
  const board = optical?.session_id === session ? optical : undefined;

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function read() {
      if (!operation.current) {
        try {
          const value = await request<UsbStatus>(path + "/status", { cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3500)]) });
          if (!controller.signal.aborted && !operation.current) {
            setStatus(value);
          }
        } catch { /* Preserve the last confirmed status. */ }
      }
      if (!controller.signal.aborted) timer = setTimeout(() => void read(), 1000);
    }
    void read();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [request]);
  useEffect(() => {
    const controller = new AbortController();
    const init = { cache: "no-store" as const, signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3500)]) };
    request<{ profiles: Profile[] }>(calibration + "/profiles", init).then(value => {
      if (!controller.signal.aborted) setProfiles(value.profiles);
    }).catch(() => undefined);
    request<Optical>(calibration + "/status", init).then(value => {
      if (!controller.signal.aborted) setOptical(value);
    }).catch(() => undefined);
    return () => controller.abort();
  }, [request, session]);
  async function act(action: () => Promise<void>) {
    if (operation.current) return;
    operation.current = true; setBusy(true); setError(false);
    try { await action(); } catch { setError(true); }
    finally { operation.current = false; setBusy(false); }
  }
  async function command(name: string, body: unknown) {
    setStatus(await request<UsbStatus>(path + "/" + name, post(body)));
  }
  function boardAction(name: string, extra = {}) {
    if (!session) return;
    void act(async () => setOptical(await request<Optical>(calibration + "/" + name, post({ session_id: session, ...extra }))));
  }
  async function refreshProfiles() {
    const data = await request<{ profiles: Profile[] }>(calibration + "/profiles", { cache: "no-store", signal: AbortSignal.timeout(3500) });
    setProfiles(data.profiles);
  }
  const stationTemplate = { profile_id: selected, station_id: "", frame_id: "", frame_revision: "", fit: [], check: [], reference_pose: { frame: "", position_m: [0, 0, 0], orientation: [0, 0, 0, 1] } };
  return <div className={styles.usbControls}>
    <p>{t(status?.managed ? "usbManaged" : "usbHelp")}</p>
    <div className={styles.scanActions}>
      <label>{t("usbAccess")} <select value={mode} disabled={busy || active} onChange={event => setMode(event.target.value)}><option value="shared">SharedReadOnly</option><option value="exclusive">ExclusiveControl</option></select></label>
      <button disabled={busy || active || !status} onClick={() => void act(async () => {
        const value = await startUsbCapture(request, mode, "native");
        setStatus(value);
      })}>{t("usbStart")}</button>
      <button disabled={busy || !active || !session || status?.managed} onClick={() => void act(async () => { await command("stop", { session_id: session }); })}>{t("usbStop")}</button>
      <span role="status">{status?.state ?? t("usbUnavailable")} · {status?.capture_status ?? "—"}</span>
    </div>
    {error && <p role="alert">{t("usbError")}</p>}
    <div className={styles.usbGrid}>
      {(["rgb", "ir"] as const).map((layer, i) => <section key={layer}>
        <h3>{layer.toUpperCase()} {status?.streams?.[i] && <small>{status.streams[i].width}×{status.streams[i].height} {status.streams[i].subtype}</small>}</h3>
        <div className={styles.usbImage}>
          {frame?.images[layer] ? <>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={frame.images[layer]} alt={layer.toUpperCase()} />
            {aligned && status.common_support && <svg className={styles.usbOverlap} viewBox="0 0 640 480" aria-label={t("usbOverlap")}><polygon points={status.common_support.polygon.map(point => point.join(",")).join(" ")} /></svg>}
            {layer === "rgb" && frame.objects.map(object => <span className={styles.usbObject} key={object.track_id} style={{ left: object.bbox[0] / frame.width * 100 + "%", top: object.bbox[1] / frame.height * 100 + "%", width: (object.bbox[2] - object.bbox[0]) / frame.width * 100 + "%", height: (object.bbox[3] - object.bbox[1]) / frame.height * 100 + "%" }}><span>#{object.track_id} <ObjectName item={object} /></span></span>)}
          </> : <span>{t("waiting")}</span>}
        </div>
      </section>)}
    </div>
    <ManualObjectLink frame={frame} t={t} request={request} />
    <p>{t("usbSync")} · {status?.statistics?.valid_pairs ?? 0} / {status?.statistics?.rejected_pairs ?? 0} · {format(status?.statistics?.fps)} FPS · P50 {format(status?.statistics?.skew_p50_ms)} ms · P95 {format(status?.statistics?.skew_p95_ms)} ms · {frame?.quality?.state ?? "—"}</p>
    <p>{aligned ? t("usbAligned") : status?.alignment_id ? t("waiting") : t("usbRaw")}{aligned && status?.common_support && " · " + format(status.common_support.fraction * 100) + "%"} · {t("usbIrHelp")}</p>
    {active && !frame && <p>{t("usbWaitingPreview")}</p>}
    <section className={styles.scanSource}>
      <h3>{t("usbOptical")}</h3>
      <p>{t("usbBoardHelp")}</p>
      <div className={styles.scanActions}>
        <label>{t("usbSquare")} <input type="number" min={10} max={23} value={square} onChange={event => setSquare(Number(event.target.value))} /></label>
        <button disabled={busy || !Number.isInteger(square) || square < 10 || square > 23} onClick={() => void act(async () => {
          const data = await request<{ pdf_base64: string }>(calibration + "/board?square_mm=" + square);
          download("vision-board.pdf", new Blob([Uint8Array.from(atob(data.pdf_base64), c => c.charCodeAt(0))], { type: "application/pdf" }));
        })}>{t("usbBoard")}</button>
        <button disabled={busy || !running || !Number.isInteger(square) || square < 10 || square > 23} onClick={() => boardAction("begin", { square_mm: square })}>{t("usbBegin")}</button>
        <button disabled={busy || !running || !board || board.rms_px != null || board.fit_poses >= 30} onClick={() => boardAction("sample")}>{t("usbSample")}</button>
        <button disabled={busy || !running || !board || board.fit_poses < 10 || !board.coverage_ready || board.rms_px != null} onClick={() => boardAction("solve")}>{t("usbSolve")}</button>
      </div>
      <p>{t("usbPoses")} {board?.fit_poses ?? 0}/10 · RMS {format(board?.rms_px)} px</p>
      <div className={styles.usbGrid}><Coverage label="RGB" cells={board?.rgb_coverage ?? []} /><Coverage label="IR" cells={board?.ir_coverage ?? []} /></div>
      {board && Object.keys(board.quality).length > 0 && <pre className={styles.usbReport}>{JSON.stringify(board.quality, null, 2)}</pre>}
      <p>{t("usbCheckHelp")}</p>
      <div className={styles.scanActions}>
        <label>{t("usbDistance")} <input type="number" min="0.15" max="5" step="0.01" value={distance} onChange={event => setDistance(event.target.value)} /></label>
        <button disabled={busy || !running || board?.rms_px == null || Number(distance) < 0.15 || Number(distance) > 5 || board.checks.length >= 10 || !!board.saved} onClick={() => boardAction("check", { distance_m: Number(distance) })}>{t("usbCheck")}</button>
        <button disabled={busy || !running || !board || board.checks.length < 3 || !!board.saved} onClick={() => void act(async () => {
          const data = await request<{ profile_id: string }>(calibration + "/save", post({ session_id: session }));
          setSelected(data.profile_id); setOptical({ ...board!, saved: data.profile_id }); await refreshProfiles();
        })}>{t("usbSave")}</button>
      </div>
      {board?.checks.map((check, i) => <p key={i}>CHECK {i + 1} · {format(check.distance_m)} m → {format(check.estimated_distance_m)} m · RGB {format(check.rgb_rms_px)} px · IR {format(check.ir_rms_px)} px · epi {format(check.epipolar_rms_px)} px</p>)}
    </section>
    <section className={styles.scanSource}>
      <h3>{t("usbProfiles")}</h3>
      <div className={styles.scanActions}>
        <select aria-label={t("usbProfiles")} value={selected} onChange={event => setSelected(event.target.value)}><option value="">—</option>{profiles.map(profile => <option key={profile.profile_id} value={profile.profile_id}>{profile.profile_id.slice(0, 12)} · RMS {format(profile.rms_px)} px</option>)}</select>
        <button disabled={busy || !running || !selected} onClick={() => void act(async () => setStatus(await request<UsbStatus>(calibration + "/align", post({ session_id: session, profile_id: selected }))))}>{t("usbAligned")}</button>
        <button disabled={busy || !running} onClick={() => void act(async () => setStatus(await request<UsbStatus>(calibration + "/align", post({ session_id: session, profile_id: null }))))}>{t("usbRaw")}</button>
        <button disabled={busy || !selected} onClick={() => void act(async () => {
          await request(calibration + "/invalidate", post({ profile_id: selected }));
          setSelected(""); await refreshProfiles();
        })}>{t("usbInvalidate")}</button>
        <button disabled={busy || !selected} onClick={() => void act(async () => {
          const profile = await request<{ alignment: unknown }>(calibration + "/profiles/" + selected);
          download("vision-rig.json", new Blob([JSON.stringify(profile.alignment, null, 2)], { type: "application/json" }));
        })}>{t("usbExport")}</button>
      </div>
    </section>
    <section className={styles.scanSource}>
      <h3>{t("usbStation")}</h3>
      <p>{t("usbStationHelp")}</p>
      <button disabled={!selected || busy} onClick={() => setSurvey(JSON.stringify(stationTemplate, null, 2))}>{t("usbTemplate")}</button>
      <textarea aria-label={t("usbStation")} rows={8} maxLength={32768} value={survey} onChange={event => setSurvey(event.target.value)} />
      <button disabled={busy || !survey.trim() || !selected} onClick={() => void act(async () => {
        const data = JSON.parse(survey);
        if (data.profile_id !== selected) throw Error("profile");
        setStation(await request<Station>(calibration + "/station", post(data)));
      })}>{t("usbStationSolve")}</button>
      {station && <p role="status">{station.qualification} · FIT {format(station.fit_rms_px)} px · CHECK {format(station.check_rms_px)} px · {format(station.position_error_m)} m · {format(station.angle_error_deg)}° {station.candidate_id ?? ""}</p>}
    </section>
  </div>;
}
