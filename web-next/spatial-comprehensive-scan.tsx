import { useEffect, useRef, useState } from "react";
import type { Translate } from "./messages";
import { api, type Transport } from "./stream";
import type { MapRef, ScanPose } from "./spatial-scans";
import styles from "./vision.module.css";
import { CaptureRegistration } from "./spatial-capture-registration";
import { AttemptPicker, OpticalReadiness, ScanCoverageReport, type ScanAttempt } from "./spatial-scan-coverage";

type Artifact = {
  artifact_id: string;
  modality: string;
  media_type: string;
  size_bytes: number;
  received_bytes: number;
  verified: boolean;
};
export type ScanBundle = {
  capture_id: string;
  attempt_id: string;
  status: "uploading" | "committed";
  manifest_sha256: string;
  artifacts: Artifact[];
  statuses?: Record<string, string>;
  map?: MapRef | null;
};
type Result = {
  capture_id: string;
  result_id?: string;
  status: "not_built" | "pending" | "unavailable";
  qualification?: {
    geometry?: string;
    color?: string;
    shared_space?: string;
    navigation?: string;
    reasons?: string[];
  };
  observations?: { accepted: number; rejected: number };
  counts?: { points: number; triangles: number; colored_vertices: number };
  artifacts?: { kind: string; sha256: string; size_bytes: number }[];
  map_ref?: MapRef | null;
};

const modalities = {
  scene: "scanModalityScene",
  trajectory: "scanModalityTrajectory",
  rgb: "scanModalityRgb",
  depth: "scanModalityDepth",
  calibration: "scanModalityCalibration",
  observations: "scanModalityObservations",
} as const;
const id = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$/;
const sha = /^[a-f0-9]{64}$/;
function validNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}
export function validBundle(bundle: ScanBundle): boolean {
  return Boolean(bundle && id.test(bundle.capture_id) && id.test(bundle.attempt_id) &&
    ["uploading", "committed"].includes(bundle.status) && sha.test(bundle.manifest_sha256) &&
    Array.isArray(bundle.artifacts) && bundle.artifacts.every(item =>
      item && id.test(item.artifact_id) && typeof item.modality === "string" &&
      typeof item.media_type === "string" && validNumber(item.size_bytes) &&
      validNumber(item.received_bytes) && item.received_bytes <= item.size_bytes &&
      typeof item.verified === "boolean"));
}

function readableBytes(value: number) {
  return value >= 1024 * 1024 ? (value / (1024 * 1024)).toFixed(1) + " MiB" : (value / 1024).toFixed(1) + " KiB";
}

function Reconstruction({ bundle, request, t, renderPreview }: Readonly<{
  bundle: ScanBundle;
  request: Transport["request"];
  t: Translate;
  renderPreview?: (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode;
}>) {
  const [result, setResult] = useState<Result>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [preview, setPreview] = useState(false);
  const active = useRef<AbortController | null>(null);
  const base = api + "/reconstruction/captures/" + encodeURIComponent(bundle.capture_id);
  async function run(method: "GET" | "POST") {
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true);
    setFailed(false);
    setPreview(false);
    try {
      const value = await request<Result>(base + (method === "POST" ? "/build" : ""), {
        method, signal: controller.signal, cache: "no-store", redirect: "error",
        ...(method === "POST" && { headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) }),
      });
      if (value.capture_id !== bundle.capture_id || !["not_built", "pending", "unavailable"].includes(value.status) ||
        (value.result_id !== undefined && !id.test(value.result_id))) throw new Error("reconstruction_result");
      if (!controller.signal.aborted) setResult(value);
    } catch {
      if (!controller.signal.aborted) setFailed(true);
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  useEffect(() => {
    setResult(undefined);
    void run("GET");
    return () => active.current?.abort();
    // The effect tracks the capture and transport; commands use their current values.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bundle.capture_id, request]);

  const resultPath = result?.result_id && base + "/results/" + encodeURIComponent(result.result_id);
  const mapRef = result?.map_ref;
  const validMap = mapRef && id.test(mapRef.map_id) && id.test(mapRef.revision) && sha.test(mapRef.sha256);
  return <section className={styles.scanSource} data-scan-reconstruction={result?.status || "loading"}>
    <h4>{t("scanReconstruct")}</h4>
    <p>{t("scanReconstructHelp")}</p>
    <div className={styles.scanActions}>
      <button disabled={busy} onClick={() => void run("POST")}>{t("scanReconstructBuild")}</button>
      {failed && <button disabled={busy} onClick={() => void run("GET")}>{t("retry")}</button>}
      {busy && <span role="status">{t("scanBusy")}</span>}
    </div>
    {failed && <p role="alert">{t("scanActionError")}</p>}
    {result && <p role="status">{t(result.status === "not_built" ? "scanReconstructMissing" :
      result.status === "unavailable" ? "scanReconstructUnavailable" : "scanReconstructPending")}</p>}
    {result?.counts && <div className={styles.mapDetails}>
      <span>{t("scanPoints")}: <b>{result.counts.points}</b></span>
      <span>{t("scanTriangles")}: <b>{result.counts.triangles}</b></span>
      <span>{t("scanColoredPoints")}: <b>{result.counts.colored_vertices}</b></span>
    </div>}
    {result?.observations && <div className={styles.mapDetails}>
      <span>{t("scanAccepted")}: <b>{result.observations.accepted}</b></span>
      <span>{t("scanRejected")}: <b>{result.observations.rejected}</b></span>
    </div>}
    {result && <OpticalReadiness qualification={result.qualification} t={t}/>}
    {result?.qualification && <details>
      <summary>{t("mapQualification")}</summary>
      <div className={styles.mapDetails}>
        {result.qualification.geometry && <span>{t("scanGeometry")}: <b>{result.qualification.geometry}</b></span>}
        {result.qualification.color && <span>{t("scanModalityRgb")}: <b>{result.qualification.color}</b></span>}
        {result.qualification.shared_space && <span>{t("scanSharedRegistration")}: <b>{result.qualification.shared_space}</b></span>}
        {result.qualification.navigation && <span>{t("scanNavigation")}: <b>{result.qualification.navigation}</b></span>}
      </div>
      {result.qualification.reasons?.length ? <ul>{result.qualification.reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul> : null}
    </details>}
    {resultPath && <div className={styles.scanActions}>
      {result.artifacts?.filter(item => id.test(item.kind) && sha.test(item.sha256)).map(item =>
        <a key={item.kind} href={resultPath + "/artifacts/" + encodeURIComponent(item.kind)} download>{t("scanArtifactDownload")} {item.kind.toUpperCase()}</a>)}
      {validMap && renderPreview && <button aria-pressed={preview} onClick={() => setPreview(value => !value)}>{t("scanPreview")}</button>}
    </div>}
    {preview && resultPath && validMap && renderPreview?.(resultPath + "/preview", mapRef)}
    {resultPath && validMap && <CaptureRegistration key={result?.result_id} resultPath={resultPath} mapRef={mapRef} request={request} t={t} renderPreview={renderPreview} />}
  </section>;
}

export function RawArtifacts({ bundle, sessionId, t, expanded }: Readonly<{
  bundle: ScanBundle;
  sessionId: string;
  t: Translate;
  expanded?: boolean;
}>) {
  const available = bundle.artifacts.filter(item => item.verified);
  const [selectedModality, setSelectedModality] = useState("rgb");
  const [selectedId, setSelectedId] = useState("");
  const categories = [...new Set(available.map(item => item.modality))];
  const modality = categories.includes(selectedModality) ? selectedModality : categories[0];
  const samples = available.filter(item => item.modality === modality);
  const selected = samples.find(item => item.artifact_id === selectedId) ?? samples[0];
  if (!selected) return null;
  const path = api + "/scans/" + encodeURIComponent(sessionId) + "/bundle/artifacts/" + encodeURIComponent(selected.artifact_id);
  const query = "?capture_id=" + encodeURIComponent(bundle.capture_id);
  const rgb = selected.modality === "rgb" && ["image/jpeg", "image/png"].includes(selected.media_type);
  const depth = selected.modality === "depth";
  return <details open={expanded}>
    <summary>{t("scanRawData")}</summary>
    <div className={styles.scanActions}>
      <select aria-label={t("scanRawData")} value={modality} onChange={event => {
        setSelectedModality(event.target.value); setSelectedId("");
      }}>
        {categories.map(category => <option key={category} value={category}>
          {category in modalities ? t(modalities[category as keyof typeof modalities]) : category}
        </option>)}
      </select>
      <select aria-label={t("scanSamples")} value={selected.artifact_id} onChange={event => setSelectedId(event.target.value)}>
        {samples.map((sample, index) => <option key={sample.artifact_id} value={sample.artifact_id}>{index + 1} / {samples.length} · {sample.artifact_id}</option>)}
      </select>
      <a href={path + query} download>{t("scanArtifactDownload")} ({readableBytes(selected.size_bytes)})</a>
    </div>
    {(rgb || depth) && <img loading="lazy" className={styles.scanRawPreview}
      src={path + (depth ? "/preview" : "") + query} alt={t(depth ? "scanModalityDepth" : "scanModalityRgb")} />}
  </details>;
}

export function ComprehensiveScan({ bundle, sessionId, request, t, renderPreview, attempts, layerCount, busy = false, onSelectAttempt, detailMode = "legacy" }: Readonly<{
  bundle?: ScanBundle;
  sessionId: string;
  request: Transport["request"];
  t: Translate;
  attempts?: ScanAttempt[];
  layerCount?: number | null;
  busy?: boolean;
  detailMode?: "active" | "legacy";
  onSelectAttempt?: (id: string) => void;
  renderPreview?: (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode;
}>) {
  const artifacts = bundle?.artifacts ?? [];
  const total = artifacts.reduce((sum, item) => sum + item.size_bytes, 0);
  const received = artifacts.reduce((sum, item) => sum + item.received_bytes, 0);
  const committed = bundle?.status === "committed";
  const [detailCapture, setDetailCapture] = useState<string>();
  const showDetails = detailMode === "legacy" || detailCapture === bundle?.capture_id;
  return <section className={styles.scanSource} data-scan-bundle={bundle?.status ?? "waiting"}>
    <h4>{t("scanBundleTitle")}</h4>
    {attempts?.length && onSelectAttempt ? <AttemptPicker attempts={attempts} sessionId={sessionId} busy={busy} onSelect={onSelectAttempt} t={t}/> : null}
    <p role="status">{t(committed ? "scanBundleVerified" : bundle ? "scanBundleReceiving" : "scanBundleWaiting")}</p>
    {total > 0 && <div>
      <progress aria-label={t("scanTransferBytes")} value={received} max={total} />
      <div className={styles.mapDetails}>{readableBytes(received)} / {readableBytes(total)}</div>
    </div>}
    <ScanCoverageReport bundle={bundle} attempt={attempts?.find(attempt => attempt.session_id === sessionId)} layerCount={layerCount} t={t}/>
    {bundle && <details>
      <summary>{t("mapTechnical")}</summary>
      <div className={styles.scanModalities}>
      {Object.entries(modalities).map(([modality, label]) => {
        const matching = artifacts.filter(item => item.modality === modality);
        const verified = matching.length > 0 && matching.every(item => item.verified);
        const status = verified ? "scanBundleLayerVerified" : matching.length ? "scanBundleReceiving"
          : committed ? "scanBundleLayerMissing" : "scanWaiting";
        return <div key={modality}>
          <strong>{t(label)}</strong>
          <span>{t(status)}{matching.length > 0 && " · " + matching.length}</span>
          {typeof bundle?.statuses?.[modality] === "string" && <small>{bundle.statuses[modality]}</small>}
        </div>;
      })}
      </div>
      <div className={styles.mapDetails}>
        <span>{t("scanCaptureId")} <b>{bundle.capture_id}</b></span>
        <span>SHA-256 <b>{bundle.manifest_sha256}</b></span>
      </div>
    </details>}
    {detailMode === "active" && bundle && committed &&
      <button type="button" aria-expanded={showDetails} onClick={() => setDetailCapture(value => value === bundle.capture_id ? undefined : bundle.capture_id)}>{t("scanReconstruct")} · {t("scanRawData")}</button>}
    {showDetails && bundle && committed && <RawArtifacts key={bundle.capture_id} bundle={bundle} sessionId={sessionId} t={t} />}
    {showDetails && bundle && committed && <Reconstruction bundle={bundle} request={request} t={t} renderPreview={renderPreview} />}
  </section>;
}
