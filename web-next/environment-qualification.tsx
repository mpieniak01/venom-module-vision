import { useEffect, useRef, useState } from "react";
import { type Translate } from "./messages";
import { api, type Transport } from "./stream";
import styles from "./vision.module.css";

type Mode = "native" | "registered";
type Readiness = {
  version: 1; source_id: "quest"; session_id: string | null; tracking_epoch: string | null;
  sequence: number | null; geometry: "ready" | "pending"; qualification: "unverified" | "measured";
  map: "unqualified" | "qualified"; reasons: string[]; reference_measurement_available: boolean;
  native_reference_available: boolean; registered_reference_available: boolean;
  native_reasons?: string[];
};
type Sample = {
  reference_id: string; session_id: string; tracking_epoch: string; sequence: number;
  width: number; height: number; rgb: string; geometry_sha256: string; mode: Mode;
};
type Measurement = {
  status: "measured" | "no_valid_depth"; physical_qualification: "unverified"; mode: Mode;
  coverage: number; mae_m: number | null; p95_abs_error_m: number | null;
  session_id: string; tracking_epoch: string; sequence: number; geometry_sha256: string;
  registered_depth_sha256: string | null; registered_calibration_sha256: string | null; rgb_sha256: string | null;
  native_depth_sha256?: string | null; native_calibration_sha256?: string | null;
  reference_id: string;
};
type ProjectionInput = {
  reference_id: string; geometry_sha256: string; evidence_sha256: string;
  evidence: { status: "validated"; origin: "measured"; map_id: string; map_revision: string; map_sha256: string };
  space?: { space_id: string; revision: string; sha256: string } | null;
};
type Region = { minimum_m: number[]; maximum_m: number[]; position_error_bound_m: number };
type Projection = {
  session_id: string; tracking_epoch: string; sequence: number; geometry_sha256: string; external_evidence_sha256: string;
  observation: { status: "qualified" | "unknown"; reason: string; origin: "measured"; map_id: string; map_revision: string;
    map_sha256: string; region: Region | null };
  shared_observation?: { status: "qualified" | "unknown"; reason: string; space_id: string; space_revision: string;
    space_sha256: string; minimum_xy_m: number[] | null; maximum_xy_m: number[] | null; position_error_bound_m: number | null } | null;
};
const reasons: Record<string, Parameters<Translate>[0]> = {
  sample_unavailable: "environmentReasonSample", rgb_unavailable: "environmentReasonRgb",
  depth_unavailable: "environmentReasonDepth", camera_calibration_unavailable: "environmentReasonCalibration",
  optical_transform_unavailable: "environmentReasonTransform", frame_binding_mismatch: "environmentReasonFrame",
  depth_model_unverified: "environmentReasonModel", clock_unverified: "environmentReasonClock",
  measurement_time_skew: "environmentReasonSkew", pose_unavailable: "environmentReasonPose",
  pose_frame_unverified: "environmentReasonPoseFrame", map_registration_unverified: "environmentReasonRegistration",
  external_qualification_required: "environmentReasonPhysical",
};
const calibrationFields = ["width", "height", "fx", "fy", "cx", "cy"] as const;
const roiLabels = ["environmentRoiLeft", "environmentRoiTop", "environmentRoiRight", "environmentRoiBottom"] as const;
const emptyCalibration = { id: "", width: "", height: "", fx: "", fy: "", cx: "", cy: "" };
const digest = /^[a-f0-9]{64}$/;
const validId = (id: unknown): id is string => typeof id === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(id);
const validDimension = (value: number) => Number.isInteger(value) && value > 0 && value <= 8192;
const valueOf = (value: string) => value.trim() ? Number(value) : NaN;
const nonnegative = (value: unknown) => typeof value === "number" && Number.isFinite(value) && value >= 0;
const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value);

function validReadiness(value: Readiness) {
  return value?.version === 1 && value.source_id === "quest"
    && ["ready", "pending"].includes(value.geometry) && ["unverified", "measured"].includes(value.qualification)
    && ["unqualified", "qualified"].includes(value.map) && Array.isArray(value.reasons)
    && value.reasons.every(reason => typeof reason === "string")
    && (value.native_reasons === undefined || Array.isArray(value.native_reasons) && value.native_reasons.every(reason => typeof reason === "string"))
    && typeof value.reference_measurement_available === "boolean"
    && typeof value.native_reference_available === "boolean" && typeof value.registered_reference_available === "boolean"
    && (value.session_id === null || validId(value.session_id)) && (value.tracking_epoch === null || validId(value.tracking_epoch))
    && (value.sequence === null || Number.isSafeInteger(value.sequence) && value.sequence > 0);
}

function validSample(value: Sample, state: Readiness, mode: Mode) {
  return validId(value?.reference_id) && value.session_id === state.session_id && value.tracking_epoch === state.tracking_epoch
    && value.mode === mode
    && Number.isSafeInteger(value.sequence) && value.sequence > 0
    && validDimension(value.width) && validDimension(value.height) && typeof value.geometry_sha256 === "string" && digest.test(value.geometry_sha256)
    && typeof value.rgb === "string" && /^data:image\/(?:png|jpeg|webp);base64,/.test(value.rgb);
}

function validMeasurement(value: Measurement, sample: Sample) {
  return value?.physical_qualification === "unverified" && nonnegative(value.coverage) && value.coverage <= 1
    && value.mode === sample.mode && value.reference_id === sample.reference_id
    && value.session_id === sample.session_id && value.tracking_epoch === sample.tracking_epoch && value.sequence === sample.sequence
    && value.geometry_sha256 === sample.geometry_sha256 && (sample.mode === "native"
      ? [value.native_depth_sha256, value.native_calibration_sha256].every(item => typeof item === "string" && digest.test(item))
        && value.registered_depth_sha256 === null && value.registered_calibration_sha256 === null && value.rgb_sha256 === null
      : [value.registered_depth_sha256, value.registered_calibration_sha256, value.rgb_sha256].every(item => typeof item === "string" && digest.test(item)))
    && (value.status === "measured" ? value.coverage > 0 && nonnegative(value.mae_m) && nonnegative(value.p95_abs_error_m)
      : value.status === "no_valid_depth" && value.coverage === 0 && value.mae_m === null && value.p95_abs_error_m === null);
}

function validProjection(value: Projection, sample: Sample, input: ProjectionInput) {
  const observation = value?.observation;
  const shared = value?.shared_observation;
  const points = (item: unknown, length: number) => Array.isArray(item) && item.length === length && item.every(finite);
  const region = observation?.region;
  return value?.session_id === sample.session_id && value.tracking_epoch === sample.tracking_epoch && value.sequence === sample.sequence
    && value.geometry_sha256 === sample.geometry_sha256 && value.external_evidence_sha256 === input.evidence_sha256
    && observation?.origin === "measured" && observation.map_id === input.evidence.map_id && observation.map_revision === input.evidence.map_revision
    && observation.map_sha256 === input.evidence.map_sha256 && typeof observation.reason === "string"
    && (observation.status === "qualified" ? !!region && points(region.minimum_m, 3) && points(region.maximum_m, 3) && nonnegative(region.position_error_bound_m)
      : observation.status === "unknown" && region === null)
    && (!input.space ? !shared : !!shared && typeof shared.reason === "string" && shared.space_id === input.space.space_id
      && shared.space_revision === input.space.revision && shared.space_sha256 === input.space.sha256
      && (shared.status === "qualified" ? observation.status === "qualified" && points(shared.minimum_xy_m, 2) && points(shared.maximum_xy_m, 2) && nonnegative(shared.position_error_bound_m)
        : shared.status === "unknown" && shared.minimum_xy_m === null && shared.maximum_xy_m === null));
}

export function EnvironmentQualification({ request, t }: Readonly<{ request: Transport["request"]; t: Translate }>) {
  const [readiness, setReadiness] = useState<Readiness>();
  const [sample, setSample] = useState<Sample>();
  const [expired, setExpired] = useState(false);
  const [calibration, setCalibration] = useState(emptyCalibration);
  const [distance, setDistance] = useState("");
  const [roi, setRoi] = useState(["", "", "", ""]);
  const [result, setResult] = useState<Measurement>();
  const [projectionFile, setProjectionFile] = useState<File>();
  const [projection, setProjection] = useState<Projection>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string>();
  const active = useRef<AbortController | null>(null);

  useEffect(() => () => { active.current?.abort(); active.current = null; }, [request]);
  useEffect(() => {
    if (!sample) return;
    const timer = setTimeout(() => { setSample(undefined); setExpired(true); }, 120_000);
    return () => clearTimeout(timer);
  }, [sample]);

  async function operation<T>(path: string, body: unknown, accept: (value: T) => void) {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true); setFailed(undefined);
    try {
      const payload = typeof body === "function" ? await body() : body;
      controller.signal.throwIfAborted();
      const options = payload === undefined ? { method: "GET", cache: "no-store" as const }
        : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) };
      const value = await request<T>(api + "/quest/" + path, { ...options, signal: controller.signal, redirect: "error" });
      if (!controller.signal.aborted) accept(value);
    } catch (error) {
      if (!controller.signal.aborted) {
        const response = error as { status?: number; data?: { detail?: string } } | null;
        if (response?.status === 409 && response.data?.detail === "reference_expired") {
          setSample(undefined);
          setExpired(true);
        } else setFailed(path);
      }
    }
    finally { if (active.current === controller) { active.current = null; setBusy(false); } }
  }

  function check() {
    setReadiness(undefined); setSample(undefined); setResult(undefined); setExpired(false);
    setProjectionFile(undefined); setProjection(undefined);
    void operation<Readiness>("environment-readiness", undefined, value => {
      if (!validReadiness(value)) throw new Error("environment_readiness");
      setReadiness(value);
    });
  }

  const ready = !!readiness?.reference_measurement_available && !!readiness.session_id && !!readiness.tracking_epoch;
  function capture(mode: Mode) {
    if (!ready || !readiness || !(mode === "native" ? readiness.native_reference_available : readiness.registered_reference_available)) return;
    setSample(undefined); setResult(undefined); setExpired(false); setRoi(["", "", "", ""]); setDistance("");
    setCalibration(emptyCalibration);
    setProjectionFile(undefined); setProjection(undefined);
    void operation<Sample>("environment-reference", { session_id: readiness.session_id, tracking_epoch: readiness.tracking_epoch, mode }, value => {
      if (!validSample(value, readiness, mode)) throw new Error("environment_sample");
      setSample(value);
    });
  }

  const [width, height, fx, fy, cx, cy] = calibrationFields.map(field => valueOf(calibration[field]));
  const referenceDistance = valueOf(distance);
  const bounds = roi.map(valueOf);
  const [left, top, right, bottom] = bounds;
  const validRoi = !!sample && bounds.every(Number.isInteger) && left >= 0 && top >= 0 && right > left
    && bottom > top && right <= sample.width && bottom <= sample.height;
  const validCalibration = validId(calibration.id) && validDimension(width) && validDimension(height)
    && [fx, fy, cx, cy].every(nonnegative) && fx > 0 && fy > 0 && cx < width && cy < height;
  const validReference = !!sample && validRoi && validCalibration && sample.width === width && sample.height === height
    && referenceDistance > 0 && referenceDistance <= 65.535;

  function measure() {
    if (!sample || !validReference) return;
    setResult(undefined); setProjectionFile(undefined); setProjection(undefined);
    void operation<Measurement>("environment-measure", {
      reference_id: sample.reference_id, geometry_sha256: sample.geometry_sha256,
      calibration: { calibration_id: calibration.id, source_id: "quest", width, height,
        calibration: { intrinsics: { fx, fy, cx, cy }, depth_aligned: true }, invalid_depth_mm: [] },
      reference: { reference_m: referenceDistance, roi: bounds },
    }, value => {
      if (!validMeasurement(value, sample)) throw new Error("environment_measurement");
      setResult(value);
    });
  }

  function project() {
    if (!sample || sample.mode !== "registered" || result?.status !== "measured" || !projectionFile) return;
    setProjection(undefined);
    let input: ProjectionInput;
    void operation<Projection>("environment-project", async () => {
      if (!projectionFile.size || projectionFile.size > 4 * 1024 * 1024) throw new Error("projection_file_size");
      input = JSON.parse(await projectionFile.text()) as ProjectionInput;
      if (input?.reference_id !== sample.reference_id || input.geometry_sha256 !== sample.geometry_sha256
        || !digest.test(input.evidence_sha256) || input.evidence?.status !== "validated" || input.evidence.origin !== "measured"
        || !digest.test(input.evidence.map_sha256)) throw new Error("projection_binding");
      return input;
    }, value => {
      if (!validProjection(value, sample, input)) throw new Error("environment_projection");
      setProjection(value);
    });
  }

  return <section className={styles.scanSource} data-environment-qualification>
    <h3>{t("environmentReferenceTitle")}</h3>
    <p>{t("environmentReferenceIntro")}</p>
    <div className={styles.scanActions}>
      <button disabled={busy} onClick={check}>{t("environmentReadinessCheck")}</button>
      {ready && readiness.native_reference_available && <button disabled={busy} onClick={() => capture("native")}>{t("environmentNativeCapture")}</button>}
      {ready && readiness.registered_reference_available && <button disabled={busy} onClick={() => capture("registered")}>{t("environmentReferenceCapture")}</button>}
    </div>
    {!readiness && <small>{t("environmentPhysicalQualification")} · {t("environmentPhysicalUnverified")} · {t("environmentReasonPhysical")}</small>}
    {readiness && <div className={styles.depthSummary} data-environment-readiness>
      <div><span>{t("environmentGeometry")} · <b>{t(readiness.geometry === "ready" ? "environmentGeometryReady" : "environmentGeometryPending")}</b></span></div>
      <div><span>{t("environmentNativeDepth")} · <b>{t(readiness.native_reference_available ? "environmentGeometryReady" : "environmentGeometryPending")}</b></span></div>
      {!!readiness.native_reasons?.length && <div>{readiness.native_reasons.map(reason => <small key={reason}>{Object.hasOwn(reasons, reason) ? t(reasons[reason]) : reason}</small>)}</div>}
      <div><span>{t("environmentPhysicalQualification")} · <b>{t("environmentPhysicalUnverified")}</b></span>
        {readiness.qualification === "measured" && <span>{t("environmentReferenceMeasured")}</span>}
        <span>{t("environmentMapRegistration")} · <b>{t(readiness.map === "qualified" ? "environmentMapQualified" : "environmentMapPending")}</b></span></div>
      {readiness.reasons.length > 0 && <div>{readiness.reasons.map(reason => <small key={reason}>{Object.hasOwn(reasons, reason) ? t(reasons[reason]) : reason}</small>)}</div>}
    </div>}
    {sample && <form className={styles.scanPane} onSubmit={event => { event.preventDefault(); measure(); }}>
      {sample.mode === "native" && <p>{t("environmentNativeCalibrationHelp")}</p>}
      <fieldset className={styles.scanChoices} disabled={busy}>
        <legend>{t(sample.mode === "native" ? "environmentNativeCalibration" : "environmentReferenceCalibration")}</legend>
        <div className={styles.registrationControl}>
          <label>{t("environmentCalibrationId")}<input value={calibration.id} maxLength={64}
            onChange={event => setCalibration({ ...calibration, id: event.target.value })}/></label>
          {calibrationFields.map(field => <label key={field}>{field === "width" ? t("environmentCalibrationWidth") : field === "height" ? t("environmentCalibrationHeight") : field}
            <input type="number" step={field === "width" || field === "height" ? "1" : "any"} min="0" value={calibration[field]}
              onChange={event => setCalibration({ ...calibration, [field]: event.target.value })}/></label>)}
        </div>
      </fieldset>
      <p>{t(sample.mode === "native" ? "environmentNativeHelp" : "environmentReferenceHelp")}</p>
      {sample && <div className={styles.scanWorkspace}>
        <section className={styles.scanPreviewPanel}>
          <p>{t(sample.mode === "native" ? "environmentNativeFrame" : "environmentReferenceFrame")} · #{sample.sequence} · {sample.width} × {sample.height}</p>
          <div className={styles.viewport} style={{ maxWidth: 560, aspectRatio: sample.width / sample.height }}>
            {/* eslint-disable-next-line @next/next/no-img-element -- ephemeral reference from local Vision API */}
            <img src={sample.rgb} alt={t(sample.mode === "native" ? "environmentNativeFrame" : "environmentReferenceFrame")} width={sample.width} height={sample.height} />
            {validRoi && <div className={styles.overlay} aria-hidden="true"><div style={{ left: 100 * left / sample.width + "%", top: 100 * top / sample.height + "%", width: 100 * (right - left) / sample.width + "%", height: 100 * (bottom - top) / sample.height + "%" }} /></div>}
          </div>
        </section>
        <fieldset className={styles.scanChoices} disabled={busy}>
          <legend>{t(sample.mode === "native" ? "environmentNativeRoi" : "environmentRoi")}</legend>
          <label>{t("environmentReferenceDistance")}<input type="number" min="0" max="65.535" step="any" value={distance}
            onChange={event => setDistance(event.target.value)} /></label>
          <div className={styles.registrationControl}>{roi.map((value, index) => <label key={index}>{t(roiLabels[index])}
            <input type="number" min="0" max={index % 2 === 0 ? sample.width : sample.height} step="1" value={value}
              onChange={event => setRoi(roi.map((item, position) => position === index ? event.target.value : item))}/></label>)}</div>
        </fieldset>
      </div>}
      <button type="submit" disabled={busy || !validReference}>{t("environmentReferenceMeasure")}</button>
    </form>}
    {busy && <p role="status">{t("loading")}</p>}
    {expired && <p role="status">{t("environmentReferenceExpired")}</p>}
    {failed && <p role="alert">{t(failed === "environment-project" ? "environmentProjectError" : "environmentReferenceError")}</p>}
    {result && <div className={styles.depthSummary} role="status" data-environment-measurement>
      <strong>#{result.sequence} · {t(result.status === "measured" ? "environmentReferenceMeasured" : "environmentReferenceEmpty")}</strong>
      <div>{t(result.mode === "native" ? "environmentNativeDepth" : "environmentGeometry")}</div>
      <div>{t("environmentReferenceCoverage")} · {Math.round(result.coverage * 100)}%</div>
      {result.mae_m !== null && <div>{t("environmentReferenceMae")} · {result.mae_m.toFixed(3)} m</div>}
      {result.p95_abs_error_m !== null && <div>{t("environmentReferenceP95")} · {result.p95_abs_error_m.toFixed(3)} m</div>}
      <small>{t("environmentPhysicalQualification")} · {t("environmentPhysicalUnverified")}</small>
      <a className={styles.registrationDownload} download={`quest-measurement-${result.sequence}.json`}
        href={"data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(result, null, 2))}>{t("environmentMeasurementExport")}</a>
    </div>}
    {sample?.mode === "registered" && result?.status === "measured" && <section className={styles.scanPane}>
      <h3>{t("environmentProjectTitle")}</h3>
      <p>{t("environmentProjectHelp")}</p>
      <label className={styles.scanFile}>{t("environmentProjectFile")}<input type="file" accept=".json,application/json" disabled={busy}
        onChange={event => { setProjectionFile(event.target.files?.[0]); setProjection(undefined); }} /></label>
      <button disabled={busy || !projectionFile} onClick={project}>{t("environmentProjectAction")}</button>
    </section>}
    {projection && <div className={styles.depthSummary} role="status" data-environment-projection={projection.observation.status}>
      <strong>#{projection.sequence} · {t(projection.observation.status === "qualified" ? "environmentProjectQualified" : "environmentProjectUnknown")}</strong>
      <p>{projection.observation.map_id} / {projection.observation.map_revision} · {projection.observation.reason}</p>
      {projection.observation.region && <pre>{JSON.stringify(projection.observation.region, null, 2)}</pre>}
      {projection.shared_observation && <><p>{projection.shared_observation.space_id} / {projection.shared_observation.space_revision} · {projection.shared_observation.reason}</p>
        {projection.shared_observation.status === "qualified" && <pre>{JSON.stringify({ minimum_xy_m: projection.shared_observation.minimum_xy_m,
          maximum_xy_m: projection.shared_observation.maximum_xy_m, position_error_bound_m: projection.shared_observation.position_error_bound_m }, null, 2)}</pre>}</>}
    </div>}
  </section>;
}
