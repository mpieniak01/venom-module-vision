import type { Translate } from "./messages";
import type { ScanBundle } from "./spatial-comprehensive-scan";
import styles from "./spatial-scan-coverage.module.css";

const modalities = ["scene", "trajectory", "rgb", "depth", "calibration", "observations"] as const;
const pitches = ["up", "level", "down"] as const;
const geometryKeys = ["wall_layers", "floor_layers", "ceiling_layers", "mesh_layers"] as const;
type Modality = typeof modalities[number];
type Sector = { yaw_index: number; rgb_count: number; depth_count: number; paired_count: number };
type Geometry = Record<typeof geometryKeys[number], number> & { status: "scene_available" | "scene_partial" | "missing"; scope?: string };
type Coverage = {
  schema_version: 1;
  quality: "approximate_unsynchronized";
  reference: "first_saved_pose_heading" | "registered_reference_heading";
  has_reference: boolean;
  yaw_bins: 12;
  total_bins: 36;
  bands: { pitch_band: typeof pitches[number]; sectors: Sector[] }[];
  position_cells: number;
  position_cell_m: number;
  position_span_m?: number;
  observations_with_pose: number;
  observation_batches: number;
  trajectory_samples?: number;
  geometry: Geometry;
  stage1_status: Geometry["status"];
  stage2_status: "completed" | "completed_partial" | "interrupted";
  completion?: string;
};
export type ScanAttempt = {
  session_id: string;
  parent_session_id?: string | null;
  status: string;
  capture_id?: string | null;
  attempt_id?: string | null;
  manifest_sha256?: string | null;
  created_ms: number;
  updated_ms: number;
  started_at?: string | null;
  finished_at?: string | null;
  transfer_status: "waiting" | "uploading" | "committed" | "cancelled";
  completeness?: { status: string; reasons?: string[] };
  modality_counts?: Partial<Record<Modality, { total: number; verified: number }>>;
  coverage?: unknown;
  error?: string | null;
};

const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const sessionId = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/;
export function validAttempts(value: unknown): value is ScanAttempt[] {
  return Array.isArray(value) && value.every(item => item && sessionId.test(item.session_id) &&
    ["waiting", "uploading", "committed", "cancelled"].includes(item.transfer_status) && count(item.created_ms) && count(item.updated_ms)) &&
    new Set(value.map(item => item.session_id)).size === value.length;
}

const timestamp = (value: string | null | undefined) => typeof value === "string" ? Date.parse(value) : NaN;
function startedMs(attempt: ScanAttempt) {
  const start = timestamp(attempt.started_at);
  return Number.isFinite(start) ? start : attempt.created_ms;
}
function durationSeconds(attempt: ScanAttempt) {
  const start = timestamp(attempt.started_at), end = timestamp(attempt.finished_at);
  return Number.isFinite(start) && Number.isFinite(end) && end >= start ? (end - start) / 1000 : undefined;
}
export function orderedAttempts(attempts: ScanAttempt[]) {
  return [...attempts].sort((a, b) => startedMs(a) - startedMs(b) || a.created_ms - b.created_ms);
}
export function latestCaptureAttempt(attempts: ScanAttempt[]) {
  return orderedAttempts(attempts).filter(attempt => attempt.capture_id || ["uploading", "committed"].includes(attempt.transfer_status)).at(-1);
}

export function parseCoverage(value: unknown): Coverage | undefined {
  const data = value as Coverage | null;
  if (!data || data.schema_version !== 1 || data.quality !== "approximate_unsynchronized" ||
    !["first_saved_pose_heading", "registered_reference_heading"].includes(data.reference) || data.yaw_bins !== 12 || data.total_bins !== 36 ||
    typeof data.has_reference !== "boolean" ||
    !count(data.position_cells) || !(data.position_cell_m > 0) || !Number.isFinite(data.position_cell_m) ||
    !count(data.observations_with_pose) || !count(data.observation_batches) || data.observations_with_pose > data.observation_batches ||
    !data.geometry || !geometryKeys.every(key => count(data.geometry[key])) ||
    !["scene_available", "scene_partial", "missing"].includes(data.stage1_status) ||
    !["completed", "completed_partial", "interrupted"].includes(data.stage2_status) ||
    !Array.isArray(data.bands) || data.bands.length !== pitches.length ||
    !pitches.every(pitch => data.bands.filter(band => band?.pitch_band === pitch).length === 1)) return undefined;
  for (const band of data.bands) {
    if (!Array.isArray(band.sectors) || band.sectors.length !== 12 ||
      !band.sectors.every(sector => sector && count(sector.yaw_index) && sector.yaw_index < 12 &&
        count(sector.rgb_count) && count(sector.depth_count) && count(sector.paired_count) &&
        sector.paired_count <= Math.min(sector.rgb_count, sector.depth_count)) ||
      new Set(band.sectors.map(sector => sector.yaw_index)).size !== 12) return undefined;
  }
  const sectors = data.bands.flatMap(band => band.sectors);
  if ((!data.has_reference && sectors.some(sector => sector.rgb_count || sector.depth_count)) ||
    (data.stage2_status === "completed" && (!data.has_reference || sectors.some(sector => sector.paired_count === 0) ||
      data.position_cells < 2 || (typeof data.position_span_m === "number" && data.position_span_m < 1)))) return undefined;
  return data;
}

function artifactCounts(bundle: ScanBundle | undefined, attempt: ScanAttempt | undefined, modality: Modality) {
  if (bundle) {
    const matches = bundle.artifacts.filter(item => item.modality === modality);
    return { total: matches.length, verified: matches.filter(item => item.verified).length };
  }
  const item = attempt?.modality_counts?.[modality];
  return item && count(item.total) && count(item.verified) && item.verified <= item.total ? item : { total: 0, verified: 0 };
}

export function AttemptPicker({ attempts, sessionId: selected, busy, onSelect, t }: Readonly<{
  attempts: ScanAttempt[];
  sessionId: string;
  busy: boolean;
  onSelect: (id: string) => void;
  t: Translate;
}>) {
  const transfers = { waiting: "scanBundleWaiting", uploading: "scanBundleReceiving", committed: "scanCoverageReceived", cancelled: "scanCancelled" } as const;
  return <section className={styles.attempts} data-scan-attempts={attempts.length}>
    <h4>{t("scanCoverageAttempts")} ({attempts.length})</h4>
    <div className={styles.attemptList}>
      {orderedAttempts(attempts).map((attempt, i) => {
        const coverage = parseCoverage(attempt.coverage);
        const active = selected === attempt.session_id;
        const duration = durationSeconds(attempt);
        return <button key={attempt.session_id} type="button" aria-pressed={active} disabled={busy || active}
          onClick={() => onSelect(attempt.session_id)} className={styles.attempt} data-scan-attempt={attempt.session_id}>
          <strong>{t("scanCoverageAttempt")} {i + 1} · {new Date(startedMs(attempt)).toLocaleString()}</strong>
          {duration !== undefined && <span>{t("scanCoverageDuration")} {duration.toFixed(1)} s</span>}
          <span>{t(transfers[attempt.transfer_status])}</span>
          {coverage && <span>{t(coverage.stage2_status === "completed" ? "scanCoverageGoal" : coverage.stage2_status === "interrupted" ? "scanCoverageInterrupted" : "scanCoveragePartial")}</span>}
          {!coverage && attempt.transfer_status === "committed" && <span>{t("scanCoverageDirectionsUnknown")}</span>}
        </button>;
      })}
    </div>
  </section>;
}

const pitchLabel = { up: "scanCoverageUp", level: "scanCoverageLevel", down: "scanCoverageDown" } as const;
const modalityLabel = { scene: "scanModalityScene", trajectory: "scanModalityTrajectory", rgb: "scanModalityRgb", depth: "scanModalityDepth", calibration: "scanModalityCalibration", observations: "scanModalityObservations" } as const;
const geometryLabel = { wall_layers: "scanCoverageWalls", floor_layers: "scanCoverageFloor", ceiling_layers: "scanCoverageCeiling", mesh_layers: "scanCoverageMesh" } as const;
const completionLabels = {
  tracking_interrupted: "scanCoverageTrackingLost",
  destroyed: "scanCoverageAppClosed",
  paused: "scanCoverageAppClosed",
  refreshed: "scanCoverageSceneChanged",
  restarted: "scanCoverageNewAttempt",
  scene_setup: "scanCoverageSceneChanged",
} as const;

export type DirectionCoverage = Pick<Coverage, "bands" | "position_cells" | "position_cell_m" | "position_span_m"> & {
  reference?: Coverage["reference"];
  observations_with_pose?: number;
  observation_batches?: number;
};

export function DirectionGrid({ coverage, t }: Readonly<{ coverage: DirectionCoverage; t: Translate }>) {
  const bands = pitches.map(pitch => coverage.bands.find(band => band.pitch_band === pitch)!);
  const sectors = bands.flatMap(band => band.sectors);
  const paired = sectors.filter(sector => sector.paired_count > 0).length;
  const captured = sectors.filter(sector => sector.rgb_count || sector.depth_count).length;
  const span = coverage.position_span_m;
  const movingNeeded = coverage.position_cells < 2 || (typeof span === "number" && Number.isFinite(span) && span < 1);
  return <section className={styles.directions}>
    <h5>{t("scanCoverageRawDirections")} · {paired}/36 {t("scanCoveragePairedDirections")}</h5>
    <p>{t(coverage.reference === "registered_reference_heading" ? "scanOperationDeviceReference" : "scanCoverageDirectionReference")}</p>
    <div className={styles.gridScroll}>
      <table className={styles.grid} aria-label={t("scanCoverageDirections")}>
        <thead><tr><th scope="col">{t("scanCoveragePitch")}</th>{Array.from({ length: 12 }, (_, i) => <th scope="col" key={i}>{i * 30}°</th>)}</tr></thead>
        <tbody>{bands.map(band => <tr key={band.pitch_band}>
          <th scope="row">{t(pitchLabel[band.pitch_band])}</th>
          {[...band.sectors].sort((a, b) => a.yaw_index - b.yaw_index).map(sector => {
            const state = sector.paired_count ? "paired" : sector.rgb_count && sector.depth_count ? "both" : sector.rgb_count ? "rgb" : sector.depth_count ? "depth" : "missing";
            const label = `${t(pitchLabel[band.pitch_band])} ${sector.yaw_index * 30}° · RGB ${sector.rgb_count} · ${t("scanModalityDepth")} ${sector.depth_count} · ${t("scanCoveragePairedDirections")} ${sector.paired_count}`;
            return <td key={sector.yaw_index} data-direction-state={state} className={styles.sector} title={label} aria-label={label}>{({ paired:"✓", both:"R+D", rgb:"R", depth:"D", missing:"—" })[state]}</td>;
          })}
        </tr>)}</tbody>
      </table>
    </div>
    <p className={styles.legend}><span data-direction-state="paired">✓</span> {t("scanCoveragePairedDirections")} · <span data-direction-state="both">R+D</span> {t("scanCoverageSeparate")} · R RGB · D {t("scanModalityDepth")} · <span data-direction-state="missing">—</span> {t("scanCoverageNoSamples")}</p>
    <p>{t("scanCoverageObservedDirections")} {captured}/36 · {t("scanCoveragePositions")} {coverage.position_cells} ({coverage.position_cell_m} m)
      {typeof span === "number" && Number.isFinite(span) && span >= 0 && ` · ${t("scanCoverageSpan")} ${span.toFixed(2)} m`}
      {coverage.observations_with_pose !== undefined && coverage.observation_batches !== undefined && ` · ${t("scanCoveragePoseBatches")} ${coverage.observations_with_pose}/${coverage.observation_batches}`}</p>
    {paired < 36 && <div className={styles.guidance}>
      <strong>{t("scanCoverageNextDirections")}</strong>
      {bands.filter(band => band.sectors.some(sector => !sector.paired_count)).map(band => <p key={band.pitch_band}>
        {t(pitchLabel[band.pitch_band])} · {[...band.sectors].sort((a, b) => a.yaw_index - b.yaw_index).filter(sector => !sector.paired_count).map(sector => `${sector.yaw_index * 30}°`).join(", ")}
      </p>)}
      {movingNeeded && <p>{t("scanCoverageMove")}</p>}
    </div>}
    {paired === 36 && movingNeeded && <p>{t("scanCoverageMove")}</p>}
    <p className={styles.muted}>{t("scanCoverageApproximate")}</p>
    <p className={styles.quality}>{t("scanCoverageOpticalHelp")}</p>
  </section>;
}

export function OpticalReadiness({ qualification, reasons = [], t }: Readonly<{
  qualification?: { geometry?: string; color?: string; reasons?: string[] };
  reasons?: string[];
  t: Translate;
}>) {
  const knownReasons = new Set([...(qualification?.reasons ?? []), ...reasons]);
  const geometry = qualification?.geometry;
  const color = qualification?.color;
  return <section className={styles.stage} data-optical-readiness>
    <h4>{t("scanOpticalReadiness")}</h4>
    <div className={styles.features}>
      <div data-optical-geometry={geometry ?? "unknown"} data-layer-presence={geometry === "unavailable" ? "missing" : "unknown"}>
        <strong>{t("scanOpticalGeometry")}</strong>
        <span>{t(geometry === "pending" ? "scanOpticalPending" : geometry === "unavailable" ? "scanOpticalNoGeometry" : "scanOpticalUnknown")}</span>
      </div>
      <div data-optical-color={color ?? "unknown"} data-layer-presence={color === "unavailable" ? "missing" : "unknown"}>
        <strong>{t("scanOpticalColor")}</strong>
        <span>{t(color === "pending" ? "scanOpticalPending" : color === "unavailable" ? "scanOpticalNoColor" : "scanOpticalUnknown")}</span>
      </div>
    </div>
    {knownReasons.has("native_tracked_surface_unavailable") && <p>{t("scanOpticalTrackedSurfaceMissing")}</p>}
    {knownReasons.has("color_registration_unavailable") && <p>{t("scanOpticalColorRegistrationMissing")}</p>}
    <p className={styles.muted}>{t("scanOpticalCoverageUnknown")}</p>
  </section>;
}

export function ScanCoverageReport({ bundle, attempt, layerCount, t }: Readonly<{
  bundle?: ScanBundle;
  attempt?: ScanAttempt;
  layerCount?: number | null;
  t: Translate;
}>) {
  const coverage = parseCoverage(attempt?.coverage);
  const committed = bundle?.status === "committed" || attempt?.transfer_status === "committed";
  const cancelled = attempt?.transfer_status === "cancelled";
  const hasData = !!bundle || attempt?.transfer_status === "uploading" || committed;
  const scene = artifactCounts(bundle, attempt, "scene");
  const received = modalities.filter(modality => artifactCounts(bundle, attempt, modality).verified > 0).length;
  const geometryMissing = coverage ? geometryKeys.filter(key => coverage.geometry[key] === 0) : [];
  const stage1Label = coverage ? coverage.stage1_status === "scene_available" ? "scanCoverageScenePresent" : coverage.stage1_status === "missing" ? "scanCoverageMissing" : "scanCoveragePartial" :
    scene.verified ? "scanCoverageSceneUnknown" : hasData ? "scanCoverageIncomplete" : "scanWaiting";
  const stage2Label = coverage ? coverage.stage2_status === "completed" ? "scanCoverageGoal" : coverage.stage2_status === "interrupted" ? "scanCoverageInterrupted" : "scanCoveragePartial" :
    committed ? received < modalities.length ? "scanCoveragePartial" : "scanCoverageDirectionsUnknown" : cancelled ? "scanCoverageInterrupted" : "scanWaiting";
  const reason = coverage?.completion;
  const reasonLabel = reason && Object.prototype.hasOwnProperty.call(completionLabels, reason) ? completionLabels[reason as keyof typeof completionLabels] : undefined;
  return <div className={styles.report}>
    {coverage && !committed && <p>{t("scanCoverageTransferPending")}</p>}
    <div className={styles.stage} data-scan-geometry-status={coverage?.stage1_status ?? "unknown"}>
      <div className={styles.stageHeader}><h4>{t("scanCoverageStep1")}</h4><span className={styles.state}>{t(stage1Label)}</span></div>
      {coverage ? <div className={styles.features}>
        {geometryKeys.map(key => <div key={key} data-layer-presence={coverage.geometry[key] > 0 ? "present" : "missing"}>
          <strong>{t(geometryLabel[key])}</strong><span>{coverage.geometry[key]}</span>
        </div>)}
      </div> : <p>{scene.verified && count(layerCount) ? `${t("scanInputLayers")}: ${layerCount} · ` : ""}{t("scanCoverageGeometryUnknown")}</p>}
      {coverage && geometryMissing.length > 0 && <p>{t("scanCoverageGeometryMissing")} {geometryMissing.map(key => t(geometryLabel[key])).join(", ")}</p>}
      {coverage && ["ambiguous", "unresolved"].includes(coverage.geometry.scope ?? "") && <p>{t("scanCoverageRoomUnclear")}</p>}
      {(!coverage || coverage.stage1_status !== "scene_available" || geometryMissing.length > 0) && <p>{t("scanCoverageGeometryHelp")}</p>}
    </div>
    <div className={styles.stage} data-scan-sensor-status={coverage?.stage2_status ?? "unknown"}>
      <div className={styles.stageHeader}><h4>{t("scanCoverageStep2")}</h4><span className={styles.state}>{t(stage2Label)}</span></div>
      <div className={styles.features}>
        {modalities.filter(modality => modality !== "scene").map(modality => {
          const item = artifactCounts(bundle, attempt, modality);
          const state = item.total > 0 && item.total === item.verified ? "present" : item.total ? "receiving" : committed ? "missing" : "unknown";
          return <div key={modality} data-layer-presence={state} data-scan-modality={modality}>
            <strong>{t(modalityLabel[modality])}</strong>
            <span>{item.verified}/{item.total} · {t(state === "present" ? "scanCoveragePresent" : state === "missing" ? "scanBundleLayerMissing" : state === "receiving" ? "scanBundleReceiving" : "scanWaiting")}</span>
          </div>;
        })}
      </div>
      <p className={styles.muted}>{t("scanCoverageArtifactCountHelp")}</p>
      {count(coverage?.trajectory_samples) && <p>{t("scanCoverageTrajectorySamples")} {coverage.trajectory_samples}</p>}
      {coverage?.has_reference ? <DirectionGrid coverage={coverage} t={t}/> : <div className={styles.guidance}>
        <strong>{t("scanCoverageDirectionsUnknown")}</strong><p>{t("scanCoverageGeneralHelp")}</p>
      </div>}
      {reasonLabel && <p>{t(reasonLabel)}</p>}
      {(cancelled || coverage?.stage2_status === "interrupted") && <p>{t("scanCoverageInterruptedHelp")}</p>}
    </div>
    <p className={styles.quality}>{t("scanCoverageUnqualified")}</p>
    {attempt?.error && <details><summary>{t("scanCoverageInterruptionDetails")}</summary><p>{attempt.error}</p></details>}
    {Array.isArray(attempt?.completeness?.reasons) && attempt.completeness.reasons.length > 0 && <details><summary>{t("mapTechnical")}</summary><ul>
      {attempt.completeness.reasons.filter(reason => typeof reason === "string").map((reason, i) => <li key={i}>{reason}</li>)}
    </ul></details>}
  </div>;
}
