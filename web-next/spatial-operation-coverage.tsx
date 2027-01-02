import { useEffect, useRef, useState } from "react";
import type { Translate } from "./messages";
import { api, type Transport } from "./stream";
import { DirectionGrid, OpticalReadiness, type DirectionCoverage, type ScanAttempt, orderedAttempts } from "./spatial-scan-coverage";
import styles from "./spatial-scan-coverage.module.css";
import type { MapRef, ScanPose } from "./spatial-scans";
import { TexturedRoomModel } from "./spatial-textured-model";

type Capture = { session_id: string; capture_id: string; manifest_sha256: string; root_capture_id: string; reason?: string | null; scene_alignment?: { max_error_m: number; rms_error_m: number; matched_polygons: number } | null };
type Group = {
  group_id: string;
  alignment: "registered" | "same_tracking_space" | "scene_relocalized" | "local_only";
  anchor_capture_id: string;
  captures: Capture[];
  coverage: (DirectionCoverage & { paired_bins: number; target_complete: boolean; samples: number }) | null;
  geometry_qualification: "unverified";
  resume_status: "relocalize_required" | "goal_reached" | "coverage_unknown";
};
type Report = { schema_version: 1; operation_id: string; quality: "approximate_unsynchronized"; groups: Group[] };
type GroupResult = {
  operation_id: string; group_id: string; status: "not_built" | "pending" | "unavailable"; result_id?: string; stale?: boolean;
  map_ref?: MapRef | null; counts?: { points: number; triangles: number; colored_vertices: number };
  captures?: { accepted: number; rejected: number }; qualification?: { geometry?: string; color?: string; reasons?: string[] };
  rejected_captures?: { capture_id: string; reason: string }[];
  artifacts?: { kind: string; sha256: string }[];
  scene?: { texture?: {
    textured_triangles: number; total_triangles: number; textured_area_m2: number; total_area_m2: number;
    area_fraction: number; depth_supported_area_m2?: number; scene_visibility_only_area_m2?: number;
  }};
};
type CoverageView = "progress" | "results" | "all";
type RenderPreview = (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode;

const count = (value: unknown) => Number.isSafeInteger(value) && Number(value) >= 0;
const digest = /^[a-f0-9]{64}$/;
const captureId = /^capture-[a-f0-9]{32}$/;
const groupLabel = { registered: "scanOperationRegistered", same_tracking_space: "scanOperationSameFrame", scene_relocalized: "scanOperationSceneRelocalized", local_only: "scanOperationLocal" } as const;
const identifier = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$/;

function GroupReconstruction({ operationId, group, request, t, renderPreview, view, onOpenResults }: Readonly<{
  operationId: string; group: Group; request: Transport["request"]; t: Translate; renderPreview?: RenderPreview; view: CoverageView; onOpenResults?: () => void;
}>) {
  const [result, setResult] = useState<GroupResult>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [preview, setPreview] = useState(false);
  const active = useRef<AbortController | null>(null);
  const base = api + "/reconstruction/operations/" + encodeURIComponent(operationId) + "/groups/" + encodeURIComponent(group.group_id);
  const signature = group.captures.map(item => item.manifest_sha256).join("|");
  async function run(method: "GET" | "POST") {
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setBusy(true); setFailed(false); setPreview(false);
    try {
      const value = await request<GroupResult>(base + (method === "POST" ? "/build" : ""), { method, signal: controller.signal, cache: "no-store", redirect: "error", ...(method === "POST" && { headers: { "Content-Type": "application/json" }, body: "{}" }) });
      if (value.operation_id !== operationId || value.group_id !== group.group_id || !["not_built", "pending", "unavailable"].includes(value.status) || (value.result_id !== undefined && !identifier.test(value.result_id))) throw new Error("group_reconstruction");
      if (!controller.signal.aborted) setResult(value);
    } catch { if (!controller.signal.aborted) setFailed(true); }
    finally { if (!controller.signal.aborted) setBusy(false); }
  }
  useEffect(() => {
    setResult(undefined);
    void run("GET");
    return () => active.current?.abort();
    // Refresh only when the exact capture set, group, or transport changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, signature, request]);
  const path = result?.result_id && base + "/results/" + encodeURIComponent(result.result_id);
  const ref = result?.map_ref;
  const validMap = ref && identifier.test(ref.map_id) && identifier.test(ref.revision) && digest.test(ref.sha256);
  const texture = result?.scene?.texture;
  const showArtifacts = view !== "progress" || !onOpenResults;
  return <section data-group-reconstruction={result?.status ?? "loading"}>
    <h4>{t(group.captures.length > 1 ? "scanOperationReconstruction" : "scanOperationSingleReconstruction")}</h4>
    <p>{t("scanReconstructHelp")}</p>
    <button disabled={busy} onClick={() => void run("POST")}>{t("scanReconstructBuild")}</button>
    {failed && <><p role="alert">{t("scanActionError")}</p><button disabled={busy} onClick={() => void run("GET")}>{t("retry")}</button></>}
    {busy && <p role="status">{t("scanBusy")}</p>}
    {result && <p>{t(result.status === "not_built" ? "scanReconstructMissing" : result.status === "pending" ? "scanReconstructPending" : "scanReconstructUnavailable")}</p>}
    {result?.stale && <p role="status">{t("scanOperationModelStale")}</p>}
    {result?.captures && <p>{t("scanAccepted")} {result.captures.accepted} · {t("scanRejected")} {result.captures.rejected}</p>}
    {result?.counts && <p>{t("scanPoints")} {result.counts.points} · {t("scanTriangles")} {result.counts.triangles} · {t("scanColoredPoints")} {result.counts.colored_vertices}</p>}
    {texture && Number.isFinite(texture.area_fraction) && texture.area_fraction >= 0 && texture.area_fraction <= 1 &&
      Number.isFinite(texture.textured_area_m2) && Number.isFinite(texture.total_area_m2) && <div>
      <p>{t("textureModelCoverage")} <b>{(texture.area_fraction * 100).toFixed(1)}%</b> · {texture.textured_area_m2.toFixed(1)} / {texture.total_area_m2.toFixed(1)} m²</p>
      <progress aria-label={t("textureModelCoverage")} value={texture.area_fraction} max={1}/>
      {Number.isFinite(texture.depth_supported_area_m2) && <p>{t("textureModelDepthSupport")} {texture.depth_supported_area_m2?.toFixed(1)} m²</p>}
      {Number.isFinite(texture.scene_visibility_only_area_m2) && <p>{t("textureModelSceneSupport")} {texture.scene_visibility_only_area_m2?.toFixed(1)} m²</p>}
    </div>}
    {result && <OpticalReadiness qualification={result.qualification} reasons={result.rejected_captures?.map(item => item.reason)} t={t}/>}
    {result?.qualification?.reasons?.length ? <details><summary>{t("mapQualification")}</summary><ul>{result.qualification.reasons.map((item, index) => <li key={index}>{item}</li>)}</ul></details> : null}
    {view === "progress" && onOpenResults && <button type="button" onClick={onOpenResults}>{t("workspaceReconstructions")}</button>}
    {showArtifacts && path && result?.artifacts?.filter(item => identifier.test(item.kind) && digest.test(item.sha256)).map(item => item.kind === "glb" ?
      <TexturedRoomModel key={item.kind} url={path + "/artifacts/glb"} t={t}/> :
      <a key={item.kind} href={path + "/artifacts/" + encodeURIComponent(item.kind)} download>{t("scanArtifactDownload")} {item.kind.toUpperCase()} </a>)}
    {showArtifacts && path && validMap && renderPreview && <button aria-pressed={preview} onClick={() => setPreview(value => !value)}>{t("scanPreview")}</button>}
    {showArtifacts && preview && path && validMap && renderPreview?.(path + "/preview", ref)}
  </section>;
}

function validReport(report: Report, operationId: string, attempts: ScanAttempt[]) {
  if (report?.schema_version !== 1 || report.operation_id !== operationId || report.quality !== "approximate_unsynchronized" || !Array.isArray(report.groups)) return false;
  const expected = new Map(attempts.map(item => [item.capture_id, item]));
  const actual = new Set<string>();
  for (const group of report.groups) {
    if (!group || !digest.test(group.group_id) || !Object.prototype.hasOwnProperty.call(groupLabel, group.alignment) || group.geometry_qualification !== "unverified" || !Array.isArray(group.captures) || !group.captures.length || !group.captures.some(item => item.capture_id === group.anchor_capture_id)) return false;
    for (const item of group.captures) {
      const attempt = expected.get(item.capture_id);
      if (!attempt || item.session_id !== attempt.session_id || item.manifest_sha256 !== attempt.manifest_sha256 || actual.has(item.capture_id)) return false;
      actual.add(item.capture_id);
    }
    const coverage = group.coverage;
    if (!coverage) continue;
    if (!count(coverage.position_cells) || !(coverage.position_cell_m > 0) || !Number.isFinite(coverage.position_cell_m) || !Number.isFinite(coverage.position_span_m) || !count(coverage.samples) || typeof coverage.target_complete !== "boolean" || !Array.isArray(coverage.bands) || coverage.bands.length !== 3) return false;
    for (const pitch of ["up", "level", "down"]) {
      const matching = coverage.bands.filter(band => band?.pitch_band === pitch);
      if (matching.length !== 1 || !Array.isArray(matching[0].sectors) || matching[0].sectors.length !== 12 || new Set(matching[0].sectors.map(item => item.yaw_index)).size !== 12 || matching[0].sectors.some(item => !count(item.yaw_index) || item.yaw_index > 11 || !count(item.rgb_count) || !count(item.depth_count) || !count(item.paired_count) || item.paired_count > Math.min(item.rgb_count, item.depth_count))) return false;
    }
    const paired = coverage.bands.flatMap(band => band.sectors).filter(sector => sector.paired_count > 0).length;
    if (coverage.paired_bins !== paired || coverage.target_complete !== (paired === 36 && coverage.position_cells >= 2 && Number(coverage.position_span_m) >= 1)) return false;
  }
  return actual.size === expected.size;
}

export function OperationCoverage({ attempts, sessionId, request, onSelect, t, renderPreview, view = "all", onOpenResults }: Readonly<{
  attempts: ScanAttempt[];
  sessionId: string;
  request: Transport["request"];
  onSelect: (id: string) => void;
  t: Translate;
  renderPreview?: RenderPreview;
  view?: CoverageView;
  onOpenResults?: () => void;
}>) {
  const operationId = attempts.find(item => !item.parent_session_id)?.session_id;
  const committed = orderedAttempts(attempts).filter(item => item.transfer_status === "committed" && captureId.test(item.capture_id ?? "") && digest.test(item.manifest_sha256 ?? ""));
  const signature = committed.map(item => `${item.capture_id}:${item.manifest_sha256}`).join("|");
  const [snapshot, setSnapshot] = useState<{ key: string; report: Report }>();
  const [refresh, setRefresh] = useState(0);
  const [failed, setFailed] = useState(false);
  const key = `${operationId}:${signature}:${refresh}`;
  useEffect(() => {
    if (!operationId || !signature) return;
    const controller = new AbortController();
    setFailed(false);
    void request<Report>(api + "/scans/" + encodeURIComponent(operationId) + "/coverage", { method: "GET", signal: controller.signal, cache: "no-store", redirect: "error" }).then(report => {
      if (!validReport(report, operationId, committed)) throw new Error("coverage_report");
      if (!controller.signal.aborted) setSnapshot({ key, report });
    }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
    // The request is tied to exact committed capture digests and explicit refresh.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [operationId, signature, request, refresh]);
  if (!operationId || !signature) return null;
  const report = snapshot?.key === key ? snapshot.report : undefined;
  const active = report?.groups.find(group => group.captures.some(item => item.session_id === sessionId)) ?? report?.groups.at(-1);
  const numberOf = (id: string) => orderedAttempts(attempts).findIndex(item => item.session_id === id) + 1;
  return <section className={styles.stage} data-operation-coverage={report ? "ready" : failed ? "error" : "loading"} data-coverage-view={view}>
    <div className={styles.stageHeader}><h4>{t("scanOperationProgress")}</h4><button type="button" onClick={() => setRefresh(value => value + 1)}>{t("scanOperationRefresh")}</button></div>
    {!report && <p role="status">{t(failed ? "scanActionError" : "scanBusy")}</p>}
    {report && <>
      <p>{t("scanOperationGroups")} {report.groups.length} · {t("scanCoverageAttempts")} {committed.length}</p>
      {report.groups.length > 1 && <p>{t("scanOperationSeparate")}</p>}
      <div className={styles.attemptList}>{report.groups.map((group, i) => <button key={group.group_id} type="button" className={styles.attempt} aria-pressed={group === active}
        onClick={() => onSelect(group.captures.at(-1)!.session_id)} disabled={group === active}>
        <strong>{i + 1} · {t(groupLabel[group.alignment])}</strong>
        <span>{t("scanCoverageAttempts")} {group.captures.map(item => numberOf(item.session_id)).join(", ")}</span>
        <span>{group.coverage ? `${group.coverage.paired_bins}/36 · ${t(group.coverage.target_complete ? "scanCoverageGoal" : "scanCoveragePartial")}` : t("scanCoverageDirectionsUnknown")}</span>
      </button>)}</div>
      {view !== "results" && active?.coverage && <div data-aggregate-directions={active.group_id}>
        <DirectionGrid coverage={active.coverage} t={t}/>
        {!active.coverage.target_complete && <div className={styles.guidance}><strong>{t("scanOperationResume")}</strong><p>{t("scanOperationRelocalize")}</p><p>{t("scanOperationAnchor")} {t("scanCoverageAttempt")} {numberOf(active.captures.find(item => item.capture_id === active.anchor_capture_id)!.session_id)}</p></div>}
      </div>}
      {active && <details><summary>{t("mapTechnical")}</summary><ul>{active.captures.map(item => <li key={item.capture_id}>{t("scanCoverageAttempt")} {numberOf(item.session_id)} · {item.capture_id}{item.reason && ` · ${item.reason}`}{item.scene_alignment && ` · ${t("scanOperationSceneRelocalized")} · RMS ${(item.scene_alignment.rms_error_m * 100).toFixed(1)} cm · max ${(item.scene_alignment.max_error_m * 100).toFixed(1)} cm · ${item.scene_alignment.matched_polygons}`}</li>)}</ul></details>}
      <p className={styles.quality}>{t("scanCoverageUnqualified")}</p>
      {active && (active.alignment === "registered" ? <p>{t("scanOperationModelVerticalMissing")}</p> : <GroupReconstruction key={active.group_id} operationId={operationId} group={active} request={request} t={t} renderPreview={renderPreview} view={view} onOpenResults={onOpenResults}/>)}
    </>}
  </section>;
}
