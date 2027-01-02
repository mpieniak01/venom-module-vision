"use client";

import { useEffect, useRef, useState } from "react";
import type { Translate } from "./messages";
import type { MapRecord, Summary } from "./spatial-maps";
import type { MapRef, ScanPose } from "./spatial-scans";
import { api, type Transport } from "./stream";
import styles from "./vision.module.css";

type Props = Readonly<{
  resultPath: string;
  mapRef: MapRef;
  request: Transport["request"];
  t: Translate;
  renderPreview?: (url: string, ref: MapRef, pose?: ScanPose) => React.ReactNode;
}>;
type Control = { pointId: string; coords: string[]; sha: string };
type PointPair = {
  point_id: string;
  source_xyz: number[];
  target_xyz: number[];
  measurement_sha256: string;
};
type Basis = MapRef & { frame_id: string; unit: "m"; metric_verified: boolean };
type Submission = {
  version: 1;
  source: Basis;
  target: Basis;
  fit: PointPair[];
  check: PointPair[];
  max_fit_error_m: number;
  max_check_error_m: number;
};
type Diagnostics = { residuals_m: number[]; median_m: number; max_m: number };
type Fit = {
  version: 1;
  request_sha256: string;
  source: Basis;
  target: Basis;
  status: "pending" | "invalid";
  reason: string;
  method: "se3";
  rotation: number[][] | null;
  translation_m: number[] | null;
  fit: Diagnostics | null;
  check: Diagnostics | null;
};
const sha = /^[a-f0-9]{64}$/;
const identifier = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$/;
const keyOf = (item: MapRef) => JSON.stringify([item.map_id, item.revision, item.sha256]);
const numeric = (value: unknown) => typeof value === "number" && Number.isFinite(value);
const xyz = (value: unknown) => Array.isArray(value) && value.length === 3 && value.every(numeric);
const makeControl = (pointId: string): Control => ({ pointId, coords: Array(6).fill(""), sha: "" });
const initialControls = (prefix: string) => Array.from({ length: 4 }, (_, i) => makeControl(prefix + (i + 1)));

function validSummary(map: Summary) {
  return Boolean(map && identifier.test(map.map_id) && identifier.test(map.revision) &&
    sha.test(map.sha256) && map.frame && identifier.test(map.frame.id) &&
    Array.isArray(map.frame.axes) && map.frame.axes.length === 3 &&
    map.frame.axes.every(axis => typeof axis === "string") &&
    map.frame.unit === "m" && map.frame.handedness === "right" && map.status === "validated");
}

function sameRoom(source: MapRecord["document"], target: Summary) {
  return (["building", "level", "room"] as const).every(field =>
    !source[field] || !target[field] || source[field] === target[field]);
}

function validFit(value: Fit, body: Submission) {
  const diagnostics = (item: Diagnostics | null, count: number) => item === null ||
    (item && numeric(item.median_m) && numeric(item.max_m) && Array.isArray(item.residuals_m) &&
      item.residuals_m.length === count && item.residuals_m.every(numeric));
  const basisMatches = (a: Basis, b: Basis) => a && keyOf(a) === keyOf(b) &&
    a.frame_id === b.frame_id && a.unit === b.unit && a.metric_verified === b.metric_verified;
  return Boolean(value && value.version === 1 && value.method === "se3" &&
    ["pending", "invalid"].includes(value.status) && sha.test(value.request_sha256) &&
    ["metric_basis_unverified", "residual_threshold_exceeded", "degenerate_controls", "reflection_detected"].includes(value.reason) &&
    basisMatches(value.source, body.source) && basisMatches(value.target, body.target) &&
    (value.rotation === null || (Array.isArray(value.rotation) && value.rotation.length === 3 && value.rotation.every(xyz))) &&
    (value.translation_m === null || xyz(value.translation_m)) &&
    diagnostics(value.fit, body.fit.length) && diagnostics(value.check, body.check.length));
}

function Controls({ group, controls, change, t, busy }: Readonly<{
  group: "FIT" | "CHECK";
  controls: Control[];
  change: (items: Control[]) => void;
  t: Translate;
  busy: boolean;
}>) {
  function edit(index: number, patch: Partial<Control>) {
    change(controls.map((item, i) => i === index ? { ...item, ...patch } : item));
  }
  return <fieldset className={styles.scanPane}>
    <legend>{group}</legend>
    {controls.map((item, i) => <div key={i} className={styles.registrationControl}>
      <label>{t("registrationPoint")} {i + 1}
        <input value={item.pointId} maxLength={128} disabled={busy}
          onChange={event => edit(i, { pointId: event.target.value })} />
      </label>
      {["source x", "source y", "source z", "target x", "target y", "target z"].map((axis, coordinate) =>
        <label key={axis}>{axis} (m)
          <input type="number" step="any" value={item.coords[coordinate]} disabled={busy}
            onChange={event => edit(i, { coords: item.coords.map((value, j) => coordinate === j ? event.target.value : value) })} />
        </label>)}
      <label>{t("registrationMeasurementSha")}
        <input value={item.sha} maxLength={64} disabled={busy} spellCheck={false}
          onChange={event => edit(i, { sha: event.target.value })} />
      </label>
      <button disabled={busy || controls.length <= 4} onClick={() => change(controls.filter((_, j) => i !== j))}>{t("registrationRemove")}</button>
    </div>)}
    <button disabled={busy || controls.length >= 128} onClick={() => change([...controls, makeControl("")])}>{t("registrationAdd")}</button>
  </fieldset>;
}

function Editor({ resultPath, mapRef, request, t, renderPreview }: Props) {
  const [source, setSource] = useState<MapRecord>();
  const [targets, setTargets] = useState<Summary[]>();
  const [failed, setFailed] = useState(false);
  const [targetKey, setTargetKey] = useState("");
  const [fit, setFit] = useState(() => initialControls("fit"));
  const [check, setCheck] = useState(() => initialControls("check"));
  const [fitError, setFitError] = useState("0.05");
  const [checkError, setCheckError] = useState("0.10");
  const [busy, setBusy] = useState(false);
  const [computeFailed, setComputeFailed] = useState(false);
  const [result, setResult] = useState<{ body: Submission; value: Fit }>();
  const [download, setDownload] = useState<string>();
  const [showMaps, setShowMaps] = useState(false);
  const active = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const options = { method: "GET", signal: controller.signal, cache: "no-store", redirect: "error" } as const;
    setFailed(false);
    setSource(undefined);
    setTargets(undefined);
    setTargetKey("");
    setResult(undefined);
    setBusy(false);
    setComputeFailed(false);
    Promise.all([
      request<MapRecord>(resultPath + "/preview", options),
      request<{maps: Summary[]}>(api + "/maps", options),
    ]).then(([record, catalogue]) => {
      const document = record?.document;
      if (!document || record.sha256 !== mapRef.sha256 || document.map_id !== mapRef.map_id ||
        document.revision !== mapRef.revision || document.status !== "pending" ||
        document.frame?.unit !== "m" || document.frame.handedness !== "right" ||
        !identifier.test(document.frame.id) || !Array.isArray(catalogue.maps)) throw new Error("registration_map");
      if (!controller.signal.aborted) {
        setSource(record);
        setTargets(catalogue.maps.filter(map => validSummary(map) && sameRoom(document, map)));
      }
    }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => { controller.abort(); active.current?.abort(); active.current = null; };
  }, [request, resultPath, mapRef.map_id, mapRef.revision, mapRef.sha256]);

  useEffect(() => {
    if (!result) { setDownload(undefined); return; }
    const url = URL.createObjectURL(new Blob([JSON.stringify({ request: result.body, result: result.value }, null, 2)], { type: "application/json" }));
    setDownload(url);
    return () => URL.revokeObjectURL(url);
  }, [result]);

  const target = targets?.find(map => keyOf(map) === targetKey);
  const all = [...fit, ...check];
  const pairs = all.map(item => ({
    point_id: item.pointId, source_xyz: item.coords.slice(0, 3).map(Number),
    target_xyz: item.coords.slice(3).map(Number), measurement_sha256: item.sha,
  }));
  const unique = (values: unknown[]) => new Set(values.map(value => JSON.stringify(value))).size === values.length;
  const valid = Boolean(source && target &&
    all.every(item => identifier.test(item.pointId) && sha.test(item.sha) &&
      item.coords.every(value => value.trim() && Number.isFinite(Number(value)) && Math.abs(Number(value)) <= 1e9)) &&
    unique(pairs.map(item => item.point_id)) && unique(pairs.map(item => item.source_xyz)) &&
    unique(pairs.map(item => item.target_xyz)) &&
    [fitError, checkError].every(value => Number(value) > 0 && Number(value) <= 10));

  function resetResult() { setResult(undefined); setComputeFailed(false); }
  async function submit() {
    if (!valid || !source || !target || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    resetResult();
    setBusy(true);
    const body: Submission = {
      version: 1,
      source: { ...mapRef, frame_id: source.document.frame.id, unit: "m", metric_verified: false },
      target: { map_id: target.map_id, revision: target.revision, sha256: target.sha256, frame_id: target.frame.id, unit: "m", metric_verified: true },
      fit: pairs.slice(0, fit.length), check: pairs.slice(fit.length),
      max_fit_error_m: Number(fitError), max_check_error_m: Number(checkError),
    };
    try {
      const value = await request<Fit>(resultPath + "/registration/preview", {
        method: "POST", signal: controller.signal, redirect: "error", cache: "no-store",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      if (!validFit(value, body)) throw new Error("registration_result");
      if (!controller.signal.aborted) setResult({ body, value });
    } catch { if (!controller.signal.aborted) setComputeFailed(true); }
    finally {
      if (active.current === controller) { active.current = null; setBusy(false); }
    }
  }
  return <section className={styles.scanPane}>
    <p>{t("registrationSpatialHelp")}</p>
    {failed && <p role="alert">{t("mapReadFailed")}</p>}
    {!source && !failed && <p role="status">{t("loading")}</p>}
    {source && <p>{t("registrationSourceMap")} {source.document.map_id} / {source.document.revision}
      {" · "}{source.document.frame.axes.join(" / ")}</p>}
    {targets?.length === 0 && <p role="status">{t("registrationSpatialNoTarget")}</p>}
    {Boolean(targets?.length) && <label>{t("registrationTargetMap")}
      <select value={targetKey} disabled={busy} onChange={event => {
        setTargetKey(event.target.value); setFit(initialControls("fit")); setCheck(initialControls("check")); resetResult();
      }}>
        <option value="">—</option>
        {targets?.map(map => <option key={keyOf(map)} value={keyOf(map)}>
          {map.map_id} / {map.revision} · {map.frame.axes.join(" / ")}
        </option>)}
      </select>
    </label>}
    {target && <>
      {renderPreview && <details onToggle={event => setShowMaps(event.currentTarget.open)}>
        <summary>{t("scanPreview")}</summary>
        {showMaps && <div className={styles.scanWorkspace}>
          <section><h4>{t("registrationSourceMap")}</h4>
            {renderPreview(resultPath + "/preview", mapRef)}
          </section>
          <section><h4>{t("registrationTargetMap")}</h4>
            {renderPreview(api + "/maps/" + encodeURIComponent(target.map_id) + "/" + encodeURIComponent(target.revision), {
              map_id: target.map_id, revision: target.revision, sha256: target.sha256,
            })}
          </section>
        </div>}
      </details>}
      <Controls group="FIT" controls={fit} change={items => { setFit(items); resetResult(); }} t={t} busy={busy} />
      <Controls group="CHECK" controls={check} change={items => { setCheck(items); resetResult(); }} t={t} busy={busy} />
      <div className={styles.scanActions}>
        <label>FIT max (m) <input type="number" min="0.001" max="10" step="0.001" value={fitError} disabled={busy}
          onChange={event => { setFitError(event.target.value); resetResult(); }} /></label>
        <label>CHECK max (m) <input type="number" min="0.001" max="10" step="0.001" value={checkError} disabled={busy}
          onChange={event => { setCheckError(event.target.value); resetResult(); }} /></label>
        <button disabled={!valid || busy} onClick={() => void submit()}>{t("registrationCompute")}</button>
      </div>
      {!valid && <p>{t("registrationControlsInvalid")}</p>}
    </>}
    {busy && <p role="status">{t("scanBusy")}</p>}
    {computeFailed && <p role="alert">{t("registrationError")}</p>}
    {result && <div className={styles.scanSource} data-spatial-registration-status={result.value.status}>
      <h4>{t("registrationResult")} · {result.value.status} · {result.value.reason}</h4>
      <p>{t("registrationTransform")}</p>
      {result.value.rotation && <pre>{result.value.rotation.map(row => row.map(n => n.toFixed(5)).join(" ")).join("\n")}</pre>}
      {result.value.translation_m && <p>XYZ (m) {result.value.translation_m.map(n => n.toFixed(5)).join(" / ")}</p>}
      {(["fit", "check"] as const).map(group => result.value[group] && <div key={group}>
        <strong>{group.toUpperCase()}</strong>
        <p>max {result.value[group]?.max_m.toFixed(4)} m · median {result.value[group]?.median_m.toFixed(4)} m</p>
        <ul>{result.value[group]?.residuals_m.map((value, i) => <li key={i}>{result.body[group][i].point_id} · {value.toFixed(4)} m</li>)}</ul>
      </div>)}
      <p>SHA-256 {result.value.request_sha256}</p>
      {download && <a className={styles.registrationDownload} href={download} download="capture-registration.json">{t("registrationDownload")}</a>}
    </div>}
  </section>;
}

export function CaptureRegistration(props: Props) {
  const [open, setOpen] = useState(false);
  return <details onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>{props.t("registrationSpatialTitle")}</summary>
    {open && <Editor {...props} />}
  </details>;
}
