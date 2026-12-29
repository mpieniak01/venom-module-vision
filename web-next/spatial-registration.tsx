import { useEffect, useRef, useState } from "react";
import { api, type Transport } from "./stream";
import { type Translate } from "./messages";
import styles from "./vision.module.css";
import type { Summary } from "./spatial-maps";

type Control = { point_id: string; coords: string[] };
const keyOf = (map: Summary) => JSON.stringify([map.map_id, map.revision, map.sha256]);
const qualified = (map: Summary) => map.status === "validated" && map.frame.unit === "m" && map.frame.handedness === "right";
const basis = (map: Summary) => ({
  map_id: map.map_id, revision: map.revision, frame_id: map.frame.id, sha256: map.sha256,
  unit: map.frame.unit, metric_verified: qualified(map),
});
function initialControls(prefix: string, count: number): Control[] {
  return Array.from({ length: count }, (_, index) => ({ point_id: prefix + (index + 1), coords: ["", "", "", ""] }));
}

function ControlEditor({ group, controls, onChange, t, busy }: Readonly<{
  group: string; controls: Control[]; onChange: (items: Control[]) => void; t: Translate; busy: boolean;
}>) {
  const minimum = group === "FIT" ? 4 : 3;
  return <fieldset className={styles.scanPane}>
    <legend>{group}</legend>
    {controls.map((control, index) => <div key={index} className={styles.registrationControl}>
      <label>{t("registrationPoint")} {index + 1}<input value={control.point_id} maxLength={128} disabled={busy}
        onChange={event => onChange(controls.map((item, i) => i === index ? {...item, point_id: event.target.value} : item))} /></label>
      {["source x", "source y", "target x", "target y"].map((axis, coordinate) =>
        <label key={axis}>{axis}<input type="number" step="any" value={control.coords[coordinate]} disabled={busy}
          onChange={event => onChange(controls.map((item, i) => i === index ? {
            ...item, coords: item.coords.map((value, j) => j === coordinate ? event.target.value : value),
          } : item))} /></label>)}
      <button disabled={busy || controls.length <= minimum} onClick={() => onChange(controls.filter((_, i) => i !== index))}>{t("registrationRemove")}</button>
    </div>)}
    <button disabled={busy || controls.length >= 128} onClick={() => onChange([...controls, { point_id: "", coords: ["", "", "", ""] }])}>{t("registrationAdd")}</button>
  </fieldset>;
}

function RegistrationEditor({ request, t, validateMap, renderMap, busy, onSubmit }: Readonly<{
  request: Transport["request"]; t: Translate; validateMap: (map: Summary) => boolean;
  renderMap: (map: Summary) => React.ReactNode; busy: boolean; onSubmit: (body: Blob) => void;
}>) {
  const [maps, setMaps] = useState<Summary[]>();
  const [failed, setFailed] = useState(false);
  const [sourceKey, setSourceKey] = useState("");
  const [targetKey, setTargetKey] = useState("");
  const [fit, setFit] = useState(() => initialControls("fit", 4));
  const [check, setCheck] = useState(() => initialControls("check", 3));
  const [fitError, setFitError] = useState("0.05");
  const [checkError, setCheckError] = useState("0.10");
  const source = maps?.find(map => keyOf(map) === sourceKey);
  const target = maps?.find(map => keyOf(map) === targetKey);
  useEffect(() => {
    const controller = new AbortController();
    request<{maps: Summary[]}>(api + "/maps", {method: "GET", signal: controller.signal, cache: "no-store", redirect: "error"})
      .then(result => {
        if (!Array.isArray(result.maps) || !result.maps.every(validateMap)) throw new Error("map_catalog");
        if (!controller.signal.aborted) setMaps(result.maps.filter(map => map.status !== "invalid" && map.frame.unit !== "unknown"));
      }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [request, validateMap]);
  const all = [...fit, ...check];
  const pairs = all.map(control => ({
    point_id: control.point_id, source_xy: control.coords.slice(0, 2).map(Number), target_xy: control.coords.slice(2).map(Number),
  }));
  const unique = (values: unknown[]) => new Set(values.map(value => JSON.stringify(value))).size === values.length;
  const valid = Boolean(source && target && sourceKey !== targetKey && qualified(target)
    && all.every(control => /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(control.point_id)
      && control.coords.every(value => value.trim() && Number.isFinite(Number(value)) && Math.abs(Number(value)) <= 1e9))
    && unique(pairs.map(item => item.point_id)) && unique(pairs.map(item => item.source_xy)) && unique(pairs.map(item => item.target_xy))
    && [fitError, checkError].every(value => Number(value) > 0 && Number(value) <= 10));
  function submit() {
    if (!source || !target || !valid) return;
    onSubmit(new Blob([JSON.stringify({ version: 1, source: basis(source), target: basis(target),
      fit: pairs.slice(0, fit.length), check: pairs.slice(fit.length),
      max_fit_error_m: Number(fitError), max_check_error_m: Number(checkError) })], {type: "application/json"}));
  }
  return <section className={styles.scanPane}>
    {failed && <p role="alert">{t("mapReadFailed")}</p>}
    {!maps && !failed && <p role="status">{t("loading")}</p>}
    <p>{t("registrationPointHelp")}</p>
    <div className={styles.scanWorkspace}>
      {([{label: "registrationSourceMap", value: sourceKey, change: setSourceKey, map: source, options: maps},
        {label: "registrationTargetMap", value: targetKey, change: setTargetKey, map: target, options: maps?.filter(qualified)}] as const).map(item =>
        <section key={item.label} className={styles.scanPreviewPanel}>
          <label>{t(item.label)} <select value={item.value} disabled={busy} onChange={event => {
            item.change(event.target.value); setFit(initialControls("fit", 4)); setCheck(initialControls("check", 3));
          }}><option value="">—</option>
            {item.options?.map(map => <option key={keyOf(map)} value={keyOf(map)}>{map.map_id} / {map.revision} · {map.frame.unit}</option>)}
          </select></label>
          {item.map && renderMap(item.map)}
        </section>)}
    </div>
    <ControlEditor group="FIT" controls={fit} onChange={setFit} busy={busy} t={t} />
    <ControlEditor group="CHECK" controls={check} onChange={setCheck} busy={busy} t={t} />
    <div className={styles.scanActions}>
      <label>FIT max (m) <input type="number" min="0.001" max="10" step="0.001" value={fitError} disabled={busy} onChange={event => setFitError(event.target.value)} /></label>
      <label>CHECK max (m) <input type="number" min="0.001" max="10" step="0.001" value={checkError} disabled={busy} onChange={event => setCheckError(event.target.value)} /></label>
    </div>
    {!valid && <p>{t("registrationControlsInvalid")}</p>}
    <button disabled={busy || !valid} onClick={submit}>{t("registrationCompute")}</button>
  </section>;
}

const contract = {
  version: 1,
  source: { map_id: "source-id", revision: "r1", frame_id: "source-frame", sha256: "<64 hex>", unit: "m|cell", metric_verified: false },
  target: { map_id: "target-id", revision: "r1", frame_id: "target-frame", sha256: "<64 hex>", unit: "m", metric_verified: true },
  fit: [{ point_id: "<4–128 unique controls>", source_xy: [0, 0], target_xy: [0, 0] }],
  check: [{ point_id: "<3–128 independent controls>", source_xy: [0, 0], target_xy: [0, 0] }],
  max_fit_error_m: 0.05, max_check_error_m: 0.1,
};
type Diagnostics = { residuals_m: number[]; median_m: number; max_m: number };
type Result = {
  version: 1; status: "pending" | "validated" | "invalid"; reason: string; method: string;
  request_sha256: string; rotation: number[][] | null; translation_m: number[] | null; scale: number | null;
  fit: Diagnostics | null; check: Diagnostics | null;
};
function validResult(value: Result): boolean {
  const numeric = (item: unknown) => typeof item === "number" && Number.isFinite(item);
  const pair = (item: unknown) => Array.isArray(item) && item.length === 2 && item.every(numeric);
  const diagnostics = (item: Diagnostics | null) => item === null || (item && numeric(item.median_m)
    && numeric(item.max_m) && Array.isArray(item.residuals_m) && item.residuals_m.length <= 128 && item.residuals_m.every(numeric));
  return Boolean(value && value.version === 1 && ["pending", "validated", "invalid"].includes(value.status)
    && ["independent_metric_controls", "metric_basis_unverified", "residual_threshold_exceeded", "degenerate_controls", "reflection_detected"].includes(value.reason)
    && ["se2", "sim2_diagnostic"].includes(value.method) && /^[a-f0-9]{64}$/.test(value.request_sha256)
    && (value.rotation === null || (Array.isArray(value.rotation) && value.rotation.length === 2 && value.rotation.every(pair)))
    && (value.translation_m === null || pair(value.translation_m))
    && (value.scale === null || numeric(value.scale)) && diagnostics(value.fit) && diagnostics(value.check));
}
export function SpatialRegistration({ request, t, validateMap, renderMap }: Readonly<{
  request: Transport["request"]; t: Translate; validateMap: (map: Summary) => boolean; renderMap: (map: Summary) => React.ReactNode;
}>) {
  const [editor, setEditor] = useState(false);
  const [file, setFile] = useState<File>();
  const [result, setResult] = useState<{ request: typeof request; busy: boolean; failed?: boolean; value?: Result }>();
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => { controller.current?.abort(); controller.current = null; }, [request]);
  const current = result?.request === request ? result : undefined;
  const [download, setDownload] = useState<{ value: Result; url: string }>();
  useEffect(() => {
    if (!current?.value) return;
    const value = current.value;
    const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
    setDownload({ value, url });
    return () => URL.revokeObjectURL(url);
  }, [current?.value]);
  async function submit(body: Blob | undefined = file) {
    if (!body || controller.current) return;
    if (!body.size || body.size > 256 * 1024) { setResult({ request, busy: false, failed: true }); return; }
    const operation = new AbortController();
    controller.current = operation;
    setResult({ request, busy: true });
    try {
      const value = await request<Result>(api + "/maps/registration", {
        method: "POST", redirect: "error", signal: operation.signal,
        body, headers: { "Content-Type": "application/json" },
      });
      if (!validResult(value)) throw new Error("invalid_registration_result");
      if (!operation.signal.aborted) setResult({ request, busy: false, value });
    } catch { if (!operation.signal.aborted) setResult({ request, busy: false, failed: true }); }
    finally { if (controller.current === operation) controller.current = null; }
  }
  return <section className={styles.scanPane}>
    <p>{t("registrationIntro")}</p>
    <details onToggle={event => setEditor(event.currentTarget.open)}>
      <summary>{t("registrationEditor")}</summary>
      {editor && <RegistrationEditor request={request} t={t} validateMap={validateMap} renderMap={renderMap}
        busy={Boolean(current?.busy)} onSubmit={body => void submit(body)} />}
    </details>
    <details><summary>{t("registrationContract")}</summary><pre>{JSON.stringify(contract, null, 2)}</pre></details>
    <label className={styles.scanFile}>{t("registrationFile")} <input type="file" accept=".json,application/json" disabled={current?.busy}
      onChange={event => { setFile(event.target.files?.[0]); setResult(undefined); }} /></label>
    <button disabled={!file || current?.busy} onClick={() => void submit()}>{t("registrationCompute")}</button>
    {current?.busy && <p role="status">{t("scanBusy")}</p>}
    {current?.failed && <p role="alert">{t("registrationError")}</p>}
    {current?.value && <div className={styles.scanSource} data-registration-status={current.value.status}>
      <h3>{t("registrationResult")}</h3>
      <p>{t("mapQualification")} {current.value.status} · {current.value.reason} · {current.value.method}</p>
      <p>SHA-256 {current.value.request_sha256}</p>
      <h3>{t("registrationTransform")}</h3>
      <pre>{JSON.stringify({ rotation: current.value.rotation, translation_m: current.value.translation_m, scale: current.value.scale }, null, 2)}</pre>
      {download?.value === current.value && <a className={styles.registrationDownload} href={download.url}
        download={"registration-" + current.value.request_sha256 + ".json"}>{t("registrationDownload")}</a>}
      <h3>{t("registrationDiagnostics")}</h3>
      <pre>{JSON.stringify({ fit: current.value.fit, check: current.value.check }, null, 2)}</pre>
    </div>}
  </section>;
}
