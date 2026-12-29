import { useEffect, useRef, useState } from "react";
import { api, type Transport } from "./stream";
import { type Translate } from "./messages";
import styles from "./vision.module.css";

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
export function SpatialRegistration({ request, t }: Readonly<{ request: Transport["request"]; t: Translate }>) {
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
  async function submit() {
    if (!file || controller.current) return;
    if (!file.size || file.size > 256 * 1024) { setResult({ request, busy: false, failed: true }); return; }
    const operation = new AbortController();
    controller.current = operation;
    setResult({ request, busy: true });
    try {
      const value = await request<Result>(api + "/maps/registration", {
        method: "POST", redirect: "error", signal: operation.signal,
        body: file, headers: { "Content-Type": "application/json" },
      });
      if (!validResult(value)) throw new Error("invalid_registration_result");
      if (!operation.signal.aborted) setResult({ request, busy: false, value });
    } catch { if (!operation.signal.aborted) setResult({ request, busy: false, failed: true }); }
    finally { if (controller.current === operation) controller.current = null; }
  }
  return <section className={styles.scanPane}>
    <p>{t("registrationIntro")}</p>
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
