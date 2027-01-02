import { useMemo, useRef, useState } from "react";
import { Layers } from "lucide-react";
import { type Translate } from "./messages";
import { MAX_REPLAY_FILE_BYTES, parseActiveReplay, type ReplayPreview } from "./active-replay-data";
import { OrbitPreview } from "./spatial-orbit";
import styles from "./vision.module.css";

type FileResult = { loadId: number; name: string; preview: ReplayPreview };

function ReplayContent({ result, t }: Readonly<{ result: FileResult; t: Translate }>) {
  const { preview } = result;
  const guide = useMemo(() => preview.roi ? {
    minimum: preview.roi.minimum,
    maximum: preview.roi.maximum,
    label: t("replayRoiGuide"),
  } : undefined, [preview.roi, t]);
  const layerStyles = useMemo(() => ({
    "static-depth": { label: t("replayStatic"), color: "#50e0c3" },
    "uncertain-depth": { label: t("replayUncertain"), color: "#f7ad82" },
  }), [t]);
  return <div className={styles.mapPreview} data-active-replay="ready">
    <div className={styles.mapDetails}>
      <span>{t("mapSource")} <b>{result.name}</b></span>
      <span>{t("mapQualification")} <b>{t("mapPending")}</b></span>
      <span>{t("mapFrame")} <b>{preview.frame.id} / {preview.revision}</b></span>
      <span>{t("mapAxes")} <b>{preview.frame.axes.join(" / ")}</b></span>
      <span>{t("mapUnit")} <b>m</b></span>
      <span>{t("replayVoxelSize")} <b>{preview.voxelSize} m</b></span>
    </div>
    <div className={styles.mapDetails}>
      <span>{t("replayAccepted")} <b data-replay-count="accepted">{preview.accepted}</b></span>
      <span>{t("replayRejected")} <b data-replay-count="rejected">{preview.rejected}</b></span>
      <span>{t("replayRetries")} <b data-replay-count="retry">{preview.retries}</b></span>
      <span>{t("replayStatic")} <b data-replay-count="static">{preview.staticCount}</b></span>
      <span>{t("replayUncertain")} <b data-replay-count="uncertain">{preview.uncertainCount}</b></span>
    </div>
    <p>{t("replayUnknown")}</p>
    {preview.roi && <div className={styles.mapDetails} data-replay-roi>
      <b>{t("replayRoi")}</b>
      <span>[{preview.roi.minimum.join(", ")}] → [{preview.roi.maximum.join(", ")}] m</span>
      <span>{t("replayStatic")} <b data-replay-roi-count="static">{preview.roi.staticCount}</b></span>
      <span>{t("replayUncertain")} <b data-replay-roi-count="uncertain">{preview.roi.uncertainCount}</b></span>
    </div>}
    {!preview.layers.length && <p role="status">{t("replayEmpty")}</p>}
    {(preview.layers.length > 0 || guide) && <OrbitPreview layers={preview.layers} frame={preview.frame}
      guide={guide} layerStyles={layerStyles} t={t} />}
    {preview.reasons.length > 0 && <div className={styles.mapDetails}>
      <b>{t("replayRejectionReasons")}</b>
      {preview.reasons.map(([reason, count]) => <span key={reason}><code>{reason}</code> · {count}</span>)}
    </div>}
  </div>;
}

function ReplayFile({ t }: Readonly<{ t: Translate }>) {
  const next = useRef(0);
  const [result, setResult] = useState<FileResult>();
  const [error, setError] = useState(false);
  const [loading, setLoading] = useState(false);
  async function load(file: File) {
    const current = ++next.current;
    setResult(undefined);
    setError(false);
    setLoading(true);
    try {
      if (!file.size || file.size > MAX_REPLAY_FILE_BYTES) throw new Error("file_size");
      const preview = parseActiveReplay(JSON.parse(await file.text()));
      if (current === next.current) setResult({ loadId: current, name: file.name, preview });
    } catch {
      if (current === next.current) setError(true);
    } finally {
      if (current === next.current) setLoading(false);
    }
  }
  function clear() {
    next.current++;
    setResult(undefined);
    setError(false);
    setLoading(false);
  }
  return <div className={styles.scanPane}>
    <p>{t("replayIntro")}</p>
    <label className={styles.scanFile}>{t("replayFile")}
      <input type="file" accept=".json,application/json" aria-label={t("replayFile")} onChange={event => {
        const file = event.currentTarget.files?.[0];
        event.currentTarget.value = "";
        if (file) void load(file);
      }} />
    </label>
    <div className={styles.scanActions}>
      <button onClick={clear} disabled={!result && !loading && !error}>{t("replayClear")}</button>
    </div>
    {loading && <p role="status">{t("loading")}</p>}
    {error && <p role="alert" data-active-replay="invalid">{t("replayInvalid")}</p>}
    {result && <ReplayContent key={result.loadId} result={result} t={t} />}
  </div>;
}

export function ActiveReplayPreview({ t, expanded }: Readonly<{ t: Translate; expanded?: boolean }>) {
  const [open, setOpen] = useState(expanded ?? false);
  return <details className={styles.sources} open={expanded} onToggle={event => setOpen(event.currentTarget.open)}>
    <summary><span className={styles.mapTitle}><Layers size={18}/>{t("replayTitle")}</span></summary>
    {open && <ReplayFile t={t} />}
  </details>;
}
