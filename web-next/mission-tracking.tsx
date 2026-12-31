import { useEffect, useRef, useState } from "react";
import type { Translate } from "./messages";
import { api, type Frame, type FrameRef, type Transport } from "./stream";
import type { Robot } from "./mission-draft";
import styles from "./mission-preview.module.css";

export type Crop = { x: number; y: number; width: number; height: number };
export type Reference = { gallery?: { frame: Frame; box: Crop }[]; frame: Frame; box?: Crop; area?: Crop; seed?: Crop };
type Result = {
  mode: "advisory"; frame_ref: FrameRef; scope: string;
  recognition: null | {
    status: "matched" | "weak_reference" | "ambiguous" | "lost";
    view_index?: number | null; bbox: number[] | null; stable: boolean; score: number; consecutive: number;
  };
  floor: null | { grid: string[]; status: "tracking" | "view_changed" | "unknown"; reason: string };
};
type Props = {
  robot: Robot; t: Translate; current: Reference; frames: () => Frame[]; request: Transport["request"];
};
const lifetime = 2500;

export function eligible(frame: Frame, source: string) {
  const ref = frame.frame_ref;
  return ref && frame.source_id === source && ref.source_id === source &&
    ref.modality === "rgb" && ref.sequence === frame.sequence && ref.session_id === frame.session_id &&
    ref.captured_ms === frame.captured_ms && ref.width === frame.width && ref.height === frame.height &&
    /^[a-f0-9]{64}$/.test(ref.sha256) && /^data:image\/(jpeg|png);base64,/.test(frame.images.rgb ?? "");
}

// A native camera can restart without changing the enclosing preview session.
function sameNative(a: unknown, b: unknown, exact: boolean) {
  if (a == null || b == null) return a == null && b == null;
  if (typeof a !== "object" || typeof b !== "object") return false;
  const keys = ["camera_session", "transport_epoch", "pipeline_revision"];
  if (exact) keys.push("frame_id", "sequence", "sha256");
  return keys.every(key => Object.hasOwn(a, key) && Object.hasOwn(b, key) && Reflect.get(a, key) === Reflect.get(b, key));
}

function sameFrame(a: FrameRef, b: FrameRef, exact = false) {
  return a.source_id === b.source_id && a.device_id === b.device_id && a.session_id === b.session_id &&
    a.epoch === b.epoch && (a.transport_epoch ?? null) === (b.transport_epoch ?? null) &&
    a.modality === b.modality && a.width === b.width && a.height === b.height &&
    sameNative(a.source_frame, b.source_frame, exact) &&
    (!exact || (a.sha256 === b.sha256 && a.sequence === b.sequence && a.captured_ms === b.captured_ms));
}

function exposure(frame: Frame) {
  return { frame_ref: frame.frame_ref, rgb: frame.images.rgb!.split(",")[1] };
}
function bounds(crop?: Crop) {
  return crop && [crop.x, crop.y, crop.x + crop.width, crop.y + crop.height];
}

const colors = { ".": "#00bf89", "#": "#fa453d", "?": "#778394" };
const labels = { lost: "trackLost", ambiguous: "trackMultiple", weak_reference: "trackWeak", matched: "trackCandidate" } as const;

function Overlay({ frame, result, area, t }: Readonly<{ frame: Frame; result: Result; area?: Crop; t: Translate }>) {
  const { floor, recognition } = result;
  const box = recognition?.bbox;
  const cells = floor?.grid.join("") ?? "";
  return <>
    <strong>#{frame.sequence} {recognition && <>· {t(recognition.stable ? "trackStable" : labels[recognition.status])}
      {box && <> · {t("trackSimilarity")} {Math.round(recognition.score * 100)}% · ×{recognition.consecutive}
        {recognition.view_index != null && <> · {t("trackView")} {recognition.view_index + 1}</>}</>}</>}</strong>
    <svg className={styles.liveMap} aria-label={t("trackLive")} role="img" viewBox={`0 0 ${frame.width} ${frame.height}`}>
      <image href={frame.images.rgb} width={frame.width} height={frame.height}/>
      {area && floor?.grid.map((row, y) => [...row].map((cell, x) =>
        <rect key={y*11+x} x={area.x+x*area.width/11} y={area.y+y*area.height/7}
          width={area.width/11} height={area.height/7} fill={colors[cell as keyof typeof colors]}
          fillOpacity=".45" stroke="#fff9" strokeWidth=".7" vectorEffect="non-scaling-stroke"/>))}
      {box && <rect x={box[0]} y={box[1]} width={box[2]-box[0]} height={box[3]-box[1]}
        fill="none" stroke="#ffbf78" strokeWidth="3" vectorEffect="non-scaling-stroke"/>}
    </svg>
    {floor && <div className={styles.row}>
      {([".", "#", "?"] as const).map((mark, i) => <span key={mark}>
        <b style={{color: colors[mark]}}>■</b> {t((["trackFree", "trackBlocked", "trackUnknown"] as const)[i])} {cells.split(mark).length-1}
      </span>)}
      {floor.status !== "tracking" && <strong>{t(floor.status === "view_changed" ? "trackMoved" : "trackPoor")}</strong>}
    </div>}
  </>;
}

export function MissionTracking({ robot, t, current, frames, request }: Readonly<Props>) {
  const [active, setActive] = useState(false);
  const [sample, setSample] = useState<{ frame: Frame; result: Result }>();
  const [failed, setFailed] = useState(false);
  const element = useRef<HTMLDivElement>(null);
  const transport = useRef({ frames, request });
  useEffect(() => { transport.current = { frames, request }; }, [frames, request]);

  useEffect(() => {
    if (!active) return;
    const { frame, box, area, seed } = current;
    const origin = frame.frame_ref!;
    const gallery = current.gallery?.map(v => ({ ...exposure(v.frame), bbox: bounds(v.box) }));
    let previous: Result | undefined;
    let last = transport.current.frames().find(f => eligible(f, frame.source_id))?.frame_ref ?? origin;
    let pending: AbortController | undefined;
    let disposed = false;
    let shownAt = 0;
    const panel = element.current?.closest("details");
    const stop = () => {
      pending?.abort();
      previous = undefined;
      setActive(false);
      setSample(undefined);
    };
    function liveFrame() {
      const candidates = transport.current.frames().filter(f => eligible(f, frame.source_id));
      if (candidates.length === 1 && sameFrame(candidates[0].frame_ref!, origin)) return candidates[0];
      setFailed(true);
      stop();
    }
    const check = () => { if (document.hidden || !panel?.open || panel.closest("[hidden]")) stop(); };
    async function tick() {
      if (document.hidden || !panel?.open || panel.closest("[hidden]")) return stop();
      const now = performance.now();
      if (shownAt && now - shownAt > lifetime) {
        setSample(undefined);
        previous = undefined;
        shownAt = 0;
      }
      const next = liveFrame();
      if (!next || pending) return;
      const ref = next.frame_ref!;
      if (gallery?.some(v => v.frame_ref?.sha256 === ref.sha256)) return;
      if (ref.sequence <= last.sequence || ref.captured_ms <= last.captured_ms ||
          ref.sha256 === last.sha256 || ref.sha256 === origin.sha256 || ref.sha256 === previous?.frame_ref.sha256) return;
      last = ref;
      const controller = new AbortController();
      pending = controller;
      const timeout = window.setTimeout(() => controller.abort(), lifetime);
      try {
        const result = await transport.current.request<Result>(api + "/missions/track", {
          method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
          body: JSON.stringify({ robot, reference: exposure(frame), current: exposure(next),
            bbox: bounds(box), gallery, area: bounds(area), seed: bounds(seed), previous }),
        });
        if (disposed || controller.signal.aborted || performance.now() - now > lifetime) return;
        // The stream may have been closed or replaced while analysis was in flight.
        if (!liveFrame()) return;
        if (result.mode !== "advisory" || !sameFrame(result.frame_ref, ref, true))
          throw new Error("frame_mismatch");
        previous = result;
        shownAt = now;
        setFailed(false);
        setSample({ result, frame: next });
      } catch (error) {
        if (disposed) return;
        previous = undefined;
        setSample(undefined);
        setFailed(true);
        if ((error as {status?: number})?.status === 422) stop();
      } finally {
        window.clearTimeout(timeout);
        pending = undefined;
      }
    }
    const timer = window.setInterval(() => void tick(), 380);
    panel?.addEventListener("toggle", check);
    document.addEventListener("visibilitychange", check);
    return () => {
      disposed = true;
      window.clearInterval(timer);
      pending?.abort();
      panel?.removeEventListener("toggle", check);
      document.removeEventListener("visibilitychange", check);
    };
  }, [active, current, robot]);

  return <div ref={element} className={styles.tracker}>
    <small>{t("trackPrivacy")}</small>
    <button type="button" onClick={() => { setSample(undefined); setFailed(false); setActive(!active); }}>
      {t(active ? "trackStop" : "trackStart")}
    </button>
    {failed ? <span role="alert">{t("trackFailed")}</span> : active && !sample && <span>{t("trackWaiting")}</span>}
    {active && sample && <Overlay {...sample} area={current.area} t={t}/>}
  </div>;
}
