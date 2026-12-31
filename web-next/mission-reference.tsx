import { useState } from "react";
import type { Translate } from "./messages";
import { eligible, MissionTracking, type Reference } from "./mission-tracking";
import type { Frame, Transport } from "./stream";
import type { Point, Robot } from "./mission-draft";
import styles from "./mission-preview.module.css";

const tools = { box: "trackObject", area: "trackArea", seed: "trackSeed" } as const;
type Tool = keyof typeof tools;
type Props = {
  find: boolean; pending: boolean; request: Transport["request"]; robot: Robot; t: Translate; current?: Reference; frames: () => Frame[];
  change: (reference?: Reference, selection?: string) => void;
};

// A reference is a frozen image, never an observation of the current target location.
export function MissionReference({ robot, t, current, frames, change, find, pending, request }: Readonly<Props>) {
  const [tool, setTool] = useState<Tool>(find ? "box" : "area");
  const [invalid, setInvalid] = useState<string>();
  const [cursor, setCursor] = useState<Point>();
  const [corner, setCorner] = useState<Point>();
  const [missing, setMissing] = useState(false);
  const [extra, setExtra] = useState<Frame>();
  const editing = extra ?? current?.frame;
  const gallery = current?.gallery ?? [];
  const views = current?.box ? [{ frame: current.frame, box: current.box }, ...gallery] : [];
  const local = robot === "rider-pi" ? "rider" : "loona";
  function capture(source: string, additional = false) {
    const candidates = frames().filter(f => eligible(f, source));
    // Do not guess which device or session to use when multiple feeds are open.
    const duplicate = additional && views.some(v => v.frame.frame_ref?.sha256 === candidates[0]?.frame_ref?.sha256);
    setMissing(candidates.length !== 1 || duplicate);
    if (candidates.length !== 1 || duplicate) return;
    select(find ? "box" : "area");
    setExtra(additional ? candidates[0] : undefined);
    if (additional) return;
    change({ frame: candidates[0] });
  }

  function select(next: Tool) {
    setTool(next);
    setInvalid(undefined);
    setCorner(undefined);
  }
  function update(next: Reference) {
    const { frame, box } = next;
    change(next, box && ["roi", frame.frame_ref?.sha256, box.x, box.y, box.width, box.height].join("."));
  }
  function pick(event: React.MouseEvent<HTMLButtonElement>) {
    if (!current || !editing) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const { x, y } = event.detail === 0 && cursor ? cursor : {
      x: Math.round(editing.width * (event.clientX - rect.left) / rect.width),
      y: Math.round(editing.height * (event.clientY - rect.top) / rect.height),
    };
    if (x < 0 || y < 0 || x > editing.width || y > editing.height) return;
    setCursor({ x, y });
    if (!corner) {
      setInvalid(undefined);
      if (!extra) update({ ...current, [tool]: undefined, ...(tool === "box" ? { gallery: undefined } : {}), ...(tool === "area" ? { seed: undefined } : {}) });
      setCorner({ x, y });
      return;
    }
    const box = { x: Math.min(x, corner.x), y: Math.min(y, corner.y),
      width: Math.abs(x - corner.x), height: Math.abs(y - corner.y) };
    setCorner(undefined);
    const a = current.area;
    if (!box.width || !box.height ||
        (tool === "box" && (box.width < 20 || box.height < 20)) ||
        (tool === "area" && (box.width < 88 || box.height < 56)) ||
        (tool === "seed" && (!a || box.width < 8 || box.height < 8 || box.x < a.x || box.y < a.y ||
          box.x + box.width > a.x + a.width || box.y + box.height > a.y + a.height))) {
      setInvalid(box.width + " × " + box.height + " px");
      return;
    }
    if (extra) {
      update({ ...current, gallery: [...gallery, { frame: extra, box }] });
      setExtra(undefined);
      return;
    }
    update({ ...current, [tool]: box });
    if (tool === "area") select("seed");
  }

  return <>
    <div className={styles.row}>
      {["xiaomi", local].map(source =>
        <button type="button" key={source} onClick={() => capture(source)}>{t("missionFrame")} · {source}</button>)}
      {current && <button type="button" onClick={() => { setExtra(undefined); select(find ? "box" : "area"); setMissing(false); change(); }}>{t("missionDiscard")}</button>}
    </div>
    {missing && <p role="status">{t("missionMissingFrame")}</p>}
    {current && editing && <>
      {views.length > 0 && <div className={styles.row}>
        {views.map(({ frame, box }, i) => <div key={frame.frame_ref!.sha256} className={styles.thumbnail}>
          <small>{t("trackView")} {i + 1} · {frame.source_id}</small>
          <svg viewBox={[box.x, box.y, box.width, box.height].join(" ")}
            style={{ aspectRatio: box.width / box.height }} aria-hidden="true">
            <image href={frame.images.rgb} width={frame.width} height={frame.height}/>
          </svg>
          {i > 0 && !extra && <>
            <button type="button" onClick={() => {
              select("box");
              update({ frame, box, gallery: views.filter((_, n) => n !== i) });
            }}>{t("trackPromote")}</button>
            <button type="button" onClick={() => {
              select("box");
              update({ ...current, gallery: gallery.filter((_, n) => n !== i - 1) });
            }}>{t("trackRemove")}</button>
          </>}
        </div>)}
        {!extra && views.length < 3 && ["xiaomi", local].map(source =>
          <button type="button" key={source} onClick={() => capture(source, true)}>{t("trackAdd")} · {source}</button>)}
      </div>}
      <small>{editing.source_id} · #{editing.sequence} · {editing.captured_ms} ms · {t("missionCorners")}</small>
      {extra ? <div className={styles.row}>
        <strong>{t("trackSame")}</strong>
        <button type="button" onClick={() => { setExtra(undefined); select("box"); }}>{t("trackCancel")}</button>
      </div> : <div className={styles.row}>
        {(Object.keys(tools) as Tool[]).filter(k => find || k !== "box").map(k =>
          <button key={k} type="button" aria-pressed={tool === k} disabled={k === "seed" && !current.area}
            onClick={() => select(k)}>{t(tools[k])}</button>)}
        {current.area && <button type="button" onClick={() => {
          select(find ? "box" : "area"); update({ ...current, area: undefined, seed: undefined });
        }}>{t("trackClear")}</button>}
      </div>}
      <small>{t(tool === "box" ? "trackObjectHint" : "trackFloorHint")}</small>
      {invalid && <span role="alert">{invalid} · {t("trackInvalid")}</span>}
      <button className={styles.reference} type="button" onClick={pick} aria-label={t("missionBox")}
        aria-description={t("missionCorners")}
        onFocus={() => setCursor({ x: Math.floor(editing.width / 2), y: Math.floor(editing.height / 2) })}
        onBlur={() => setCursor(undefined)}
        onKeyDown={event => {
          if (!cursor) return;
          const step = event.shiftKey ? 10 : 1;
          const dx = event.key === "ArrowRight" ? step : event.key === "ArrowLeft" ? -step : 0;
          const dy = event.key === "ArrowDown" ? step : event.key === "ArrowUp" ? -step : 0;
          if (!dx && !dy) return;
          event.preventDefault();
          setCursor({ x: Math.max(0, Math.min(editing.width, cursor.x + dx)),
            y: Math.max(0, Math.min(editing.height, cursor.y + dy)) });
        }}>
        <svg viewBox={`0 0 ${editing.width} ${editing.height}`} aria-hidden="true">
          <image href={editing.images.rgb} width={editing.width} height={editing.height}/>
          {corner && <circle r={editing.width / 80} cx={corner.x} cy={corner.y} fill="#ffbf78"/>}
          {current.area && !extra && <rect data-floor="" {...current.area}/>}
          {current.seed && !extra && <rect data-seed="" {...current.seed}/>}
          {current.box && !extra && <rect {...current.box}/>}
          {cursor && <circle cx={cursor.x} cy={cursor.y} r={editing.width / 90}
            fill="none" stroke="white" strokeWidth="2" vectorEffect="non-scaling-stroke"/>}
        </svg>
      </button>
      <output>{cursor && <>{corner && <>{corner.x}, {corner.y} → </>}{cursor.x}, {cursor.y} px</>}</output>
      {!pending && !extra && !corner && !invalid && (current.box || current.seed) && (!current.area || current.seed) &&
        <MissionTracking key={JSON.stringify([views.map(v => v.frame.frame_ref?.sha256), current.area, current.seed])}
          robot={robot} current={current} frames={frames} request={request} t={t}/>}
    </>}
  </>;
}
