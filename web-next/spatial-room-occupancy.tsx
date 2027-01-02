import { useEffect, useMemo, useRef, useState } from "react";
import type { Language, Translate } from "./messages";
import type { FixedStart, MapReference, RoomContext, RoomOccupancy } from "./room-context";
import { ObjectCardLink } from "./object-presentation";
import { ReferenceLayoutView, ReferenceModelDetails, ReferenceViewTabs, referenceViewText, RobotModelView, type ReferenceLayout, type ReferenceViewMode } from "./spatial-reference-layout";
import { spatialReason, spatialText } from "./spatial-workspace-messages";
import styles from "./spatial-workspace.module.css";

const colors = [[78, 93, 109], [179, 212, 204], [248, 154, 105], [245, 204, 74]] as const;
type Grid = NonNullable<RoomOccupancy["grid"]>;

export function validOccupancyGrid(grid: Grid): boolean {
  return Number.isInteger(grid.width) && grid.width > 0 && grid.width <= 2048 &&
    Number.isInteger(grid.height) && grid.height > 0 && grid.height <= 2048 &&
    Number.isFinite(grid.cell_m) && grid.cell_m > 0 && Array.isArray(grid.origin_xy_m) &&
    grid.origin_xy_m.length === 2 && grid.origin_xy_m.every(Number.isFinite) &&
    Array.isArray(grid.cells) && grid.cells.length === grid.width * grid.height &&
    grid.cells.every(cell => cell === -1 || cell === 0 || cell === 1 || cell === 2);
}

function FixedStartOverlay({grid, start}: Readonly<{grid: Grid; start: FixedStart}>) {
  const point = ([x,y]: [number,number]) => [(x-grid.origin_xy_m[0])/grid.cell_m, grid.height-(y-grid.origin_xy_m[1])/grid.cell_m];
  const [x,y] = point(start.position_xy_m), [xt,yt] = point(start.heading_point_xy_m);
  const length = Math.hypot(xt-x,yt-y);
  if (![x,y,xt,yt,length].every(Number.isFinite) || length <= 0 || x < 0 || y < 0 || x > grid.width || y > grid.height) return null;
  const dx = (xt-x)/length, dy = (yt-y)/length;
  const tipX = x+dx*Math.min(length,8), tipY = y+dy*Math.min(length,8);
  return <svg className={styles.gridOverlay} viewBox={`0 0 ${grid.width} ${grid.height}`} aria-hidden data-fixed-start-g>
    <path d={`M${x} ${y}L${tipX} ${tipY}`} stroke="#35efd1" strokeWidth="1.3"/>
    <path d={`M${tipX} ${tipY}l${-dx*2-dy} ${-dy*2+dx}l${2*dy} ${-2*dx}Z`} fill="#35efd1"/>
    <circle cx={x} cy={y} r="2.1" fill="#35efd1" stroke="#082a2c" strokeWidth=".5"/>
    <text x={x} y={y+.85} fontSize="2.5" fontWeight="700" textAnchor="middle" fill="#082a2c">{start.point_id}</text>
  </svg>;
}

function OccupancyCanvas({grid, label, cell, onCell, start}: Readonly<{grid: Grid; label: string; cell: number | null; onCell: (index: number) => void; start?: FixedStart}>) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(grid.width, grid.height);
    grid.cells.forEach((value, index) => {
      const x = index % grid.width, y = Math.floor(index / grid.width);
      const offset = (x + (grid.height - y - 1) * grid.width) * 4;
      image.data.set(colors[value + 1], offset);
      image.data[offset + 3] = 255;
    });
    ctx.putImageData(image, 0, 0);
  }, [grid]);
  return <div className={styles.occupancyRaster} style={{width: `min(100%, ${Math.min(800, 570 * grid.width / grid.height)}px)`}}>
    <canvas ref={canvas} width={grid.width} height={grid.height} role="img" aria-label={label} tabIndex={0} data-shared-occupancy
      onClick={event => {
        const bounds = event.currentTarget.getBoundingClientRect();
        const x = Math.floor((event.clientX - bounds.left) * grid.width / bounds.width);
        const row = Math.floor((event.clientY - bounds.top) * grid.height / bounds.height);
        if (x >= 0 && x < grid.width && row >= 0 && row < grid.height) onCell(x + (grid.height - 1 - row) * grid.width);
      }}
      onKeyDown={event => {
        const index = cell ?? 0;
        const x = index % grid.width, y = Math.floor(index / grid.width);
        const offsets: Record<string, [number, number]> = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]};
        const offset = offsets[event.key];
        if (!offset) return;
        event.preventDefault();
        const nextX = Math.max(0, Math.min(grid.width - 1, x + offset[0]));
        const nextY = Math.max(0, Math.min(grid.height - 1, y + offset[1]));
        onCell(nextX + nextY * grid.width);
      }}/>
    {cell !== null && <span aria-hidden className={styles.selectedCell} style={{
      left: `${(cell % grid.width) * 100 / grid.width}%`, top: `${(grid.height - 1 - Math.floor(cell / grid.width)) * 100 / grid.height}%`,
      width: `${100 / grid.width}%`, height: `${100 / grid.height}%`,
    }}/>}
    {start && <FixedStartOverlay grid={grid} start={start}/>}
  </div>;
}

function decodeMask(value: string | undefined, size: number) {
  if (!value || value.length !== 4 * Math.ceil(Math.ceil(size / 8) / 3)) return null;
  try {
    const bytes = atob(value);
    return bytes.length === Math.ceil(size / 8) ? bytes : null;
  } catch { return null; }
}

function hasBit(bytes: string | null, index: number) {
  return !!bytes && Boolean(bytes.charCodeAt(Math.floor(index / 8)) & (1 << index % 8));
}

function CellEvidence({grid, occupancy, t, lang, start}: Readonly<{grid: Grid; occupancy: RoomOccupancy; t: Translate; lang: Language; start?: FixedStart}>) {
  const [selected, setSelected] = useState<number | null>(null);
  const text = (key: Parameters<typeof spatialText>[1]) => spatialText(lang, key);
  const sources = useMemo(() => occupancy.sources.map(source => ({source,
    free: decodeMask(source.free_mask_base64, grid.cells.length),
    blocked: decodeMask(source.occupied_mask_base64, grid.cells.length),
  })), [occupancy.sources, grid.cells.length]);
  const labels = [t("mapCellUnknown"), occupancy.status === "estimated" ? text("estimatedFree") : t("mapCellFree"), t("mapCellOccupied"), text("conflict")];
  return <>
    <OccupancyCanvas grid={grid} label={text("occupancy")} cell={selected} onCell={setSelected} start={start}/>
    {grid.width * grid.cell_m >= 1 && <div className={styles.gridScale} style={{width: `min(100%, ${Math.min(800, 570 * grid.width / grid.height)}px)`}}>
      <span style={{width:`${100 / (grid.width * grid.cell_m)}%`}}>1 m</span>
    </div>}
    <div className={styles.legend}>
      {labels.map((label, index) => <span key={index}><i style={{background:`rgb(${colors[index].join(",")})`}}/>{label}</span>)}
      {start && <span><i style={{background:"#35efd1"}}/>{start.point_id} · {t("workspaceFixedStart")}</span>}
    </div>
    <small>{text("cellHelp")}</small>
    {selected !== null && <section className={styles.cellEvidence} aria-live="polite" data-cell-evidence>
      <strong>{labels[grid.cells[selected] + 1]} · {text("provenance")}</strong>
      <p>X {(grid.origin_xy_m[0] + (selected % grid.width + .5) * grid.cell_m).toFixed(3)} m / Y {(grid.origin_xy_m[1] + (Math.floor(selected / grid.width) + .5) * grid.cell_m).toFixed(3)} m</p>
      {sources.filter(item => hasBit(item.free, selected) || hasBit(item.blocked, selected)).map(({source,free,blocked}) =>
        <p key={`${source.reference.sha256}/${source.zone_layer_id}/${source.zone_id}`}>
          {source.reference.map_id} / {source.reference.revision} · {hasBit(free,selected) && t("mapCellFree")} {hasBit(blocked,selected) && t("mapCellOccupied")}
        </p>)}
    </section>}
  </>;
}

export function SharedOccupancy({context, occupancy, controls, t, lang, refresh, mode, onMode, active = true, onOpenSource, onHistory, onNavigate, visualLayout, visualNote}: Readonly<{
  context: RoomContext | null; occupancy: RoomOccupancy | null; controls: React.ReactNode;
  t: Translate; lang: Language; refresh: () => void;
  mode: ReferenceViewMode; onMode: (mode: ReferenceViewMode) => void; active?: boolean;
  onOpenSource: (ref: MapReference) => void; onHistory: (id?: string) => void; onNavigate?: () => void;
  visualLayout?: ReferenceLayout; visualNote?: string;
}>) {
  const text = (key: Parameters<typeof spatialText>[1]) => spatialText(lang, key);
  const [evidence, setEvidence] = useState(false);
  const layout = context?.reference_layout;
  const modelText = referenceViewText(lang);
  const exact = occupancy && occupancy.context_revision === context?.context_revision &&
    occupancy.shared_space_ref?.space_id === context.shared_space_ref?.space_id &&
    occupancy.shared_space_ref?.revision === context.shared_space_ref?.revision &&
    occupancy.shared_space_ref?.sha256 === context.shared_space_ref?.sha256 ? occupancy : null;
  const grid = exact?.grid && validOccupancyGrid(exact.grid) ? exact.grid : null;
  const status = exact?.status ?? (context?.readiness.offline_planning ? "estimated" : context?.shared_space_status) ?? "pending";
  return <div className={styles.viewer} data-map-mode="shared">
    <div className={styles.viewport}>
      {layout && <div className={styles.modelHeading}><strong>{modelText.model}</strong><span>{text(status)}</span></div>}
      {layout && <ReferenceViewTabs mode={mode} onMode={onMode} lang={lang}/>}
      {visualNote && <small role="status">{visualNote}</small>}
      {layout && mode !== "passability" ? (active && <ReferenceLayoutView layout={mode === "textures" ? visualLayout ?? layout : layout} lang={lang} mode={mode} showDetails={false}/>) : <div className={styles.occupancy}>
        <strong>{text("occupancy")}</strong>
        {layout?.robot_model && <nav className={styles.modelModes} aria-label={modelText.passability}>
          <button aria-pressed={!evidence} onClick={() => setEvidence(false)}>{modelText.occupancy}</button>
          <button aria-pressed={evidence} onClick={() => setEvidence(true)}>{modelText.evidence}</button>
        </nav>}
        {evidence && layout?.robot_model ? <RobotModelView model={layout.robot_model} lang={lang}/> : grid && exact ? <>
          <CellEvidence key={exact.context_revision} grid={grid} occupancy={exact} t={t} lang={lang} start={exact.status === "estimated" ? layout?.robot_model?.fixed_start : undefined}/>
          <small>{grid.width} × {grid.height} · {grid.cell_m} m · X → · Y ↑</small>
          <small>X [{grid.origin_xy_m[0]} … {(grid.origin_xy_m[0] + grid.width * grid.cell_m).toFixed(3)}] m · Y [{grid.origin_xy_m[1]} … {(grid.origin_xy_m[1] + grid.height * grid.cell_m).toFixed(3)}] m</small>
        </> : <p role="status">{text("occupancyMissing")}</p>}
      </div>}
    </div>
    <aside className={styles.sidebar}>
      <strong>{text("shared")} · {text(status)}</strong>
      <p className={styles.warning}>{text(status === "estimated" ? "estimatedOccupancy" : "shared3D")}</p>
      {layout && <ReferenceModelDetails layout={visualLayout ?? layout} lang={lang} onOpenSource={onOpenSource} onHistory={onHistory} onNavigate={onNavigate}/>}
      {controls}
      {context?.shared_space_ref && <details><summary>{t("mapTechnical")}</summary><div className={styles.meta}>
        <span>{context.shared_space_ref.space_id} / {context.shared_space_ref.revision}</span>
        <span>SHA-256 {context.shared_space_ref.sha256}</span>
        {context.coordinate_frame && <><span>{context.coordinate_frame.frame_id} · {context.coordinate_frame.unit} · {context.coordinate_frame.axes.join(" / ")}</span>
          <span>{context.coordinate_frame.target.map_id} / {context.coordinate_frame.target.revision}</span></>}
      </div></details>}
      {context?.readiness.reasons?.map(reason => <small key={reason} title={reason}>{spatialReason(lang, reason)}</small>)}
      {exact?.reason && <small title={exact.reason}>{spatialReason(lang, exact.reason)}</small>}
      <details><summary>{text("provenance")}</summary>
        {exact?.sources.map(source => <p key={`${source.reference.sha256}/${source.zone_layer_id}/${source.zone_id}`} className={styles.meta}>
          <b>{source.reference.map_id} / {source.reference.revision}</b>
          <span>{source.status === "included" || source.status === "excluded" || source.status === "no_evidence" ? text(source.status) : source.status}</span>
          {source.layer_ids?.length ? <span>{source.layer_ids.join(" / ")}</span> : null}
          {source.registration_id && <small>{source.registration_id}</small>}
          {source.reason && <small title={source.reason}>{spatialReason(lang, source.reason)}</small>}
        </p>)}
      </details>
      {context?.semantic_objects && <details><summary>{text("objects")} · {context.semantic_objects.count ?? t("unknown")}</summary>
        <p>{text("objectProjection")}</p>
        {context.semantic_objects.objects.map(item => <p key={item.object_id} className={styles.meta}>
          <ObjectCardLink id={item.object_id}>{item.display_name}</ObjectCardLink>
          <span>{item.placement ? `${text("sourceLocal")} · ${item.placement.map.map_id} / ${item.placement.map.revision}` : t("objectUnknownPosition")}</span>
        </p>)}
        {context.semantic_objects.truncated && <small>{t("objectMore")}</small>}
      </details>}
      <button onClick={refresh}>{t("mapRefresh")}</button>
      {context?.readiness.offline_planning ? <small>{t("workspaceFixedStart")}</small> : context?.robots.map(robot => <small key={robot.source_id}>{robot.source_id === "rider" && context.reference_layout ? text("referenceRobot") : `${text("robotPose")} · ${robot.source_id} · ${t("unknown")}`}</small>)}
    </aside>
  </div>;
}
