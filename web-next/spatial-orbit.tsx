import { useEffect, useMemo, useRef, useState } from "react";
import { type Translate } from "./messages";
import { type Frame, type Layer } from "./spatial-maps";
import type { ScanPose } from "./spatial-scans";
import styles from "./vision.module.css";
import { createProjection, frameAxes, hitTest, initialCamera, layerVertices, PLAN_CAMERA, sceneBounds, type MapHit, type Point3 } from "./spatial-geometry";

type Guide = { minimum: [number, number, number]; maximum: [number, number, number]; label: string };
type LayerStyle = { label: string; color: string };
export type EditorMarker = { id: string; label: string; points: Point3[]; selected?: boolean; closed?: boolean; edges?: [Point3,Point3][] };
const colors = ["#50e0c3", "#f7ad82", "#8ab8ff", "#d9a9fc", "#fadc81"];
const width = 640, height = 400, maxPrimitives = 20_000;
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

function qualifiedPose(pose: ScanPose | undefined, frame: Frame) {
  if (pose?.tracking !== "tracked" || pose.frame_id !== frame.id || frame.unit !== "m" ||
      !Array.isArray(pose.position_m) || pose.position_m.length !== 3 || !pose.position_m.every(Number.isFinite)) return;
  return pose.position_m;
}
function headsetForward(pose: ScanPose | undefined, frame: Frame) {
  if (pose?.kind !== "headset" || frame.handedness !== "right" ||
      frame.axes.join("/") !== "right/up/back" || !Array.isArray(pose.orientation) ||
      pose.orientation.length !== 4 || !pose.orientation.every(Number.isFinite)) return;
  const [x, y, z, w] = pose.orientation;
  if (Math.abs(Math.hypot(x, y, z, w) - 1) > 0.01) return;
  return [-2 * (x * z + w * y), -2 * (y * z - w * x), -(1 - 2 * (x * x + y * y))];
}

export function OrbitPreview({ layers, frame, t, pose, guide, layerStyles, compact = false, plan = false, onPick, markers = [], selection, onSelectMarker, hiddenLayers }: Readonly<{
  layers: Layer[]; frame: Frame; t: Translate; pose?: ScanPose;
  guide?: Guide; layerStyles?: Record<string, LayerStyle>; compact?: boolean;
  plan?: boolean; onPick?: (hits: MapHit[]) => void; markers?: EditorMarker[]; selection?: MapHit; onSelectMarker?: (id: string) => void;
  hiddenLayers?: string[];
}>) {
  const marker = qualifiedPose(pose, frame);
  const direction = headsetForward(pose, frame);
  const { up } = frameAxes(frame);
  const [camera, setCamera] = useState(initialCamera);
  const [localHidden, setHidden] = useState<string[]>([]);
  const hidden = hiddenLayers ?? localHidden;
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null);
  const visible = useMemo(()=>layers.filter(layer=>!hidden.includes(layer.layer_id)),[layers,hidden]);
  const fitLayers=onPick&&visible.length?visible:layers;
  const { center, radius } = useMemo(() => sceneBounds(fitLayers, guide ? [guide.minimum, guide.maximum] : []), [fitLayers, guide]);
  const view = plan ? { ...PLAN_CAMERA, zoom:camera.zoom, x:camera.x, y:camera.y } : camera;
  const projection = useMemo(()=>createProjection(frame,center,radius,view,width,height),[frame,center,radius,view.yaw,view.pitch,view.zoom,view.x,view.y]);
  const budget = Math.max(1, Math.floor(maxPrimitives / Math.max(1, layers.length)));
  const sampled = layers.some(layer => layer.kind !== "grid" && (layer.kind === "mesh" ? layer.triangles.length : layer.vertices.length) > budget);
  const rasters = useMemo(() => new Map<string, HTMLCanvasElement>(), [layers]);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    context.fillStyle = "#071420";
    context.fillRect(0, 0, width, height);
    const project = projection.project;
    function line(vertices: number[][], close: boolean) {
      context!.beginPath();
      vertices.forEach((point, index) => {
        const [x, y] = project(point);
        if (index === 0) context!.moveTo(x, y); else context!.lineTo(x, y);
      });
      if (close) context!.closePath();
      context!.stroke();
    }
    layers.forEach((layer, index) => {
      if (hidden.includes(layer.layer_id)) return;
      context.strokeStyle = context.fillStyle = layerStyles?.[layer.layer_id]?.color ?? colors[index % colors.length];
      if (layer.kind === "grid") {
        // The small raster is cached across redraws; picking uses its original indices.
        let raster = rasters.get(layer.layer_id);
        if (!raster) {
          raster = document.createElement("canvas");
          raster.width = layer.width; raster.height = layer.height;
          const rasterContext = raster.getContext("2d");
          if (rasterContext) {
            const image = rasterContext.createImageData(layer.width,layer.height);
            const colors = [[78,93,109],[179,212,204],[248,154,105]];
            let raw: string | undefined;
            try { if (layer.raw_cells_base64) raw = atob(layer.raw_cells_base64); } catch { /* use normalized occupancy */ }
            layer.cells.forEach((value,i) => {
              const code = raw?.charCodeAt(i);
              const rgb = code && code>0 ? [56+code*131%192,56+code*73%192,56+code*197%192] : colors[value+1];
              image.data.set([...rgb,255],i*4);
            });
            rasterContext.putImageData(image,0,0);
          }
          rasters.set(layer.layer_id,raster);
        }
        const [origin, right, , bottom] = layerVertices(layer).map(project);
        context.save();
        context.transform((right[0]-origin[0])/layer.width,(right[1]-origin[1])/layer.width,
          (bottom[0]-origin[0])/layer.height,(bottom[1]-origin[1])/layer.height,origin[0],origin[1]);
        context.imageSmoothingEnabled=false;
        context.drawImage(raster,0,0);
        context.restore();
      } else if (layer.kind === "mesh") {
        const step = Math.max(1, Math.ceil(layer.triangles.length / budget));
        for (let i = 0; i < layer.triangles.length; i += step) {
          line(layer.triangles[i].map(vertex => layer.vertices[vertex]), true);
        }
      } else {
        const step = Math.max(1, Math.ceil(layer.vertices.length / budget));
        if (layer.kind === "polygon" && step === 1) line(layer.vertices, true);
        else for (let i = 0; i < layer.vertices.length; i += step) {
          const [x, y] = project(layer.vertices[i]);
          context.fillRect(x - 1.5, y - 1.5, 3, 3);
        }
      }
    });
    if (guide) {
      // Draw only the twelve box edges. This is a local ROI ruler, not scene geometry.
      context.save();
      context.strokeStyle = "#b9c9e6";
      context.setLineDash([6, 4]);
      for (let corner = 0; corner < 8; corner++) {
        const point = [0, 1, 2].map(axis =>
          corner & (1 << axis) ? guide.maximum[axis] : guide.minimum[axis]);
        for (let axis = 0; axis < 3; axis++) {
          if (corner & (1 << axis)) continue;
          const other = [...point];
          other[axis] = guide.maximum[axis];
          line([point, other], false);
        }
      }
      context.restore();
    }
    for (const item of markers) {
      if (!item.points.length) continue;
      context.save();
      context.strokeStyle = context.fillStyle = item.selected ? "#ffdd57" : "#b9c9e6";
      context.lineWidth = item.selected ? 2 : 1;
      if (item.edges) item.edges.forEach(edge => line(edge,false));
      else if (item.points.length > 1) line(item.points, Boolean(item.closed));
      const [x,y] = project(item.points[0]);
      context.beginPath(); context.arc(x,y,item.selected ? 5 : 3,0,Math.PI*2); context.fill();
      if (item.label) context.fillText(item.label,x+8,y-8);
      context.restore();
    }
    if (selection) {
      const [x,y] = project(selection.point);
      context.strokeStyle="#ffdd57"; context.lineWidth=2;
      context.beginPath(); context.arc(x,y,7,0,Math.PI*2); context.stroke();
    }
    if (marker) {
      const [x, y] = project(marker);
      context.fillStyle = context.strokeStyle = "#ffdd57";
      context.beginPath();
      context.arc(x, y, 5, 0, Math.PI * 2);
      context.fill();
      if (direction) {
        context.lineWidth = 2;
        line([marker, marker.map((value, axis) => value + direction[axis] * 0.4)], false);
        context.lineWidth = 1;
      }
    }
  }, [layers, projection, hidden, budget, guide, layerStyles, marker, direction, markers, selection, rasters]);
  function rotate(dx: number, dy: number) {
    if (plan) return;
    setCamera(view => ({ ...view, yaw: view.yaw + dx, pitch: clamp(view.pitch + dy, -1.5, 1.5) }));
  }
  function zoom(factor: number) {
    setCamera(view => ({ ...view, zoom: clamp(view.zoom * factor, 0.25, 16) }));
  }
  return <div className={styles.mapPreview}>
    <p>{plan ? t("objectPlanHelp") : compact ? t("mapOrbitSimple") : `${t("mapOrbitHelp")} ${t("mapOrbitUp")} · ${frame.axes[up]}.`}</p>
    {marker && <p data-map-pose>{t("mapTrackedPose")}</p>}
    {hiddenLayers === undefined && <details open={compact ? undefined : true} className={styles.sources}>
      <summary>{t("mapShowLayers")}</summary>
    <fieldset className={styles.scanChoices}><legend>{t("mapShowLayers")}</legend>
      {layers.map((layer, index) => <label key={layer.layer_id}>
        <input type="checkbox" checked={!hidden.includes(layer.layer_id)} onChange={event => {
          setHidden(items => event.target.checked ? items.filter(id => id !== layer.layer_id) : [...items, layer.layer_id]);
        }} /><i className={styles.mapSwatch} style={{ background: layerStyles?.[layer.layer_id]?.color ?? colors[index % colors.length] }} />
        {layerStyles?.[layer.layer_id]?.label ?? layer.layer_id} · {layer.kind === "grid" ? layer.cells.length : layer.vertices.length} {t(layer.kind==="grid"?"mapCells":"mapVertices")}
      </label>)}
    </fieldset>
    </details>}
    {guide && <p data-orbit-guide>{guide.label}</p>}
    {onPick&&<p>{frame.axes.join(" / ")} · 100 px ≈ {(100/projection.pixelsPerUnit).toPrecision(3)} {frame.unit}</p>}
    <canvas ref={canvas} width={width} height={height} className={styles.mapCanvas + " " + styles.mapOrbitCanvas}
      data-map-orbit data-map-up={frame.axes[up]} data-map-plan={plan} role="img" aria-label={t("mapOrbitPreview")} tabIndex={0}
      onPointerDown={event => {
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
      }}
      onPointerMove={event => {
        const previous = drag.current;
        if (!previous || previous.id !== event.pointerId) return;
        const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
        if (!previous.moved && Math.hypot(dx,dy) < 3) return;
        drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved:true };
        if (event.shiftKey || plan) {
          const factor = width / Math.max(1, event.currentTarget.clientWidth);
          setCamera(view => ({ ...view, x: view.x + dx * factor, y: view.y + dy * factor }));
        } else rotate(dx * 0.01, dy * 0.01);
      }}
      onPointerUp={event => {
        const previous=drag.current;
        drag.current=null;
        if (!previous || previous.moved || previous.id!==event.pointerId) return;
        const rect=event.currentTarget.getBoundingClientRect();
        const pixel: [number,number] = [(event.clientX-rect.left)*width/rect.width,(event.clientY-rect.top)*height/rect.height];
        if (onSelectMarker) {
          const item=markers.find(item => item.points.some(point => {
            const [x,y]=projection.project(point);
            return Math.hypot(x-pixel[0],y-pixel[1])<=7;
          }));
          if (item) { onSelectMarker(item.id); return; }
        }
        onPick?.(hitTest(visible,projection,pixel));
      }} onLostPointerCapture={() => { drag.current = null; }}
      onKeyDown={event => {
        switch (event.key) {
          case "ArrowLeft": rotate(-0.2, 0); break;
          case "ArrowRight": rotate(0.2, 0); break;
          case "ArrowUp": rotate(0, 0.2); break;
          case "ArrowDown": rotate(0, -0.2); break;
          case "+": zoom(1.25); break;
          case "-": zoom(0.8); break;
          case "Home": setCamera(initialCamera); break;
          default: return;
        }
        event.preventDefault();
      }} />
    <div className={styles.scanActions}>
      {!plan && <><button onClick={() => rotate(-0.2, 0)} aria-label={t("mapRotateLeft")}>←</button>
      <button onClick={() => rotate(0.2, 0)} aria-label={t("mapRotateRight")}>→</button>
      <button onClick={() => rotate(0, 0.2)} aria-label={t("mapRotateUp")}>↑</button>
      <button onClick={() => rotate(0, -0.2)} aria-label={t("mapRotateDown")}>↓</button></>}
      <button onClick={() => zoom(1.25)} aria-label={t("mapZoomIn")}>+</button>
      <button onClick={() => zoom(0.8)} aria-label={t("mapZoomOut")}>−</button>
      <button onClick={() => setCamera(initialCamera)}>{t("mapFit")}</button>
    </div>
    {sampled && <p>{t("mapSampled")}</p>}
  </div>;
}
