import { useEffect, useMemo, useRef, useState } from "react";
import { type Translate } from "./messages";
import { type Frame, type Layer } from "./spatial-maps";
import type { ScanPose } from "./spatial-scans";
import styles from "./vision.module.css";

type Geometry = Exclude<Layer, { kind: "grid" }>;
type Guide = { minimum: [number, number, number]; maximum: [number, number, number]; label: string };
type LayerStyle = { label: string; color: string };
type Camera = { yaw: number; pitch: number; zoom: number; x: number; y: number };
const initialCamera: Camera = { yaw: -0.5, pitch: 0.6, zoom: 1, x: 0, y: 0 };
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

export function OrbitPreview({ layers, frame, t, pose, guide, layerStyles, compact = false }: Readonly<{
  layers: Geometry[]; frame: Frame; t: Translate; pose?: ScanPose;
  guide?: Guide; layerStyles?: Record<string, LayerStyle>; compact?: boolean;
}>) {
  const marker = qualifiedPose(pose, frame);
  const direction = headsetForward(pose, frame);
  const namedUp = frame.axes.findIndex(axis => axis.toLowerCase() === "up");
  const up = namedUp === -1 ? 2 : namedUp;
  const horizontalAxis = up === 0 ? 1 : 0;
  const depthAxis = up === 2 ? 1 : 2;
  const [camera, setCamera] = useState(initialCamera);
  const [hidden, setHidden] = useState<string[]>([]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const { center, radius } = useMemo(() => {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (const layer of layers) for (const point of layer.vertices) {
      for (let axis = 0; axis < 3; axis++) {
        min[axis] = Math.min(min[axis], point[axis]);
        max[axis] = Math.max(max[axis], point[axis]);
      }
    }
    if (guide) for (let axis = 0; axis < 3; axis++) {
      min[axis] = Math.min(min[axis], guide.minimum[axis]);
      max[axis] = Math.max(max[axis], guide.maximum[axis]);
    }
    const center = min.map((value, axis) => (value + max[axis]) / 2);
    return { center, radius: Math.hypot(...max.map((value, axis) => value - center[axis])) || 1 };
  }, [layers, guide]);
  const budget = Math.max(1, Math.floor(maxPrimitives / Math.max(1, layers.length)));
  const sampled = layers.some(layer => (layer.kind === "mesh" ? layer.triangles.length : layer.vertices.length) > budget);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    context.fillStyle = "#071420";
    context.fillRect(0, 0, width, height);
    const scale = (height / 2 - 20) / radius * camera.zoom;
    const project = (point: number[]): [number, number] => {
      const x = point[horizontalAxis] - center[horizontalAxis];
      const y = point[depthAxis] - center[depthAxis];
      const z = point[up] - center[up];
      const horizontal = x * Math.cos(camera.yaw) - y * Math.sin(camera.yaw);
      const depth = x * Math.sin(camera.yaw) + y * Math.cos(camera.yaw);
      const vertical = z * Math.cos(camera.pitch) + depth * Math.sin(camera.pitch);
      return [width / 2 + camera.x + horizontal * scale, height / 2 + camera.y - vertical * scale];
    };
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
      if (layer.kind === "mesh") {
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
  }, [layers, camera, hidden, center, radius, budget, horizontalAxis, depthAxis, up, guide, layerStyles, marker, direction]);
  function rotate(dx: number, dy: number) {
    setCamera(view => ({ ...view, yaw: view.yaw + dx, pitch: clamp(view.pitch + dy, -1.5, 1.5) }));
  }
  function zoom(factor: number) {
    setCamera(view => ({ ...view, zoom: clamp(view.zoom * factor, 0.25, 16) }));
  }
  return <div className={styles.mapPreview}>
    <p>{compact ? t("mapOrbitSimple") : `${t("mapOrbitHelp")} ${t("mapOrbitUp")} · ${frame.axes[up]}.`}</p>
    {marker && <p data-map-pose>{t("mapTrackedPose")}</p>}
    <details open={compact ? undefined : true} className={styles.sources}>
      <summary>{t("mapShowLayers")}</summary>
    <fieldset className={styles.scanChoices}><legend>{t("mapShowLayers")}</legend>
      {layers.map((layer, index) => <label key={layer.layer_id}>
        <input type="checkbox" checked={!hidden.includes(layer.layer_id)} onChange={event => {
          setHidden(items => event.target.checked ? items.filter(id => id !== layer.layer_id) : [...items, layer.layer_id]);
        }} /><i className={styles.mapSwatch} style={{ background: layerStyles?.[layer.layer_id]?.color ?? colors[index % colors.length] }} />
        {layerStyles?.[layer.layer_id]?.label ?? layer.layer_id} · {layer.vertices.length} {t("mapVertices")}
      </label>)}
    </fieldset>
    </details>
    {guide && <p data-orbit-guide>{guide.label}</p>}
    <canvas ref={canvas} width={width} height={height} className={styles.mapCanvas + " " + styles.mapOrbitCanvas}
      data-map-orbit data-map-up={frame.axes[up]} role="img" aria-label={t("mapOrbitPreview")} tabIndex={0}
      onPointerDown={event => {
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
      }}
      onPointerMove={event => {
        const previous = drag.current;
        if (!previous || previous.id !== event.pointerId) return;
        const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
        drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY };
        if (event.shiftKey) {
          const factor = width / Math.max(1, event.currentTarget.clientWidth);
          setCamera(view => ({ ...view, x: view.x + dx * factor, y: view.y + dy * factor }));
        } else rotate(dx * 0.01, dy * 0.01);
      }}
      onPointerUp={() => { drag.current = null; }} onLostPointerCapture={() => { drag.current = null; }}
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
      <button onClick={() => rotate(-0.2, 0)} aria-label={t("mapRotateLeft")}>←</button>
      <button onClick={() => rotate(0.2, 0)} aria-label={t("mapRotateRight")}>→</button>
      <button onClick={() => rotate(0, 0.2)} aria-label={t("mapRotateUp")}>↑</button>
      <button onClick={() => rotate(0, -0.2)} aria-label={t("mapRotateDown")}>↓</button>
      <button onClick={() => zoom(1.25)} aria-label={t("mapZoomIn")}>+</button>
      <button onClick={() => zoom(0.8)} aria-label={t("mapZoomOut")}>−</button>
      <button onClick={() => setCamera(initialCamera)}>{t("mapFit")}</button>
    </div>
    {sampled && <p>{t("mapSampled")}</p>}
  </div>;
}
