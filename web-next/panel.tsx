"use client";

import { UsbCamera, useUsbPreview } from "./usb-camera";
import { RoomCalibration } from "./room-calibration";
import { ObjectMemory } from "./object-memory";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Aperture,
  Bot,
  Camera,
  Check,
  ChevronDown,
  FileVideo,
  Focus,
  Glasses,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Scan,
  StepForward,
  Upload,
  Video,
  Wifi,
  X,
} from "lucide-react";
import {
  translate,
  motionLabel,
  type Language,
  type Translate,
} from "./messages";
import {
  api,
  useStream,
  type Transport,
  type StreamConfig,
  type Frame,
  type Catalog,
  type StereoConfig,
  type Source,
  type Layer,
} from "./stream";
import { useLive, type Pair, type QuestStatus } from "./live";
import { QuestSensorControls } from "./quest-control";
import { RobotCameraControls } from "./robot-camera-control";
import { NativeImage, useNativeCameras, type NativeCamera, type PreviewState } from "./native-cameras";
import styles from "./vision.module.css";
import { CatalogNames, ObjectName, ManualObjectLink, ObjectCardLink } from "./object-presentation";
import { SpatialMaps } from "./spatial-maps";
import { MissionPreview } from "./mission-preview";
import { MissionTimeline } from "./mission-timeline";
import { ActiveReplayPreview } from "./active-replay-preview";

const icons = {
  xiaomi: Wifi,
  usb: Camera,
  rgbd: Layers,
  rider: Bot,
  loona: Bot,
  quest: Glasses,
  rtsp: Video,
  recording: FileVideo,
};
const layers: Layer[] = ["rgb", "segmentation", "depth", "environment_depth", "ir", "right"];

function layerLabel(layer: Layer, t: Translate) {
  if (layer === "ir" || layer === "rgb") return layer.toUpperCase();
  return t(layer);
}

function metricDistance(kind: Frame["depth_kind"], value?: number | null) {
  return (kind === "sensor" || kind === "stereo") && typeof value === "number" && Number.isFinite(value) && value > 0
    ? `${value.toFixed(2)} m` : undefined;
}

function Overlay({ frame }: Readonly<{ frame: Frame }>) {
  return (
    <div className={styles.overlay} aria-hidden="true">
      {frame.objects.map(
        (item) => {
          const { bbox: [x, y, x2, y2], score, track_id, motion } = item;
          const distance = metricDistance(frame.depth_kind, item.distance_m);
          return (
          <div
            key={track_id}
            data-moving={motion === "moving"}
            style={{
              left: (100 * x) / frame.width + "%",
              top: (100 * y) / frame.height + "%",
              width: (100 * (x2 - x)) / frame.width + "%",
              height: (100 * (y2 - y)) / frame.height + "%",
            }}
          >
            <span
              style={{ bottom: y / frame.height > 0.16 ? "100%" : undefined }}
            >
              {distance && <><b data-object-distance>{distance}</b> · </>}
              #{track_id} <ObjectName item={item} /> · {Math.round(score * 100)}%
            </span>
          </div>
        );},
      )}
    </div>
  );
}

function depthLabel(frame: Pick<Frame, "depth_kind">, t: Translate) {
  const kind = frame.depth_kind;
  if (kind === "stereo") return "Stereo";
  if (kind === "none") return "—";
  return t(kind);
}

function DepthSummary({ frame, layer, t }: Readonly<{ frame: Frame; layer: Layer; t: Translate }>) {
  const observation = frame.environment_observation;
  if (observation?.version === 1) {
    const depth = observation.depth;
    const legend = depth?.legend;
    return (
      <div className={styles.depthSummary} data-environment-depth-summary>
        <div>
          <strong>{t("environment_depth")} · {depth?.valid && frame.images.environment_depth ? `${depth.width} × ${depth.height}` : t("depthUnavailable")}</strong>
          {typeof depth?.valid_fraction === "number" && <span>{t("environmentCoverage")} · {Math.round(depth.valid_fraction * 100)}%</span>}
        </div>
        <div>
          <span>{t(observation.pose?.valid && observation.pose.fresh !== false ? "environmentPose" : "environmentNoPose")}</span>
          <span>{t(depth?.calibration ? "environmentCalibration" : "environmentNoCalibration")}</span>
          <span>{depth?.timestamp?.ns && depth.timestamp.kind !== "unknown" ? `${depth.timestamp.clock_domain} · ${depth.timestamp.kind} · ${depth.timestamp.ns} ns` : t("environmentNoTime")}</span>
        </div>
        {layer === "environment_depth" && legend && frame.images.environment_depth && (
          <div className={styles.depthLegend} data-environment-depth-legend>
            <div className={styles.depthScale} style={{ background: "linear-gradient(to right,#7a0403,#e96c0d,#a4fc3b,#28b7eb,#30123b)" }} />
            <div><span>{legend.near.toFixed(2)}</span><span>{legend.far.toFixed(2)}</span></div>
            <small>{t(depth?.encoding === "float32-le-meters" ? "environmentNativeUnits" : "environmentRelativeUnits")}</small>
            <small>{t("depthInvalid")}</small>
          </div>
        )}
        {layer === "depth" && frame.depth_kind === "estimated" && <small>{t("depth")} · {t("estimated")} · {t("depthRelativeLegend")}</small>}
        <small>{t("environmentUnqualified")}</small>
      </div>
    );
  }
  const metric = frame.depth_kind === "sensor" || frame.depth_kind === "stereo";
  if (frame.source_id !== "quest" && layer !== "depth") return null;
  const center = metricDistance(frame.depth_kind, frame.diagnostics.center_distance_m);
  const coverage = frame.diagnostics.stereo_valid_fraction;
  const matchTime = frame.diagnostics.stereo_match_ms;
  const measured = frame.objects.filter(item => metricDistance(frame.depth_kind, item.distance_m)).length;
  return (
    <div className={styles.depthSummary} data-depth-summary>
      <div>
        {frame.source_id === "quest" && <span>{frame.quest_profile?.startsWith("stereo_") || frame.images.right ? "Stereo" : "RGB"} · {frame.width} × {frame.height}</span>}
        <strong>{t("depth")} · {frame.depth_kind === "none" ? t("depthUnavailable") : depthLabel(frame, t)}{metric ? " (m)" : ""}</strong>
        {frame.diagnostics.stereo_backend && <span>Stereo · {frame.diagnostics.stereo_backend.toUpperCase()}{typeof matchTime === "number" && Number.isFinite(matchTime) ? ` · ${matchTime.toFixed(1)} ms` : ""}{frame.diagnostics.stereo_fallback_reason ? ` · ${t("stereoFallback")}` : ""}</span>}
      </div>
      {metric && <div><span>{t("depthCenter")} · <b>{center ?? "—"}</b></span><span>{t("depthMeasuredObjects")} · {measured}/{frame.objects.length}</span>
        {typeof coverage === "number" && Number.isFinite(coverage) && <span>{t("depthCoverage")} · {Math.round(coverage * 100)}%</span>}
      </div>}
      {layer === "depth" && frame.images.depth && (metric ? (
        <div className={styles.depthLegend} data-depth-legend>
          <div className={styles.depthScale} />
          <div><span>0 m</span><span>2 m</span><span>4 m</span><span>6 m</span><span>8+ m</span></div>
          <small>{t("depthInvalid")}</small>
        </div>
      ) : frame.depth_kind === "estimated" && <small>{t("depthRelativeLegend")}</small>)}
    </div>
  );
}

type LivePreview = {
  nativeImage?: React.ReactNode;
  nativeReady?: boolean;
  preferNativeRgb?: boolean;
  standby?: React.ReactNode;
  enlarge: React.ReactNode;
  details: React.ReactNode;
};

function Viewer({
  frame,
  t,
  live,
}: Readonly<{ frame?: Frame; t: Translate; live?: LivePreview }>) {
  const [layer, setLayer] = useState<Layer>("rgb");
  const [boxes, setBoxes] = useState(true);
  const active = frame?.environment_observation && !frame.images[layer]
    ? frame.images.rgb ? "rgb" : frame.images.environment_depth ? "environment_depth" : layer
    : layer;
  const depth = active === "environment_depth" ? frame?.environment_observation?.depth : undefined;
  const width = depth?.width ?? frame?.width ?? 1;
  const height = depth?.height ?? frame?.height ?? 1;
  const available = !!frame?.images[active];
  const overlayAllowed = active !== "right" && active !== "environment_depth";
  const showNative = live?.nativeReady && active === "rgb" && (!frame || (live.preferNativeRgb && frame.profile === "raw"));
  const controls = frame && (
    <div role="group" aria-label={t("layers")} className={styles.layers}>
      {layers
        .filter((key) => frame.images[key] || key === active)
        .map((key) => (
          <button
            key={key}
            aria-pressed={key === active}
            disabled={!frame.images[key]}
            onClick={() => setLayer(key)}
            data-layer={key}
          >
            {layerLabel(key, t)}
          </button>
        ))}
      {frame.profile !== "raw" && (
        <button
          disabled={!available || !overlayAllowed}
          title={t("boxes")}
          aria-label={t("boxes")}
          aria-pressed={boxes && overlayAllowed}
          onClick={() => setBoxes(!boxes)}
        >
          <Scan size={17} />
        </button>
      )}
    </div>
  );
  const picture = frame && (available ? (
    <div
      className={styles.viewport}
      data-frame-image
      style={{
        aspectRatio: width / height,
        // Fit the image inside the fixed 16:9 preview so overlays follow the
        // source pixels, including cameras that send 4:3 frames.
        ...(live
          ? { width: Math.min(100, 100 * (width / height) / (16 / 9)) + "%" }
          : { maxWidth: (56 * width) / height + "vh" }),
      }}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- transient API data URI */}
      <img
        src={frame.images[active]}
        alt={layerLabel(active, t)}
        width={width}
        height={height}
      />
      {frame.profile !== "raw" && boxes && overlayAllowed && (
        <Overlay frame={frame} />
      )}
    </div>
  ) : <div className={styles.standby}>{t("layerUnavailable")} · {layerLabel(active, t)}</div>);
  if (live) {
    return (
      <>
        <div className={`${styles.scene} ${styles.liveScene}`} data-preview-viewport>
          {live.nativeImage && <div className={styles.nativeImage} hidden={!showNative}>{live.nativeImage}</div>}
          {!showNative && picture}
          {!frame && !showNative && live.nativeReady && <div className={styles.standby}>{t("layerUnavailable")} · {layerLabel(active, t)}</div>}
          {live.standby}
        </div>
        <div className={styles.liveDetails}>
          <div className={styles.liveToolbar}>
            <select aria-label={t("layers")} data-live-layer value={active} disabled={!frame && !live.nativeReady}
              onChange={(event) => setLayer(event.target.value as Layer)}>
              {layers.filter(key => key === "rgb" || key === active || frame?.images[key]).map(key => (
                <option key={key} value={key} disabled={key === "rgb" ? !live.nativeReady && !!frame?.environment_observation && !frame.images.rgb : !frame?.images[key]}>{layerLabel(key, t)}</option>
              ))}
            </select>
            <button type="button" title={t("boxes")} aria-label={t("boxes")}
              disabled={!available || frame?.profile === "raw" || !overlayAllowed}
              aria-pressed={!!frame && frame.profile !== "raw" && boxes && overlayAllowed}
              onClick={() => setBoxes(!boxes)}>
              <Scan size={17} />
            </button>
            {live.enlarge}
          </div>
          {frame && <DepthSummary frame={frame} layer={active} t={t} />}
          {live.details}
        </div>
      </>
    );
  }
  return (
    <>
      {controls}
      <div className={styles.scene}>
        {picture}
      </div>
      {frame && <DepthSummary frame={frame} layer={active} t={t} />}
    </>
  );
}

type Analysis = Pick<Frame, "camera" | "objects" | "quality" | "depth_kind" | "sequence">;

function Metrics({ frame, t, stable = false }: Readonly<{ frame?: Analysis; t: Translate; stable?: boolean }>) {
  const camera = frame?.camera;
  const quality = frame?.quality;
  return (
      <div className={stable ? styles.liveMetrics : styles.metrics}>
        {(quality || stable) && (
          <>
            <span>
              {t("quality")} · {quality ? (
                <><b>{t(quality.state)}</b> · {quality.luma_median}/255{quality.enhanced && " · " + t("enhanced")}</>
              ) : "—"}
            </span>
            <span>
              {t("rejected")} · {quality?.rejected ?? "—"}
            </span>
          </>
        )}
        <span>
          <Activity size={15} />
          {t("camera")} · <b>{camera ? motionLabel(t, camera.state) : "—"}</b>
        </span>
        <span>
          X {camera?.dx_px.toFixed(1) ?? "—"} / Y {camera?.dy_px.toFixed(1) ?? "—"} px
        </span>
        {(stable || (frame && frame.depth_kind !== "none")) && (
          <span>
            {t("depth")} · {frame ? depthLabel(frame, t) : "—"}
          </span>
        )}
      </div>
  );
}

function ObjectRow({ item, frame, t, stable = false }: Readonly<{
  item: Frame["objects"][number]; frame: Analysis; t: Translate; stable?: boolean;
}>) {
  const distance = metricDistance(frame.depth_kind, item.distance_m);
  return (
    <li data-track-id={item.track_id} data-moving={item.motion === "moving"}>
      <b>#{item.track_id}</b>
      <strong title={item.label}><ObjectName item={item} link={t("objectOpen")} /></strong>
      <span>{Math.round(item.score * 100)}%</span>
      <span>{motionLabel(t, item.motion)}</span>
      {(distance || stable) && <b>{distance ?? "—"}</b>}
    </li>
  );
}

function noObjects(frame: Analysis | undefined, t: Translate) {
  if (!frame) return t("noAnalysis");
  const quality = frame.quality;
  return t(quality?.limited_view || quality?.state === "too_dark" || quality?.state === "overexposed" ? "noEvidence" : "none");
}

function Results({ frame, t }: Readonly<{ frame: Frame; t: Translate }>) {
  return (
    <>
      <Metrics frame={frame} t={t} />
      <h3>
        {t("objects")} <small>{frame.objects.length}</small>
      </h3>
      <ul className={styles.objects}>
        {frame.objects.length === 0 && <li>{noObjects(frame, t)}</li>}
        {frame.objects.map((item) => (
          <ObjectRow key={item.track_id} item={item} frame={frame} t={t} />
        ))}
      </ul>
    </>
  );
}

const objectsPerPage = 6;

function ObjectBrowser({ frame, t, request }: Readonly<{ frame?: Frame; t: Translate; request: Transport["request"] }>) {
  const [snapshot, setSnapshot] = useState<Analysis>();
  const [page, setPage] = useState(0);
  const live = frame && frame.profile !== "raw" ? frame : undefined;
  const analysis = snapshot ?? live;
  const objects = [...(analysis?.objects ?? [])].sort((a, b) => a.track_id - b.track_id);
  const pages = Math.max(1, Math.ceil(objects.length / objectsPerPage));
  const currentPage = Math.min(page, pages - 1);
  const visible = objects.slice(currentPage * objectsPerPage, (currentPage + 1) * objectsPerPage);

  function freeze() {
    if (!snapshot && live) {
      const { camera, objects, quality, depth_kind, sequence } = live;
      setSnapshot({ camera, objects, quality, depth_kind, sequence });
    }
  }

  function changePage(next: number) {
    freeze();
    setPage(next);
  }

  return (
    <div data-object-browser data-frozen={!!snapshot}>
      <Metrics frame={analysis} t={t} stable />
      <div className={styles.objectHeader}>
        <h3>{t("objects")} <small>{analysis ? objects.length : "—"}</small></h3>
        <small>{snapshot ? `${t("frozenList")} · #${snapshot.sequence}` : t("liveList")}</small>
        <button type="button" disabled={!snapshot && !live} onClick={() => {
          if (snapshot) { setSnapshot(undefined); setPage(0); }
          else freeze();
        }}>
          {snapshot ? <Play size={16} /> : <Pause size={16} />}
          {t(snapshot ? "resumeList" : "freezeList")}
        </button>
      </div>
      <ul className={`${styles.objects} ${styles.liveObjects}`}>
        {analysis && visible.map(item => <ObjectRow key={item.track_id} item={item} frame={analysis} t={t} stable />)}
        {!visible.length && <li className={styles.objectEmpty}>{noObjects(analysis, t)}</li>}
        {Array.from({ length: objectsPerPage - Math.max(1, visible.length) }, (_, index) => (
          <li key={"empty-" + index} aria-hidden="true" />
        ))}
      </ul>
      {snapshot && visible.map(item => item.association_status === "confirmed" && item.catalog_object_id
        ? <ObjectMemory key={[item.track_id,item.catalog_object_id,item.catalog_revision].join("/")} id={item.catalog_object_id} request={request} t={t} />
        : null)}
      <ManualObjectLink frame={frame} t={t} request={request} />
      <div className={styles.objectPagination}>
        <button type="button" disabled={currentPage === 0} onClick={() => changePage(currentPage - 1)}>{t("previousPage")}</button>
        <span>{t("page")} {currentPage + 1} / {pages}</span>
        <button type="button" disabled={currentPage + 1 === pages} onClick={() => changePage(currentPage + 1)}>{t("nextPage")}</button>
      </div>
    </div>
  );
}

type ViewProps = StreamConfig & { t: Translate; reset: () => void };
function Stream({ t, reset, ...config }: Readonly<ViewProps>) {
  const { frame, error, paused, ended, busy, setPaused, next } =
    useStream(config);
  const { source } = config;
  return (
    <article className={styles.card} data-camera={source.id}>
      <header>
        <h2>{source.name}</h2>
        <small>{config.file?.name ?? t("demo")}</small>
      </header>
      {error ? (
        <div role="alert" className={styles.alert}>
          {t(error)} <button onClick={reset}>{t("retry")}</button>
        </div>
      ) : (
        <>
          {frame ? (
            <Viewer frame={frame} t={t} />
          ) : (
            <div className={styles.placeholder}>{t("loading")}</div>
          )}
          <div className={styles.controls}>
            {ended ? (
              <span>{t("end")}</span>
            ) : (
              <>
                <button
                  onClick={() => setPaused(!paused)}
                  aria-label={paused ? t("play") : t("pause")}
                >
                  {paused ? <Play size={16} /> : <Pause size={16} />}{" "}
                  {paused ? t("play") : t("pause")}
                </button>
                <button
                  disabled={busy || !paused}
                  title={t("next")}
                  aria-label={t("next")}
                  onClick={() => next.current()}
                >
                  <StepForward size={17} />
                </button>
              </>
            )}
            <button
              title={t("replay")}
              aria-label={t("replay")}
              onClick={reset}
            >
              <RotateCcw size={16} />
            </button>
            {frame && (
              <small>
                #{frame.sequence} · {frame.diagnostics.elapsed_ms.toFixed(1)} ms
              </small>
            )}
          </div>
          {frame && <Results frame={frame} t={t} />}
        </>
      )}
      <details>
        <summary>
          {t("diagnostics")} <ChevronDown size={16} />
        </summary>
        <div className={styles.details}>
          <p>
            {source.id} · {source.motion} · {config.profile}{" "}
            {frame && "· " + frame.width + " × " + frame.height}
          </p>
          <p>
            {t("streams")} · {source.streams.join(", ")}
          </p>
          {!!source.capabilities.length && (
            <p>
              {t("features")} · {source.capabilities.join(", ")}
            </p>
          )}
          {frame && (
            <p>
              {frame.diagnostics.device.toUpperCase()} · {t("inference")}{" "}
              {frame.diagnostics.inference_ms.toFixed(1)} ms
              {" · "}
              {t("skew")} {frame.diagnostics.skew_ms.toFixed(1)} ms
            </p>
          )}
        </div>
      </details>
    </article>
  );
}

function View(props: Readonly<Omit<ViewProps, "reset">>) {
  const [iteration, setIteration] = useState(0);
  return (
    <Stream
      {...props}
      key={iteration}
      reset={() => setIteration((value) => value + 1)}
    />
  );
}

type PanelProps = Transport & {
  riderMode?:(owner:string|undefined,refresh:()=>void)=>React.ReactNode;
  language: Language;
  startCamera?: typeof import("@/lib/optional-modules/vision-stream").startVisionStream;
};

type WorkspaceProps = PanelProps & {
  missionFrames: React.RefObject<Frame[]>;
  calibrationFrames: React.RefObject<Frame[]>;
  catalog: Catalog;
  refresh: () => void;
  refreshing: boolean;
  checked: string;
  tab: "live" | "library" | "maps" | "calibration";
  setTab: (tab: "live" | "library" | "maps" | "calibration") => void;
  cameraContext?: React.ReactNode;
};
const panels = [
  ["Smart Life", "/smart-life"],
  ["Pilot", "/chat2/pilot"],
  ["Rider-Pi", "/rider"],
  ["Loona", "/loona"],
  ["Venom XR", "/xr"],
];
const routes: Record<string, string> = {
  xiaomi: "/smart-life",
  usb: "/smart-life",
  rider: "/rider",
  loona: "/loona",
  quest: "/xr",
};

function capabilities(source: Source, t: Translate) {
  return [
    ...source.streams.map((key) => layerLabel(key as Layer, t)),
    ...source.capabilities.map((key) => {
      switch (key) {
        case "pose":
        case "pan":
        case "tilt":
        case "metric_depth":
        case "environment_depth":
        case "frame_identity":
          return t(key);
        case "stereo":
          return "Stereo";
        default:
          return key;
      }
    }),
  ];
}

type DetailView = "objects" | "settings";
type CameraDetails = { view: DetailView; open: boolean };

function QuestProfileControls({ status, frame, request, t }: Readonly<{
  status?: QuestStatus;
  frame?: Frame;
  request: Transport["request"];
  t: Translate;
}>) {
  const [pending, setPending] = useState<string>();
  const [failed, setFailed] = useState(false);
  const current = status?.profile ?? frame?.quest_profile;
  const enabled = !!(status?.streaming && status.profile_control && status.session_id);
  const requested = pending ?? status?.requested_profile;
  useEffect(() => {
    setPending(undefined);
    setFailed(false);
  }, [status?.session_id]);
  useEffect(() => {
    if (!pending) return;
    const timer = setTimeout(() => { setPending(undefined); setFailed(true); }, 12000);
    return () => clearTimeout(timer);
  }, [pending]);

  async function change(profile: string) {
    if (!enabled || requested || profile === current) return;
    setPending(profile);
    setFailed(false);
    try {
      await request<QuestStatus>(api + "/quest/profile", {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: status?.session_id, profile }),
      });
    } catch {
      setPending(undefined);
      setFailed(true);
    }
  }
  return <div className={styles.cameraSettings}>
    <label className={styles.mode}>{t("questCaptureProfile")}
      <select value={requested ?? current ?? ""} disabled={!enabled || !!requested}
        onChange={event => void change(event.currentTarget.value)}>
        {current !== "stereo_640" && current !== "stereo_1280" && <option value={current ?? ""} disabled>{current === "environment" ? t("environment_depth") : current ?? t("missing")}</option>}
        <option value="stereo_640">Stereo · 640 × 640</option>
        <option value="stereo_1280">Stereo · 1280 × 1280</option>
      </select>
    </label>
    {requested ? <small role="status">{t("questProfileWaiting")}</small>
      : failed ? <small role="alert">{t("questProfileFailed")}</small>
      : !enabled && <small>{t("questProfileUnavailable")}</small>}
  </div>;
}

function StereoControls({ config, request, t, onApplied }: Readonly<{
  config: StereoConfig;
  request: Transport["request"];
  t: Translate;
  onApplied: (config: StereoConfig) => void;
}>) {
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [failed, setFailed] = useState(false);
  async function save(form: HTMLFormElement) {
    const data = new FormData(form);
    setSaving(true);
    setFailed(false);
    try {
      const result = await request<StereoConfig>(api + "/stereo-config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          backend: data.get("backend"),
          disparities: Number(data.get("disparities")),
          paths: Number(data.get("paths")),
        }),
      });
      onApplied(result);
      setSaved(true);
    } catch {
      setFailed(true);
    } finally {
      setSaving(false);
    }
  }
  return (
    <form className={styles.cameraSettings} onSubmit={event => {
      event.preventDefault();
      void save(event.currentTarget);
    }}>
      <h3>{t("stereoCompute")}</h3>
      <label className={styles.mode}>{t("stereoBackend")}
        <select name="backend" key={config.requested} defaultValue={config.requested} disabled={saving}>
          <option value="auto">{t("stereoAuto")}</option>
          <option value="cpu">CPU · StereoSGBM</option>
          <option value="cuda">CUDA · libSGM</option>
        </select>
      </label>
      <label className={styles.mode}>{t("stereoDisparities")}
        <select name="disparities" key={config.cuda_disparities} defaultValue={config.cuda_disparities === "auto" ? 0 : config.cuda_disparities} disabled={saving}>
          <option value={0}>{t("stereoAuto")}</option>
          <option value={64}>64</option>
          <option value={128}>128</option>
          <option value={256}>256</option>
        </select>
      </label>
      <label className={styles.mode}>{t("stereoPaths")}
        <select name="paths" key={config.cuda_paths} defaultValue={config.cuda_paths} disabled={saving}>
          <option value={4}>4</option>
          <option value={8}>8</option>
        </select>
      </label>
      <button type="submit" disabled={saving}>{t("stereoApply")}</button>
      {config.requested !== "cpu" && !config.library_configured && <small>{t("stereoLibraryMissing")}</small>}
      {config.fallback_reason && <small>{t("stereoFallback")} · {config.fallback_reason}</small>}
      {failed ? <small role="alert">{t("saveFailure")}</small> : saved && <small role="status">{t("stereoSaved")}</small>}
    </form>
  );
}

function LiveViews({
  missionFrames,
  calibrationFrames,
  riderMode,
  startCamera,
  refresh,
  refreshing,
  checked,
  catalog,
  request,
  language,
  uuid,
}: Readonly<WorkspaceProps>) {
  const t = translate(language);
  const [pairs, setPairs] = useState<Pair[]>([]);
  const [issue, setIssue] = useState<"invalidKey" | "duplicate">();
  const [onlyLive, setOnlyLive] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState(false);
  const [focus, setFocus] = useState("");
  const [cameraDetails, setCameraDetails] = useState<Record<string, CameraDetails>>({});
  const [revision, setRevision] = useState(0);
  const [previews, setPreviews] = useState<Record<string, PreviewState>>({});
  const [seenShared, setSeenShared] = useState<string[]>([]);
  const [powerBusy, setPowerBusy] = useState("");
  const [powerError, setPowerError] = useState("");
  const [stereoConfig, setStereoConfig] = useState(catalog.stereo);
  useEffect(() => setStereoConfig(catalog.stereo), [catalog.stereo]);
  const discovery = useNativeCameras(request, revision);
  const { frames, missing, disconnect, questStatus } = useLive(request, pairs, 0, true);
  const usb = useUsbPreview(request, revision);
  useEffect(() => {
    const shared = frames.filter(item => item.id.startsWith("operator-")).map(item => item.id);
    setSeenShared(old => shared.every(id => old.includes(id)) ? old : [...new Set([...old, ...shared])]);
  }, [frames]);
  const report = useCallback((id: string, patch: Partial<PreviewState>) => {
    setPreviews(previous => {
      const current = previous[id] ?? { ready: false };
      if (previous[id] && Object.entries(patch).every(([key, value]) => current[key as keyof PreviewState] === value)) return previous;
      return { ...previous, [id]: { ...current, ...patch } };
    });
  }, []);
  useEffect(() => {
    const active = new Set([...discovery.cameras.map(camera => camera.id), "operator-rgbd"]);
    setPreviews(previous => Object.keys(previous).every(id => active.has(id)) ? previous : Object.fromEntries(Object.entries(previous).filter(([id]) => active.has(id))));
  }, [discovery.cameras]);
  const sources = catalog.sources.filter((source) => source.id !== "recording");
  const recent = new Set(catalog.recent_sources ?? []);
  for (const { frame } of frames) recent.add(frame.source_id);
  const owned = new Set(Object.values(previews).map(preview => preview.session));
  const passiveSessions = new Set(frames.filter(item => item.id.startsWith("operator-")).map(item => item.frame.session_id));
  const knownUsbState = usb.reason !== undefined;
  const feeds = frames.flatMap(({ frame, id }) => {
    // A cached analysis response must not restore a just-stopped USB preview.
    if (id === "operator-rgbd" && knownUsbState && !usb.streaming) return [];
    const source = sources.find((item) => item.id === frame.source_id);
    return source && !owned.has(frame.session_id) && (id.startsWith("operator-") || !passiveSessions.has(frame.session_id))
      ? [{ source, frame, id }] : [];
  });
  type Slot = { source: Source; frame?: Frame; id: string; native?: NativeCamera; shared?: boolean; ready?: boolean };
  const consumed = new Set<string>();
  const nativeCameras: NativeCamera[] = [...discovery.cameras.filter(camera => !onlyLive || camera.available === true || camera.streaming)];
  if (usb.available === true || usb.streaming || (!onlyLive && (usb.available === false || knownUsbState) && !feeds.some(feed => feed.source.id === "rgbd" && feed.id !== "operator-rgbd"))) {
    nativeCameras.push({ id: "operator-rgbd", source: "rgbd", name: "USB RGB / IR", url: api + "/usb-rgb-ir/preview.mjpg",
      available: usb.available, enabled: usb.enabled, streaming: usb.streaming, frame_age_seconds: usb.frame_age_seconds, reason: usb.reason });
  }
  const nativeSlots: Slot[] = nativeCameras.flatMap(native => {
    const source = sources.find(item => item.id === native.source);
    if (!source) return [];
    const preview = previews[native.id];
    const single = discovery.cameras.filter(camera => camera.source === native.source).length === 1;
    const shared = native.source === "rgbd" ? feeds.find(feed => feed.id === "operator-rgbd")
      : single ? feeds.find(feed => feed.source.id === native.source && feed.id.startsWith("tab-")) : undefined;
    if (shared) consumed.add(shared.id);
    const canPreview = native.streaming || native.source === "rider" && native.enabled === true;
    const ready = canPreview && preview?.ready;
    if (ready || shared) recent.add(source.id);
    return [{ source, id: native.id, native, ready, frame: native.enabled === false || native.reason === "stopping" ? undefined : shared?.frame ?? (canPreview ? preview?.frame : undefined), shared: !!shared }];
  });
  const displayedFeeds: Slot[] = [...nativeSlots, ...feeds.filter(feed => !consumed.has(feed.id))];
  const questSource = sources.find(item => item.id === "quest");
  if (questSource && questStatus && (questStatus.available === true || (!onlyLive && !displayedFeeds.some(row => row.source.id === "quest"))) && !displayedFeeds.some(row => row.id === "operator-quest")) {
    displayedFeeds.push({ source: questSource, id: "operator-quest" });
  }
  const knownShared = seenShared.flatMap(id => {
    const source = sources.find(item => id === "operator-" + item.id);
    const unavailable = onlyLive && ((source?.id === "quest" && questStatus && questStatus.available !== true)
      || (source?.id === "rgbd" && knownUsbState && usb.available !== true));
    return source && !unavailable && !displayedFeeds.some(row => row.source.id === source.id) ? [{ source, id }] : [];
  });

  const models = catalog.models.filter(
    (model) =>
      model.available &&
      model.id !== "demo" &&
      model.features.includes("objects"),
  );
  async function save(source: string, profile: string) {
    setSaving(true);
    setSaveError(false);
    try {
      await request(api + "/live-profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source, profile }),
      });
      refresh();
    } catch {
      setSaveError(true);
    } finally {
      setSaving(false);
    }
  }
  function mode(source = "default", name = "") {
    const prefs = catalog.live_profiles;
    if (!prefs) return null;
    const global = source === "default";
    const label = global ? t("defaultMode") : t("mode");
    const options = [
      { id: "raw", name: t("raw") },
      { id: "provider", name: t("sourceMode") },
      ...models,
    ];
    const value = prefs[source] ?? "inherit";
    return (
      <label className={styles.mode}>
        {label}
        <select
          aria-label={global ? label : label + " · " + name}
          data-profile={source}
          disabled={saving || refreshing}
          value={value}
          onChange={(event) => void save(source, event.target.value)}
        >
          {!global && (
            <option value="inherit">
              {t("inherit")} ·{" "}
              {options.find((o) => o.id === prefs.default)?.name ??
                prefs.default}
            </option>
          )}
          {value !== "inherit" && !options.some((o) => o.id === value) && (
            <option disabled value={value}>
              {value} · {t("missing")}
            </option>
          )}
          {options.map((o) => (
            <option key={o.id} value={o.id}>
              {o.name}
            </option>
          ))}
        </select>
      </label>
    );
  }
  const sharedSlots: Slot[] = [
    ...displayedFeeds.filter(row => !row.native && row.id.startsWith("operator-")),
    ...knownShared,
  ].sort((a, b) => a.id.localeCompare(b.id));
  const allSlots: Slot[] = [
    ...nativeSlots,
    ...sharedSlots,
    ...displayedFeeds.filter(row => !row.native && !row.id.startsWith("operator-")),
    ...sources
      .filter((item) => !onlyLive || (item.id !== "quest" || questStatus === undefined || questStatus.available === true)
        && (item.id !== "rgbd" || !knownUsbState || usb.available === true) && recent.has(item.id))
      .filter((item) => ![...displayedFeeds, ...knownShared].some((row) => row.source.id === item.id))
      .map((source) => ({
        source,
        id: "idle-" + source.id,
      })),
  ];
  useEffect(() => {
    calibrationFrames.current = allSlots.flatMap(({ frame, source }) =>
      frame && frame.source_id === source.id && frame.origin === "upload" && frame.images.rgb ? [frame] : []);
    missionFrames.current = allSlots.flatMap(({ frame, source }) =>
      frame && frame.source_id === source.id && ["xiaomi", "rider", "loona"].includes(source.id) ? [frame] : []);
    return () => { missionFrames.current = []; calibrationFrames.current = []; };
  });
  const selected = allSlots.find(slot => slot.id === focus);
  const activeCount = displayedFeeds.filter(slot => slot.ready || (slot.frame && Object.keys(slot.frame.images).length > 0)).length;
  function toggleDetails(id: string, view: DetailView) {
    setCameraDetails(previous => ({
      ...previous,
      [id]: { view, open: !(previous[id]?.open && previous[id].view === view) },
    }));
  }

  async function togglePower(camera: NativeCamera) {
    setPowerBusy(camera.id);
    setPowerError("");
    try {
      if (camera.source === "rgbd") await usb.setEnabled(!camera.enabled);
      else await discovery.setEnabled(camera, !camera.enabled);
    } catch { setPowerError(camera.id); }
    finally { setPowerBusy(""); }
  }

  function refreshCameras() {
    setSeenShared(frames.filter(item => item.id.startsWith("operator-")).map(item => item.id));
    setRevision(value => value + 1);
    refresh();
  }


  return (
    <>
      <section className={styles.sources}>
        <header>
          <h2>
            <Video size={18} />
            {t("active")} · {activeCount}
          </h2>
          <span>
            {t("recent")} · {catalog.recent_sources ? recent.size : "—"}
          </span>
          <button type="button" className={styles.refreshCameras} onClick={refreshCameras} disabled={refreshing || discovery.checking} aria-busy={discovery.checking || usb.checking}>
            <RotateCcw size={16} /> {t("refresh")}
          </button>
          <label>
            <input
              type="checkbox"
              checked={onlyLive}
              onChange={(event) => {
                setFocus("");
                setSeenShared(frames.filter(item => item.id.startsWith("operator-")).map(item => item.id));
                setOnlyLive(event.target.checked);
              }}
            />
            {t("onlyLive")}
          </label>
        </header>
        <small aria-live="polite">
          {checked} · {usb.checking && `USB RGB/IR · ${t("loading")} · `}{t("passive")}
        </small>
        <details>
          <summary>{t("cameraSettings")} <ChevronDown size={16} /></summary>
          {mode()}
          {stereoConfig && <StereoControls
            config={stereoConfig} onApplied={setStereoConfig} request={request} t={t}
          />}
          {saveError && <p role="alert">{t("saveFailure")}</p>}
          <div className={styles.dock}>
          {pairs.length < 4 && (
            <form
              className={styles.pair}
              onSubmit={(event) => {
                event.preventDefault();
                const form = event.currentTarget;
                const code = String(new FormData(form).get("code"))
                  .replace(/\s/g, "")
                  .toLowerCase();
                if (!/^[0-9a-f]{32}$/.test(code)) return setIssue("invalidKey");
                if (pairs.some((row) => row.code === code))
                  return setIssue("duplicate");
                setPairs([...pairs, { code, id: "pair-" + uuid() }]);
                setIssue(undefined);
                form.reset();
              }}
            >
              <label>
                {t("key")}
                <input
                  type="password"
                  autoComplete="off"
                  name="code"
                  maxLength={64}
                  required
                  onChange={() => setIssue(undefined)}
                />
              </label>
              <button type="submit">{t("connect")}</button>
            </form>
          )}
          {issue && <small role="alert">{t(issue)}</small>}
          <small>{t(catalog.automation ? "automatic" : "private")}</small>
          </div>
          {pairs.map(({ id }, index) => {
          const frame = frames.find((item) => item.id === id)?.frame;
          const source = sources.find((item) => item.id === frame?.source_id);
          return (
            <div key={id} className={styles.connection}>
              <span>
                {t("paired")} {index + 1} ·{" "}
                {source?.name ??
                  t(missing.includes(id) ? "noView" : "loading")}
              </span>
              <button
                onClick={() => {
                  disconnect(id);
                  setPairs(pairs.filter((pair) => pair.id !== id));
                  setIssue(undefined);
                }}
              >
                {t("disconnect")}
              </button>
            </div>
          );
          })}
        </details>
      </section>
      <div
        className={styles.wall}
        data-focus={!!selected}
        aria-label={t("wall")}
      >
        {allSlots.map(({ source, frame, id, native, ready, shared }) => {
          const Icon = icons[source.id as keyof typeof icons] ?? Camera;
          const href = routes[source.id];
          const same = allSlots.filter((feed) => feed.source.id === source.id);
          const cameraName = id === "operator-rgbd"
            ? "USB RGB / IR" : native?.name ?? source.name;
          const name = cameraName + (same.length > 1 ? " · " + (same.findIndex(feed => feed.id === id) + 1) : "");
          const live = !!ready || !!(frame && Object.keys(frame.images).length);
          const hidden = !!selected && selected.id !== id;
          const detail = cameraDetails[id];
          const detailId = `vision-details-${id}`;
          const state = discovery.states[source.id as keyof typeof discovery.states];
          const quest = id === "operator-quest" || id === "idle-quest" ? questStatus : undefined;
          const nativeImage = native && native.url && (native.streaming || native.source === "rider" && native.enabled === true) && (
            <NativeImage
              key={id}
              revision={revision}
              camera={native}
              startCamera={startCamera}
              analyze={!shared && native.source !== "rgbd"}
              report={report}
              name={name}
              hidden={false}
            />
          );
          const powerControl = native && (native.source === "rgbd" || native.powerEntity) && native.enabled !== null;
          const powerLabel = t(native?.enabled ? "disableCamera" : "enableCamera");
          const standby = !live && (
            <div className={styles.standby}>
              <Icon size={29} strokeWidth={1.5} />
              {native ? (
                <strong>{t(native.reason === "stopping" || native.robotControl?.media_stopping ? "cameraStopping" : native.reason === "frame_expired" ? "cameraFrameExpired" : native.reason === "capture_failed" ? "cameraCaptureFailed"
                  : native.available !== true ? (native.available === false ? "cameraDisconnected" : native.reason === "unknown" ? "cameraUnknown" : "sourceUnavailable")
                  : native.enabled === null ? "cameraUnknown" : native.enabled === false ? "cameraDisabled" : native.streaming ? "noSignal" : "cameraEnabledNoFrame")}</strong>
              ) : quest ? (
                <strong>{t(quest.reason === "frame_expired" ? "cameraFrameExpired" : quest.available === null ? "cameraUnknown" : quest.available === false ? "sourceUnavailable" : quest.enabled === false ? "cameraDisabled" : "cameraEnabledNoFrame")}</strong>
              ) : id === "operator-rgbd" ? (
                <strong>{t(usb.available === true ? "cameraConnected" : usb.available === false ? "cameraDisconnected" : "sourceUnavailable")}</strong>
              ) : recent.has(source.id) ? (
                <>
                  <strong className={styles.received}>{t("received")}</strong>
                  <small>{t("hidden")}</small>
                </>
              ) : (
                <strong>{t(native ? (previews[id] ? "noSignal" : "loading") : state === "unavailable" ? "sourceUnavailable" : "idle")}</strong>
              )}
              {source.id === "quest" && <small>{t("headset")}</small>}
              {["usb", "rgbd", "rtsp"].includes(source.id) && id !== "operator-rgbd" && (
                <small>{t("provider")}</small>
              )}
            </div>
          );
          const status = frame
            ? `${frame.profile === "raw" ? frame.analysis_location === "local" ? "Rider-Pi" : t("raw") : frame.profile + " · " + frame.diagnostics.device.toUpperCase()} · ${frame.diagnostics.elapsed_ms.toFixed(1)} ms · #${frame.sequence}`
            : t(live ? "raw" : "noSignal");
          const details = (
            <>
              <small className={styles.liveStatus} title={status}>{status}</small>
              <div className={styles.liveActions}>
                <button type="button" data-camera-objects aria-label={`${t("objects")} · ${name}`}
                  aria-pressed={detail?.open === true && detail.view === "objects"}
                  aria-controls={detail ? detailId : undefined}
                  onClick={() => toggleDetails(id, "objects")}>
                  {t("objects")} · {frame && frame.profile !== "raw" ? frame.objects.length : "—"}
                </button>
                <button type="button" data-camera-settings aria-label={`${t("settings")} · ${name}`}
                  aria-pressed={detail?.open === true && detail.view === "settings"}
                  aria-controls={detail ? detailId : undefined}
                  onClick={() => toggleDetails(id, "settings")}>
                  {t("settings")}
                </button>
                {href && <a className={styles.openPanel} target="_blank" rel="noopener noreferrer" href={href}>{t("open")} ↗</a>}
              </div>
            </>
          );
          return (
            <div className={styles.cameraColumn} key={id} data-camera-column={id} hidden={hidden}>
              <article
                className={styles.card}
                data-slot={hidden ? undefined : source.id}
                data-device={frame?.frame_ref?.device_id}
                data-effective={frame?.profile}
                data-available={native?.available ?? quest?.available ?? undefined}
                data-enabled={native?.enabled ?? quest?.enabled ?? undefined}
                data-live={!hidden && live ? source.id : undefined}
              >
                <header>
                  <h2>
                    <Icon size={18} />
                    <span title={name}>{name}</span>
                  </h2>
                  <div className={styles.cameraState}>
                    <span className={styles.onAir} style={live ? undefined : { visibility: "hidden" }} aria-hidden={!live}>
                      {t("live")}
                    </span>
                    {powerControl && <button type="button" data-camera-power aria-label={`${powerLabel} · ${name}`}
                      disabled={!!powerBusy || native.reason === "stopping" || (!native.enabled && native.available !== true)}
                      title={powerError === id ? t("cameraPowerError") : undefined}
                      onClick={() => void togglePower(native)}>{powerLabel}</button>}
                  </div>
                </header>
                <Viewer frame={frame} t={t} live={{ nativeImage, nativeReady: !!ready, preferNativeRgb: native?.source === "rgbd", standby, details, enlarge: (
                  <button type="button" disabled={!live && selected?.id !== id} onClick={() => setFocus(selected ? "" : id)}>
                    {t(selected ? "restore" : "enlarge")}
                  </button>
                ) }} />
                {(powerError === id || native?.robotControl || quest?.control) && (
                  <div className={styles.cameraControls}>
                    {powerError === id && <small role="alert">{t("cameraPowerError")}</small>}
                    {native?.robotControl && <RobotCameraControls state={native.robotControl} command={discovery.commandRobot} language={language} />}
                    {quest?.control && <QuestSensorControls control={quest.control} language={language}
                      command={(sensors, expectedRevision) => request(api + "/quest/control", {
                        method: "PUT", cache: "no-store", headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ ...sensors, expected_revision: expectedRevision }), signal: AbortSignal.timeout(6000),
                      })} />}
                  </div>
                )}
              </article>
              {detail && (
                <section id={detailId} className={`${styles.sources} ${styles.cameraDetails}`}
                  aria-label={`${name} · ${t(detail.view)}`} data-camera-details={source.id} hidden={!detail.open}>
                  <header><h2>{name}</h2></header>
                  <div hidden={detail.view !== "objects"}>
                    <ObjectBrowser frame={frame} t={t} request={request} />
                  </div>
                  {detail.view === "settings" && (
                    <div className={styles.cameraSettings}>
                      {source.id === "rider" && riderMode
                        ? riderMode(catalog.rider_owner, refresh)
                        : mode(source.id, name)}
                      {source.id === "quest" && <QuestProfileControls status={quest} frame={frame} request={request} t={t} />}
                      {source.id === "quest" && stereoConfig && <>
                        <small>{t("stereoShared")}</small>
                        <StereoControls config={stereoConfig} onApplied={setStereoConfig} request={request} t={t} />
                      </>}
                      <h3>{t("features")}</h3>
                      <div className={styles.tags}>
                        {capabilities(source, t).map(label => <span key={label}>{label}</span>)}
                      </div>
                      <p>{t("recognition")} · {models.map(m => m.name).join(" / ") || t("missing")}</p>
                      <p>{t("tracking")} · {t("camera")} · {t("quality")}</p>
                    </div>
                  )}
                </section>
              )}
            </div>
          );
        })}
      </div>
      {!activeCount && <p role="status">{t("waiting")}</p>}
      <details className={styles.sources}>
        <summary>
          {t("panels")}
          <ChevronDown size={16} />
        </summary>
        <div className={styles.links}>
          {panels.map(([title, url]) => (
            <a key={url} target="_blank" rel="noopener noreferrer" href={url}>
              {title} ↗
            </a>
          ))}
        </div>
      </details>
    </>
  );
}

function Workspace(props: Readonly<WorkspaceProps>) {
  const { language } = props;
  const t = translate(language);
  const { tab, setTab } = props;
  const [calibrationMode, setCalibrationMode] = useState<"room" | "usb">("room");

  return (
    <>
      <div className={styles.bar}>
        <div>
          <h1>
            <Aperture size={28} /> Venom Vision
          </h1>
          {(tab === "live" || tab === "library") && <p>{t(tab === "live" ? "liveHint" : "info")}</p>}
        </div>
        <div className={styles.layers}>
          <button aria-pressed={tab === "live"} onClick={() => setTab("live")}>
            <Video size={16} /> {t("live")}
          </button>
          <button
            aria-pressed={tab === "library"}
            onClick={() => setTab("library")}
          >
            <FileVideo size={16} /> {t("library")}
          </button>
          <button aria-pressed={tab === "maps"} onClick={() => setTab("maps")}>
            <Layers size={16} /> {t("mapsTab")}
          </button>
          <button aria-pressed={tab === "calibration"} onClick={() => setTab("calibration")}>
            <Focus size={16} /> {t("calibrationTab")}
          </button>
        </div>
      </div>
      {props.cameraContext}
      <div hidden={tab === "maps" || tab === "calibration"}>
        {tab !== "library" ? <LiveViews {...props} /> : <Library {...props} />}
      </div>
      {tab === "calibration" && <>
        <div className={styles.layers} role="group" aria-label="Tryb kalibracji">
          <button type="button" aria-pressed={calibrationMode === "room"} onClick={() => setCalibrationMode("room")}>Pomieszczenie · naturalne punkty</button>
          <button type="button" aria-pressed={calibrationMode === "usb"} onClick={() => setCalibrationMode("usb")}>USB · wzornik i optyka</button>
        </div>
        {calibrationMode === "room" ? <RoomCalibration request={props.request} frames={props.calibrationFrames} /> : <UsbCamera request={props.request} t={t} />}
      </>}
    </>
  );
}

function Library({
  catalog,
  language,
  ...transport
}: Readonly<PanelProps & { catalog: Catalog }>) {
  const t = translate(language);
  const [selected, setSelected] = useState([
    catalog.sources.find((item) => item.id === "rgbd")?.id ??
      catalog.sources[0].id,
  ]);
  const [compare, setCompare] = useState(false);
  const [profile, setProfile] = useState("demo");
  const [file, setFile] = useState<File>();
  const input = useRef<HTMLInputElement>(null);

  function choose(id: string) {
    if (!compare) setSelected([id]);
    else if (!selected.includes(id)) setSelected([...selected, id]);
    else if (selected.length > 1)
      setSelected(selected.filter((item) => item !== id));
    if (id !== "recording") setFile(undefined);
  }
  function load(media?: File) {
    if (!media) return;
    setCompare(false);
    setSelected(["recording"]);
    setFile(media);
  }

  return (
    <>
      <section className={styles.sources}>
        <header>
          <h2>{t("sources")}</h2>
          <label>
            <input
              type="checkbox"
              checked={compare}
              disabled={!!file}
              onChange={(event) => {
                setCompare(event.target.checked);
                if (!event.target.checked) setSelected(selected.slice(0, 1));
              }}
            />
            {t("compare")}
          </label>
        </header>
        <div className={styles.grid}>
          {catalog.sources.map((source) => {
            const Icon = icons[source.id as keyof typeof icons] ?? Camera;
            const checked = selected.includes(source.id);
            return (
              <button
                key={source.id}
                aria-pressed={checked}
                data-source={source.id}
                disabled={compare && !checked && selected.length >= 4}
                onClick={() => choose(source.id)}
              >
                <Icon size={20} />
                <span>{source.name}</span>
                {checked && <Check size={16} />}
              </button>
            );
          })}
        </div>
        <div className={styles.settings}>
          <label>
            <Focus size={17} />
            {t("model")}
            <select
              value={profile}
              onChange={(e) => setProfile(e.target.value)}
            >
              {catalog.models.map((model) => (
                <option
                  key={model.id}
                  value={model.id}
                  disabled={!model.available}
                >
                  {model.name}
                  {model.available ? "" : " · " + t("missing")}
                </option>
              ))}
            </select>
          </label>
          <input
            hidden
            ref={input}
            type="file"
            accept="image/jpeg,image/png,video/mp4,video/webm"
            onChange={(e) => {
              load(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          {file ? (
            <button onClick={() => setFile(undefined)}>
              <X size={16} />
              {t("clear")}
            </button>
          ) : (
            <button onClick={() => input.current?.click()}>
              <Upload size={16} />
              {t("upload")}
            </button>
          )}
          <small>{t("files")}</small>
          {profile === "demo" && <small>{t("demoHint")}</small>}
        </div>
      </section>
      <div className={styles.views}>
        {catalog.sources
          .filter((source) => selected.includes(source.id))
          .map((source) => (
            <View
              key={source.id + "-" + profile + "-" + (file ? "file" : "demo")}
              {...transport}
              source={source}
              profile={profile}
              file={file}
              t={t}
            />
          ))}
      </div>
    </>
  );
}

export default function VisionPanel(props: Readonly<PanelProps>) {
  const t = translate(props.language);
  const [catalog, setCatalog] = useState<Catalog>();
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [checked, setChecked] = useState("");
  const missionFrames = useRef<Frame[]>([]);
  const calibrationFrames = useRef<Frame[]>([]);
  const [cameraNavigationError,setCameraNavigationError]=useState(false);
  const [cameraTarget, setCameraTarget] = useState<{source:string;device?:string;object:string}>();
  const cameraFocus = useRef<number | undefined>(undefined);
  const lastMapHref = useRef<string | undefined>(undefined);
  const [refreshing, setRefreshing] = useState(false);
  const [tab, setTab] = useState<"live" | "library" | "maps" | "calibration">("live");
  useEffect(() => {
    function readRoute() {
      const params = new URLSearchParams(window.location.search);
      const object = params.get("object"), source = params.get("source");
      const view = params.get("view");
      if (view === "live") {
        setTab("live");
        setCameraTarget(object && source ? {object, source, device: params.get("device") ?? undefined} : undefined);
      } else {
        setCameraTarget(undefined);
        setCameraNavigationError(false);
        if (view === "library" || view === "calibration") setTab(view);
        else if (object || view || (params.has("map") && params.has("revision"))) {
          lastMapHref.current = window.location.href;
          setTab("maps");
        } else setTab("live");
      }
    }
    readRoute();
    window.addEventListener("popstate", readRoute);
    window.addEventListener("vision-route", readRoute);
    return () => {
      window.removeEventListener("popstate", readRoute);
      window.removeEventListener("vision-route", readRoute);
    };
  }, []);
  function openObject(id:string) {
    const url = new URL(window.location.href);
    url.searchParams.set("object", id);
    url.searchParams.set("view", "objects");
    url.searchParams.delete("source");
    url.searchParams.delete("device");
    if (url.href !== window.location.href) window.history.pushState(null, "", url);
    window.dispatchEvent(new Event("vision-route"));
  }
  function openCamera(source: string, device: string | undefined, id: string, map?: {map_id:string;revision:string}) {
    const url = new URL(window.location.href);
    url.searchParams.set("object", id);
    url.searchParams.set("view", "objects");
    if (map) {
      url.searchParams.set("map", map.map_id);
      url.searchParams.set("revision", map.revision);
    } else {
      url.searchParams.delete("map");
      url.searchParams.delete("revision");
    }
    window.history.replaceState(null, "", url);
    lastMapHref.current = url.href;
    url.searchParams.set("source", source);
    if (device) url.searchParams.set("device", device); else url.searchParams.delete("device");
    url.searchParams.set("view", "live");
    window.history.pushState(null, "", url);
    window.dispatchEvent(new Event("vision-route"));
  }
  useEffect(() => {
    if (!cameraTarget || tab !== "live" || !catalog) return;
    cameraFocus.current = requestAnimationFrame(() => {
      const slots = [...document.querySelectorAll<HTMLElement>("[data-slot]")]
        .filter(element => element.dataset.slot === cameraTarget.source);
      const exact = slots.find(element => cameraTarget.device && element.dataset.device === cameraTarget.device);
      const fallback = slots.filter(element => !cameraTarget.device || !element.dataset.device);
      const target = exact ?? (fallback.length === 1 ? fallback[0] : undefined);
      setCameraNavigationError(!target);
      if (target) {
        target.setAttribute("tabindex", "-1");
        target.focus({preventScroll:true});
        target.scrollIntoView({block:"start"});
      }
    });
    return () => {if (cameraFocus.current !== undefined) cancelAnimationFrame(cameraFocus.current);};
  }, [cameraTarget, tab, catalog]);
  function changeTab(next: typeof tab) {
    if (next === tab) return;
    if (tab === "maps") lastMapHref.current = window.location.href;
    const url = new URL(next === "maps" && lastMapHref.current ? lastMapHref.current : window.location.href);
    if (next !== "maps" || !lastMapHref.current) {
      for (const param of ["map", "revision", "object", "source", "device"]) url.searchParams.delete(param);
      url.searchParams.set("view", next);
    }
    if (url.href !== window.location.href) window.history.pushState(null, "", url);
    window.dispatchEvent(new Event("vision-route"));
  }
  const refresh = useCallback(() => setAttempt((n) => n + 1), []);
  const { request } = props;
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setRefreshing(true);
    request<Catalog>(api + "/status", { signal, cache: "no-store" })
      .then((result) => {
        if (!result.sources.length || !result.models.length)
          throw new Error("empty");
        if (!signal.aborted) {
          setCatalog(result);
          setChecked(new Date().toLocaleTimeString(props.language));
          setFailed(false);
        }
      })
      .catch(() => {
        if (!signal.aborted) {
          setFailed(true);
        }
      })
      .finally(() => {
        if (!signal.aborted) setRefreshing(false);
      });
    return () => controller.abort();
  }, [request, attempt, props.language]);
  return (
    <CatalogNames request={request} language={props.language} onOpen={openObject}>
    <section className={styles.panel} lang={props.language}>
      {failed && (
        <div role="alert" className={styles.alert}>
          {t("unavailable")}
          <button
            onClick={() => {
              setFailed(false);
              setAttempt(attempt + 1);
            }}
          >
            {t("retry")}
          </button>
        </div>
      )}
      {!failed && !catalog && <p role="status">{t("loading")}</p>}
      {catalog && (
        <Workspace
          {...props}
          catalog={catalog}
          missionFrames={missionFrames}
          calibrationFrames={calibrationFrames}
          refresh={refresh}
          refreshing={refreshing}
          checked={checked}
          tab={tab}
          setTab={changeTab}
          cameraContext={tab === "live" && cameraTarget ? <section className={styles.scanPane}>
            <ObjectCardLink id={cameraTarget.object}>{t("objectOpen")}</ObjectCardLink>
            <ObjectMemory id={cameraTarget.object} request={request} t={t}/>
            {cameraNavigationError && <p role="status">{t("objectCameraUnavailable")}</p>}
          </section> : undefined}
        />
      )}
      <div hidden={tab !== "maps"}>
      <SpatialMaps request={request} uuid={props.uuid} t={t} lang={props.language} active={tab === "maps"} onCamera={openCamera}/>
      <MissionPreview frames={() => missionFrames.current} request={request} t={t} lang={props.language} />
      <MissionTimeline request={request} t={t} lang={props.language} />
      <ActiveReplayPreview t={t} />
      </div>
    </section>
    </CatalogNames>
  );
}
