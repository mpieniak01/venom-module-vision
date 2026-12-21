"use client";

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
  type Source,
  type Layer,
} from "./stream";
import { useLive, type Pair } from "./live";
import styles from "./vision.module.css";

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
const layers: Layer[] = ["rgb", "segmentation", "depth", "ir", "right"];

function layerLabel(layer: Layer, t: Translate) {
  if (layer === "ir" || layer === "rgb") return layer.toUpperCase();
  return t(layer);
}

function Overlay({ frame }: Readonly<{ frame: Frame }>) {
  return (
    <div className={styles.overlay} aria-hidden="true">
      {frame.objects.map(
        ({ bbox: [x, y, x2, y2], label, score, track_id, motion }) => (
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
              #{track_id} {label} · {Math.round(score * 100)}%
            </span>
          </div>
        ),
      )}
    </div>
  );
}

function depthLabel(frame: Frame, t: Translate) {
  const kind = frame.depth_kind;
  if (kind === "stereo") return "Stereo";
  if (kind === "none") return "—";
  return t(kind);
}

function Viewer({ frame, t }: Readonly<{ frame: Frame; t: Translate }>) {
  const [layer, setLayer] = useState<Layer>("rgb");
  const [boxes, setBoxes] = useState(true);
  const active = frame.images[layer] ? layer : "rgb";
  return (
    <>
      <div role="group" aria-label={t("layers")} className={styles.layers}>
        {layers
          .filter((key) => frame.images[key])
          .map((key) => (
            <button
              key={key}
              aria-pressed={key === active}
              onClick={() => setLayer(key)}
              data-layer={key}
            >
              {layerLabel(key, t)}
            </button>
          ))}
        {frame.profile !== "raw" && (
          <button
            disabled={active === "right"}
            title={t("boxes")}
            aria-label={t("boxes")}
            aria-pressed={boxes && active !== "right"}
            onClick={() => setBoxes(!boxes)}
          >
            <Scan size={17} />
          </button>
        )}
      </div>
      <div className={styles.scene}>
        <div
          className={styles.viewport}
          style={{
            aspectRatio: frame.width / frame.height,
            maxWidth: (56 * frame.width) / frame.height + "vh",
          }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element -- transient API data URI */}
          <img
            src={frame.images[active]}
            alt={layerLabel(active, t)}
            width={frame.width}
            height={frame.height}
          />
          {frame.profile !== "raw" && boxes && active !== "right" && (
            <Overlay frame={frame} />
          )}
        </div>
      </div>
    </>
  );
}

function Results({ frame, t }: Readonly<{ frame: Frame; t: Translate }>) {
  const { camera, objects, quality } = frame;
  const blind =
    quality?.limited_view ||
    quality?.state === "too_dark" ||
    quality?.state === "overexposed";
  return (
    <>
      <div className={styles.metrics}>
        {quality && (
          <>
            <span>
              {t("quality")} · <b>{t(quality.state)}</b> · {quality.luma_median}
              /255
              {quality.enhanced && " · " + t("enhanced")}
            </span>
            <span>
              {t("rejected")} · {quality.rejected}
            </span>
          </>
        )}
        <span>
          <Activity size={15} />
          {t("camera")} · <b>{motionLabel(t, camera.state)}</b>
        </span>
        <span>
          X {camera.dx_px.toFixed(1)} / Y {camera.dy_px.toFixed(1)} px
        </span>
        {frame.depth_kind !== "none" && (
          <span>
            {t("depth")} · {depthLabel(frame, t)}
          </span>
        )}
      </div>
      <h3>
        {t("objects")} <small>{objects.length}</small>
      </h3>
      <ul className={styles.objects}>
        {objects.length === 0 && <li>{t(blind ? "noEvidence" : "none")}</li>}
        {objects.map((item) => (
          <li key={item.track_id} data-moving={item.motion === "moving"}>
            <b>#{item.track_id}</b>
            <strong>{item.label}</strong>
            <span>{Math.round(item.score * 100)}%</span>
            <span>{motionLabel(t, item.motion)}</span>
            {item.distance_m != null &&
              (frame.depth_kind === "sensor" ||
                frame.depth_kind === "stereo") && (
                <b>{item.distance_m.toFixed(2)} m</b>
              )}
          </li>
        ))}
      </ul>
    </>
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

function WifiCamera({ startCamera, request, language }: Readonly<PanelProps>) {
  const t = translate(language);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState<
    "loading" | "wifiFailed" | "wifiMultiple" | "wifiStale" | "received"
  >();
  useEffect(() => {
    if (!running || !startCamera) return;
    const controller = new AbortController();
    const image = new Image();
    let stop: (() => void) | undefined;
    const fail = () => {
      if (controller.signal.aborted) return;
      setMessage("wifiFailed");
      setRunning(false);
    };
    const timeout = window.setTimeout(fail, 20000);
    image.onerror = fail;
    request<{ entity_id: string; camera_live: boolean }[]>(
      "/api/v1/smart-home/devices",
      { signal: controller.signal, cache: "no-store" },
    )
      .then((devices) => {
        if (controller.signal.aborted) return;
        const cameras = devices.filter(
          (d) =>
            d.camera_live &&
            /^(camera|switch)\.[a-z0-9_]{1,100}$/.test(d.entity_id),
        );
        if (cameras.length !== 1) {
          setMessage(cameras.length ? "wifiMultiple" : "wifiFailed");
          setRunning(false);
          return;
        }
        image.src =
          "/api/v1/smart-home/devices/" +
          cameras[0].entity_id +
          "/camera-analysis/live";
        stop = startCamera({
          source: "xiaomi",
          getFrame: () => image,
          onResult: (result) => {
            if (controller.signal.aborted) return;
            if (result) {
              window.clearTimeout(timeout);
              setMessage("received");
            } else setMessage((old) => (old === "loading" ? old : "wifiStale"));
          },
        });
      })
      .catch(fail);
    return () => {
      controller.abort();
      window.clearTimeout(timeout);
      stop?.();
      image.onerror = null;
      image.removeAttribute("src");
    };
  }, [running, request, startCamera]);
  return (
    <div className={styles.connection}>
      <button
        type="button"
        aria-pressed={running}
        onClick={() => {
          setMessage(running ? undefined : "loading");
          setRunning(!running);
        }}
      >
        <Wifi size={16} /> {t(running ? "wifiStop" : "wifiStart")}
      </button>
      <small role="status">{message && t(message)}</small>
    </div>
  );
}
type WorkspaceProps = PanelProps & {
  catalog: Catalog;
  refresh: () => void;
  refreshing: boolean;
  checked: string;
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

function LiveViews({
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
  const [onlyLive, setOnlyLive] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState(false);
  const [focus, setFocus] = useState("");
  const { frames, missing, disconnect } = useLive(request, pairs);
  const sources = catalog.sources.filter((source) => source.id !== "recording");
  const recent = new Set(catalog.recent_sources);
  for (const { frame } of frames) recent.add(frame.source_id);
  useEffect(() => {
    const update = () => {
      if (!document.hidden) refresh();
    };
    const timer = window.setInterval(update, 15000);
    document.addEventListener("visibilitychange", update);
    const changed=(e:StorageEvent)=>{if(e.key==="vision-mode")update()};
    window.addEventListener("storage",changed);
    return () => {
      window.removeEventListener("storage",changed);
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", update);
    };
  }, [refresh]);
  const feeds = frames.flatMap(({ frame, id }) => {
    const source = sources.find((item) => item.id === frame.source_id);
    return source ? [{ source, frame, id }] : [];
  });
  const selected = feeds.find((row) => row.id === focus);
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
  const slots: { source: Source; frame?: Frame; id: string }[] = selected
    ? [selected]
    : [
        ...feeds,
        ...sources
          .filter((item) => !onlyLive || recent.has(item.id))
          .filter((item) => !feeds.some((row) => row.source.id === item.id))
          .map((source) => ({ source, id: "idle-" + source.id })),
      ];

  return (
    <>
      <section className={styles.sources}>
        <header>
          <h2>
            <Video size={18} />
            {t("active")} · {feeds.length}
          </h2>
          <span>
            {t("recent")} · {catalog.recent_sources ? recent.size : "—"}
          </span>
          <button type="button" onClick={refresh} disabled={refreshing}>
            <RotateCcw size={16} /> {t("refresh")}
          </button>
          <label>
            <input
              type="checkbox"
              checked={onlyLive}
              onChange={(event) => {
                setFocus("");
                setOnlyLive(event.target.checked);
              }}
            />
            {t("onlyLive")}
          </label>
        </header>
        <small aria-live="polite">
          {checked} · {t("passive")}
        </small>
        {mode()}
        {saveError && <p role="alert">{t("saveFailure")}</p>}
        <div className={styles.dock}>
          {startCamera && (
            <WifiCamera {...{ startCamera, request, language, uuid }} />
          )}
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
          const feed = feeds.find((item) => item.id === id);
          return (
            <div key={id} className={styles.connection}>
              <span>
                {t("paired")} {index + 1} ·{" "}
                {feed?.source.name ??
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
      </section>
      {!feeds.length && <p role="status">{t("waiting")}</p>}
      <div
        className={styles.wall}
        data-focus={!!selected}
        aria-label={t("wall")}
      >
        {slots.map(({ source, frame, id }) => {
          const Icon = icons[source.id as keyof typeof icons] ?? Camera;
          const href = routes[source.id];
          const same = feeds.filter((feed) => feed.source.id === source.id);
          const info = capabilities(source, t);
          return (
            <article
              className={styles.card}
              key={id}
              data-slot={source.id}
              data-effective={frame?.profile}
              data-live={frame && source.id}
            >
              <header>
                <h2>
                  <Icon size={18} />
                  {source.name}
                  {frame && same.length > 1
                    ? " · " + (same.findIndex((feed) => feed.id === id) + 1)
                    : ""}
                </h2>
                {frame && <span className={styles.onAir}>{t("live")}</span>}
              </header>
              {source.id==="rider"&&riderMode?riderMode(catalog.rider_owner,refresh):mode(source.id, source.name)}
              {frame ? (
                <>
                  <Viewer frame={frame} t={t} />
                  <div className={styles.connection}>
                    <small>
                      {frame.profile === "raw"
                        ? frame.analysis_location === "local" ? "Rider-Pi" : t("raw")
                        : frame.profile +
                          " · " +
                          frame.diagnostics.device.toUpperCase()}{" "}
                      · {frame.diagnostics.elapsed_ms.toFixed(1)} ms · #
                      {frame.sequence}
                    </small>
                    <button onClick={() => setFocus(selected ? "" : id)}>
                      {t(selected ? "restore" : "enlarge")}
                    </button>
                  </div>
                  {frame.profile !== "raw" && <Results frame={frame} t={t} />}
                </>
              ) : (
                <div className={styles.standby}>
                  <Icon size={29} strokeWidth={1.5} />
                  {recent.has(source.id) ? (
                    <>
                      <strong className={styles.received}>
                        {t("received")}
                      </strong>
                      <small>{t("hidden")}</small>
                    </>
                  ) : (
                    <strong>{t("idle")}</strong>
                  )}
                  {source.id === "quest" && <small>{t("headset")}</small>}
                  {["usb", "rgbd", "rtsp"].includes(source.id) && (
                    <small>{t("provider")}</small>
                  )}
                </div>
              )}
              <div className={styles.tags}>
                {info.map((label) => (
                  <span key={label}>{label}</span>
                ))}
              </div>
              <details>
                <summary>
                  {t("features")}
                  <ChevronDown size={16} />
                </summary>
                <p>
                  {t("recognition")} ·{" "}
                  {models.map((m) => m.name).join(" / ") || t("missing")}
                </p>
                <p>
                  {t("tracking")} · {t("camera")} · {t("quality")}
                </p>
              </details>
              {href && (
                <a
                  className={styles.openPanel}
                  target="_blank"
                  rel="noopener noreferrer"
                  href={href}
                >
                  {t("open")} ·{" "}
                  {source.id === "quest"
                    ? "Venom XR"
                    : href === "/smart-life"
                      ? "Smart Life"
                      : source.name}{" "}
                  ↗
                </a>
              )}
            </article>
          );
        })}
      </div>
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
  const [live, setLive] = useState(true);

  return (
    <>
      <div className={styles.bar}>
        <div>
          <h1>
            <Aperture size={28} /> Venom Vision
          </h1>
          <p>{t(live ? "liveHint" : "info")}</p>
        </div>
        <div className={styles.layers}>
          <button aria-pressed={live} onClick={() => setLive(true)}>
            <Video size={16} /> {t("live")}
          </button>
          <button
            aria-pressed={!live}
            onClick={() => {
              setLive(false);
            }}
          >
            <FileVideo size={16} /> {t("library")}
          </button>
        </div>
      </div>
      {live ? <LiveViews {...props} /> : <Library {...props} />}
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
  const [refreshing, setRefreshing] = useState(false);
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
          setCatalog((old) => old && { ...old, recent_sources: undefined });
        }
      })
      .finally(() => {
        if (!signal.aborted) setRefreshing(false);
      });
    return () => controller.abort();
  }, [request, attempt, props.language]);
  return (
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
          refresh={refresh}
          refreshing={refreshing}
          checked={checked}
        />
      )}
    </section>
  );
}
