import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRobotControls, type RobotControl } from "./robot-camera-control";
import type { startVisionStream } from "@/lib/optional-modules/vision-stream";
import type { Frame, Transport } from "./stream";
import { validFrame } from "./live";
import { useCameraStatus } from "./camera-status";

export type CameraState = {
  available: boolean | null;
  enabled: boolean | null;
  streaming: boolean;
  frame_age_seconds?: number | null;
  reason?: string;
  requested_enabled?: boolean | null;
  capture_active?: boolean | null;
};
export type NativeCamera = CameraState & {
  id: string;
  source: "xiaomi" | "rider" | "loona" | "rgbd";
  url: string;
  snapshot?: boolean;
  powerEntity?: string;
  robotControl?: RobotControl;
  name?: string;
};
type DiscoveryState = "checking" | "inactive" | "unavailable";
type SourceId = Exclude<NativeCamera["source"], "rgbd">;
const sourceOrder: SourceId[] = ["xiaomi", "rider", "loona"];
type Discovery = { cameras: NativeCamera[]; states: Record<SourceId, DiscoveryState> };
const empty: Discovery = {
  cameras: [],
  states: { xiaomi: "checking", rider: "checking", loona: "checking" },
};
type WifiCamera = Partial<CameraState> & { entity_id: string; active?: boolean; name?: string };
const wifiPath = "/api/v1/smart-home/camera-previews";

function wifiCameras(devices: WifiCamera[]): NativeCamera[] {
  if (!Array.isArray(devices)) throw Error("devices");
  return devices.filter(device => /^(camera|switch)\.[a-z0-9_]{1,100}$/.test(device?.entity_id) &&
    (Object.hasOwn(device, "available") || device.active === true)).map(device => ({
    id: "wifi-" + device.entity_id, source: "xiaomi", powerEntity: Object.hasOwn(device, "enabled") ? device.entity_id : undefined,
    name: device.name,
    url: "/api/v1/smart-home/devices/" + device.entity_id + "/camera-analysis/live?existing_only=true",
    available: Object.hasOwn(device, "available") ? device.available ?? null : device.active === true ? true : null,
    enabled: Object.hasOwn(device, "enabled") ? device.enabled ?? null : device.active === true ? true : null,
    streaming: device.streaming ?? device.active === true, frame_age_seconds: device.frame_age_seconds, reason: device.reason,
  }));
}

export function useNativeCameras(request: Transport["request"], revision: number) {
  const [discovery, setDiscovery] = useState(empty);
  const robots = useRobotControls(request, true, revision);
  const [checking, setChecking] = useState(true);
  const wifiEventVersion = useRef(0);
  const wifiMutating = useRef(false);
  const update = useCallback((source: SourceId, found: NativeCamera[]) => {
    setDiscovery(previous => ({ ...previous,
      cameras: [...previous.cameras.filter(camera => camera.source !== source), ...found].sort((a, b) => sourceOrder.indexOf(a.source as SourceId) - sourceOrder.indexOf(b.source as SourceId)),
      states: { ...previous.states, [source]: "inactive" },
    }));
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    const options = (timeout = 4500) => ({ cache: "no-store" as const, signal: AbortSignal.any([controller.signal, AbortSignal.timeout(timeout)]) });
    async function readSource(source: SourceId, read: () => Promise<NativeCamera[]>) {
      const version = wifiEventVersion.current;
      const current = () => !controller.signal.aborted && (source !== "xiaomi" || (!wifiMutating.current && version === wifiEventVersion.current));
      try {
        const found = await read();
        if (current()) update(source, found);
      } catch {
        if (current()) setDiscovery(previous => ({ ...previous, states: { ...previous.states, [source]: "unavailable" } }));
      }
    }
    setChecking(true);
    const jobs = [
      readSource("xiaomi", async () => {
        // Refresh the existing HA inventory only on the explicit user action.
        if (revision > 0) await request("/api/v1/smart-home/devices", options()).catch(() => undefined);
        return wifiCameras(await request<WifiCamera[]>(wifiPath, options()));
      }),
      readSource("rider", async () => {
        const rider = await request<{ supported?: boolean; state?: string; camera_session?: string }>("/api/v1/rider/camera/pipeline", options());
        const enabled = rider?.state === "active" && !!rider.camera_session;
        return rider?.supported === true ? [{ id: "native-rider", source: "rider", url: "/api/v1/rider/camera/vision-preview", snapshot: true, available: true, enabled, streaming: enabled }] : [];
      }),
      readSource("loona", async () => {
        const loona = await request<{ phase?: string; readings?: { age_seconds?: number; time?: string }; media?: { id: string; phase: string; frame_age_seconds: number | null } }>("/api/loona/v1/status", options());
        const media = loona?.media;
        const enabled = !!media && /^[a-f0-9-]{36}$/.test(media.id) && ["connecting", "connected"].includes(media.phase);
        const streaming = enabled && media.phase === "connected" && typeof media.frame_age_seconds === "number" && media.frame_age_seconds >= 0 && media.frame_age_seconds < 2.5;
        // The Loona integration regards a timestamped device reading up to 60
        // seconds old as online, even after the pilot session has been released.
        const age = loona?.readings?.age_seconds;
        const observed = typeof age === "number" && Number.isFinite(age) && age >= 0 && age <= 60 && Number.isFinite(Date.parse(loona?.readings?.time ?? ""));
        return loona?.phase === "active" || enabled || observed ? [{ id: "native-loona", source: "loona", url: enabled ? "/api/loona/v1/media/" + encodeURIComponent(media.id) + "/stream.mjpg" : "", available: true, enabled, streaming, frame_age_seconds: media?.frame_age_seconds }] : [];
      }),
    ];
    void Promise.allSettled(jobs).then(() => { if (!controller.signal.aborted) setChecking(false); });
    return () => controller.abort();
  }, [request, revision, update]);
  const updateWifi = useCallback((devices: WifiCamera[], source: "event" | "cache") => {
    if (source === "cache" && wifiMutating.current) return;
    const cameras = wifiCameras(devices);
    wifiEventVersion.current++;
    update("xiaomi", cameras);
  }, [update]);
  useCameraStatus(request, wifiPath + "/ws", wifiPath, updateWifi, true, undefined, wifiEventVersion);
  async function setEnabled(camera: NativeCamera, enabled: boolean) {
    if (!camera.powerEntity) return;
    wifiEventVersion.current++;
    wifiMutating.current = true;
    try {
      await request("/api/v1/smart-home/devices/" + camera.powerEntity + "/power", {
        method: "POST", cache: "no-store", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ state: enabled ? "on" : "off" }), signal: AbortSignal.timeout(20000),
      });
      const version = ++wifiEventVersion.current;
      const found = wifiCameras(await request<WifiCamera[]>(wifiPath, { cache: "no-store", signal: AbortSignal.timeout(4500) }));
      if (version === wifiEventVersion.current) update("xiaomi", found);
    } finally {
      wifiEventVersion.current++;
      wifiMutating.current = false;
    }
  }
  const cameras = useMemo(() => {
    const found = discovery.cameras.filter(camera => camera.source !== "rider" && camera.source !== "loona" || !robots.states[camera.source]);
    const rider = robots.states.rider;
    if (rider) found.push({ ...rider, id: "native-rider", source: "rider", url: "/api/v1/rider/camera/vision-preview",
      snapshot: true, robotControl: rider });
    const loona = robots.states.loona;
    if (loona) found.push({ ...loona, id: "native-loona", source: "loona",
      url: loona.media_id && /^[a-f0-9-]{36}$/.test(loona.media_id) ? "/api/loona/v1/media/" + encodeURIComponent(loona.media_id) + "/stream.mjpg" : "",
      robotControl: loona });
    return found.sort((a, b) => sourceOrder.indexOf(a.source as SourceId) - sourceOrder.indexOf(b.source as SourceId));
  }, [discovery.cameras, robots.states]);
  return { ...discovery, cameras, checking, setEnabled, commandRobot: robots.command };
}

export type PreviewState = { ready: boolean; frame?: Frame; session?: string };

export function NativeImage({ camera, startCamera, analyze, report, hidden, name, revision }: Readonly<{
  camera: NativeCamera;
  startCamera?: typeof startVisionStream;
  analyze: boolean;
  report: (id: string, patch: Partial<PreviewState>) => void;
  hidden: boolean;
  name: string;
  revision: number;
}>) {
  const image = useRef<HTMLImageElement>(null);
  const retry = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [attempt, setAttempt] = useState(0);
  const { id, url, snapshot, source } = camera;
  useEffect(() => {
    const element = image.current;
    if (!snapshot && element) {
      // Manual discovery refresh must also reopen a stream that ended without an error.
      const address = new URL(url, globalThis.location.href);
      address.searchParams.set("vision_refresh", String(revision));
      if (attempt) address.searchParams.set("retry", String(attempt));
      element.removeAttribute("src");
      element.src = address.href;
    }
    return () => { if (retry.current) clearTimeout(retry.current); retry.current = null; };
  }, [revision, snapshot, url, attempt]);
  useEffect(() => {
    if (!snapshot) return;
    const controller = new AbortController();
    let currentUrl: string | undefined;
    let timer: ReturnType<typeof setTimeout>;
    let lastImage = 0;
    async function read() {
      try {
        const response = await fetch(url, { cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(3500)]) });
        if (!response.ok || response.headers.get("X-Rider-Stale") === "true" || !/^image\/(jpeg|png|webp)$/.test(response.headers.get("Content-Type") ?? "")) throw Error("frame");
        const blob = await response.blob();
        if (controller.signal.aborted || !image.current) return;
        const next = URL.createObjectURL(blob);
        image.current.src = next;
        if (currentUrl) URL.revokeObjectURL(currentUrl);
        currentUrl = next;
        lastImage = performance.now();
      } catch {
        if (!controller.signal.aborted && performance.now() - lastImage > 2500) {
          image.current?.removeAttribute("src");
          report(id, { ready: false, frame: undefined });
        }
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(() => void read(), 650);
      }
    }
    void read();
    return () => { controller.abort(); clearTimeout(timer); if (currentUrl) URL.revokeObjectURL(currentUrl); };
  }, [id, url, snapshot, report]);

  useEffect(() => {
    const element = image.current;
    let ready = false;
    const timer = setInterval(() => {
      const next = !!element?.getAttribute("src") && !!element.naturalWidth;
      if (next !== ready) { ready = next; report(id, { ready }); }
    }, 100);
    return () => { clearInterval(timer); report(id, { ready: false, frame: undefined }); };
  }, [id, report]);

  useEffect(() => {
    if (!startCamera || !analyze) return;
    let expiry: ReturnType<typeof setTimeout>;
    const stop = startCamera({
      source,
      deviceId: source === "xiaomi" ? id : undefined,
      transportEpoch: source === "xiaomi" ? Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-") : undefined,
      getFrame: () => image.current?.getAttribute("src") ? image.current : null,
      onResult: result => {
        const frame = result as unknown as Frame | null;
        if (frame && validFrame(frame)) {
          clearTimeout(expiry);
          report(id, { frame, session: frame.session_id });
          expiry = setTimeout(() => report(id, { frame: undefined }), 2500);
        }
      },
    });
    return () => { clearTimeout(expiry); stop(); report(id, { frame: undefined, session: undefined }); };
  }, [id, source, startCamera, analyze, report, url, revision, attempt]);

  return (
    // eslint-disable-next-line @next/next/no-img-element -- same-origin live camera or bounded snapshot
    <img ref={image} alt={name} style={hidden ? { display: "none" } : undefined}
      onLoad={() => report(id, { ready: true })}
      onError={() => {
        image.current?.removeAttribute("src");
        report(id, { ready: false, frame: undefined });
        if (!snapshot && !retry.current) retry.current = setTimeout(() => { retry.current = null; setAttempt(value => value + 1); }, 1000);
      }} />
  );
}
