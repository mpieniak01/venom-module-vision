import { useEffect, useRef, useState } from "react";
import type { startVisionStream } from "@/lib/optional-modules/vision-stream";
import type { Frame, Transport } from "./stream";
import { validFrame } from "./live";

export type NativeCamera = {
  id: string;
  source: "xiaomi" | "rider" | "loona";
  url: string;
  snapshot?: boolean;
};
type DiscoveryState = "checking" | "inactive" | "unavailable";
type Discovery = { cameras: NativeCamera[]; states: Record<NativeCamera["source"], DiscoveryState>; usbConnected: boolean | null; revision: number };

const empty: Discovery = {
  cameras: [],
  revision: 0,
  usbConnected: null,
  states: { xiaomi: "checking", rider: "checking", loona: "checking" },
};

export function useNativeCameras(request: Transport["request"], revision: number) {
  const [discovery, setDiscovery] = useState(empty);
  const [checking, setChecking] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let usbTimer: ReturnType<typeof setTimeout>;
    async function read() {
      setChecking(true);
      const options = { cache: "no-store" as const, signal: AbortSignal.any([controller.signal, AbortSignal.timeout(4500)]) };
      const results = await Promise.allSettled([
        request<{ entity_id: string; active: boolean }[]>("/api/v1/smart-home/camera-previews", options),
        request<{ supported?: boolean; state?: string; camera_session?: string }>("/api/v1/rider/camera/pipeline", options),
        request<{ phase?: string; media?: { id: string; phase: string; frame_age_seconds: number | null } }>("/api/loona/v1/status", options),
      ]);
      if (controller.signal.aborted) return;
      const [wifi, rider, loona] = results;
      setDiscovery(previous => {
        const cameras: NativeCamera[] = [];
        if (wifi.status === "fulfilled" && Array.isArray(wifi.value)) {
          for (const device of wifi.value) {
            if (!/^(camera|switch)\.[a-z0-9_]{1,100}$/.test(device?.entity_id)) continue;
            const id = "wifi-" + device.entity_id;
            if (device.active === true) {
              const url = "/api/v1/smart-home/devices/" + device.entity_id + "/camera-analysis/live";
              cameras.push({ id, source: "xiaomi", url: url + "?existing_only=true" });
            }
          }
        }
        if (rider.status === "fulfilled" && rider.value?.supported === true && rider.value.state === "active" && rider.value.camera_session) {
          cameras.push({ id: "native-rider-" + rider.value.camera_session, source: "rider", url: "/api/v1/rider/camera/vision-preview", snapshot: true });
        }
        const media = loona.status === "fulfilled" ? loona.value?.media : undefined;
        if (media?.phase === "connected" && /^[a-f0-9-]{36}$/.test(media.id) && typeof media.frame_age_seconds === "number" && media.frame_age_seconds >= 0 && media.frame_age_seconds < 2.5) {
          cameras.push({ id: "native-loona-" + media.id, source: "loona", url: "/api/loona/v1/media/" + encodeURIComponent(media.id) + "/stream.mjpg" });
        }
        return {
          cameras,
          usbConnected: previous.usbConnected,
          revision,
          states: {
            xiaomi: wifi.status === "fulfilled" ? "inactive" : "unavailable",
            rider: rider.status === "fulfilled" ? "inactive" : "unavailable",
            loona: loona.status === "fulfilled" ? "inactive" : "unavailable",
          },
        };
      });
      setChecking(false);
      timer = setTimeout(() => void read(), 10000);
    }
    async function readUsb() {
      let connected: boolean | null = null;
      try {
        const result = await request<{ connected: boolean | null }>("/api/vision/v1/usb-rgb-ir/devices", {
          cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(8000)]),
        });
        if (typeof result?.connected === "boolean") connected = result.connected;
      } catch {
        // USB availability is unknown until the next successful discovery.
      }
      if (controller.signal.aborted) return;
      setDiscovery(previous => ({ ...previous, usbConnected: connected }));
      usbTimer = setTimeout(() => void readUsb(), 10000);
    }
    void read();
    void readUsb();
    return () => { controller.abort(); clearTimeout(timer); clearTimeout(usbTimer); };
  }, [request, revision]);
  return { ...discovery, checking };
}

export type PreviewState = { ready: boolean; frame?: Frame; session?: string };

export function NativeImage({ camera, startCamera, analyze, report, hidden, name }: Readonly<{
  camera: NativeCamera;
  startCamera?: typeof startVisionStream;
  analyze: boolean;
  report: (id: string, patch: Partial<PreviewState>) => void;
  hidden: boolean;
  name: string;
}>) {
  const image = useRef<HTMLImageElement>(null);
  const { id, url, snapshot, source } = camera;
  useEffect(() => {
    if (!snapshot) return;
    const controller = new AbortController();
    let currentUrl: string | undefined;
    let timer: ReturnType<typeof setTimeout>;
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
      } catch {
        if (!controller.signal.aborted) {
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
    return startCamera({
      source,
      getFrame: () => image.current,
      onResult: result => {
        const frame = result as unknown as Frame | null;
        if (frame && validFrame(frame)) report(id, { frame, session: frame.session_id });
        else report(id, { frame: undefined });
      },
    });
  }, [id, source, startCamera, analyze, report]);

  return (
    // eslint-disable-next-line @next/next/no-img-element -- same-origin live camera or bounded snapshot
    <img ref={image} src={snapshot ? undefined : url} alt={name} style={hidden ? { display: "none" } : undefined}
      onLoad={() => report(id, { ready: true })}
      onError={() => { image.current?.removeAttribute("src"); report(id, { ready: false, frame: undefined }); }} />
  );
}
