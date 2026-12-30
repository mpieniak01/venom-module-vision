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
type SourceId = NativeCamera["source"];
const sourceOrder: SourceId[] = ["xiaomi", "rider", "loona"];
type Discovery = { cameras: NativeCamera[]; states: Record<SourceId, DiscoveryState> };
const empty: Discovery = {
  cameras: [],
  states: { xiaomi: "checking", rider: "checking", loona: "checking" },
};

export function useNativeCameras(request: Transport["request"], revision: number) {
  const [discovery, setDiscovery] = useState(empty);
  const [checking, setChecking] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    const options = (timeout = 4500) => ({ cache: "no-store" as const, signal: AbortSignal.any([controller.signal, AbortSignal.timeout(timeout)]) });
    async function readSource(source: SourceId, read: () => Promise<NativeCamera[]>) {
      try {
        const found = await read();
        if (controller.signal.aborted) return;
        setDiscovery(previous => ({ ...previous,
          cameras: [...previous.cameras.filter(camera => camera.source !== source), ...found].sort((a, b) => sourceOrder.indexOf(a.source) - sourceOrder.indexOf(b.source)),
          states: { ...previous.states, [source]: "inactive" },
        }));
      } catch {
        if (!controller.signal.aborted) setDiscovery(previous => ({ ...previous, states: { ...previous.states, [source]: "unavailable" } }));
      }
    }
    setChecking(true);
    const jobs = [
      readSource("xiaomi", async () => {
        const devices = await request<{ entity_id: string; active: boolean }[]>("/api/v1/smart-home/camera-previews", options());
        if (!Array.isArray(devices)) throw Error("devices");
        return devices.filter(device => /^(camera|switch)\.[a-z0-9_]{1,100}$/.test(device?.entity_id) && device.active === true).map(device => ({
          id: "wifi-" + device.entity_id, source: "xiaomi", url: "/api/v1/smart-home/devices/" + device.entity_id + "/camera-analysis/live?existing_only=true",
        }));
      }),
      readSource("rider", async () => {
        const rider = await request<{ supported?: boolean; state?: string; camera_session?: string }>("/api/v1/rider/camera/pipeline", options());
        return rider?.supported === true && rider.state === "active" && rider.camera_session ? [{ id: "native-rider", source: "rider", url: "/api/v1/rider/camera/vision-preview", snapshot: true }] : [];
      }),
      readSource("loona", async () => {
        const loona = await request<{ media?: { id: string; phase: string; frame_age_seconds: number | null } }>("/api/loona/v1/status", options());
        const media = loona?.media;
        return media?.phase === "connected" && /^[a-f0-9-]{36}$/.test(media.id) && typeof media.frame_age_seconds === "number" && media.frame_age_seconds >= 0 && media.frame_age_seconds < 2.5 ? [{ id: "native-loona", source: "loona", url: "/api/loona/v1/media/" + encodeURIComponent(media.id) + "/stream.mjpg" }] : [];
      }),
    ];
    void Promise.allSettled(jobs).then(() => { if (!controller.signal.aborted) setChecking(false); });
    return () => controller.abort();
  }, [request, revision]);
  return { ...discovery, checking };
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
  const { id, url, snapshot, source } = camera;
  useEffect(() => {
    const element = image.current;
    if (!snapshot && element) {
      // Manual discovery refresh must also reopen a stream that ended without an error.
      const address = new URL(url, globalThis.location.href);
      address.searchParams.set("vision_refresh", String(revision));
      element.src = address.href;
    }
  }, [revision, snapshot, url]);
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
      getFrame: () => image.current,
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
  }, [id, source, startCamera, analyze, report]);

  return (
    // eslint-disable-next-line @next/next/no-img-element -- same-origin live camera or bounded snapshot
    <img ref={image} alt={name} style={hidden ? { display: "none" } : undefined}
      onLoad={() => report(id, { ready: true })}
      onError={() => { image.current?.removeAttribute("src"); report(id, { ready: false, frame: undefined }); }} />
  );
}
