import { useEffect, useState } from "react";
import { api, type Frame, type Transport } from "./stream";

type Sample = { frame: Frame; received: number };
const lifetime = 2200;

function validFrame(frame: Frame) {
  const quality = frame?.quality;
  return (
    (quality === undefined ||
      (quality != null &&
        ["ok", "too_dark", "overexposed", "low_contrast", "low_light"].includes(quality.state) &&
        Number.isInteger(quality.luma_median) &&
        quality.luma_median >= 0 && quality.luma_median <= 255 &&
        typeof quality.enhanced === "boolean" &&
        (quality.limited_view === undefined || typeof quality.limited_view === "boolean") &&
        Number.isInteger(quality.rejected) && quality.rejected >= 0)) &&
    frame?.origin === "upload" &&
    frame.profile !== "demo" &&
    typeof frame.session_id === "string" &&
    Array.isArray(frame.objects) &&
    frame.images?.rgb?.startsWith("data:image/") &&
    frame.camera &&
    frame.diagnostics
  );
}

export function useLive(request: Transport["request"], key: string) {
  const [frames, setFrames] = useState<Sample[]>([]);
  const [missing, setMissing] = useState(false);
  useEffect(() => {
    const abort = new AbortController();
    const { signal } = abort;
    const cache = new Map<string, Sample>();
    let channel: BroadcastChannel | undefined;
    function refresh() {
      const now = performance.now();
      for (const [id, value] of cache)
        if (now - value.received > lifetime) cache.delete(id);
      setFrames([...cache.values()]);
    }
    function add(frame: Frame) {
      if (!validFrame(frame)) return;
      const old = cache.get(frame.session_id);
      if (old && old.frame.sequence >= frame.sequence) return;
      if (!old && cache.size >= 4) return;
      cache.set(frame.session_id, { frame, received: performance.now() });
      refresh();
    }
    let timer: ReturnType<typeof setTimeout>;
    async function read() {
      try {
        const frame = await request<Frame>(api + "/view", {
          method: "POST",
          cache: "no-store",
          signal,
          redirect: "error",
          headers: { "X-Vision-View": key },
        });
        if (signal.aborted) return;
        if (!validFrame(frame)) throw Error("frame");
        setMissing(false);
        add(frame);
      } catch {
        if (!signal.aborted) {
          cache.clear();
          refresh();
          setMissing(true);
        }
      } finally {
        if (!signal.aborted)
          timer = setTimeout(() => void read(), cache.size ? 300 : 1500);
      }
    }
    if (key) void read();
    else if (typeof BroadcastChannel !== "undefined") {
      channel = new BroadcastChannel("venom-vision-live-v1");
      channel.onmessage = ({ data }) => {
        if (data?.ended) {
          cache.delete(data.session_id);
          refresh();
        } else add(data);
      };
    }
    const expiry = setInterval(() => {
      if (cache.size) refresh();
    }, 500);
    return () => {
      abort.abort();
      clearTimeout(timer);
      clearInterval(expiry);
      channel?.close();
    };
  }, [key, request]);
  return { frames, missing };
}
