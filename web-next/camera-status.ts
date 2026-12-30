import { useEffect } from "react";
import type { Transport } from "./stream";

// Status upgrades do not occupy the HTTP/1.1 connections used by shared MJPEG.
// A fallback reads only provider cache, and only while the panel is visible.
export function useCameraStatus<T>(request: Transport["request"], socketPath: string, cachePath: string, update: (value: T, source: "event" | "cache") => void, enabled = true, missing?: () => void, generation?: {current: number}, stale?: () => void, staleOnDisconnect = true) {
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let socket: WebSocket | undefined;
    let handshake: ReturnType<typeof setTimeout> | undefined;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let failed = false;
    let retryAt = 0;
    let reading = false;
    let delay = 3000;
    let socketDelay = 15000;
    let transportEpoch = 0;

    function closeSocket() {
      clearTimeout(handshake);
      if (socket) {
        socket.onclose = socket.onmessage = socket.onerror = socket.onopen = null;
        socket.close();
        socket = undefined;
      }
    }

    async function fallback() {
      if (controller.signal.aborted || !failed || reading) return;
      reading = true;
      if (document.visibilityState === "visible") {
        const epoch = transportEpoch;
        const version = generation?.current;
        try {
          const state = await request<T>(cachePath, { cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(4500)]) });
          if (!controller.signal.aborted && failed && epoch === transportEpoch && version === generation?.current) update(state, "cache");
          delay = 3000;
        } catch (error) {
          if (!controller.signal.aborted && failed && epoch === transportEpoch && version === generation?.current && [404, 405].includes((error as {status?: number} | null)?.status ?? 0)) {
            missing?.();
          } else if (!controller.signal.aborted && failed && epoch === transportEpoch && version === generation?.current) {
            stale?.();
          }
          delay = Math.min(delay * 2, 15000);
        }
        if (Date.now() >= retryAt) connect();
      }
      reading = false;
      if (!controller.signal.aborted && failed) retry = setTimeout(fallback, delay);
    }

    function unavailable() {
      closeSocket();
      if (!failed) {
        if (staleOnDisconnect) stale?.();
        failed = true;
        retryAt = Date.now() + socketDelay;
        void fallback();
      }
    }

    function connect() {
      if (controller.signal.aborted || socket || typeof WebSocket === "undefined") return;
      retryAt = Date.now() + socketDelay;
      socketDelay = Math.min(socketDelay * 2, 60000);
      const address = new URL(socketPath, globalThis.location.href);
      address.protocol = address.protocol === "https:" ? "wss:" : "ws:";
      try {
        socket = new WebSocket(address.href);
      } catch {
        unavailable();
        return;
      }
      handshake = setTimeout(unavailable, 4500);
      socket.onopen = () => {
        clearTimeout(handshake);
        clearTimeout(retry);
        transportEpoch++;
        failed = false;
        socketDelay = 15000;
        delay = 3000;
      };
      socket.onmessage = event => {
        try { update(JSON.parse(event.data) as T, "event"); } catch { /* Wait for the next provider state. */ }
      };
      socket.onclose = unavailable;
      socket.onerror = unavailable;
    }

    function visible() {
      if (document.visibilityState === "visible" && failed) {
        clearTimeout(retry);
        void fallback();
      }
    }
    document.addEventListener("visibilitychange", visible);
    if (typeof WebSocket === "undefined") unavailable();
    else connect();
    return () => {
      controller.abort();
      document.removeEventListener("visibilitychange", visible);
      clearTimeout(retry);
      closeSocket();
    };
  }, [request, socketPath, cachePath, update, enabled, missing, generation, stale, staleOnDisconnect]);
}
