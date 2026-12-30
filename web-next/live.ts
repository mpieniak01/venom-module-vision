import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Frame, type Transport } from "./stream";
import { useCameraStatus } from "./camera-status";
import { parseSensorControl, type SensorControl } from "./quest-control";

type Sample = { id: string; frame: Frame; received: number };
const lifetime = 2200;

export function validFrame(frame: Frame) {
  const quality = frame?.quality;
  return (
    (quality === undefined ||
      (quality != null &&
        ["ok", "too_dark", "overexposed", "low_contrast", "low_light"].includes(
          quality.state,
        ) &&
        Number.isInteger(quality.luma_median) &&
        quality.luma_median >= 0 &&
        quality.luma_median <= 255 &&
        typeof quality.enhanced === "boolean" &&
        (quality.limited_view === undefined ||
          typeof quality.limited_view === "boolean") &&
        Number.isInteger(quality.rejected) &&
        quality.rejected >= 0)) &&
    frame?.origin === "upload" &&
    ["segformer", "hog", "scene", "raw"].includes(frame.profile) &&
    (frame.profile !== "raw" || frame.objects?.length === 0) &&
    ["none", "estimated", "sensor", "stereo"].includes(frame.depth_kind) &&
    typeof frame.source_id === "string" &&
    Number.isInteger(frame.sequence) &&
    Number.isInteger(frame.width) &&
    frame.width > 0 &&
    Number.isInteger(frame.height) &&
    frame.height > 0 &&
    typeof frame.session_id === "string" &&
    Array.isArray(frame.objects) &&
    frame.objects.every(
      (o) =>
        o &&
        Array.isArray(o.bbox) &&
        o.bbox.length === 4 &&
        o.bbox.every(Number.isFinite) &&
        Number.isFinite(o.score) &&
        Number.isInteger(o.track_id) &&
        typeof o.motion === "string" &&
        typeof o.label === "string" &&
        (o.distance_m == null || Number.isFinite(o.distance_m)),
    ) &&
    (typeof frame.images?.rgb === "string" ||
      (frame.source_id === "quest" && frame.quest_profile === "environment" &&
        frame.environment_observation?.version === 1 &&
        frame.environment_observation.session_id === frame.session_id &&
        frame.environment_observation.sequence === frame.sequence &&
        frame.environment_observation.map_status === "unqualified" &&
        !!frame.images)) &&
    Object.values(frame.images).every(
      (value) =>
        typeof value === "string" &&
        /^data:image\/(?:png|jpeg|webp);base64,/.test(value),
    ) &&
    typeof frame.camera?.state === "string" &&
    Number.isFinite(frame.camera?.dx_px) &&
    Number.isFinite(frame.camera?.dy_px) &&
    Number.isFinite(frame.diagnostics?.elapsed_ms) &&
    typeof frame.diagnostics.device === "string" &&
    frame.camera &&
    frame.diagnostics
  );
}

export type Pair = { id: string; code: string };

export type QuestStatus = {
  version: 1;
  source_id: "quest";
  available: boolean | null;
  enabled: boolean | null;
  streaming: boolean;
  frame_age_seconds: number | null;
  reason: "unknown" | "starting" | "live" | "stopped" | "frame_expired" | "depth_only" | "sample_unavailable";
  session_id: string | null;
  profile?: string | null;
  profile_control?: boolean;
  requested_profile?: string | null;
  control?: SensorControl;
};

function questFrameMatches(state: QuestStatus, frame: Frame) {
  return frame.session_id === state.session_id && (
    state.streaming ? !!frame.images.rgb :
      (state.reason === "depth_only" || state.reason === "sample_unavailable") &&
      frame.quest_profile === "environment" && !frame.images.rgb
  );
}

export function useLive(request: Transport["request"], pairs: Pair[], revision: number, automatic = false, withQuest = true) {
  const [frames, setFrames] = useState<Sample[]>([]);
  const [missing, setMissing] = useState<string[]>([]);
  const [questStatus, setQuestStatus] = useState<QuestStatus>();
  const questState = useRef<QuestStatus | undefined>(undefined);
  const updateQuest = useCallback((state: QuestStatus) => {
    if (state?.source_id !== "quest" || state.version !== 1 || typeof state.streaming !== "boolean") return;
    const control = parseSensorControl(state.control);
    state = { ...state, control,
      available: control?.available === true ? true : state.available,
      enabled: control?.available === true && control.actual ? Object.values(control.actual).some(Boolean) : state.enabled,
      streaming: state.streaming && control?.actual?.rgb !== false,
    };
    questState.current = state;
    setQuestStatus(state);
    setFrames(rows => rows.some(row => row.id === "operator-quest" && !questFrameMatches(state, row.frame))
      ? rows.filter(row => row.id !== "operator-quest" || questFrameMatches(state, row.frame)) : rows);
  }, []);
  const legacyQuest = useCallback(() => {
    if (!questState.current) return;
    questState.current = undefined;
    setQuestStatus(undefined);
  }, []);
  const staleQuestControl = useCallback(() => {
    const current = questState.current;
    if (!current?.control?.can_control) return;
    const next: QuestStatus = { ...current, control: { ...current.control,
      available: null, actual: null, state: "unavailable", can_control: false, streaming: false,
    } };
    questState.current = next;
    setQuestStatus(next);
  }, []);
  useCameraStatus(request, api + "/quest/ws", api + "/quest/status", updateQuest, automatic && withQuest, legacyQuest, undefined, staleQuestControl);
  // Keep the cursor even after the corresponding image has expired.
  const cursors = useRef(
    new Map<string, { session: string; sequence: number; received: number }>(),
  );

  useEffect(() => {
    function drop(id: string) {
      setFrames((rows) => rows.filter((row) => row.id !== id));
    }
    function add(id: string, frame: Frame) {
      const received = performance.now();
      setFrames((rows) => {
        const old = rows.find((row) => row.id === id);
        if (
          old &&
          old.frame.session_id === frame.session_id &&
          old.frame.sequence >= frame.sequence
        )
          return rows;
        const sample = { id, frame, received };
        if (old) return rows.map((row) => (row === old ? sample : row));
        if (rows.length >= 12) return rows;
        return [...rows, sample];
      });
    }
    const channel =
      typeof BroadcastChannel === "undefined"
        ? undefined
        : new BroadcastChannel("venom-vision-live-v1");
    if (channel)
      channel.onmessage = ({ data }) => {
        if (typeof data?.session_id !== "string") return;
        const id = "tab-" + data.session_id;
        if (data.ended) drop(id);
        else if (validFrame(data)) add(id, data);
      };

    // Each private feed has its own poll loop. Never mix viewer keys with
    // broadcast session IDs or refresh a frozen frame on a repeated response.
    const abort = new AbortController();
    const timers = new Map<string, ReturnType<typeof setTimeout>>();
    async function read(pair: Pair) {
      const { id, code } = pair;
      let delay = 1500;
      try {
        const frame = await request<Frame>(api + "/view", {
          method: "POST",
          cache: "no-store",
          signal: AbortSignal.any([abort.signal, AbortSignal.timeout(3500)]),
          redirect: "error",
          headers: { "X-Vision-View": code },
        });
        if (abort.signal.aborted) return;
        if (!validFrame(frame)) throw Error("frame");
        const last = cursors.current.get(id);
        const received = performance.now();
        if (
          last?.session === frame.session_id &&
          last.sequence >= frame.sequence
        ) {
          if (received - last.received > lifetime) throw Error("stale");
          delay = 350;
          return;
        }
        cursors.current.set(id, {
          session: frame.session_id,
          sequence: frame.sequence,
          received,
        });
        setMissing((ids) =>
          ids.includes(id) ? ids.filter((item) => item !== id) : ids,
        );
        add(id, frame);
        delay = 350;
      } catch {
        if (abort.signal.aborted) return;
        drop(id);
        setMissing((ids) => (ids.includes(id) ? ids : [...ids, id]));
      } finally {
        if (!abort.signal.aborted)
          timers.set(
            id,
            setTimeout(() => void read(pair), delay),
          );
      }
    }
    pairs.forEach((pair) => void read(pair));
    const passiveSources = withQuest ? ["quest", "rgbd"] : ["rgbd"];
    async function readActive() {
      let delay = 2000;
      try {
        if (document.visibilityState !== "visible") return;
        const result = await request<{ frames: Frame[] }>(api + "/camera-previews", {
          cache: "no-store", redirect: "error",
          signal: AbortSignal.any([abort.signal, AbortSignal.timeout(3500)]),
        });
        if (abort.signal.aborted) return;
        if (!Array.isArray(result.frames)) throw Error("previews");
        for (const source of passiveSources) {
          const id = "operator-" + source;
          const frame = result.frames.find(item => validFrame(item) && item.source_id === source);
          if (frame) {
            // A STOP/session change may arrive while the cached GET is in flight.
            const status = questState.current;
            if (source === "quest" && status && !questFrameMatches(status, frame)) continue;
            delay = 500;
            const last = cursors.current.get(id);
            if (last?.session !== frame.session_id || last.sequence < frame.sequence) {
              cursors.current.set(id, { session: frame.session_id, sequence: frame.sequence, received: performance.now() });
              add(id, frame);
            }
          }
          // A slow source may briefly have no new frame. The freshness timer
          // expires it without clearing another source or flashing on a failed poll.
        }
      } catch {
        // Keep independently received frames until their freshness deadline.
      } finally {
        if (!abort.signal.aborted) timers.set("operator", setTimeout(() => void readActive(), delay));
      }
    }
    if (automatic) void readActive();
    const expiry = setInterval(() => {
      const now = performance.now();
      setFrames((rows) =>
        rows.some((row) => now - row.received > lifetime)
          ? rows.filter((row) => now - row.received <= lifetime)
          : rows,
      );
    }, 250);
    return () => {
      abort.abort();
      timers.forEach((timer) => clearTimeout(timer));
      clearInterval(expiry);
      channel?.close();
    };
  }, [pairs, request, revision, automatic, withQuest]);
  function disconnect(id: string) {
    cursors.current.delete(id);
    setFrames((rows) => rows.filter((row) => row.id !== id));
    setMissing((ids) => ids.filter((item) => item !== id));
  }
  return { frames, missing, disconnect, questStatus };
}
