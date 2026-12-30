import { useEffect, useRef, useState } from "react";
import { openReplay, stepMs } from "./replay";

export type Transport = {
  request: <T>(path: string, init?: RequestInit) => Promise<T>;
  uuid: () => string;
};

export type Source = {
  id: string;
  name: string;
  motion: string;
  streams: string[];
  capabilities: string[];
};

export type StereoConfig = {
  requested: "auto" | "cpu" | "cuda";
  library_configured: boolean;
  cuda_disparities: "auto" | 64 | 128 | 256;
  cuda_paths: 4 | 8;
  fallback_reason?: string | null;
};

export type Catalog = {
  stereo?: StereoConfig;
  rider_owner?:string;
  live_profiles?: Record<string, string>;
  recent_sources?: string[];
  automation?: boolean;
  live?: boolean;
  sources: Source[];
  models: {
    id: string;
    name: string;
    available: boolean;
    features: string[];
  }[];
};

export type Layer = "rgb" | "depth" | "right" | "segmentation" | "ir" | "environment_depth";

type SampleTimestamp = {
  ns?: string | null;
  clock_domain: string;
  kind: "sample" | "exposure" | "predicted" | "unknown";
  uncertainty_ns?: string | null;
};

type EnvironmentSample = {
  timestamp: SampleTimestamp;
  valid: boolean;
  fresh?: boolean;
  width: number;
  height: number;
  calibration?: { fx: number; fy: number; cx: number; cy: number; frame_id?: string };
};

export type EnvironmentObservation = {
  version: 1;
  source_id: "quest";
  session_id: string;
  sequence: number;
  tracking_epoch: string;
  rgb?: EnvironmentSample;
  depth?: EnvironmentSample & {
    encoding: "float32-le-meters" | "float32-le-relative";
    valid_fraction?: number;
    legend?: { near: number; far: number } | null;
  };
  pose?: { valid: boolean; fresh?: boolean; timestamp: SampleTimestamp; frame_id?: string };
  map_status: "unqualified";
};

export type FrameRef = {
  source_id: string; device_id: string; session_id: string; epoch: string;
  sequence: number; captured_ms: number; sha256: string; width: number; height: number;
  modality: "rgb"; transport_epoch?: string | null; source_frame?: unknown;
};

export type Frame = {
  source_id: string;
  session_id: string;
  sequence: number;
  captured_ms: number | null;
  profile: string;
  quest_profile?: "stereo_640" | "stereo_1280" | "rgb_640" | "rgb_1280" | "environment";
  environment_observation?: EnvironmentObservation;
  analysis_location?: string;
  width: number;
  height: number;
  origin: "demo" | "upload";
  quality?: {
    state: "ok" | "too_dark" | "overexposed" | "low_contrast" | "low_light";
    luma_median: number;
    enhanced: boolean;
    rejected: number;
    limited_view?: boolean;
  };
  images: Partial<Record<Layer, string>>;
  frame_ref?: FrameRef;
  observation_capability?: number;
  objects: {
    label: string;
    category_id?: string;
    category_labels?: Partial<Record<"pl" | "en" | "de", string>>;
    catalog_object_id?: string;
    object_display_name?: string;
    association_status?: string;
    catalog_revision?: number;
    score: number;
    bbox: [number, number, number, number];
    track_id: number;
    motion: string;
    distance_m: number | null;
  }[];
  camera: { state: string; dx_px: number; dy_px: number };
  depth_kind: "none" | "estimated" | "sensor" | "stereo";
  diagnostics: {
    elapsed_ms: number;
    inference_ms: number;
    skew_ms: number;
    device: string;
    center_distance_m?: number | null;
    stereo_backend?: "cpu" | "cuda";
    stereo_fallback_reason?: string | null;
    stereo_valid_fraction?: number;
    stereo_match_ms?: number;
  };
};

export type StreamConfig = Transport & {
  source: Source;
  profile: string;
  file?: File;
};

export const api = "/api/vision/v1";

export function useStream({
  request,
  uuid,
  source,
  profile,
  file,
}: StreamConfig) {
  const [frame, setFrame] = useState<Frame>();
  const [paused, setPaused] = useState(false);
  const [busy, setBusy] = useState(true);
  const [ended, setEnded] = useState(false);
  const [error, setError] = useState<"failed" | "invalid">();
  const next = useRef<() => void>(() => {});

  // Parent remounts on source/profile/file change. One outstanding request per
  // view, a fresh tracking session per replay, no queued catch-up frames.
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const session_id = uuid();
    const replay = file ? openReplay(file, signal) : undefined;
    let sequence = 0;
    let pending = false;
    async function read() {
      if (pending || signal.aborted) return;
      pending = true;
      setBusy(true);
      const time = sequence * stepMs;
      let decoding = true;
      try {
        const input = await replay;
        const rgb = await input?.read(time);
        signal.throwIfAborted();
        decoding = false;
        sequence++;
        const result = await request<Frame>(api + "/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source_id: source.id,
            session_id,
            sequence,
            captured_ms: time,
            profile,
            rgb,
          }),
          signal,
          redirect: "error",
        });
        if (
          result.source_id !== source.id ||
          result.session_id !== session_id ||
          result.sequence !== sequence ||
          result.profile !== profile ||
          result.origin !== (file ? "upload" : "demo") ||
          !result.images.rgb
        )
          throw new Error("frame");
        if (signal.aborted) return;
        setFrame(result);
        setEnded(input !== undefined && time + stepMs >= input.durationMs);
      } catch {
        if (!signal.aborted) setError(decoding ? "invalid" : "failed");
      } finally {
        pending = false;
        if (!signal.aborted) setBusy(false);
      }
    }
    next.current = () => {
      void read();
    };
    next.current();
    return () => controller.abort();
  }, [file, profile, request, source.id, uuid]);

  useEffect(() => {
    if (busy || paused || ended || error || !frame) return;
    const timer = setTimeout(() => next.current(), stepMs);
    return () => clearTimeout(timer);
  }, [busy, paused, ended, error, frame]);

  return { frame, paused, busy, ended, error, setPaused, next };
}
