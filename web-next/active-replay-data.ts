import type { Frame, Layer } from "./spatial-maps";

type Point = [number, number, number];
type Geometry = Exclude<Layer, { kind: "grid" }>;
type RecordValue = Record<string, unknown>;
type ROI = { minimum: Point; maximum: Point; staticCount: number; uncertainCount: number };
export type ReplayPreview = {
  frame: Frame;
  revision: string;
  voxelSize: number;
  layers: Geometry[];
  staticCount: number;
  uncertainCount: number;
  accepted: number;
  rejected: number;
  retries: number;
  reasons: [string, number][];
  roi: ROI | null;
};

export const MAX_REPLAY_FILE_BYTES = 64 * 1024 * 1024;
const MAX_VERTICES = 250_000;
const MAX_COORDINATE = 10_000;
const MAX_CAPTURE_PIXELS = 1920 * 1080;
const MAX_SKEW_MS = 35;
const identity = /^[A-Za-z0-9_-]{1,64}$/;
const digest = /^[a-f0-9]{64}$/;

function requireValue(condition: unknown): asserts condition {
  if (!condition) throw new Error("invalid_active_replay");
}

function record(value: unknown): RecordValue {
  requireValue(value !== null && typeof value === "object" && !Array.isArray(value));
  return value as RecordValue;
}

function integer(value: unknown, min: number, max: number): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max;
}

function finite(value: unknown, min: number, max: number): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= min && value <= max;
}

function id(value: unknown): value is string {
  return typeof value === "string" && identity.test(value);
}

function hash(value: unknown): value is string {
  return typeof value === "string" && digest.test(value);
}

function point(value: unknown): value is Point {
  return Array.isArray(value) && value.length === 3 &&
    value.every(coord => finite(coord, -MAX_COORDINATE, MAX_COORDINATE));
}

function captureKey(data: RecordValue) {
  requireValue(id(data.source_id) && id(data.session_id) &&
    integer(data.sequence, 1, Number.MAX_SAFE_INTEGER) &&
    finite(data.captured_ms, 0, Number.MAX_SAFE_INTEGER));
  return JSON.stringify([data.source_id, data.session_id, data.sequence]);
}

function parseVoxels(value: unknown, capacity: number, sampleLimit: number, voxelSize: number) {
  requireValue(Array.isArray(value) && value.length <= capacity);
  const vertices: Point[] = [];
  let previous: number[] | undefined;
  let sampleCount = 0;
  for (const item of value) {
    const voxel = record(item);
    const index = voxel.index;
    requireValue(Array.isArray(index) && index.length === 3 &&
      index.every(coord => integer(coord, -2_000_001, 2_000_001)));
    if (previous) {
      // The replay exporter sorts unique voxel indices lexicographically.
      requireValue(index[0] > previous[0] || (index[0] === previous[0] &&
        (index[1] > previous[1] || (index[1] === previous[1] && index[2] > previous[2]))));
    }
    previous = index;
    requireValue(point(voxel.point_m) && integer(voxel.samples, 1, sampleLimit));
    // Accumulation can round a centroid very slightly at a voxel boundary.
    requireValue(voxel.point_m.every((coord, axis) => coord >= index[axis] * voxelSize - 1e-6 &&
      coord <= (index[axis] + 1) * voxelSize + 1e-6));
    sampleCount += voxel.samples;
    requireValue(sampleCount <= sampleLimit);
    vertices.push(voxel.point_m);
  }
  return { vertices, sampleCount };
}

/** Validate the existing replay envelope and its cross-references before local rendering. */
export function parseActiveReplay(value: unknown): ReplayPreview {
  const replay = record(value);
  requireValue(replay.schema_version === 1 && replay.status === "pending" &&
    replay.coverage === "observed_points_only" &&
    replay.uncertain_semantic === "sensor_depth_excluded_from_static_mask");
  const reconstruction = record(replay.reconstruction);
  requireValue(reconstruction.schema_version === 1 && reconstruction.status === "pending" &&
    reconstruction.convention === "optical_to_local_xyzw");
  const rawFrame = record(reconstruction.frame);
  const setup = record(reconstruction.setup);
  requireValue(id(rawFrame.id) && id(rawFrame.revision) && rawFrame.unit === "m" &&
    rawFrame.handedness === "right" && Array.isArray(rawFrame.axes) &&
    rawFrame.axes.length === 3 && rawFrame.axes.join("/") === "x/y/z" &&
    setup.schema_version === 1 && setup.frame_id === rawFrame.id &&
    setup.frame_revision === rawFrame.revision && finite(setup.voxel_m, 0.005, 0.5) &&
    integer(setup.max_frames, 1, 256) && integer(setup.max_voxels, 1, MAX_VERTICES) &&
    integer(setup.max_samples_per_frame, 1, MAX_VERTICES) &&
    integer(setup.stride_px, 1, 64) &&
    finite(setup.min_depth_m, Number.MIN_VALUE, 65.534) &&
    finite(setup.max_depth_m, Number.MIN_VALUE, 65.534) &&
    setup.min_depth_m < setup.max_depth_m);
  const frame: Frame = { id: rawFrame.id, unit: "m", handedness: "right", axes: ["x", "y", "z"] };
  const maxSamples = setup.max_frames * setup.max_samples_per_frame;
  const fixed = parseVoxels(reconstruction.voxels, setup.max_voxels, maxSamples, setup.voxel_m);
  const uncertain = parseVoxels(replay.uncertain_voxels, setup.max_voxels, maxSamples, setup.voxel_m);
  requireValue(Array.isArray(reconstruction.observations) &&
    reconstruction.observations.length <= setup.max_frames &&
    Array.isArray(replay.receipts) && replay.receipts.length <= 512);

  const observed = new Map<string, { samples: number; valid: number; captured: unknown }>();
  for (const raw of reconstruction.observations) {
    const evidence = record(raw);
    const key = captureKey(evidence);
    requireValue(!observed.has(key) && evidence.pose_status === "validated" &&
      evidence.calibration_status === "validated" && evidence.depth_kind === "sensor" &&
      evidence.camera_model === "undistorted_pinhole_axial_z" &&
      (evidence.tracking === "tracked" || evidence.tracking === "fixed") &&
      integer(evidence.valid_samples, 0, MAX_CAPTURE_PIXELS) &&
      evidence.merged_samples === Math.min(evidence.valid_samples, setup.max_samples_per_frame) &&
      finite(evidence.captured_ms, 0, Number.MAX_SAFE_INTEGER) &&
      finite(evidence.pose_ms, 0, Number.MAX_SAFE_INTEGER) &&
      Math.abs(evidence.pose_ms - evidence.captured_ms) <= MAX_SKEW_MS &&
      hash(evidence.rgb_sha256) && hash(evidence.depth_sha256) &&
      hash(evidence.static_mask_sha256) && hash(evidence.calibration_sha256));
    const pose = record(evidence.pose);
    requireValue(pose.frame === frame.id && point(pose.position_m) &&
      Array.isArray(pose.orientation) && pose.orientation.length === 4 &&
      pose.orientation.every(coord => finite(coord, -1.001, 1.001)) &&
      Math.abs(Math.hypot(...pose.orientation) - 1) <= 0.001);
    observed.set(key, { samples: Math.min(evidence.valid_samples, setup.max_samples_per_frame), valid: evidence.valid_samples, captured: evidence.captured_ms });
  }

  let accepted = 0, rejected = 0, retries = 0, staticSamples = 0, uncertainSamples = 0;
  const reasons = new Map<string, number>();
  const receipts: RecordValue[] = [];
  const firstCaptures = new Map<string, RecordValue>();
  for (const raw of replay.receipts) {
    const row = record(raw);
    requireValue(row.record_index === receipts.length && hash(row.record_sha256));
    if (row.status === "accepted") {
      const key = captureKey(row);
      const observation = observed.get(key);
      requireValue(observation && !firstCaptures.has(key) &&
        row.static_integrated === observation.samples && row.static_valid === observation.valid &&
        row.captured_ms === observation.captured &&
        integer(row.static_integrated, 0, setup.max_samples_per_frame) &&
        integer(row.uncertain_valid, 0, MAX_CAPTURE_PIXELS - observation.valid) &&
        integer(row.uncertain_integrated, 0, setup.max_samples_per_frame) &&
        row.uncertain_integrated === Math.min(row.uncertain_valid, setup.max_samples_per_frame));
      observed.delete(key);
      firstCaptures.set(key, row);
      accepted++;
      staticSamples += row.static_integrated;
      uncertainSamples += row.uncertain_integrated;
    } else if (row.status === "rejected") {
      requireValue(typeof row.reason === "string" && /^[a-z0-9_]{1,128}$/.test(row.reason));
      if (row.reason === "invalid_sample") {
        requireValue(row.source_id === undefined && row.session_id === undefined &&
          row.sequence === undefined && row.captured_ms === undefined);
      } else {
        const key = captureKey(row);
        const first = firstCaptures.get(key);
        if (row.reason === "capture_identity_conflict") {
          requireValue(first && first.record_sha256 !== row.record_sha256);
        } else {
          requireValue(!first);
          firstCaptures.set(key, row);
        }
      }
      reasons.set(row.reason, (reasons.get(row.reason) ?? 0) + 1);
      rejected++;
    } else {
      requireValue(row.status === "retry" &&
        integer(row.original_record_index, 0, receipts.length - 1));
      const prior = receipts[row.original_record_index];
      const key = captureKey(row);
      requireValue(firstCaptures.get(key) === prior &&
        (prior.status === "accepted" || prior.status === "rejected") &&
        row.original_status === prior.status && row.record_sha256 === prior.record_sha256 &&
        (row.reason ?? null) === (prior.reason ?? null) && row.captured_ms === prior.captured_ms);
      retries++;
    }
    receipts.push(row);
  }
  requireValue(observed.size === 0 && staticSamples === fixed.sampleCount &&
    uncertainSamples === uncertain.sampleCount);

  let roi: ROI | null = null;
  if (replay.roi !== null) {
    const data = record(replay.roi);
    requireValue(data.frame_id === frame.id && data.frame_revision === rawFrame.revision &&
      data.unobserved_volume === "unknown" && point(data.minimum_m) && point(data.maximum_m));
    const minimum = data.minimum_m, maximum = data.maximum_m;
    requireValue(minimum.every((low, axis) => low < maximum[axis]));
    const count = (vertices: Point[]) => vertices.filter(vertex =>
      vertex.every((coord, axis) => coord >= minimum[axis] && coord <= maximum[axis])).length;
    const counts = record(data.observed_voxels);
    const staticCount = count(fixed.vertices), uncertainCount = count(uncertain.vertices);
    requireValue(counts["static-depth"] === staticCount && counts["uncertain-depth"] === uncertainCount);
    roi = { minimum, maximum, staticCount, uncertainCount };
  }

  const layers: Geometry[] = [];
  for (const [layerId, vertices] of [
    ["static-depth", fixed.vertices], ["uncertain-depth", uncertain.vertices],
  ] as const) {
    if (vertices.length) layers.push({
      kind: "pointcloud", layer_id: layerId, frame_id: frame.id, status: "pending",
      source_id: "vision-rgbd-reconstruction", source_revision: rawFrame.revision, vertices,
    });
  }
  return {
    frame, revision: rawFrame.revision, voxelSize: setup.voxel_m, layers,
    staticCount: fixed.vertices.length, uncertainCount: uncertain.vertices.length,
    accepted, rejected, retries, reasons: [...reasons], roi,
  };
}