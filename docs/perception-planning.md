# Perception planning (Voyager W4–W6, I11 and I12)

Vision exposes a read-only planning interface for offline evaluation and operator
tools. It uses submitted evidence and explicit resource limits. A plan authorizes
neither acquisition nor motion and never updates object memory, map or catalogue.

## Stored world context (M11/M12)

`GET /api/vision/v1/perception/world-context?limit=50` is an operator-only,
read-only view of the existing evidence. The limit accepts 1–100 per bounded
collection. Optional `name`, `room` and `object_id` parameters filter object
memory. Responses use `Cache-Control: no-store` and exclude image bytes.

The contract lists versioned maps, their original coordinate frames and
qualification state, explicit room bindings, known rooms, configured source
profiles, local calibration evidence and object memory with recorded provenance.
`issues` and `truncated` identify unavailable or incomplete collections. A
pending map can be inspected with its original geometry. A matching explicit
binding establishes its recorded room association, independently of registration.

Validated local RGB plane results include a sample at the support polygon
centroid, its coordinate frame, the image digest, calibration revision and
natural control residual. Each sample assumes that the pixel belongs to that
plane. Source availability and synchronization remain unknown in this stored
view, while `world_fusion_available` is false. A reported placement refers to
its recorded map revision. The source of a confirmation and its time are
distinct from current device pose, exposure time and current object position.

The existing map panel and the optional Vision conversation provider use this
stored evidence. Explicit operator questions such as “Jaki jest stan mapy
mieszkania?”, “Które kamery widzą salon?” and “Vision, stan kalibracji” can
request context. The provider reports missing evidence and uses the existing
private conversation path. The endpoint and provider perform no acquisition,
robot movement or catalogue updates.

## Mobile evidence replay (M13/M14 and M15 preparation)

`POST /api/vision/v1/perception/mobile-replay` reviews normalized historical
metadata from Rider and Loona under the existing operator transport policy.
It accepts 1–128 observations, up to 8 rows requesting a projection or a
relocalization review, and a 128 KiB body. Each row has an evidence SHA-256,
an opaque relative record reference and a source ID. The `evidence_kind`
distinguishes camera (default), IMU, executor and status records. The server
does not open the referenced archive or a robot transport.

The optional `as_of` object evaluates timestamps only within the supplied
clock and `max_age_ms` policy (250 ms default).

```json
{
  "schema_version": 1,
  "observations": [
    {
      "source_id": "loona",
      "evidence_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "record_ref": "manifest/frame-1",
      "received_ms": 900,
      "receipt_clock_id": "host-session",
      "telemetry_available": false,
      "odometry_available": false
    }
  ],
  "as_of": {"clock_id": "host-session", "now_ms": 1000, "max_age_ms": 250}
}
```

`captured_ms` and `capture_clock_id` are paired. `timestamp_basis` distinguishes
capture, presentation and unknown timestamps; the comparison of exposure age
also requires `uncertainty_ms`. Device observation and host receipt pairs
(`source_observed_ms`/`source_observed_clock_id` and
`received_ms`/`receipt_clock_id`) retain independent timing. A UTC receipt,
publication time/clock and publication age are optional archival metadata.
Even a recent receipt does not establish exposure time. Missing odometry or
telemetry remains explicit. `telemetry_transition` distinguishes loss and
resumption within a single ordered, comparable archival receipt stream of the
same source, evidence kind and session (archive digest when no transport
session digest is provided). It describes that submitted stream only.

Rows preserve all submitted metadata and separately report the clock
evaluations, telemetry and odometry status, zone hint and local pose
hypothesis. Optional `projection` uses the existing calibrated-plane schema
below. It requires the observation's `image_sha256` to match both the exact
stored RGB bytes and the current profile's image identity. A successful
projection is local to the measured plane, with its coordinate frame and
measurement residual. It is not a mobile camera pose.

The optional `candidate` prepares a diagnostic relocalization review. It
contains an exact `map` reference (`map_id`, `revision`, `sha256`), a versioned
`transform` (`transform_id`, `revision`, `sha256`, `source_frame_id`,
`target_frame_id`), a `method` (`visual`, `odometry`, `hybrid`), a three-axis
`position_m` proposal, and optional `yaw_deg`, `position_error_bound_m` and
`control_sha256`. The review reports exact map reference, active metric map
status, capture timing and other rejection reasons. Independent mobile
transform qualification is not available in this diagnostic implementation,
so all relocalization proposals are rejected, including proposals referring
to an active metric map. Supplied digests and bounds are not endorsements.

Responses have `evidence_basis: submitted`, `effects: none`, `rows` in input
order and explicitly unavailable world pose and fusion. No catalogue or map
mutation, device command, physical acquisition or active localization is
performed. The API returns `Cache-Control: no-store`.

## HTTP contract

`POST /api/vision/v1/perception/plan` accepts a JSON `attention` object and an
optional `prediction` object. Both endpoints require the existing operator
transport policy and return `Cache-Control: no-store`. The request limit is 32 KiB.

```json
{
  "attention": {
    "object_id": "remote-1",
    "clock_id": "replay-1",
    "now_ms": 3000,
    "deadline_ms": 4000,
    "max_age_ms": 500,
    "age_ms": null,
    "priority": 80,
    "budget_ms": 300,
    "views": [
      {"source_id": "xiaomi", "modality": "rgb", "enabled": true, "available": true, "cost_ms": 150}
    ]
  }
}
```

`age_ms` is an independently established upper bound. Omit it or use `null` when
the observation clock or evidence age is unknown. A catalogue confirmation or
predicted position never refreshes that age. Costs are caller estimates in
milliseconds, including acquisition, transfer and processing; they reserve serial
latency and budget. `changed`, `uncertain` and `conflict` are independent optional
signals. The response exposes `request`, `wait` or `abstain` with the reason,
candidate source/modality, cost and remaining budget. The proposed source is only
a nominated available candidate, not an assurance of target visibility.

`POST /api/vision/v1/perception/next` accepts `{"requests": [...]}` of attention
objects (128 maximum, 128 KiB body). It returns one proposal or `null` when no
request fits. Requests share a clock, decision time and remaining budget; priority
and deadline determine order. The caller must account for the actual cost and
outcome before planning again. Neither endpoint opens a source or changes a device.

## Predictions

`temporal_prediction.PredictionRequest` is the optional `prediction` schema.
It takes latest and optional previous position samples, the decision timestamp
`as_of_ms`, `max_age_ms`, `min_interval_ms` and `max_interval_ms`. A sample carries
the track, source, session, capture clock, frame, units, position reference,
origin, evidence digest, sequence, timestamp and position/error when qualified.
Metric samples additionally require map and calibration digests. The same entity
and decision clock/time must be supplied in the attention object.
When both sections identify the same evidence digest, the supplied age must
cover the elapsed time since capture.

Both last-position and constant-velocity hypotheses are evaluated at 0.5, 1 and
2 seconds from the decision time. Constant velocity requires compatible causal
history. Propagated measurement error is conditional on the motion model; model
disagreement is returned separately. Both are distinct from a measured future
position. When prediction is unknown or velocity cannot be estimated, the joint
plan requests attention as uncertain (subject to availability, deadline and
budget). The caller can also signal uncertainty from model disagreement. There is
no calibrated disagreement threshold in this interface.

The Python `from_geometry` adapter accepts the existing bound spatial observation
receipt and map. The HTTP response labels its inputs `submitted`; it does not
independently authenticate the submitted observations. Reject incompatible source,
clock, session, map revision or position references instead of interpolating them.

## Calibration and distributed observation

A local natural-plane calibration applies to the exact qualified source, image,
region and plane. A planar residual is not a bound on object position, a 3D camera
pose or a common map transform. A following frame must supply its own compatible
evidence. The W6 independent replay in Cooperation Lab evaluates source coverage
and available calibration evidence; automatic cross-source identity, active
relocalization and device dispatch remain subject to independent qualification.

`POST /api/vision/v1/perception/calibrated-plane` projects 1–128 pixels
from an exact stored RGB image onto a measured floor or cabinet plane. It
requires the current `profile_id` and `revision`, plus `capture_id`,
`source_id`, `image_sha256`, `width`, `height`, `plane_id`,
`cabinet_region` (null when unused) and `pixels` (pairs of image coordinates).
The server validates the committed result, image bytes, supported region and
revision before returning local metric coordinates in the named plane frame.
The response includes the natural validation residual and explicitly reports
unavailable world pose, map position, error bound and fusion. The caller must
establish that each pixel lies on the selected plane. Requests use the existing
operator policy, the bounded analysis executor and a 32 KiB JSON limit.

## I11 diagnostic comparison

`POST /api/vision/v1/perception/shadow` accepts the
`shadow_perception.ShadowRequest` schema (operator policy, 32 KiB).
An exact scope binds the M09 report, baseline, model, policy, source pair,
calibration digests, map revision and digest, catalogue digest, profile, mapping
version, modality, variant and maximum age. The manual decision and optional
suggestion bind the same observation, source, device (when known), capture,
stream, sequence and clock. The supplied decision time bounds the comparison.

The default mode is `off`. Explicit `replay` returns a diagnostic comparison
with `status: blocked`, `effects: none` and `evidence_basis: submitted`.
Scope changes, inconsistent observations, stale timestamps, clock mismatches
and manual conflicts suppress the suggestion. HTTP rejects `shadow` activation
with 409 and rejects request-provided approvals. The Python comparator defines
a separate trusted approval contract for a future qualified implementation.
No HTTP caller can grant this approval. M09 GO, F1/W1/F2 and a specific qualified
device scope are prerequisites for an active comparison. No memory writes,
catalogue changes, sensor acquisition or assistant effects occur.


## I12 diagnostic suggestion review

`POST /api/vision/v1/perception/suggestion-review` accepts a
`SuggestionReviewRequest` under the operator policy, with a 32 KiB JSON limit.
The nested `shadow` is the I11 comparison input. The optional `current`
contains the exact `scope`, observation `ref`, `manual` decision, `as_of_ms`,
`capture_clock_id`, candidate `catalog_revision`, and `source_availability`
entries (source, device and state) for both members of the source pair.
All of these inputs are submitted replay evidence. The default shadow mode is
`off`; HTTP rejects `shadow` activation. There is no approval field.

A diagnostic proposal is exposed only for an explicit replay with comparable
original evidence, a matching current scope, observation, device and clock,
causal and sufficiently recent evidence, available sources, matching catalogue
revision, no geometry conflict and no confirmed, conflicting or revoked manual
decision. A manual confirmation takes priority even when it agrees. The
response status `eligible` means eligible for this diagnostic display. Geometry
may be unknown; no position is inferred. The response always carries
`evidence_basis: submitted` and `effects: none`.

`action: review` (default) yields a deterministic SHA-256 `receipt_id`, with a
`proposal_id` and the submitted suggestion only when eligible. Ordering of
source availability entries does not change the receipt. `reject` and `withdraw`
require `prior_receipt_id` from an eligible review; when current inputs have
changed, supply the matching `prior_context` so the earlier review can be
recomputed. The result preserves the proposal digest and suppresses the
suggestion. These receipts are stateless and provide replay deduplication keys;
consumers retain any rejection state in their own diagnostic review. The API
has no durable approvals or rejection ledger and performs no mutation.

The existing operator-only `GET /api/vision/v1/objects/suggestions` is separately
backed by an immutable saved observation and the most recent manual decision.
It accepts an optional expected `decision_id` and returns that confirmation's
ID and catalogue revision, `effects: none` and `evidence_basis:
stored_category_mapping`. A revoked or replaced decision, or an inactive
manual object, produces a conflict. Each returned candidate retains its own
catalogue revision; appearance and spatial compatibility remain unknown.
The object panel binds the response to the selected confirmation, supports
local dismissal and discards stale results on a change of review context.
Manual identity, placement and history require their existing explicit
operations. The category display is independent of the submitted M09 replay.

## M15 map maintenance review

`POST /api/vision/v1/perception/map-maintenance` accepts
`map_maintenance.MapMaintenanceRequest` with exact baseline and candidate map
references, layer ID, evaluation mode, observations and regression controls.
The endpoint uses the operator-only analysis executor and a 128 KiB JSON limit.
The default measured mode requires the current validated metric baseline and
a pending direct successor. The optional synthetic mode is for controlled
fixtures and requires synthetic transform evidence. The server reads transform
revisions from the module's local catalogue; the request cannot publish them.

The response reports submitted evidence, reasons, per-cell proposals,
regression controls, and agreement with the candidate. A diagnostic result
never authorizes a map update, world pose or fusion. The endpoint does not
write a map, change the active revision, acquire observations or dispatch a
device. See the [mobile transform contract](mobile-transforms.md) and
[map maintenance contract](map-maintenance.md) for the full eligibility
conditions.
