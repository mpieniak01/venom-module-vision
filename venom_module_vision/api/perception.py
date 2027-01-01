"""Read-only perception planning and local calibration evidence."""

from hashlib import sha256
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import Field, ValidationError, model_validator

from ..map_maintenance import (
    MapMaintenanceRequest,
    MapMaintenanceResult,
    review_map_maintenance,
)
from ..mobile_replay import MobileReplayRequest, MobileReplayResult, replay_mobile
from ..mobile_transforms import TransformCatalog
from ..observation_attention import (
    AttentionPlan,
    AttentionRequest,
    next_attention,
    plan_attention,
)
from ..room_calibration import CalibrationError, _image_bytes
from ..room_calibration_consumers import PlaneProjection, project_measured_plane
from ..shadow_perception import ShadowRequest, ShadowResult, compare_shadow
from ..sources import Contract
from ..suggestion_review import (
    SuggestionReviewRequest,
    SuggestionReviewResult,
    review_suggestion,
)
from ..temporal_prediction import PredictionRequest, PredictionResult, predict
from ..world_context import read_world_context
from . import maps, missions, objects
from .scans import _NO_STORE, _operator_only, _read_json

router = APIRouter(prefix="/perception")


@router.get("/world-context")
def world_context(request: Request, response: Response):
    _operator_only(request, response)
    filters = objects._query(request, {"limit", "name", "room", "object_id"})
    try:
        return read_world_context(**filters)
    except LookupError:
        raise HTTPException(
            404, "unknown_or_ambiguous_room", headers=_NO_STORE
        ) from None
    except ValueError:
        raise HTTPException(
            422, "invalid_world_context_request", headers=_NO_STORE
        ) from None
    except RuntimeError as exc:
        if str(exc) != "world_context_busy":
            raise
        raise HTTPException(429, "world_context_busy", headers=_NO_STORE) from None


@router.post("/mobile-replay", response_model=MobileReplayResult)
async def mobile_replay(request: Request, response: Response):
    return await missions._analyze(
        request,
        response,
        MobileReplayRequest,
        lambda item: replay_mobile(
            item, maps._catalog(), missions._calibration_store()
        ),
        131_072,
    )


def _map_maintenance(item: MapMaintenanceRequest) -> MapMaintenanceResult:
    catalog = maps._catalog()
    transforms = TransformCatalog(catalog.root.parent / "mobile-transforms", catalog)
    return review_map_maintenance(item, catalog, transforms)


@router.post("/map-maintenance", response_model=MapMaintenanceResult)
async def map_maintenance(request: Request, response: Response):
    return await missions._analyze(
        request, response, MapMaintenanceRequest, _map_maintenance, 131_072
    )


class PlanRequest(Contract):
    attention: AttentionRequest
    prediction: PredictionRequest | None = None

    @model_validator(mode="after")
    def shared_context(self):
        if self.prediction is not None:
            sample = self.prediction.latest
            scope = sample.scope
            if (
                scope.track_id != self.attention.object_id
                or scope.capture_clock_id != self.attention.clock_id
                or self.prediction.as_of_ms != self.attention.now_ms
            ):
                raise ValueError("perception_context_mismatch")
            if (
                self.attention.observation_sha256 == sample.evidence_sha256
                and self.attention.age_ms is not None
                and not 0
                <= self.attention.now_ms - sample.captured_ms
                <= self.attention.age_ms
            ):
                raise ValueError("perception_age_mismatch")
        return self


class PlanResult(Contract):
    schema_version: Literal[1] = 1
    mode: Literal["dry_run"] = "dry_run"
    evidence_basis: Literal["submitted"] = "submitted"
    prediction: PredictionResult | None
    attention: AttentionPlan


class AttentionQueue(Contract):
    requests: list[AttentionRequest] = Field(max_length=128)


def build_plan(item: PlanRequest) -> PlanResult:
    hypothesis = predict(item.prediction) if item.prediction else None
    attention = item.attention
    if hypothesis is not None and (
        hypothesis.status == "unknown" or hypothesis.velocity_reason != "available"
    ):
        attention = attention.model_copy(update={"uncertain": True})
    return PlanResult(prediction=hypothesis, attention=plan_attention(attention))


@router.post("/plan", response_model=PlanResult)
async def plan(request: Request, response: Response):
    _operator_only(request, response)
    raw = await _read_json(request, 32_768)
    try:
        item = PlanRequest.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(422, "invalid_perception_plan", headers=_NO_STORE) from None
    return build_plan(item)


@router.post("/next", response_model=AttentionPlan | None)
async def next_plan(request: Request, response: Response):
    _operator_only(request, response)
    raw = await _read_json(request, 131_072)
    try:
        queue = AttentionQueue.model_validate_json(raw)
        return next_attention(queue.requests)
    except ValueError:
        raise HTTPException(422, "invalid_attention_queue", headers=_NO_STORE) from None


def _calibrated_plane(data: PlaneProjection) -> dict:
    def project(profile):
        result = project_measured_plane(profile, data)
        store = missions._calibration_store()
        image = store.image(profile["session_id"], data.capture_id)
        if sha256(_image_bytes(image)).hexdigest() != data.image_sha256:
            raise CalibrationError("capture_digest_mismatch")
        return result

    return missions._with_calibration(data, project)


@router.post("/calibrated-plane")
async def calibrated_plane(request: Request, response: Response):
    return await missions._analyze(
        request, response, PlaneProjection, _calibrated_plane, 32768
    )


class SubmittedShadowResult(ShadowResult):
    evidence_basis: Literal["submitted"] = "submitted"


@router.post("/shadow", response_model=SubmittedShadowResult)
async def shadow(request: Request, response: Response):
    _operator_only(request, response)
    raw = await _read_json(request, 32_768)
    try:
        item = ShadowRequest.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(422, "invalid_shadow_request", headers=_NO_STORE) from None
    if item.mode == "shadow":
        raise HTTPException(409, "shadow_activation_unavailable", headers=_NO_STORE)
    return SubmittedShadowResult(**compare_shadow(item).model_dump())


@router.post("/suggestion-review", response_model=SuggestionReviewResult)
async def suggestion_review(request: Request, response: Response):
    _operator_only(request, response)
    raw = await _read_json(request, 32_768)
    try:
        item = SuggestionReviewRequest.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(
            422, "invalid_suggestion_review", headers=_NO_STORE
        ) from None
    if item.shadow.mode == "shadow":
        raise HTTPException(409, "shadow_activation_unavailable", headers=_NO_STORE)
    return review_suggestion(item)
