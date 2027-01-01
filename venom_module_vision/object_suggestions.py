"""Read-only manual candidate suggestions from saved observation provenance."""

from .object_catalog import ObjectError
from .object_taxonomy import CATEGORIES, resolve_label

_PARENTS = {category.category_id: category.parent_id for category in CATEGORIES}


def _lineage(category):
    lineage = set()
    while category is not None:
        lineage.add(category)
        category = _PARENTS.get(category)
    return lineage


def suggestions(
    catalog, observations, *, observation_id, decision_id=None, cursor=None, limit=50
):
    if (
        not isinstance(observation_id, str)
        or len(observation_id) != 64
        or any(char not in "0123456789abcdef" for char in observation_id)
    ):
        raise ObjectError("invalid_object_request")
    if decision_id is not None and (
        not isinstance(decision_id, str)
        or len(decision_id) != 32
        or any(char not in "0123456789abcdef" for char in decision_id)
    ):
        raise ObjectError("invalid_object_request")
    record = observations.read_review_record(observation_id)
    if record is None:
        raise ObjectError("object_observation_not_found")
    evidence, decision = record
    if (
        decision is None
        or decision["association_status"] != "confirmed"
        or (decision_id is not None and decision_id != decision["decision_id"])
    ):
        raise ObjectError("object_observation_review_conflict")
    manual = catalog.get(decision["object_id"])
    if manual.state != "active":
        raise ObjectError("object_observation_review_conflict")
    mapping = resolve_label(
        "vision", evidence.get("profile"), evidence.get("raw_label")
    )
    observed = None
    if (
        mapping
        and mapping.relation != "ambiguous"
        and evidence.get("mapping_version") == mapping.mapping_version
        and evidence.get("model_runtime") == mapping.runtime
        and evidence.get("category_id") == mapping.category_id
        and mapping.category_id != "unknown"
    ):
        observed = mapping.category_id
    page = catalog.list(state="active", cursor=cursor, limit=limit)
    candidates = []
    for item in page["objects"]:
        if observed is None or item.category_id == "unknown":
            category, reason = "unknown", "category_evidence_unavailable_or_ambiguous"
        elif observed in _lineage(item.category_id) or item.category_id in _lineage(
            observed
        ):
            category, reason = "compatible", "category_mapping_compatible"
        else:
            category, reason = "conflict", "category_mapping_conflict"
        candidates.append(
            {
                "object_id": item.object_id,
                "display_name": item.display_name,
                "revision": item.revision,
                "category_id": item.category_id,
                "category": category,
                "appearance": "unknown",
                "spatial": "unknown",
                "reason": reason,
            }
        )
    # The catalogue is a separate store; detect a decision change while reading it.
    if observations.read_review_record(observation_id) != record:
        raise ObjectError("object_observation_review_conflict")
    return {
        "schema_version": 1,
        "effects": "none",
        "evidence_basis": "stored_category_mapping",
        "observation_id": observation_id,
        "decision_id": decision["decision_id"],
        "catalog_revision": decision["catalog_revision"],
        "candidates": candidates,
        "next_cursor": page["next_cursor"],
    }
