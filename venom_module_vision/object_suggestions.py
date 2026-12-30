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


def suggestions(catalog, observations, *, observation_id, cursor=None, limit=50):
    if (
        not isinstance(observation_id, str)
        or len(observation_id) != 64
        or any(char not in "0123456789abcdef" for char in observation_id)
    ):
        raise ObjectError("invalid_object_request")
    evidence = observations.read_evidence(observation_id)
    if evidence is None:
        raise ObjectError("object_observation_not_found")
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
    return {
        "observation_id": observation_id,
        "candidates": candidates,
        "next_cursor": page["next_cursor"],
    }
