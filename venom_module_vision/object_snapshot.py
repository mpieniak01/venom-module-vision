"""Bounded additive transfer of catalogue history; maps remain independent."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, Field

from .map_catalog import MapRef
from .object_annotations import annotation_on_layer
from .object_catalog import ObjectCatalog, ObjectError, _decode
from .object_contracts import (
    HistoryEvent,
    ObjectRecord,
    Placement,
    PlacementInput,
    Proposal,
)
from .sources import Contract
from .spatial_map import Digest, canonical_json

MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024


class Snapshot(Contract):
    objects: list[ObjectRecord] = Field(max_length=10000)
    events: list[HistoryEvent] = Field(max_length=50000)
    proposals: list[Proposal] = Field(max_length=10000)

    def digest(self):
        return sha256(canonical_json(self.model_dump(mode="json"))).hexdigest()


class SnapshotEnvelope(Contract):
    schema_version: Literal[1]
    sha256: Digest
    catalog: Snapshot


def _bounded_records[Record: BaseModel](
    connection, query, model: type[Record], limit, remaining
):
    records: list[Record] = []
    for (raw,) in connection.execute(query):
        remaining -= len(raw.encode("utf-8"))
        if remaining < 0 or len(records) >= limit:
            raise ObjectError("object_payload_too_large")
        records.append(_decode(model, raw))
    return records, remaining


def export_snapshot(catalog):
    with catalog._connection(write=False) as connection:
        connection.execute("BEGIN")
        objects, remaining = _bounded_records(
            connection,
            "SELECT record FROM objects ORDER BY id",
            ObjectRecord,
            10000,
            MAX_SNAPSHOT_BYTES,
        )
        events, remaining = _bounded_records(
            connection,
            "SELECT event FROM history ORDER BY object_id,revision",
            HistoryEvent,
            50000,
            remaining,
        )
        proposals, _ = _bounded_records(
            connection,
            "SELECT record FROM proposals ORDER BY id",
            Proposal,
            10000,
            remaining,
        )
    payload = Snapshot(objects=objects, events=events, proposals=proposals)
    result = SnapshotEnvelope(
        schema_version=1, sha256=payload.digest(), catalog=payload
    )
    if len(canonical_json(result.model_dump(mode="json"))) > MAX_SNAPSHOT_BYTES:
        raise ObjectError("object_payload_too_large")
    return result


def _require(condition):
    if not condition:
        raise ObjectError("invalid_object_snapshot")


_RELATED_ACTIONS = {
    "merge": "merged",
    "merged": "merge",
    "split": "split_from",
    "split_from": "split",
}


def _unchanged_fields(previous, current, *allowed):
    fields = {"revision", "updated_ms", *allowed}
    return previous.model_dump(exclude=fields) == current.model_dump(exclude=fields)


def _revert_key(item):
    # Revert copies an earlier record, issuing a new revision and placement identity.
    return canonical_json(
        item.model_dump(
            mode="json",
            exclude={
                "revision": True,
                "updated_ms": True,
                "current_placement": {"placement_id", "object_revision", "created_ms"},
            },
        )
    )


def _validate_transition(event, previous):
    item = event.object
    action = event.action
    _require((event.related_object_id is not None) == (action in _RELATED_ACTIONS))
    placement = item.current_placement
    fresh_placement = (
        placement is not None and placement.object_revision == item.revision
    )
    if previous is None:
        _require(item.state == "active" and item.created_ms == item.updated_ms)
        if action == "split":
            _require(placement is None)
        if action == "proposal":
            _require(placement is not None and placement.proposal_id is not None)
        return
    _require(previous.state != "merged")
    if action == "placement":
        _require(previous.state == item.state == "active" and fresh_placement)
        _require(_unchanged_fields(previous, item, "current_placement"))
    elif action == "patch":
        _require(item.state != "merged")
        _require(
            (fresh_placement and previous.state == "active")
            or placement == previous.current_placement
        )
    elif action == "revert":
        _require(item.state != "merged" and (placement is None or fresh_placement))
    elif action == "merged":
        _require(previous.state == "active" and item.state == "merged")
        _require(item.merged_into == event.related_object_id)
        _require(_unchanged_fields(previous, item, "state", "merged_into"))
    elif action in ("merge", "split_from"):
        _require(previous.state == item.state == "active")
        _require(_unchanged_fields(previous, item))


def _validate_events(snapshot: Snapshot):
    objects = {item.object_id: item for item in snapshot.objects}
    proposals = {item.proposal_id: item for item in snapshot.proposals}
    _require(
        len(objects) == len(snapshot.objects)
        and len(proposals) == len(snapshot.proposals)
    )
    _require(len({item.display_id for item in objects.values()}) == len(objects))
    events: defaultdict[str, list[HistoryEvent]] = defaultdict(list)
    placement_owners: dict[str, str] = {}
    related_events: Counter[tuple] = Counter()
    for event in snapshot.events:
        _require(event.object.object_id in objects)
        events[event.object.object_id].append(event)
    for object_id, record in objects.items():
        history = sorted(events[object_id], key=lambda event: event.revision)
        _require(len(history) == record.revision and bool(history))
        _require(history[-1].object == record)
        _require(history[0].action in ("create", "split", "proposal"))
        seen_placements: dict[str, Placement] = {}
        previous: ObjectRecord | None = None
        previous_states: set[bytes] = set()
        for revision, event in enumerate(history, start=1):
            item = event.object
            _require(event.revision == item.revision == revision)
            _require(
                item.created_ms == record.created_ms
                and event.created_ms == item.updated_ms
            )
            _require(item.display_id == record.display_id == f"O-{object_id[:12]}")
            _require((item.state == "merged") == (item.merged_into is not None))
            _require(
                item.merged_into is None
                or (item.merged_into in objects and item.merged_into != object_id)
            )
            _require(
                event.related_object_id is None
                or (
                    event.related_object_id in objects
                    and event.related_object_id != object_id
                )
            )
            _require(
                revision == 1 or event.action not in ("create", "split", "proposal")
            )
            _validate_transition(event, previous)
            if item.state != "merged":
                state = _revert_key(item)
                if event.action == "revert":
                    _require(state in previous_states)
                previous_states.add(state)
            if event.related_object_id is not None:
                related_events[
                    (object_id, event.related_object_id, event.action, event.reason)
                ] += 1
            previous = item
            placement = item.current_placement
            if placement:
                _require(
                    placement_owners.setdefault(placement.placement_id, object_id)
                    == object_id
                )
                _require(
                    placement.object_id == object_id
                    and placement.object_revision <= revision
                )
                _require(
                    placement.status
                    == ("local" if placement.unit == "cell" else "pending")
                )
                if placement.placement_id in seen_placements:
                    _require(seen_placements[placement.placement_id] == placement)
                else:
                    _require(
                        placement.object_revision == revision
                        and placement.created_ms == item.updated_ms
                    )
                    seen_placements[placement.placement_id] = placement
                if placement.proposal_id:
                    proposal = proposals.get(placement.proposal_id)
                    if proposal is None:
                        raise ObjectError("invalid_object_snapshot")
                    _require(
                        proposal.object_id == object_id
                        and proposal.status == "accepted"
                    )
                    _require(
                        proposal.layer_id == placement.source_layer_id
                        and proposal.model_dump(
                            include=set(PlacementInput.model_fields)
                        )
                        == placement.model_dump(
                            include=set(PlacementInput.model_fields)
                        )
                    )
                else:
                    _require(placement.source_layer_id is None)
        events[object_id] = history
    for (object_id, related_id, action, reason), count in related_events.items():
        inverse = (related_id, object_id, _RELATED_ACTIONS[action], reason)
        _require(related_events[inverse] == count)
    checked_merges = set()
    for object_id in objects:
        path = set()
        current: str | None = object_id
        while current is not None and current not in checked_merges:
            _require(current not in path)
            path.add(current)
            current = objects[current].merged_into
        checked_merges.update(path)
    for proposal in snapshot.proposals:
        _require((proposal.status == "accepted") == (proposal.object_id is not None))
        if proposal.object_id:
            _require(proposal.object_id in objects)
            first = events[proposal.object_id][0]
            placement = first.object.current_placement
            if first.action != "proposal" or placement is None:
                raise ObjectError("invalid_object_snapshot")
            _require(placement.proposal_id == proposal.proposal_id)
    return events


def _validate_proposal(catalog, proposal, document):
    layer = next(
        (layer for layer in document.layers if layer.layer_id == proposal.layer_id),
        None,
    )
    if layer is None or layer.status == "invalid":
        raise ObjectError("invalid_object_snapshot")
    source = next(
        (
            source
            for source in document.sources
            if source.source_id == layer.source_id
            and source.revision == layer.source_revision
        ),
        None,
    )
    if source is None or source.source_id != "quest":
        raise ObjectError("invalid_object_snapshot")
    profile = source.metadata.get("producer")
    _require(profile in ("webxr-scene", "native-scene-poc", "unity-scene-fixture"))
    if proposal.annotation:
        _require(
            profile == "webxr-scene" and proposal.annotation.layer_id == layer.layer_id
        )
        _require(
            document.frame.unit == "m"
            and annotation_on_layer(proposal.annotation.position, layer)
        )
    else:
        _require(bool(layer.semantic))
    original = catalog._make_proposal(
        proposal.map, document, layer, profile, proposal.annotation
    )
    excluded = {"status", "object_id", "decision_reason"}
    _require(
        original.model_dump(exclude=excluded) == proposal.model_dump(exclude=excluded)
    )


def _existing_history(connection, object_id, history):
    rows = connection.execute(
        "SELECT event FROM history WHERE object_id=? ORDER BY revision", (object_id,)
    )
    _require(len(history) > 0)
    existing = [_decode(HistoryEvent, raw) for (raw,) in rows]
    if existing != history:
        raise ObjectError("object_snapshot_conflict")
    expected = [
        event.object.current_placement
        for event in history
        if event.object.current_placement
        and event.object.current_placement.object_revision == event.revision
    ]
    actual = [
        _decode(Placement, raw)
        for (raw,) in connection.execute(
            "SELECT record FROM placements WHERE object_id=? ORDER BY revision",
            (object_id,),
        )
    ]
    if actual != expected:
        raise ObjectError("object_snapshot_conflict")


def restore_snapshot(catalog: ObjectCatalog, envelope: SnapshotEnvelope):
    snapshot = envelope.catalog
    _require(snapshot.digest() == envelope.sha256)
    if len(canonical_json(envelope.model_dump(mode="json"))) > MAX_SNAPSHOT_BYTES:
        raise ObjectError("object_payload_too_large")
    events = _validate_events(snapshot)

    # Revalidate every distinct placement against exact local map artifacts.
    # Historic metadata assignments remain valid alongside current exact bindings.
    # Import does not create, activate, re-register or qualify a map.
    @lru_cache(maxsize=2)
    def map_document(map_id, revision, digest):
        return catalog._map(MapRef(map_id=map_id, revision=revision, sha256=digest))

    checked = set()
    for history in events.values():
        for event in history:
            item = event.object
            placement = item.current_placement
            if not placement:
                continue
            key = (
                placement.placement_id,
                item.building_id,
                item.level_id,
                item.room_id,
            )
            if key not in checked:
                ref = placement.map
                catalog._placement(
                    placement,
                    item,
                    document=map_document(ref.map_id, ref.revision, ref.sha256),
                    historical_scope=True,
                )
                checked.add(key)
    for proposal in snapshot.proposals:
        ref = proposal.map
        _validate_proposal(
            catalog, proposal, map_document(ref.map_id, ref.revision, ref.sha256)
        )
    with catalog._connection(write=True) as connection:
        for item in snapshot.objects:
            existing = connection.execute(
                "SELECT record FROM objects WHERE id=? OR display_id=?",
                (item.object_id, item.display_id),
            ).fetchall()
            history = events[item.object_id]
            if existing:
                if len(existing) != 1 or _decode(ObjectRecord, existing[0][0]) != item:
                    raise ObjectError("object_snapshot_conflict")
                _existing_history(connection, item.object_id, history)
                continue
            for event in history:
                placement = event.object.current_placement
                catalog._save(
                    connection,
                    event.object,
                    event.action,
                    event.reason,
                    related_object_id=event.related_object_id,
                    placement_changed=placement is not None
                    and placement.object_revision == event.revision,
                )
        for proposal in snapshot.proposals:
            row = connection.execute(
                "SELECT record FROM proposals WHERE id=?", (proposal.proposal_id,)
            ).fetchone()
            if row:
                if _decode(Proposal, row[0]) != proposal:
                    raise ObjectError("object_snapshot_conflict")
            else:
                catalog._insert_proposal(connection, proposal)
    return {
        "objects": len(snapshot.objects),
        "events": len(snapshot.events),
        "proposals": len(snapshot.proposals),
    }
