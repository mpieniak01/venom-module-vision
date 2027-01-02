"""Read-only room workspace derived from exact catalogue revisions."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .locations import Locations
from .map_catalog import CatalogError, MapCatalog, MapRecord
from .room_map_bindings import BindingSnapshot, RoomMapBinding, RoomRef
from .room_reference_layout import read_reference_layout
from .shared_space import RegistrationEnvelope, SpaceEnvelope, SpaceMember
from .spatial_map import GridLayer, MeshLayer, PolygonLayer, canonical_json


class RoomContextError(ValueError):
    pass


def _key(ref):
    return ref.map_id, ref.revision, ref.sha256


def _scope(record):
    doc = record.document
    return doc.building, doc.level, doc.room


def resolve_room(record, directory, bindings):
    key = _key(record.reference())
    rooms = {
        binding.room.key(): binding.room
        for binding in bindings.bindings
        if _key(binding.map) == key and binding.room.exists(directory)
    }
    if rooms:
        return {
            "room": next(iter(rooms.values())) if len(rooms) == 1 else None,
            "ambiguous": len(rooms) > 1,
        }
    if any((b.map.map_id, b.map.revision) == key[:2] for b in bindings.bindings):
        return {"room": None, "ambiguous": False}
    scope = _scope(record)
    room = (
        RoomRef(building_id=scope[0], level_id=scope[1], room_id=scope[2])
        if all(scope)
        else None
    )
    return {
        "room": room if room and room.exists(directory) else None,
        "ambiguous": False,
    }


@dataclass(frozen=True)
class RoomSource:
    record: MapRecord
    binding: RoomMapBinding | None
    member: SpaceMember | None

    @property
    def registration_status(self):
        return self.member.status if self.member else "unregistered"

    def summary(self):
        return {
            "reference": self.record.reference().model_dump(mode="json"),
            "summary": self.record.summary(),
            "binding": self.binding.model_dump(mode="json") if self.binding else None,
            "preferred": self.binding is not None,
            "registration_status": self.registration_status,
        }

    def validated_meshes(self, layer):
        return [
            mesh
            for mesh in self.record.document.layers
            if isinstance(mesh, MeshLayer)
            and mesh.status == "validated"
            and (mesh.source_id, mesh.source_revision, mesh.frame_id)
            == (layer.source_id, layer.source_revision, layer.frame_id)
        ]

    def eligible_layers(self):
        if self.member is None or self.registration_status not in {
            "reference",
            "registered",
        }:
            return []
        # Grid room labels are supported only in the native H40 cell frame.
        # A binding to a labelled zone cannot qualify the entire metric layer.
        if self.binding and self.binding.zone_id is not None:
            return []
        doc = self.record.document
        return [
            layer
            for layer in doc.layers
            if layer.status == "validated"
            and (
                self.binding is None
                or self.binding.zone_layer_id is None
                or self.binding.zone_layer_id == layer.layer_id
            )
            and (
                (
                    isinstance(layer, GridLayer)
                    and self.member.basis == "right_forward_up"
                    and any(cell >= 0 for cell in layer.cells)
                )
                or (
                    isinstance(layer, PolygonLayer)
                    and layer.semantic == "floor"
                    and self.member.basis == "right_up_back"
                    and self.validated_meshes(layer)
                )
            )
        ]


@dataclass(frozen=True)
class RoomContext:
    payload: dict
    sources: list[RoomSource]
    selected_space: SpaceEnvelope | None
    registrations: dict[str, RegistrationEnvelope]


def _space_ref(envelope):
    request = envelope.record.request
    return {
        "space_id": request.space_id,
        "revision": request.revision,
        "sha256": envelope.sha256,
    }


def _coordinate_frame(maps, selected):
    if not selected:
        return None
    ref = selected.record.request.target
    target = maps.get(ref.map_id, ref.revision)
    if target.reference() != ref:
        raise CatalogError("map_storage_corrupt")
    frame = target.document.frame
    return {
        "target": ref.model_dump(mode="json"),
        "frame_id": frame.id,
        "unit": "m",
        "axes": ["right", "forward"],
        "target_axes": frame.axes,
        "vertical_reference": "native",
    }


def _source_summaries(sources):
    grouped = defaultdict(list)
    for source in sources:
        grouped[_key(source.record.reference())].append(source)
    summaries = []
    for group in grouped.values():
        source = group[0]
        item = source.summary()
        assignments = [row.binding for row in group if row.binding]
        item["bindings"] = [binding.model_dump(mode="json") for binding in assignments]
        if len(assignments) > 1:
            item["binding"] = None
        whole = not assignments or any(
            binding.zone_layer_id is None for binding in assignments
        )
        zones = {binding.zone_layer_id for binding in assignments}
        item["layers"] = [
            {
                "layer_id": layer.layer_id,
                "kind": layer.kind,
                "semantic": layer.semantic,
                "frame_id": layer.frame_id,
                "source_id": layer.source_id,
                "source_revision": layer.source_revision,
                "data_sha256": layer.data_sha256,
                "status": layer.status,
                "room_assigned": whole or layer.layer_id in zones,
                "registration_status": source.registration_status,
                "vertical_reference": "native",
            }
            for layer in source.record.document.layers
        ]
        summaries.append(item)
    return summaries


def _semantic_refs(semantic_objects, refs):
    if semantic_objects is None:
        return {
            "status": "unavailable",
            "revision": None,
            "count": None,
            "objects": [],
            "truncated": False,
        }
    objects = []
    for item in semantic_objects["objects"]:
        placement = item["placement"]
        if placement:
            ref = placement["map"]
            if (ref["map_id"], ref["revision"], ref["sha256"]) not in refs:
                placement = None
        objects.append({**item, "placement": placement})
    return {**semantic_objects, "objects": objects}


def _candidates(spaces, room, refs):
    scoped = [
        space
        for space in spaces
        if (space.record.request.building_id, space.record.request.level_id)
        == room.key()[:2]
    ]
    superseded = {
        (s.record.request.space_id, s.record.request.previous_revision) for s in scoped
    }
    return [
        s
        for s in scoped
        if (s.record.request.space_id, s.record.request.revision) not in superseded
        and any(_key(member.reference) in refs for member in s.record.members)
    ]


def _registration_summary(item):
    record = item.record
    return {
        "registration_id": item.registration_id,
        "sha256": item.sha256,
        "status": record.status,
        "reason": record.reason,
        "source": record.result.source.model_dump(mode="json"),
        "target": record.result.target.model_dump(mode="json"),
    }


def _profiles(profiles, room, directory):
    scoped = room.model_dump(mode="json")
    unique_id = (
        sum(
            location.id == room.room_id
            for building in directory.buildings
            for level in building.levels
            for location in level.rooms
        )
        == 1
    )
    return [
        {
            **{
                key: profile.get(key)
                for key in (
                    "id",
                    "revision",
                    "room",
                    "room_id",
                    "template_id",
                    "status",
                    "created_at",
                    "previous_profile_id",
                )
            },
            "results": [
                {key: result.get(key) for key in ("source_id", "status", "modality")}
                for result in profile.get("results", [])
            ],
            "scope_status": "scoped" if profile.get("room") == scoped else "unverified",
            "sha256": sha256(canonical_json(profile)).hexdigest(),
        }
        for profile in profiles
        if profile.get("room") == scoped
        or (
            unique_id
            and profile.get("room") is None
            and profile.get("room_id") == room.room_id
        )
    ]


def build_room_context(
    maps: MapCatalog,
    directory: Locations,
    bindings: BindingSnapshot,
    spaces: list[SpaceEnvelope],
    registrations: list[RegistrationEnvelope],
    profiles: list[dict],
    room: RoomRef,
    semantic_objects: dict | None = None,
    reference_layout_path: Path | None = None,
) -> RoomContext:
    if not room.exists(directory):
        raise RoomContextError("unknown_room")
    assignments = defaultdict(list)
    for binding in bindings.bindings:
        assignments[binding.map.map_id, binding.map.revision].append(binding)
    matched = []
    for record in maps.records():
        ref = record.reference()
        explicit = assignments[ref.map_id, ref.revision]
        if explicit:
            matched.extend(
                (record, item)
                for item in explicit
                if item.room == room and item.map == ref
            )
        elif _scope(record) == room.key():
            matched.append((record, None))
    refs = {_key(record.reference()) for record, _ in matched}
    candidates = _candidates(spaces, room, refs)
    selected = candidates[0] if len(candidates) == 1 else None
    members = (
        {_key(m.reference): m for m in selected.record.members} if selected else {}
    )
    sources = [
        RoomSource(record, binding, members.get(_key(record.reference())))
        for record, binding in matched
    ]
    registered = {
        item.registration_id: item
        for item in registrations
        if (item.record.submission.building_id, item.record.submission.level_id)
        == room.key()[:2]
        and (
            _key(item.record.submission.registration.source) in refs
            or _key(item.record.submission.registration.target) in refs
        )
    }
    status = "conflict" if len(candidates) > 1 else "pending"
    qualified_geometry = any(
        s.registration_status in {"reference", "registered"} for s in sources
    )
    if selected and qualified_geometry:
        status = "qualified" if selected.record.status == "qualified" else "partial"
        if any(
            s.binding and s.registration_status not in {"reference", "registered"}
            for s in sources
        ):
            status = "partial"
    occupancy = any(source.eligible_layers() for source in sources)
    reasons = ["robot_pose_unknown"]
    if not selected:
        reasons.append(
            "shared_space_conflict" if candidates else "shared_space_missing"
        )
    elif not qualified_geometry:
        reasons.append("room_geometry_unqualified")
    if not occupancy:
        reasons.append("qualified_occupancy_missing")
    payload = {
        "schema_version": 1,
        "room": room.model_dump(mode="json"),
        "locations": directory.model_dump(mode="json"),
        "binding_revision": bindings.revision,
        "bindings": [
            b.model_dump(mode="json") for b in bindings.bindings if b.room == room
        ],
        "source_refs": _source_summaries(sources),
        "coordinate_frame": _coordinate_frame(maps, selected),
        "semantic_objects": _semantic_refs(semantic_objects, refs),
        "shared_space_ref": _space_ref(selected) if selected else None,
        "shared_space_status": status,
        "shared_space_candidates": [
            {**_space_ref(s), "status": s.record.status} for s in candidates
        ],
        "registrations": [_registration_summary(item) for item in registered.values()],
        "camera_profiles": _profiles(profiles, room, directory),
        "robots": [
            {"source_id": robot, "pose": None, "pose_status": "unknown"}
            for robot in ("rider", "loona")
        ],
        "readiness": {
            "shared_geometry": qualified_geometry,
            "occupancy": occupancy,
            "robot_navigation": False,
            "reasons": reasons,
        },
    }
    if reference_layout_path is not None:
        layout = read_reference_layout(
            reference_layout_path,
            room,
            payload["source_refs"],
            payload["camera_profiles"],
        )
        if layout is not None:
            payload["reference_layout"] = layout
            model = layout.get("robot_model")
            if model and model.get("planning_grid") and not occupancy:
                # The exact saved room revision is sufficient for offline planning.
                # Keep the qualified-space catalogue available independently.
                payload["shared_space_status"] = "estimated"
                start = model["fixed_start"]
                payload["robots"] = [
                    {"source_id": robot, "pose": start, "pose_status": "fixed_start"}
                    for robot in ("rider", "loona")
                ]
                payload["readiness"] = {
                    "shared_geometry": True,
                    "occupancy": True,
                    "robot_navigation": False,
                    "offline_planning": True,
                    "basis": "room_model_estimate",
                    "reasons": [],
                }
    payload["context_revision"] = sha256(
        canonical_json({"occupancy_version": 2, "context": payload})
    ).hexdigest()
    return RoomContext(payload, sources, selected, registered)
