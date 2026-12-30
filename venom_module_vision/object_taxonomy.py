"""Versioned operator catalogue labels. Mappings are hypotheses, never object identities."""

from typing import Literal

from .sources import Contract

MAPPING_VERSION = "v1"
_ADE = (
    "nvidia/segformer-b0-finetuned-ade-512-512@489d5cd81a0b59fab9b7ea758d3548ebe99677da"
)


class Category(Contract):
    category_id: str
    parent_id: str | None
    labels: dict[str, str]
    status: Literal["active"] = "active"


class LabelMapping(Contract):
    mapping_version: Literal["v1"] = MAPPING_VERSION
    provider: str
    profile: str
    runtime: str
    raw_label: str
    category_id: str
    relation: Literal["exact", "broader", "ambiguous"]


def _category(key, parent, pl, en, de):
    return Category(
        category_id=key, parent_id=parent, labels={"pl": pl, "en": en, "de": de}
    )


CATEGORIES = (
    _category("unknown", None, "Nieznany", "Unknown", "Unbekannt"),
    _category("structure", None, "Konstrukcja", "Structure", "Bauwerk"),
    _category("wall", "structure", "Ściana", "Wall", "Wand"),
    _category("floor", "structure", "Podłoga", "Floor", "Boden"),
    _category("ceiling", "structure", "Sufit", "Ceiling", "Decke"),
    _category("door", "structure", "Drzwi", "Door", "Tür"),
    _category("window", "structure", "Okno", "Window", "Fenster"),
    _category("furniture", None, "Mebel", "Furniture", "Möbel"),
    _category("chair", "furniture", "Krzesło", "Chair", "Stuhl"),
    _category("table", "furniture", "Stół", "Table", "Tisch"),
    _category("desk", "furniture", "Biurko", "Desk", "Schreibtisch"),
    _category("sofa", "furniture", "Sofa", "Sofa", "Sofa"),
    _category("bed", "furniture", "Łóżko", "Bed", "Bett"),
    _category("cabinet", "furniture", "Szafka", "Cabinet", "Schrank"),
    _category("shelf", "furniture", "Półka", "Shelf", "Regal"),
    _category("electronics", None, "Elektronika", "Electronics", "Elektronik"),
    _category("screen", "electronics", "Ekran", "Screen", "Bildschirm"),
    _category("monitor", "screen", "Monitor", "Monitor", "Monitor"),
    _category("television", "screen", "Telewizor", "Television", "Fernseher"),
    _category("computer", "electronics", "Komputer", "Computer", "Computer"),
    _category("appliance", None, "Urządzenie", "Appliance", "Haushaltsgerät"),
    _category("refrigerator", "appliance", "Lodówka", "Refrigerator", "Kühlschrank"),
    _category("lamp", "appliance", "Lampa", "Lamp", "Lampe"),
    _category("plant", None, "Roślina", "Plant", "Pflanze"),
    _category("person", None, "Osoba", "Person", "Person"),
    _category("container", None, "Pojemnik", "Container", "Behälter"),
    _category("decor", None, "Dekoracja", "Decoration", "Dekoration"),
    _category("sink", "structure", "Umywalka", "Sink", "Waschbecken"),
)
CATEGORY_IDS = frozenset(item.category_id for item in CATEGORIES)

# Verified against the installed pinned ADE20K id2label config and inference.py.
_ADE_LABELS = (
    ("wall", "wall", "exact"),
    ("floor", "floor", "exact"),
    ("ceiling", "ceiling", "exact"),
    ("door", "door", "exact"),
    ("windowpane", "window", "broader"),
    ("chair", "chair", "exact"),
    ("armchair", "chair", "broader"),
    ("swivel chair", "chair", "broader"),
    ("seat", "furniture", "ambiguous"),
    ("table", "table", "exact"),
    ("coffee table", "table", "broader"),
    ("desk", "desk", "exact"),
    ("sofa", "sofa", "exact"),
    ("bed", "bed", "exact"),
    ("cabinet", "cabinet", "exact"),
    ("wardrobe", "cabinet", "broader"),
    ("shelf", "shelf", "exact"),
    ("bookcase", "shelf", "broader"),
    ("monitor", "monitor", "exact"),
    ("screen", "screen", "ambiguous"),
    ("crt screen", "screen", "broader"),
    ("television receiver", "television", "exact"),
    ("computer", "computer", "exact"),
    ("refrigerator", "refrigerator", "exact"),
    ("lamp", "lamp", "exact"),
    ("plant", "plant", "exact"),
    ("person", "person", "exact"),
    ("box", "container", "broader"),
    ("basket", "container", "broader"),
    ("painting", "decor", "broader"),
    ("sink", "sink", "exact"),
)
# WebXR semanticLabel is supplied by the device/runtime; preserve unlisted
# labels verbatim as unknown. Do not equate different device profiles.
_QUEST_LABELS = (
    ("wall", "wall", "exact"),
    ("floor", "floor", "exact"),
    ("ceiling", "ceiling", "exact"),
    ("door", "door", "exact"),
    ("window", "window", "exact"),
    ("chair", "chair", "exact"),
    ("table", "table", "exact"),
    ("desk", "desk", "exact"),
    ("couch", "sofa", "exact"),
    ("sofa", "sofa", "exact"),
    ("bed", "bed", "exact"),
    ("screen", "screen", "ambiguous"),
    ("monitor", "monitor", "exact"),
    ("plant", "plant", "exact"),
    ("sink", "sink", "exact"),
)


def _mapping(provider, profile, runtime, entry):
    label, category, relation = entry
    return LabelMapping(
        provider=provider,
        profile=profile,
        runtime=runtime,
        raw_label=label,
        category_id=category,
        relation=relation,
    )


LABEL_MAPPINGS = (
    _mapping(
        "vision",
        "hog",
        "opencv-hog-default-people-detector",
        ("person", "person", "exact"),
    ),
    *(
        _mapping("vision", profile, _ADE, entry)
        for profile in ("segformer", "scene")
        for entry in _ADE_LABELS
    ),
    *(
        _mapping("quest", "native-scene-poc", "meta-xr-sdk-core-205.0.0", entry)
        for entry in _QUEST_LABELS
    ),
    *(
        _mapping("quest", "webxr-scene", "webxr-semanticLabel", entry)
        for entry in _QUEST_LABELS
    ),
)
_MAPPINGS = {
    (item.provider, item.profile, item.raw_label): item for item in LABEL_MAPPINGS
}


def resolve_label(provider: str, profile: str, raw_label: str) -> LabelMapping | None:
    return _MAPPINGS.get((provider, profile, raw_label))
