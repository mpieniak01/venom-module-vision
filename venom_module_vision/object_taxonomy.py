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


_EXTRA_ADE = (
    ("building", "structure", "Budynek", "Building", "Gebäude"),
    ("sky", None, "Niebo", "Sky", "Himmel"),
    ("tree", "plant", "Drzewo", "Tree", "Baum"),
    ("road", "structure", "Droga", "Road", "Straße"),
    ("grass", "plant", "Trawa", "Grass", "Gras"),
    ("sidewalk", "structure", "Chodnik", "Sidewalk", "Gehweg"),
    ("earth", None, "Ziemia", "Earth", "Erde"),
    ("mountain", None, "Góra", "Mountain", "Berg"),
    ("curtain", "decor", "Zasłona", "Curtain", "Vorhang"),
    ("car", None, "Samochód", "Car", "Auto"),
    ("water", None, "Woda", "Water", "Wasser"),
    ("house", "structure", "Dom", "House", "Haus"),
    ("sea", None, "Morze", "Sea", "Meer"),
    ("mirror", "decor", "Lustro", "Mirror", "Spiegel"),
    ("rug", "decor", "Dywan", "Rug", "Teppich"),
    ("field", None, "Pole", "Field", "Feld"),
    ("fence", "structure", "Ogrodzenie", "Fence", "Zaun"),
    ("rock", None, "Skała", "Rock", "Fels"),
    ("bathtub", "structure", "Wanna", "Bathtub", "Badewanne"),
    ("railing", "structure", "Balustrada", "Railing", "Geländer"),
    ("cushion", "decor", "Poduszka ozdobna", "Cushion", "Zierkissen"),
    ("base", "structure", "Podstawa", "Base", "Sockel"),
    ("column", "structure", "Kolumna", "Column", "Säule"),
    ("signboard", "decor", "Szyld", "Signboard", "Schild"),
    ("chest of drawers", "furniture", "Komoda", "Chest of drawers", "Kommode"),
    ("counter", "furniture", "Lada", "Counter", "Theke"),
    ("sand", None, "Piasek", "Sand", "Sand"),
    ("skyscraper", "structure", "Wieżowiec", "Skyscraper", "Wolkenkratzer"),
    ("fireplace", "structure", "Kominek", "Fireplace", "Kamin"),
    ("grandstand", "structure", "Trybuna", "Grandstand", "Tribüne"),
    ("path", "structure", "Ścieżka", "Path", "Pfad"),
    ("stairs", "structure", "Schody", "Stairs", "Treppe"),
    ("runway", "structure", "Pas startowy", "Runway", "Startbahn"),
    ("case", "container", "Futerał", "Case", "Behältnis"),
    ("pool table", "table", "Stół bilardowy", "Pool table", "Billardtisch"),
    ("pillow", "decor", "Poduszka", "Pillow", "Kissen"),
    ("screen door", "door", "Drzwi siatkowe", "Screen door", "Fliegengittertür"),
    ("stairway", "structure", "Klatka schodowa", "Stairway", "Treppenaufgang"),
    ("river", None, "Rzeka", "River", "Fluss"),
    ("bridge", "structure", "Most", "Bridge", "Brücke"),
    ("blind", "decor", "Roleta", "Blind", "Jalousie"),
    ("toilet", "structure", "Toaleta", "Toilet", "Toilette"),
    ("flower", "plant", "Kwiat", "Flower", "Blume"),
    ("book", None, "Książka", "Book", "Buch"),
    ("hill", None, "Wzgórze", "Hill", "Hügel"),
    ("bench", "furniture", "Ławka", "Bench", "Bank"),
    ("countertop", "furniture", "Blat", "Countertop", "Arbeitsplatte"),
    ("stove", "appliance", "Kuchenka", "Stove", "Herd"),
    ("palm", "plant", "Palma", "Palm", "Palme"),
    ("kitchen island", "furniture", "Wyspa kuchenna", "Kitchen island", "Kücheninsel"),
    ("boat", None, "Łódź", "Boat", "Boot"),
    ("bar", "furniture", "Bar", "Bar", "Bar"),
    (
        "arcade machine",
        "electronics",
        "Automat do gier",
        "Arcade machine",
        "Spielautomat",
    ),
    ("hovel", "structure", "Chata", "Hovel", "Hütte"),
    ("bus", None, "Autobus", "Bus", "Bus"),
    ("towel", None, "Ręcznik", "Towel", "Handtuch"),
    ("light", "appliance", "Oświetlenie", "Light", "Beleuchtung"),
    ("truck", None, "Ciężarówka", "Truck", "Lastwagen"),
    ("tower", "structure", "Wieża", "Tower", "Turm"),
    ("chandelier", "lamp", "Żyrandol", "Chandelier", "Kronleuchter"),
    ("awning", "structure", "Markiza", "Awning", "Markise"),
    ("streetlight", "lamp", "Latarnia uliczna", "Streetlight", "Straßenlaterne"),
    ("booth", "structure", "Budka", "Booth", "Kabine"),
    ("airplane", None, "Samolot", "Airplane", "Flugzeug"),
    ("dirt track", "structure", "Droga gruntowa", "Dirt track", "Feldweg"),
    ("apparel", None, "Odzież", "Apparel", "Kleidung"),
    ("pole", "structure", "Słup", "Pole", "Mast"),
    ("land", None, "Ląd", "Land", "Land"),
    ("bannister", "structure", "Poręcz", "Bannister", "Handlauf"),
    ("escalator", "structure", "Schody ruchome", "Escalator", "Rolltreppe"),
    ("ottoman", "furniture", "Pufa", "Ottoman", "Polsterhocker"),
    ("bottle", "container", "Butelka", "Bottle", "Flasche"),
    ("buffet", "furniture", "Kredens", "Buffet", "Anrichte"),
    ("poster", "decor", "Plakat", "Poster", "Poster"),
    ("stage", "structure", "Scena", "Stage", "Bühne"),
    ("van", None, "Furgon", "Van", "Lieferwagen"),
    ("ship", None, "Statek", "Ship", "Schiff"),
    ("fountain", "structure", "Fontanna", "Fountain", "Brunnen"),
    ("conveyer belt", "appliance", "Taśmociąg", "Conveyor belt", "Förderband"),
    ("canopy", "structure", "Zadaszenie", "Canopy", "Überdachung"),
    ("washer", "appliance", "Pralka", "Washing machine", "Waschmaschine"),
    ("plaything", None, "Zabawka", "Toy", "Spielzeug"),
    ("swimming pool", "structure", "Basen", "Swimming pool", "Schwimmbecken"),
    ("stool", "furniture", "Taboret", "Stool", "Hocker"),
    ("barrel", "container", "Beczka", "Barrel", "Fass"),
    ("waterfall", None, "Wodospad", "Waterfall", "Wasserfall"),
    ("tent", "structure", "Namiot", "Tent", "Zelt"),
    ("bag", "container", "Torba", "Bag", "Tasche"),
    ("minibike", None, "Minibike", "Minibike", "Minibike"),
    ("cradle", "furniture", "Kołyska", "Cradle", "Wiege"),
    ("oven", "appliance", "Piekarnik", "Oven", "Backofen"),
    ("ball", None, "Piłka", "Ball", "Ball"),
    ("food", None, "Żywność", "Food", "Lebensmittel"),
    ("step", "structure", "Stopień", "Step", "Stufe"),
    ("tank", "container", "Zbiornik", "Tank", "Tank"),
    ("trade name", "decor", "Nazwa handlowa", "Trade name", "Markenname"),
    ("microwave", "appliance", "Kuchenka mikrofalowa", "Microwave", "Mikrowelle"),
    ("pot", "container", "Garnek", "Pot", "Topf"),
    ("animal", None, "Zwierzę", "Animal", "Tier"),
    ("bicycle", None, "Rower", "Bicycle", "Fahrrad"),
    ("lake", None, "Jezioro", "Lake", "See"),
    ("dishwasher", "appliance", "Zmywarka", "Dishwasher", "Geschirrspüler"),
    ("blanket", "decor", "Koc", "Blanket", "Decke"),
    ("sculpture", "decor", "Rzeźba", "Sculpture", "Skulptur"),
    ("hood", "appliance", "Okap", "Hood", "Dunstabzugshaube"),
    ("sconce", "lamp", "Kinkiet", "Sconce", "Wandleuchte"),
    ("vase", "container", "Wazon", "Vase", "Vase"),
    ("traffic light", "electronics", "Sygnalizator świetlny", "Traffic light", "Ampel"),
    ("tray", "container", "Taca", "Tray", "Tablett"),
    ("ashcan", "container", "Kosz na śmieci", "Trash can", "Abfalleimer"),
    ("fan", "appliance", "Wentylator", "Fan", "Ventilator"),
    ("pier", "structure", "Molo", "Pier", "Pier"),
    ("plate", None, "Talerz", "Plate", "Teller"),
    ("bulletin board", "decor", "Tablica ogłoszeń", "Bulletin board", "Pinnwand"),
    ("shower", "structure", "Prysznic", "Shower", "Dusche"),
    ("radiator", "appliance", "Grzejnik", "Radiator", "Heizkörper"),
    ("glass", "container", "Szklanka", "Glass", "Glas"),
    ("clock", "electronics", "Zegar", "Clock", "Uhr"),
    ("flag", "decor", "Flaga", "Flag", "Flagge"),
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
    *(
        _category(raw.replace(" ", "_"), parent, pl, en, de)
        for raw, parent, pl, en, de in _EXTRA_ADE
    ),
    _category("loona", None, "Loona", "Loona", "Loona"),
    _category("rider_pi", None, "Rider-Pi", "Rider-Pi", "Rider-Pi"),
    _category("demo_red", None, "Czerwony (demo)", "Red (demo)", "Rot (Demo)"),
    _category("demo_green", None, "Zielony (demo)", "Green (demo)", "Grün (Demo)"),
    _category("demo_blue", None, "Niebieski (demo)", "Blue (demo)", "Blau (Demo)"),
)
CATEGORIES_BY_ID = {item.category_id: item for item in CATEGORIES}
CATEGORY_IDS = frozenset(CATEGORIES_BY_ID)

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
    *((raw, raw.replace(" ", "_"), "exact") for raw, *_ in _EXTRA_ADE),
)
# The pinned model's zero-based id2label order (also used by Rider's ADE detector).
ADE20K_RAW_LABELS = (
    "wall",
    "building",
    "sky",
    "floor",
    "tree",
    "ceiling",
    "road",
    "bed",
    "windowpane",
    "grass",
    "cabinet",
    "sidewalk",
    "person",
    "earth",
    "door",
    "table",
    "mountain",
    "plant",
    "curtain",
    "chair",
    "car",
    "water",
    "painting",
    "sofa",
    "shelf",
    "house",
    "sea",
    "mirror",
    "rug",
    "field",
    "armchair",
    "seat",
    "fence",
    "desk",
    "rock",
    "wardrobe",
    "lamp",
    "bathtub",
    "railing",
    "cushion",
    "base",
    "box",
    "column",
    "signboard",
    "chest of drawers",
    "counter",
    "sand",
    "sink",
    "skyscraper",
    "fireplace",
    "refrigerator",
    "grandstand",
    "path",
    "stairs",
    "runway",
    "case",
    "pool table",
    "pillow",
    "screen door",
    "stairway",
    "river",
    "bridge",
    "bookcase",
    "blind",
    "coffee table",
    "toilet",
    "flower",
    "book",
    "hill",
    "bench",
    "countertop",
    "stove",
    "palm",
    "kitchen island",
    "computer",
    "swivel chair",
    "boat",
    "bar",
    "arcade machine",
    "hovel",
    "bus",
    "towel",
    "light",
    "truck",
    "tower",
    "chandelier",
    "awning",
    "streetlight",
    "booth",
    "television receiver",
    "airplane",
    "dirt track",
    "apparel",
    "pole",
    "land",
    "bannister",
    "escalator",
    "ottoman",
    "bottle",
    "buffet",
    "poster",
    "stage",
    "van",
    "ship",
    "fountain",
    "conveyer belt",
    "canopy",
    "washer",
    "plaything",
    "swimming pool",
    "stool",
    "barrel",
    "basket",
    "waterfall",
    "tent",
    "bag",
    "minibike",
    "cradle",
    "oven",
    "ball",
    "food",
    "step",
    "tank",
    "trade name",
    "microwave",
    "pot",
    "animal",
    "bicycle",
    "lake",
    "dishwasher",
    "screen",
    "blanket",
    "sculpture",
    "hood",
    "sconce",
    "vase",
    "traffic light",
    "tray",
    "ashcan",
    "fan",
    "pier",
    "crt screen",
    "plate",
    "monitor",
    "bulletin board",
    "shower",
    "radiator",
    "glass",
    "clock",
    "flag",
)

ADE20K_BACKGROUND = frozenset(
    {
        "wall",
        "sky",
        "floor",
        "ceiling",
        "road",
        "grass",
        "sidewalk",
        "earth",
        "water",
        "sea",
        "sand",
    }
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
        _mapping(
            "vision",
            profile,
            "legacy-normalized-label",
            ("television", "television", "exact"),
        )
        for profile in ("segformer", "scene")
    ),
    *(
        _mapping("vision", profile, "robot-template", entry)
        for profile in ("hog", "segformer", "scene")
        for entry in (("loona", "loona", "exact"), ("rider-pi", "rider_pi", "exact"))
    ),
    *(
        _mapping("vision", "demo", "synthetic-colors", (raw, f"demo_{raw}", "exact"))
        for raw in ("red", "green", "blue")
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


def annotate_detection(profile: str, item: dict) -> dict:
    """Attach stable semantics and optional presentation metadata without changing raw evidence."""
    mapping = resolve_label("vision", profile, item["label"])
    category_id = mapping.category_id if mapping else "unknown"
    category = CATEGORIES_BY_ID[category_id]
    return {
        **item,
        "category_id": category_id,
        **({"category_labels": category.labels} if mapping else {}),
    }


def ade20k_classes() -> list[dict]:
    return [
        {
            "class_id": class_id,
            "raw_label": raw,
            "category_id": resolve_label("vision", "segformer", raw).category_id,
        }
        for class_id, raw in enumerate(ADE20K_RAW_LABELS)
    ]


def detectable_categories(profile: str) -> frozenset[str]:
    """Only exact, emitted evidence can drive existing category rules."""
    return frozenset(
        item.category_id
        for item in LABEL_MAPPINGS
        if item.provider == "vision"
        and item.profile == profile
        and item.relation == "exact"
        and item.raw_label not in ADE20K_BACKGROUND
    )
