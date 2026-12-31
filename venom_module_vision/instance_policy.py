"""Frozen offline DEV operating points, independent of the live camera profile."""

from .instance_profiles import OPEN_CLASSES

COMMON = OPEN_CLASSES[:12]
CONTROL = OPEN_CLASSES[:16]
EXTRA = OPEN_CLASSES[16:]
RF = "rfdetr-seg-nano"
YOLO = "yolo26n-seg"
OPEN = "yoloe-26s-seg"
BOX = "omdet-turbo"
SEG = "segformer-b0"
# Frozen confidence thresholds. Keep the existing Vision threshold for ADE.
THRESHOLDS = {
    RF: 0.3570269048213959,
    YOLO: 0.11013282090425491,
    OPEN: 0.3614303767681122,
    BOX: 0.4265996217727661,
    SEG: 0.4,
}


_ALIASES = {
    "plant": "potted plant",
    "armchair": "chair",
    "swivel chair": "chair",
    "sofa": "couch",
    "table": "dining table",
    "television receiver": "tv",
    "computer": "laptop",
}


def canonical_target(target: str | None) -> str | None:
    return _ALIASES.get(target, target)


def default_profile(
    device: str, target: str | None = None, *, scene: bool = False
) -> str:
    if device not in ("cpu", "cuda"):
        raise ValueError("invalid device")
    if scene:
        return SEG
    target = canonical_target(target)
    if target in EXTRA:
        return OPEN
    if target is not None and target not in CONTROL:
        raise ValueError("unsupported target")
    return RF
