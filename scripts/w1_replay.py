"""Score a single offline Xiaomi tracker epoch against independent W1 boxes."""

import argparse
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from typing import Annotated, BinaryIO

from pydantic import Field, model_validator

from venom_module_vision.adapters import records
from venom_module_vision.instance_masks import _rectangle_iou
from venom_module_vision.object_memory import (
    Name,
    Number,
    ObjectMemory,
    _Frame,
    _Stream,
)
from venom_module_vision.sources import Contract, Millis

Coord = Annotated[int, Field(ge=0, le=8192)]
Box = tuple[Coord, Coord, Coord, Coord]


class Reference(Contract):
    sequence: Number
    captured_ms: Millis
    visible: Annotated[dict[Name, Box], Field(max_length=2)]

    @model_validator(mode="after")
    def ordered(self):
        if any(x >= u or y >= v for x, y, u, v in self.visible.values()):
            raise ValueError("invalid_reference_box")
        return self


def evaluate(trace: BinaryIO, labels: BinaryIO, label: str) -> dict:
    frames, truth = records(trace), records(labels)
    header = _Stream.model_validate_json(next(frames, b""))
    if header.source_id != "xiaomi" or header != _Stream.model_validate_json(
        next(truth, b"")
    ):
        raise ValueError("wrong_stream")
    memory = ObjectMemory(**header.model_dump())
    counts = Counter(
        dict.fromkeys(
            (
                "frames",
                "initial",
                "correct",
                "incorrect",
                "id_switches",
                "fragmentation",
                "uncertain",
                "missed",
                "unmatched_observed",
            ),
            0,
        )
    )
    owners = {}
    last = {}
    targets = set()
    previous = set()
    states = Counter()
    for data, annotation in zip_longest(frames, truth):
        if data is None or annotation is None or counts["frames"] >= 10000:
            raise ValueError("invalid_frame_count")
        frame = _Frame.model_validate_json(data)
        ref = Reference.model_validate_json(annotation)
        if (frame.sequence, frame.captured_ms) != (ref.sequence, ref.captured_ms):
            raise ValueError("wrong_frame")
        targets.update(ref.visible)
        if len(targets) > 2:
            raise ValueError("too_many_targets")
        snapshot = memory.update(**frame.model_dump())
        counts["frames"] += 1
        states.update(s["status"] for s in snapshot if s["label"] == label)
        observed = {
            s["track_id"]: s["instance_id"]
            for s in snapshot
            if s["status"] == "observed" and s["label"] == label
        }
        candidates = {
            name: [
                o.track_id
                for o in frame.objects
                if o.label == label and _rectangle_iou(box, o.bbox) >= 0.5
            ]
            for name, box in ref.visible.items()
        }
        uses = Counter(t for tracks in candidates.values() for t in tracks)
        current = set()
        for name, tracks in candidates.items():
            if not tracks:
                counts["missed"] += 1
                continue
            if len(tracks) != 1 or uses[tracks[0]] != 1 or tracks[0] not in observed:
                counts["uncertain"] += 1
                continue
            instance = observed.pop(tracks[0])
            if instance in owners and owners[instance] != name:
                counts["incorrect"] += 1
            elif instance in owners:
                counts["correct"] += 1
            else:
                counts["initial"] += 1
                owners[instance] = name
            if name in last and last[name] != instance:
                counts["id_switches" if name in previous else "fragmentation"] += 1
            current.add(name)
            last[name] = instance
        counts["unmatched_observed"] += len(observed)
        previous = current
    if not counts["frames"] or not label.strip():
        raise ValueError("empty_trial")
    return {
        "stream": header.model_dump(),
        "label": label,
        "counts": dict(counts),
        "states": dict(states),
        "targets_seen": len(last),
        "targets_labeled": len(targets),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    with args.trace.open("rb") as trace, args.labels.open("rb") as labels:
        print(json.dumps(evaluate(trace, labels, args.label), sort_keys=True))


if __name__ == "__main__":
    main()
