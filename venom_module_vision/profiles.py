"""Local live preview preferences. Never store frame data or pairing codes."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal

from .sources import SOURCES, Contract, Id


class Selection(Contract):
    source: Id
    profile: Literal["inherit", "provider", "raw", "segformer", "hog", "scene"]

    def valid(self):
        if self.source == "default":
            return self.profile != "inherit"
        return self.source in SOURCES and self.source != "recording"


class LiveProfiles:
    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()
        self._values = {"default": "provider"}
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            if isinstance(data, dict):
                for source, profile in data.items():
                    item = Selection(source=source, profile=profile)
                    if item.valid() and profile != "inherit":
                        self._values[source] = profile
        except (OSError, ValueError):
            pass

    def snapshot(self):
        with self.lock:
            return self._values.copy()

    def save(self, item: Selection):
        with self.lock:
            values = self._values.copy()
            if item.profile == "inherit":
                values.pop(item.source, None)
            else:
                values[item.source] = item.profile
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=self.path.parent, delete=False) as f:
                json.dump(values, f)
            Path(f.name).replace(self.path)
            self._values = values
            return values.copy()
