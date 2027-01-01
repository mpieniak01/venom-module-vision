"""Camera evidence independent of room assignment, map and object identity."""

from typing import Literal

from pydantic import Field, model_validator

from .geometry import image_digest
from .sources import MAX_SKEW_MS, Contract, Id, Millis, NativeSourceFrame, Packet
from .spatial_map import Digest


Modality = Literal["rgb", "right", "depth", "ir"]
CHANNELS: tuple[Modality, ...] = ("rgb", "right", "depth", "ir")


class ImageEvidence(Contract):
    modality: Modality
    captured_ms: Millis
    sha256: Digest


class CaptureEvidence(Contract):
    source_id: Id
    device_id: Id | None
    session_id: Id
    transport_epoch: Id | None
    source_frame: NativeSourceFrame | None
    sequence: int = Field(ge=1, le=2**53 - 1)
    captured_ms: Millis
    clock: Literal["session_relative"] = "session_relative"
    digest_basis: Literal["packet_encoded_text", "preview_bytes"]
    images: tuple[ImageEvidence, ...] = Field(max_length=4)

    @model_validator(mode="after")
    def check_images(self):
        channels = {image.modality: image for image in self.images}
        times = [self.captured_ms, *(image.captured_ms for image in self.images)]
        if (
            len(channels) != len(self.images)
            or (self.images and "rgb" not in channels)
            or ("rgb" in channels and channels["rgb"].captured_ms != self.captured_ms)
            or max(times) - min(times) > MAX_SKEW_MS
            or (self.digest_basis == "preview_bytes" and set(channels) != {"rgb"})
            or (self.source_frame and (self.source_id != "rider" or not self.images))
        ):
            raise ValueError("inconsistent_capture")
        return self

    @classmethod
    def from_packet(cls, packet: Packet):
        images = []
        for name in CHANNELS:
            value = getattr(packet, name)
            if value is not None:
                images.append(
                    ImageEvidence(
                        modality=name,
                        captured_ms=packet.captured_ms
                        if name == "rgb"
                        else packet.timestamps[name],
                        sha256=image_digest(value),
                    )
                )
        return cls(
            source_id=packet.source_id,
            device_id=packet.device_id,
            session_id=packet.session_id,
            transport_epoch=packet.transport_epoch,
            source_frame=packet.source_frame,
            sequence=packet.sequence,
            captured_ms=packet.captured_ms,
            digest_basis="packet_encoded_text",
            images=tuple(images),
        )

    def digest(self, modality: str) -> str | None:
        return next((i.sha256 for i in self.images if i.modality == modality), None)
