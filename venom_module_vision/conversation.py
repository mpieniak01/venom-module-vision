"""Expose the private reader only to the host's operator-aware provider."""

from .room_memory import read_memory


def create_provider(app):
    from venom_core.services.vision_conversation import VisionConversationProvider

    return VisionConversationProvider(read_memory)
