"""Expose the private reader only to the host's operator-aware provider."""

from .room_memory import read_memory


def _read_chat_memory(**criteria):
    from venom_core.services.vision_conversation import MAX_CHAT_MEMORY_ROWS

    from .api.objects import _object_catalog

    if not _object_catalog().path.exists():
        raise FileNotFoundError("object_catalog_missing")
    return read_memory(
        **criteria, limit=MAX_CHAT_MEMORY_ROWS + 1, allow_partial_history=True
    )


def create_provider(app):
    from venom_core.services.vision_conversation import VisionConversationProvider

    from .world_context import read_world_context

    return VisionConversationProvider(
        _read_chat_memory, read_world_context=read_world_context
    )
