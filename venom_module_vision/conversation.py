"""Expose the private reader only to the host's operator-aware provider."""

from inspect import signature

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
    from importlib import import_module

    host = import_module("venom_core.services.vision_conversation")

    VisionConversationProvider = host.VisionConversationProvider
    parameters = signature(VisionConversationProvider).parameters
    if not hasattr(host, "MAX_CHAT_MEMORY_ROWS") or (
        "read_world_context" not in parameters
        and not any(p.kind == p.VAR_KEYWORD for p in parameters.values())
    ):
        return VisionConversationProvider(read_memory)

    from .world_context import read_world_context

    return VisionConversationProvider(
        _read_chat_memory, read_world_context=read_world_context
    )
