"""Direct, bounded delivery of a live packet to the local Vision API."""

from contextlib import closing
from http.client import HTTPConnection

from .sources import MAX_BODY


def post_packet(packet, headers, *, timeout=30, connection_factory=None):
    body = packet.model_dump_json(exclude_none=True).encode()
    if len(body) > MAX_BODY:
        raise ValueError("packet_too_large")
    # Direct connection, fixed path. Never use proxy settings or follow a redirect.
    connect = connection_factory or HTTPConnection
    with closing(connect("127.0.0.1", 8800, timeout=timeout)) as conn:
        conn.request("POST", "/api/vision/v1/live", body=body, headers=headers)
        status = conn.getresponse().status
    if status == 429:
        return False
    if not 200 <= status < 300:
        raise RuntimeError(f"Vision HTTP {status}")
    return True
