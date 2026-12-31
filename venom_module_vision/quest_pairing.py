"""Short-lived Quest pairing requests, authorized by the Vision operator."""

from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from threading import Lock
from time import time
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field

from .scan_sessions import ScanError, ScanStore
from .sources import Contract

REQUEST_TTL_MS = 5 * 60 * 1000
MAX_REQUESTS = 8
RequestId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Claim = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
DeviceKind = Literal["native", "web"]


class PairRequest(Contract):
    claim: Claim
    device: DeviceKind


class PairPoll(Contract):
    request_id: RequestId
    claim: Claim


class PairApproval(Contract):
    request_id: RequestId
    session_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]


@dataclass
class Pending:
    request_id: str
    claim_digest: str
    device: DeviceKind
    created_ms: int
    expires_ms: int
    session_id: str | None = None
    token: str | None = None


def now_ms() -> int:
    return int(time() * 1000)


class QuestPairing:
    def __init__(self):
        self._lock = Lock()
        self._requests: dict[str, Pending] = {}

    def _expire(self, now: int) -> None:
        self._requests = {
            key: value
            for key, value in self._requests.items()
            if value.expires_ms > now
        }

    @staticmethod
    def _digest(claim: str) -> str:
        return sha256(claim.encode("ascii")).hexdigest()

    def request(self, body: PairRequest) -> dict:
        with self._lock:
            now = now_ms()
            self._expire(now)
            digest = self._digest(body.claim)
            for item in self._requests.values():
                if compare_digest(item.claim_digest, digest):
                    if item.device != body.device:
                        raise ScanError("scan_transfer_denied")
                    return {
                        "request_id": item.request_id,
                        "expires_ms": item.expires_ms,
                    }
            if len(self._requests) >= MAX_REQUESTS:
                raise ScanError("scan_capacity")
            item = Pending(uuid4().hex, digest, body.device, now, now + REQUEST_TTL_MS)
            self._requests[item.request_id] = item
            return {"request_id": item.request_id, "expires_ms": item.expires_ms}

    def list(self) -> list[dict]:
        with self._lock:
            self._expire(now_ms())
            return [
                {
                    "request_id": item.request_id,
                    "device": item.device,
                    "created_ms": item.created_ms,
                    "expires_ms": item.expires_ms,
                }
                for item in self._requests.values()
                if item.session_id is None
            ]

    def approve(self, body: PairApproval, store: ScanStore) -> dict:
        with self._lock:
            self._expire(now_ms())
            item = self._requests.get(body.request_id)
            if item is None:
                raise ScanError("scan_not_found")
            if item.session_id == body.session_id:
                return {"status": "approved"}
            if item.session_id is not None or any(
                other.session_id == body.session_id for other in self._requests.values()
            ):
                raise ScanError("scan_transfer_conflict")
            issued = store.issue_token(body.session_id, "quest", require_empty=True)
            item.session_id = body.session_id
            item.token = issued.token
            # Keep the approval retrievable for a short time if a response is lost.
            item.expires_ms = min(issued.expires_ms, now_ms() + REQUEST_TTL_MS)
            return {"status": "approved"}

    def poll(self, body: PairPoll) -> dict:
        with self._lock:
            self._expire(now_ms())
            item = self._requests.get(body.request_id)
            if item is None or not compare_digest(
                item.claim_digest, self._digest(body.claim)
            ):
                raise ScanError("scan_transfer_denied")
            if item.session_id is None:
                return {"status": "waiting"}
            return {
                "status": "approved",
                "session_id": item.session_id,
                "token": item.token,
            }
