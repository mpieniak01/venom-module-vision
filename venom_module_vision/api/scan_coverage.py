"""Operator-only, on-demand aggregation of committed Quest captures."""

from threading import BoundedSemaphore

from fastapi import APIRouter, HTTPException, Request, Response

from ..scan_coverage import operation_coverage
from .maps import _catalog
from .scans import _NO_STORE, _invoke, _operator_only, _store
from .spaces import _call
from .spaces import _store as _spaces

router = APIRouter(prefix="/scans")
_SLOT = BoundedSemaphore(1)


@router.get("/{operation_id}/coverage")
def coverage(operation_id: str, request: Request, response: Response):
    _operator_only(request, response)
    if not _SLOT.acquire(timeout=5):
        raise HTTPException(503, "scan_busy", headers=_NO_STORE)
    try:
        registrations = _call(lambda: _spaces().registrations())
        return _invoke(
            operation_coverage, _store(), operation_id, registrations, _catalog()
        )
    finally:
        _SLOT.release()
