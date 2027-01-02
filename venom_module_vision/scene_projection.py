"""Bounded perspective rasterization of the exact native Scene geometry."""

import numpy as np

_NEAR_M = 0.05
_MAX_PIXELS = 250000


def _clip_near(triangle):
    clipped = []
    for a, b in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
        if a[2] >= _NEAR_M:
            clipped.append(a)
        if (a[2] >= _NEAR_M) != (b[2] >= _NEAR_M):
            t = (_NEAR_M - a[2]) / (b[2] - a[2])
            clipped.append(a + t * (b - a))
    return [
        np.stack((clipped[0], clipped[i], clipped[i + 1]))
        for i in range(1, len(clipped) - 1)
    ]


def scene_zbuffer(points, faces, lens, width, height, size=320):
    """Render positive optical Z using perspective-correct inverse-Z interpolation."""
    scale = min(size / width, size / height)
    out_width, out_height = max(1, round(width * scale)), max(1, round(height * scale))
    triangles = points[faces]
    depths = triangles[:, :, 2]
    whole = triangles[np.all(depths >= _NEAR_M, axis=1)]
    crossing = triangles[
        np.any(depths >= _NEAR_M, axis=1) & np.any(depths < _NEAR_M, axis=1)
    ]
    clipped = [part for triangle in crossing for part in _clip_near(triangle)]
    if clipped:
        whole = np.concatenate((whole, np.asarray(clipped)))
    buffer = np.full(out_width * out_height, np.inf, dtype=np.float32)
    if not len(whole):
        return buffer.reshape(out_height, out_width), scale
    z = whole[:, :, 2]
    uv = np.stack(
        (
            lens.fx * whole[:, :, 0] / z + lens.cx,
            lens.fy * whole[:, :, 1] / z + lens.cy,
        ),
        axis=2,
    )
    uv = (uv + 0.5) * scale - 0.5
    lo = np.maximum(np.ceil(uv.min(axis=1)), 0)
    hi = np.minimum(np.floor(uv.max(axis=1)), [out_width - 1, out_height - 1])
    intersects = np.all(hi >= lo, axis=1)
    uv, z = uv[intersects], z[intersects]
    lo, hi = lo[intersects].astype(int), hi[intersects].astype(int)
    widths, heights = (hi - lo + 1).T
    counts = widths * heights
    cumulative = np.cumsum(counts)
    start = 0
    while start < len(counts):
        previous = cumulative[start - 1] if start else 0
        stop = max(
            start + 1,
            int(np.searchsorted(cumulative, previous + _MAX_PIXELS, side="right")),
        )
        ids = np.repeat(np.arange(start, stop), counts[start:stop])
        offset = np.arange(len(ids)) - np.repeat(
            cumulative[start:stop] - counts[start:stop] - previous, counts[start:stop]
        )
        x = lo[ids, 0] + offset % widths[ids]
        y = lo[ids, 1] + offset // widths[ids]
        a, b, c = uv[ids, 0], uv[ids, 1], uv[ids, 2]
        ab, ac = b - a, c - a
        px, py = x - a[:, 0], y - a[:, 1]
        denom = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            wb = (px * ac[:, 1] - py * ac[:, 0]) / denom
            wc = (ab[:, 0] * py - ab[:, 1] * px) / denom
            wa = 1 - wb - wc
            invz = wa / z[ids, 0] + wb / z[ids, 1] + wc / z[ids, 2]
        valid = (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6) & (invz > 0)
        np.minimum.at(buffer, y[valid] * out_width + x[valid], 1 / invz[valid])
        start = stop
    return buffer.reshape(out_height, out_width), scale
