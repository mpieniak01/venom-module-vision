"""Find visually similar patches on CPU. No tracker state or identity claims.

The score measures local image agreement. Even a perfect copy might depict a
different physical item. Inputs use BGR and half-open pixel boundaries.
"""

from math import hypot

import cv2
import numpy as np

_MIN_MATCH = 0.79
_MIN_RIVAL = 0.72
_MIN_PROJECTIVE_MATCH = 0.83
_INVERSE = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP


def _result(status, reason, score=0.0, bbox=None):
    return {
        "status": status,
        "reason": reason,
        "score": float(np.clip(score, 0, 1)),
        "bbox": bbox,
    }


def _reference(reference, current, bbox):
    for image in (reference, current):
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
        ):
            raise ValueError("recognition_bgr_required")
    if (
        not isinstance(bbox, (tuple, list))
        or len(bbox) != 4
        or not all(type(v) is int or isinstance(v, np.integer) for v in bbox)
    ):
        raise ValueError("recognition_bbox_invalid")
    x, y, u, v = map(int, bbox)
    if not (0 <= x < u <= reference.shape[1] and 0 <= y < v <= reference.shape[0]):
        raise ValueError("recognition_bbox_invalid")
    return reference[y:v, x:u]


def _textured(gray):
    h, w = gray.shape
    if min(h, w) < 20 or gray.std() < 10:
        return False
    points = cv2.goodFeaturesToTrack(gray, 32, 0.015, max(2, min(h, w) / 15))
    return (
        points is not None
        and len(points) >= 5
        and cv2.contourArea(cv2.convexHull(points)) >= 0.05 * w * h
    )


def _transform(size, scale, angle, center):
    origin = (np.array(size) - 1) * 0.5
    matrix = cv2.getRotationMatrix2D(tuple(origin), angle, scale)
    matrix[:, 2] += center - origin
    return matrix


def _detail(image):
    """Band-pass filter for fine structure amid strong background contrast."""
    soft = cv2.GaussianBlur(image, (0, 0), 0.7)
    return cv2.subtract(soft, cv2.GaussianBlur(soft, (0, 0), 2), dtype=cv2.CV_32F)


def _proposals(template, image):
    """Scan all positions on a reduced grid and keep separate runner-ups."""
    h, w = template.shape
    side = max(image.shape)
    ratio = min(1.0, 480 / side, max(288 / side, 20 / min(h, w)))
    small = cv2.resize(
        image,
        tuple(max(1, round(d * ratio)) for d in image.shape[::-1]),
        interpolation=cv2.INTER_AREA,
    )
    # A small copy of a translucent object can fall out of the top two
    # intensity peaks at every scale. Seed a second search by local detail.
    details = _detail(small) if min(h, w) < 40 else None
    proposals = []
    for scale in (1.0, 0.8, 1.25, 0.64, 1.5625):
        a, b = round(w * ratio * scale), round(h * ratio * scale)
        if min(a, b) < 7 or a > small.shape[1] or b > small.shape[0]:
            continue
        sigma = max(0.9, min(a, b) * 0.045)
        scene = cv2.GaussianBlur(small, (0, 0), sigma)
        patch = cv2.resize(template, (a, b), interpolation=cv2.INTER_AREA)
        if details is not None:
            for score, x, y in _peaks(details, _detail(patch), 0.50):
                center = np.array([x + a / 2, y + b / 2]) / ratio - 0.5
                proposals.append((score, _transform((w, h), scale, 0, center)))
        for angle in (0, -15, 15, -30, 30):
            matrix = cv2.getRotationMatrix2D(((a - 1) / 2, (b - 1) / 2), angle, 1)
            rotated = cv2.warpAffine(
                patch, matrix, (a, b), borderValue=float(patch.mean())
            )
            blurred = cv2.GaussianBlur(rotated, (0, 0), sigma)
            if blurred.std() < 2:
                continue
            for score, x, y in _peaks(scene, blurred, 0.42):
                center = np.array([x + a / 2, y + b / 2]) / ratio - 0.5
                proposals.append((score, _transform((w, h), scale, angle, center)))
    # Repeated poses of a strong match must not crowd a rival out of the
    # refinement budget. Try one pose per location before additional poses.
    ranked = sorted(proposals, key=lambda p: -p[0])
    separate, extra = [], []
    for _, matrix in ranked:
        box = _box(matrix, w, h, image.shape[1], image.shape[0])
        if box and all(_distinct(box, prev) for _, prev in separate):
            separate.append((matrix, box))
        else:
            extra.append(matrix)
    return [matrix for matrix, _ in separate] + extra


def _refine(gray, scene, seed):
    """Refine the coarse pose by intensity alignment, keeping a similarity."""
    h, w = gray.shape
    sample = cv2.warpAffine(scene, seed, (w, h), flags=_INVERSE)
    if np.array_equal(sample, gray):
        return seed
    try:
        _, warp = cv2.findTransformECC(
            gray,
            sample,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.0001),
            None,
            7,
        )
    except cv2.error:
        return seed
    if not np.isfinite(warp).all():
        return seed
    matrix = seed @ np.vstack((warp, [0, 0, 1]))
    a = (matrix[0, 0] + matrix[1, 1]) / 2
    b = (matrix[0, 1] - matrix[1, 0]) / 2
    scale = hypot(a, b)
    if not 0.52 <= scale <= 1.85 or a < 0.75 * scale:
        return seed
    linear = np.array([[a, b], [-b, a]])
    matrix[:, 2] += (matrix[:, :2] - linear) @ np.array([(w - 1) / 2, (h - 1) / 2])
    matrix[:, :2] = linear
    return matrix


def _perspective(gray, scene, seed):
    """Fit a projective warp to intensities in a padded candidate region.

    A 20-pixel target rarely provides enough independent descriptors for
    keypoint RANSAC. ECC can use all of its pixels, from coarse to fine.
    """
    h, w = gray.shape
    border = max(6, round(max(w, h) * 0.3))
    origin = np.eye(3)
    origin[:2, 2] = -border
    local = np.vstack([seed, [0, 0, 1]]) @ origin
    image = cv2.warpAffine(
        scene, local[:2], (w + 2 * border, h + 2 * border), flags=_INVERSE
    )
    warp = np.eye(3, dtype=np.float32)
    warp[:2, 2] = border
    try:
        coarse = max(3, (min(w, h) // 12) | 1)
        for kernel in (coarse, 3) if coarse > 3 else (3,):
            quality, warp = cv2.findTransformECC(
                gray,
                image,
                warp,
                cv2.MOTION_HOMOGRAPHY,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, 0.0001),
                None,
                kernel,
            )
            if quality < 0.45 or not np.isfinite(warp).all():
                return None
    except cv2.error:
        return None
    return local @ warp


def _projection_box(matrix, w, h, width, height):
    corners = np.float32(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]
    )
    points = cv2.perspectiveTransform(corners[None], matrix)[0] + 0.5
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):
        return None
    if cv2.contourArea(points, oriented=True) < 0.3 * w * h:
        return None
    # Reject collapsed, mirrored, extreme and partly out-of-frame warps.
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    scales = lengths / [w, h, w, h]
    if scales.min() < 0.45 or scales.max() > 1.95 or scales.max() > 2.45 * scales.min():
        return None
    directions = edges / lengths[:, None]
    cosines = (directions * np.roll(directions, -1, axis=0)).sum(axis=1)
    if np.max(np.abs(cosines)) > 0.8:
        return None
    x, y = points.min(axis=0).round().astype(int)
    u, v = points.max(axis=0).round().astype(int)
    if x < 0 or y < 0 or u > width or v > height:
        return None
    return [int(x), int(y), int(u), int(v)]


def _detail_evidence(patch, sample, score, *, projective):
    """Distinguish shared edges and backgrounds from a repeated object.

    A single table edge can dominate normalized correlation on a small
    transparent object. Check the gradient field independently, and compare
    detail after normalizing local exposure separately in each quadrant.
    A projective warp has more degrees of freedom and must pass both tests.
    """
    a, b = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (patch, sample))

    def gradient(image):
        return cv2.merge([cv2.Sobel(image, cv2.CV_32F, i, 1 - i) for i in (0, 1)])

    def share_edges(left, right):
        correlation = cv2.matchTemplate(
            gradient(left), gradient(right), cv2.TM_CCORR_NORMED
        )
        return correlation[0, 0] >= 0.40

    edges = share_edges(a, b)
    local_edges = 0
    h, w = a.shape
    support = 0
    gains = []
    for y in (0, h - h // 2):
        for x in (0, w - w // 2):
            window = np.s_[y : y + h // 2, x : x + w // 2]
            left, right = a[window], b[window]
            before, after = left.std(), right.std()
            # Do not amplify quantization noise in nearly uniform regions.
            gains.append(max(3, after) / max(3, before))
            if (
                min(before, after) >= 2
                and cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.50
            ):
                support += 1
                if not edges and share_edges(left, right):
                    local_edges += 1
    # A single shared corner or table edge cannot establish a second copy.
    if projective:
        plausible = edges and support == 4
    else:
        plausible = edges or (support >= 3 and local_edges >= 2)
    # Similar silhouettes can share strong edges even when one has buttons
    # missing at one end. Uneven contrast may veto a match but cannot rule
    # out an occluded second copy. Allow more variation at high correlation.
    balanced = max(gains) <= (3 if score >= 0.90 else 2) * min(gains)
    return plausible, balanced and (edges or support == 4)


def _projective_match(patch, current, target, reduced, seed, ratio):
    matrix = _perspective(target, reduced, seed)
    if matrix is None:
        return None
    if ratio < 1:
        shrink = np.array(
            [[ratio, 0, (ratio - 1) / 2], [0, ratio, (ratio - 1) / 2], [0, 0, 1]]
        )
        matrix = np.linalg.inv(shrink) @ matrix @ shrink
    h, w = patch.shape[:2]
    box = _projection_box(matrix, w, h, current.shape[1], current.shape[0])
    if box is None:
        return None
    sample = cv2.warpPerspective(current, matrix, (w, h), flags=_INVERSE)
    return sample, box


def _box(matrix, w, h, width, height):
    corners = np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]
    )
    points = corners @ matrix[:, :2].T + matrix[:, 2] + 0.5
    x, y = points.min(axis=0).round().astype(int)
    u, v = points.max(axis=0).round().astype(int)
    if x < 0 or y < 0 or u > width or v > height or x >= u or y >= v:
        return None
    return [int(x), int(y), int(u), int(v)]


def _similarity(reference, sample):
    # Compare both broad structure and fine detail after alignment. Normalized
    # correlation is insensitive to uniform exposure gain and offset.
    raw = cv2.matchTemplate(sample, reference, cv2.TM_CCOEFF_NORMED)[0, 0]
    a = cv2.GaussianBlur(reference, (5, 5), 1)
    b = cv2.GaussianBlur(sample, (5, 5), 1)
    smooth = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0]
    return float(0.4 * raw + 0.6 * smooth)


def _distinct(a, b):
    for i in (0, 1):
        gap = abs(a[i] + a[i + 2] - b[i] - b[i + 2])
        if gap > min(a[i + 2] - a[i], b[i + 2] - b[i]):
            return True
    return False


def _foreshortened(gray, scene, poses):
    """Search for a full outline around the strongest local proposals.

    A similarity transform may fit a narrow central stripe of a foreshortened
    object very well. A small bank of upright trapezoids tests whether the
    texture continues to agree towards *both* ends. Keep the wide edge fixed
    per scale. The projective fit is constrained, never extrapolated by ECC.
    """
    h, w = gray.shape
    origin = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    areas = []
    for seed in poses[:3]:
        cx, cy = seed @ np.array([w / 2, h / 2, 1])
        x, y = max(0, round(cx - w)), max(0, round(cy - h * 1.1))
        area = scene[y : round(cy + h * 1.1), x : round(cx + w)]
        areas.append((x, y, area))
    # A finer spacing on small targets limits the registration error
    # at their near edge to a few pixels. Larger windows cost more to scan.
    fractions = (
        (0.375, 0.45, 0.525, 0.6, 0.675) if min(h, w) < 40 else (0.375, 0.5, 0.625)
    )
    for scale in (0.8, 0.89, 1, 1.12, 1.25):
        wide, depth = w * scale, h * scale
        a, b = round(wide), round(depth)
        for narrow in fractions:
            margin = narrow * wide / 2
            for top, bottom in ((margin, 0), (0, margin)):
                points = np.float32(
                    [[top, 0], [wide - top, 0], [wide - bottom, depth], [bottom, depth]]
                )
                matrix = cv2.getPerspectiveTransform(origin, points)
                patch = cv2.warpPerspective(
                    gray, matrix, (a, b), borderMode=cv2.BORDER_REPLICATE
                )
                if cv2.meanStdDev(patch)[1][0, 0] < 2:
                    continue
                for x, y, area in areas:
                    for _, u, v in _peaks(area, patch, _MIN_RIVAL):
                        left, upper = x + u, y + v
                        warp = matrix.copy()
                        warp[:2] += np.float64([[left], [upper]]) @ matrix[2:]
                        yield warp, [left, upper, left + a, upper + b]


def _peaks(scene, gray, minimum):
    """Return two spatially distinct local maxima on the selected grid."""
    h, w = gray.shape
    if h > scene.shape[0] or w > scene.shape[1]:
        return
    response = cv2.matchTemplate(scene, gray, cv2.TM_CCOEFF_NORMED)
    for _ in range(2):
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        if score < minimum:
            break
        yield score, x, y
        response[
            max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1
        ] = -1


def recognize(
    reference: np.ndarray, current: np.ndarray, bbox: tuple[int, int, int, int]
) -> dict:
    patch = _reference(reference, current, bbox)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if not _textured(gray):
        return _result("weak_reference", "insufficient_texture")
    height, width = current.shape[:2]
    h, w = gray.shape
    if min(height, width) < 10:
        return _result("lost", "no_visual_match")
    scene = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    # Bound ECC work for large selections. Estimate each transform at the
    # same resolution in both images, then verify against the original pixels.
    ratio = min(1.0, 128 / max(h, w))
    if ratio < 1:
        if min(h, w) * ratio < 10:
            return _result("weak_reference", "unsupported_aspect_ratio")
        if min(width, height) * ratio < 1:
            return _result("lost", "no_visual_match")
        target = cv2.resize(
            gray, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA
        )
        reduced = cv2.resize(
            scene, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA
        )
    else:
        target, reduced = gray, scene
    # Also check native displacement peaks. A second copy can disappear
    # during downsampling even when the first one remains visible.
    candidates = []
    rivals = []

    def record(sample, box, *, projective=False):
        score = _similarity(patch, sample)
        if score < _MIN_RIVAL:
            if not projective:
                candidates.append((score, box))
            return False
        plausible, strong = _detail_evidence(
            patch, sample, score, projective=projective
        )
        if not plausible:
            return False
        required = _MIN_PROJECTIVE_MATCH if projective else _MIN_MATCH
        if score >= required and strong:
            candidates.append((score, box))
            return True
        rivals.append((score, box))
        return False

    for _, x, y in _peaks(scene, gray, _MIN_RIVAL):
        record(current[y : y + h, x : x + w], [x, y, x + w, y + h])
    # Small patches cost less to refine, and have more plausible poses.
    # Retain enough poses to check for a second, differently warped copy.
    projective_limit = 8 if max(target.shape) < 64 else 4
    if min(target.shape) < 32 and max(target.shape) < 64:
        projective_limit = 24
    poses = _proposals(target, reduced)[: max(12, projective_limit)]
    for index, seed in enumerate(poses):
        initial = _box(
            seed, target.shape[1], target.shape[0], reduced.shape[1], reduced.shape[0]
        )
        if initial and any(
            score >= _MIN_MATCH and not _distinct([v / ratio for v in initial], box)
            for score, box in candidates
        ):
            continue
        matrix = _refine(target, reduced, seed)
        if ratio < 1:
            # Fallback can alias the reduced seed used by _projective_match.
            matrix = matrix.copy()
            matrix[:, 2] = (
                matrix[:, 2] + (0.5 * ratio - 0.5) * (matrix[:, :2].sum(axis=1) - 1)
            ) / ratio
        box = _box(matrix, w, h, width, height)
        if box is not None:
            sample = cv2.warpAffine(current, matrix, (w, h), flags=_INVERSE)
            if record(sample, box):
                continue
        if index < projective_limit:
            candidate = _projective_match(patch, current, target, reduced, seed, ratio)
            if candidate is not None:
                record(*candidate, projective=True)
    # Verify the full rectified patch at native resolution. Repeated
    # edges can agree over a small strip, so require a stronger score
    # and support in all four quadrants. Keep all existing rivals.
    if poses and max(h, w) <= 96:
        for warp, box in _foreshortened(gray, scene, poses):
            sample = cv2.warpPerspective(current, warp, (w, h), flags=_INVERSE)
            score = _similarity(patch, sample)
            if score >= 0.90 and all(
                _detail_evidence(patch, sample, score, projective=True)
            ):
                candidates.append((score, box))
    candidates.sort(reverse=True)
    score, box = candidates[0] if candidates else (0.0, None)
    if score < _MIN_MATCH:
        return _result("lost", "no_visual_match", score)
    if any(
        s >= _MIN_RIVAL and _distinct(box, other)
        for s, other in candidates[1:] + rivals
    ):
        return _result("ambiguous", "multiple_visual_matches", score)
    return _result("matched", "appearance_only", score, box)
