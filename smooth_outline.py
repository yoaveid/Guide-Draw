from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np


Point = Tuple[int, int]


def smooth_points_catmull_rom(points: Sequence[Point], samples_per_segment: int = 12, closed: bool = True) -> List[Point]:
    """Create smooth curve points from ordered landmarks (no scipy dependency)."""
    if len(points) < 3:
        return list(points)

    p = [np.array([pt[0], pt[1]], dtype=np.float32) for pt in points]
    if closed:
        extended = [p[-1]] + p + [p[0], p[1]]
    else:
        extended = [p[0]] + p + [p[-1]]

    out: List[Point] = []
    for i in range(1, len(extended) - 2):
        p0, p1, p2, p3 = extended[i - 1], extended[i], extended[i + 1], extended[i + 2]
        for j in range(samples_per_segment):
            t = j / float(samples_per_segment)
            t2, t3 = t * t, t * t * t
            # Catmull-Rom spline basis
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append((int(round(pt[0])), int(round(pt[1]))))
    if not closed:
        out.append((int(points[-1][0]), int(points[-1][1])))
    return out


def draw_smooth_outline(
    image: np.ndarray,
    points: Sequence[Point],
    color: Tuple[int, int, int],
    thickness: int = 2,
    closed: bool = True,
    samples_per_segment: int = 12,
    debug_raw: bool = False,
    alpha: float = 1.0,
) -> np.ndarray:
    """Draw ordered facial contours as anti-aliased smooth outlines."""
    if len(points) < 2:
        return image

    overlay = image.copy()
    if debug_raw:
        arr = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [arr], closed, color, max(1, thickness), cv2.LINE_AA)
    else:
        smooth = smooth_points_catmull_rom(points, samples_per_segment=samples_per_segment, closed=closed)
        arr = np.array(smooth, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [arr], closed, color, max(1, thickness), cv2.LINE_AA)

    a = float(np.clip(alpha, 0.0, 1.0))
    if a >= 0.999:
        return overlay
    return cv2.addWeighted(overlay, a, image, 1.0 - a, 0.0)

