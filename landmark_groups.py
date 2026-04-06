from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LandmarkGroupInfo:
    indices: List[int]
    rationale: str


# MediaPipe Face Mesh indices (ordered to follow natural contour direction).
LANDMARK_GROUPS: Dict[str, LandmarkGroupInfo] = {
    "left_eye": LandmarkGroupInfo(
        indices=[33, 160, 158, 133, 153, 144],
        rationale=(
            "Uses eye corners plus upper/lower eyelid curvature points. "
            "Corners (33,133) anchor width; lid points define almond shape."
        ),
    ),
    "right_eye": LandmarkGroupInfo(
        indices=[362, 385, 387, 263, 373, 380],
        rationale=(
            "Mirror of left eye contour. Corners (362,263) anchor symmetry; "
            "lid points preserve natural curvature."
        ),
    ),
    "left_eyebrow": LandmarkGroupInfo(
        indices=[70, 63, 105, 66, 107],
        rationale=(
            "Keeps key brow ridge arc with minimal points. Inner/outer ends and "
            "peak curvature are preserved for expression."
        ),
    ),
    "right_eyebrow": LandmarkGroupInfo(
        indices=[336, 296, 334, 293, 300],
        rationale=(
            "Symmetric brow arc set for right side. Chosen for clean eyebrow "
            "outline without dense/noisy interior points."
        ),
    ),
    "nose_bridge": LandmarkGroupInfo(
        indices=[168, 6, 197, 195, 5, 4],
        rationale=(
            "Tracks nose centerline from glabella to tip. Useful for axis/alignment "
            "guides and bridge volume."
        ),
    ),
    "nose_nostrils": LandmarkGroupInfo(
        indices=[98, 97, 2, 326, 327],
        rationale=(
            "Captures nostril wings and base curvature. Outer alar edges (98,327) "
            "and base anchors shape of lower nose."
        ),
    ),
    "mouth_outer": LandmarkGroupInfo(
        indices=[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 267, 0, 37, 39, 40, 185],
        rationale=(
            "Outer vermilion border loop. Includes lip corners and peak curves to "
            "produce a realistic mouth silhouette."
        ),
    ),
    "mouth_inner": LandmarkGroupInfo(
        indices=[78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
        rationale=(
            "Inner lip opening contour. Provides accurate lip-separation shape for "
            "construction and mouth detail staging."
        ),
    ),
    "jawline": LandmarkGroupInfo(
        indices=[234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454],
        rationale=(
            "Lower face contour from left to right jaw, through chin. Chosen to "
            "keep a clean, continuous head silhouette."
        ),
    ),
}

