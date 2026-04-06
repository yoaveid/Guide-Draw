from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Dict, Tuple


Point = Tuple[int, int]


@dataclass
class Metric:
    name: str
    value: float
    unit: str
    balanced: bool
    note: str


def _dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def analyze_proportions(points: Dict[str, Point]) -> Dict[str, Metric]:
    left_eye_center = (
        (points["left_eye_outer"][0] + points["left_eye_inner"][0]) // 2,
        (points["left_eye_outer"][1] + points["left_eye_inner"][1]) // 2,
    )
    right_eye_center = (
        (points["right_eye_outer"][0] + points["right_eye_inner"][0]) // 2,
        (points["right_eye_outer"][1] + points["right_eye_inner"][1]) // 2,
    )
    eye_line_y = int((left_eye_center[1] + right_eye_center[1]) / 2)
    nose_y = points["nose_tip"][1]
    mouth_y = points["mouth_center"][1]

    eye_distance = _dist(left_eye_center, right_eye_center)
    eye_to_nose = max(1.0, float(nose_y - eye_line_y))
    nose_to_mouth = max(1.0, float(mouth_y - nose_y))
    ratio_eye_to_nose_vs_nose_to_mouth = eye_to_nose / nose_to_mouth

    face_height = _dist(points["brow_center"], points["chin"])
    face_width = _dist(points["jaw_left"], points["jaw_right"])
    face_h_w_ratio = face_height / max(1.0, face_width)

    # Heuristic balanced ranges used only as soft guidance.
    return {
        "eye_distance": Metric(
            name="Distance between eyes",
            value=eye_distance,
            unit="px",
            balanced=eye_distance > 15,
            note="Useful as a base unit for sketch scaling.",
        ),
        "eye_nose_ratio": Metric(
            name="Eye-to-nose vs nose-to-mouth ratio",
            value=ratio_eye_to_nose_vs_nose_to_mouth,
            unit="ratio",
            balanced=0.8 <= ratio_eye_to_nose_vs_nose_to_mouth <= 1.35,
            note="Near 1.0 often looks balanced in frontal portraits.",
        ),
        "nose_mouth_distance": Metric(
            name="Nose to mouth distance",
            value=nose_to_mouth,
            unit="px",
            balanced=nose_to_mouth > 8,
            note="Tracks middle-lower face spacing.",
        ),
        "face_height_width_ratio": Metric(
            name="Face height vs width ratio",
            value=face_h_w_ratio,
            unit="ratio",
            balanced=1.15 <= face_h_w_ratio <= 1.75,
            note="Typical front-view portrait range.",
        ),
    }
