from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple


Point = Tuple[int, int]


@dataclass
class EyeProportionData:
    left_edge: Point
    right_edge: Point
    left_eye_point: Point
    right_eye_point: Point
    y: int
    left_ratio: float
    center_ratio: float
    right_ratio: float
    imbalanced: bool


def calculate_eye_proportions(
    points: Dict[str, Point],
    orientation: Literal["horizontal", "diagonal"] = "horizontal",
) -> EyeProportionData:
    left_eye_center = (
        (points["left_eye_outer"][0] + points["left_eye_inner"][0]) // 2,
        (points["left_eye_outer"][1] + points["left_eye_inner"][1]) // 2,
    )
    right_eye_center = (
        (points["right_eye_outer"][0] + points["right_eye_inner"][0]) // 2,
        (points["right_eye_outer"][1] + points["right_eye_inner"][1]) // 2,
    )
    # Face boundaries estimated from jaw landmarks.
    left_face_x = min(points["jaw_left"][0], points["jaw_right"][0])
    right_face_x = max(points["jaw_left"][0], points["jaw_right"][0])
    face_width = max(1.0, float(right_face_x - left_face_x))

    left_segment = max(0.0, float(left_eye_center[0] - left_face_x))
    center_segment = max(0.0, float(right_eye_center[0] - left_eye_center[0]))
    right_segment = max(0.0, float(right_face_x - right_eye_center[0]))

    left_ratio = left_segment / face_width
    center_ratio = center_segment / face_width
    right_ratio = right_segment / face_width

    # Subtle imbalance check between left and right side spaces.
    imbalanced = abs(left_ratio - right_ratio) > 0.08

    if orientation == "diagonal":
        dx = right_eye_center[0] - left_eye_center[0]
        dy = right_eye_center[1] - left_eye_center[1]
        slope = 0.0 if dx == 0 else (dy / dx)
        left_y = int(round(left_eye_center[1] + slope * (left_face_x - left_eye_center[0])))
        right_y = int(round(left_eye_center[1] + slope * (right_face_x - left_eye_center[0])))
        left_edge = (left_face_x, left_y)
        right_edge = (right_face_x, right_y)
        left_eye_point = left_eye_center
        right_eye_point = right_eye_center
        y = int((left_y + right_y) / 2)
    else:
        y = int((left_eye_center[1] + right_eye_center[1]) / 2)
        left_edge = (left_face_x, y)
        right_edge = (right_face_x, y)
        left_eye_point = (left_eye_center[0], y)
        right_eye_point = (right_eye_center[0], y)

    return EyeProportionData(
        left_edge=left_edge,
        right_edge=right_edge,
        left_eye_point=left_eye_point,
        right_eye_point=right_eye_point,
        y=y,
        left_ratio=left_ratio,
        center_ratio=center_ratio,
        right_ratio=right_ratio,
        imbalanced=imbalanced,
    )
