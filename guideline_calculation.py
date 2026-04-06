from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


Point = Tuple[int, int]


@dataclass
class LineSegment:
    p1: Point
    p2: Point


def _avg_y(*points: Point) -> int:
    return int(sum(p[1] for p in points) / len(points))


def calculate_guidelines(
    points: Dict[str, Point],
    image_shape: tuple[int, int, int],
    eye_guideline_mode: str = "horizontal",
) -> Dict[str, List[LineSegment]]:
    h, w = image_shape[:2]
    left_eye_center = (
        (points["left_eye_outer"][0] + points["left_eye_inner"][0]) // 2,
        (points["left_eye_outer"][1] + points["left_eye_inner"][1]) // 2,
    )
    right_eye_center = (
        (points["right_eye_outer"][0] + points["right_eye_inner"][0]) // 2,
        (points["right_eye_outer"][1] + points["right_eye_inner"][1]) // 2,
    )
    eye_center_y = _avg_y(left_eye_center, right_eye_center)
    eye_top_y = _avg_y(points["left_eye_top"], points["right_eye_top"])
    eye_bottom_y = _avg_y(points["left_eye_bottom"], points["right_eye_bottom"])

    nose_y = points["nose_tip"][1]
    mouth_upper_y = points["mouth_upper"][1]
    mouth_mid_y = points["mouth_center"][1]
    mouth_bottom_y = points["mouth_lower"][1]
    chin_y = points["chin"][1]
    brow_y = points["brow_center"][1]
    face_height = max(1, chin_y - brow_y)
    neck_y = min(h - 1, chin_y + int(face_height * 0.18))

    mouth_left_x = points["mouth_left"][0]
    mouth_right_x = points["mouth_right"][0]
    mouth_center_x = points["mouth_center"][0]

    # Two vertical dividers inside the mouth width.
    mouth_left_div_x = int((mouth_left_x + mouth_center_x) / 2)
    mouth_right_div_x = int((mouth_center_x + mouth_right_x) / 2)

    # Nose verticals aligned to inner eye corners, extending to mouth region.
    nose_vert_top_y = eye_center_y
    nose_vert_bottom_y = min(h - 1, mouth_bottom_y)
    left_nose_x = points["left_eye_inner"][0]
    right_nose_x = points["right_eye_inner"][0]

    eyes: List[LineSegment] = []
    if eye_guideline_mode in {"horizontal", "both"}:
        eyes.extend(
            [
                LineSegment((0, eye_center_y), (w - 1, eye_center_y)),
                LineSegment((0, eye_top_y), (w - 1, eye_top_y)),
                LineSegment((0, eye_bottom_y), (w - 1, eye_bottom_y)),
            ]
        )
    if eye_guideline_mode in {"diagonal", "both"}:
        # Diagonal lines follow the true eye tilt from landmark positions.
        eyes.extend(
            [
                LineSegment(points["left_eye_top"], points["right_eye_top"]),
                LineSegment(left_eye_center, right_eye_center),
                LineSegment(points["left_eye_bottom"], points["right_eye_bottom"]),
            ]
        )
    nose = [
        LineSegment((0, nose_y), (w - 1, nose_y)),
        LineSegment((left_nose_x, nose_vert_top_y), (left_nose_x, nose_vert_bottom_y)),
        LineSegment((right_nose_x, nose_vert_top_y), (right_nose_x, nose_vert_bottom_y)),
    ]
    mouth = [
        LineSegment((0, mouth_upper_y), (w - 1, mouth_upper_y)),
        LineSegment((0, mouth_mid_y), (w - 1, mouth_mid_y)),
        LineSegment((0, mouth_bottom_y), (w - 1, mouth_bottom_y)),
        LineSegment((mouth_left_div_x, mouth_upper_y), (mouth_left_div_x, chin_y)),
        LineSegment((mouth_right_div_x, mouth_upper_y), (mouth_right_div_x, chin_y)),
    ]
    neck = [LineSegment((0, neck_y), (w - 1, neck_y))]
    return {"eyes": eyes, "nose": nose, "mouth": mouth, "neck": neck}
