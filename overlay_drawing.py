from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from eye_proportion import calculate_eye_proportions
from overlay_config import OverlayConfig
from guideline_calculation import calculate_guidelines


Point = Tuple[int, int]


def _draw_grid(base: np.ndarray, config: OverlayConfig) -> np.ndarray:
    if not config.grid.enabled:
        return base.copy()
    overlay = base.copy()
    h, w = base.shape[:2]
    rows = max(2, config.grid.rows)
    cols = max(2, config.grid.cols)
    thickness = max(1, config.grid.thickness)
    color = config.grid.color

    for c in range(1, cols):
        x = int(c * w / cols)
        cv2.line(overlay, (x, 0), (x, h), color, thickness, cv2.LINE_AA)
    for r in range(1, rows):
        y = int(r * h / rows)
        cv2.line(overlay, (0, y), (w, y), color, thickness, cv2.LINE_AA)
    return overlay


def _draw_guidelines(
    image: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
) -> np.ndarray:
    out = image.copy()
    grouped_lines = calculate_guidelines(
        points,
        image.shape,
        eye_guideline_mode=config.eye_guideline_mode,
    )

    for group_name, lines in grouped_lines.items():
        style = config.group_styles[group_name]
        if not style.enabled:
            continue
        for segment in lines:
            cv2.line(
                out,
                segment.p1,
                segment.p2,
                style.color,
                max(1, style.thickness),
                cv2.LINE_AA,
            )

    if config.show_landmark_points:
        for p in points.values():
            cv2.circle(out, p, config.point_radius, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, p, config.point_radius + 1, (20, 20, 20), 1, cv2.LINE_AA)

    if config.show_eye_proportion_line:
        base_color = config.eye_proportion_color
        thickness = max(1, config.eye_proportion_thickness)
        label_size = max(10, config.eye_proportion_label_size)
        text_scale = label_size / 30.0
        text_thickness = max(1, int(label_size / 14))

        proportion_orientations = []
        if config.eye_guideline_mode == "both":
            proportion_orientations = ["horizontal", "diagonal"]
        else:
            proportion_orientations = [config.eye_guideline_mode]

        for orientation in proportion_orientations:
            data = calculate_eye_proportions(points, orientation=orientation)
            side_color = (80, 80, 255) if data.imbalanced else base_color

            # Full face-width line using selected eye mode orientation.
            cv2.line(out, data.left_edge, data.right_edge, base_color, thickness, cv2.LINE_AA)
            # Segment markers at eye positions.
            cv2.circle(out, data.left_eye_point, 4 + thickness, base_color, -1, cv2.LINE_AA)
            cv2.circle(out, data.right_eye_point, 4 + thickness, base_color, -1, cv2.LINE_AA)

            # Subtle imbalance feedback on side segments.
            cv2.line(out, data.left_edge, data.left_eye_point, side_color, thickness, cv2.LINE_AA)
            cv2.line(out, data.right_eye_point, data.right_edge, side_color, thickness, cv2.LINE_AA)

            if config.show_eye_proportion_labels:
                left_mid_x = (data.left_edge[0] + data.left_eye_point[0]) // 2
                center_mid_x = (data.left_eye_point[0] + data.right_eye_point[0]) // 2
                right_mid_x = (data.right_eye_point[0] + data.right_edge[0]) // 2
                left_mid_y = (data.left_edge[1] + data.left_eye_point[1]) // 2
                center_mid_y = (data.left_eye_point[1] + data.right_eye_point[1]) // 2
                right_mid_y = (data.right_eye_point[1] + data.right_edge[1]) // 2

                labels = [
                    (f"{data.left_ratio * 100:.0f}%", left_mid_x, left_mid_y),
                    (f"{data.center_ratio * 100:.0f}%", center_mid_x, center_mid_y),
                    (f"{data.right_ratio * 100:.0f}%", right_mid_x, right_mid_y),
                ]
                for text, x, y in labels:
                    cv2.putText(
                        out,
                        text,
                        (max(0, x - 18), max(14, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        text_scale,
                        base_color,
                        text_thickness,
                        cv2.LINE_AA,
                    )
    return out


def render_overlay(
    image_bgr: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
) -> np.ndarray:
    grid_layer = _draw_grid(image_bgr, config)
    with_grid = cv2.addWeighted(
        grid_layer, config.grid.alpha, image_bgr, 1.0 - config.grid.alpha, 0
    )
    lines_layer = _draw_guidelines(with_grid, points, config)
    return cv2.addWeighted(lines_layer, config.line_alpha, with_grid, 1.0 - config.line_alpha, 0)
