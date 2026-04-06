from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from eye_proportion import calculate_eye_proportions
from guideline_calculation import calculate_guidelines
from overlay_config import OverlayConfig
from overlay_drawing import render_overlay
from smooth_outline import draw_smooth_outline


Point = Tuple[int, int]

STEP_TITLES = [
    "Step 1 - Basic Structure",
    "Step 2 - Eyes",
    "Step 3 - Nose",
    "Step 4 - Mouth",
    "Step 5 - Full Feature Layout",
    "Step 6 - Shading Preparation",
    "Step 7 - Details",
]

STEP_FEATURES: Dict[int, List[str]] = {
    0: ["structure"],
    1: ["eyes"],
    2: ["nose"],
    3: ["mouth"],
    4: ["eyes", "nose", "mouth", "neck"],
    5: [],
    6: ["structure", "eyes", "nose", "mouth", "neck"],
}

FEATURE_LANDMARKS: Dict[str, List[str]] = {
    "eyes": [
        "left_eye_outer",
        "left_eye_inner",
        "left_eye_top",
        "left_eye_bottom",
        "right_eye_outer",
        "right_eye_inner",
        "right_eye_top",
        "right_eye_bottom",
    ],
    "nose": ["nose_tip", "nose_left", "nose_right", "left_eye_inner", "right_eye_inner"],
    "mouth": [
        "mouth_left",
        "mouth_right",
        "mouth_upper",
        "mouth_center",
        "mouth_lower",
        "mouth_upper_left",
        "mouth_upper_right",
        "mouth_lower_left",
        "mouth_lower_right",
    ],
}


def _get_point(points: Dict[str, Point], name: str, fallback: str) -> Point:
    return points[name] if name in points else points[fallback]


def _line(out: np.ndarray, a: Point, b: Point, color: tuple[int, int, int], t: int = 2) -> None:
    cv2.line(out, a, b, color, max(1, t), cv2.LINE_AA)


def _dim_except_rect(image_bgr: np.ndarray, rect: tuple[int, int, int, int], dim_strength: float = 0.55) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = rect
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return image_bgr.copy()

    dark = (image_bgr * (1.0 - dim_strength)).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    # Soft edge for smoother transitions.
    mask = cv2.GaussianBlur(mask, (41, 41), 0)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    out = (dark.astype(np.float32) * (1.0 - alpha) + image_bgr.astype(np.float32) * alpha).astype(
        np.uint8
    )
    return out


def _draw_landmarks(out: np.ndarray, points: Dict[str, Point], names: List[str], color: tuple[int, int, int]) -> None:
    for name in names:
        if name not in points:
            continue
        p = points[name]
        cv2.circle(out, p, 3, color, -1, cv2.LINE_AA)
        cv2.circle(out, p, 5, (20, 20, 20), 1, cv2.LINE_AA)


def _draw_outline(
    out: np.ndarray,
    contour: List[Point],
    color: tuple[int, int, int],
    config: OverlayConfig,
    t: int = 2,
    closed: bool = True,
) -> np.ndarray:
    return draw_smooth_outline(
        out,
        contour,
        color=color,
        thickness=max(1, t),
        closed=closed,
        samples_per_segment=max(4, config.outline_smoothing_samples),
        debug_raw=(not config.smooth_outline_mode),
        alpha=float(config.outline_alpha),
    )


def _face_structure_layer(
    image_bgr: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
    feature_groups: Optional[Dict[str, List[Point]]] = None,
) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]
    jaw_left = points["jaw_left"]
    jaw_right = points["jaw_right"]
    chin = points["chin"]
    brow = points["brow_center"]
    left_eye_center = (
        (points["left_eye_outer"][0] + points["left_eye_inner"][0]) // 2,
        (points["left_eye_outer"][1] + points["left_eye_inner"][1]) // 2,
    )
    right_eye_center = (
        (points["right_eye_outer"][0] + points["right_eye_inner"][0]) // 2,
        (points["right_eye_outer"][1] + points["right_eye_inner"][1]) // 2,
    )
    eye_y = int((left_eye_center[1] + right_eye_center[1]) / 2)
    nose_y = points["nose_tip"][1]
    mouth_y = points["mouth_center"][1]

    # Face boundary from precise jaw contour group when available.
    jaw_group = (feature_groups or {}).get("jawline", [])
    if len(jaw_group) >= 4:
        out = _draw_outline(out, jaw_group, (180, 255, 180), config, 3, closed=False)
    else:
        _line(out, jaw_left, chin, (180, 255, 180), 3)
        _line(out, chin, jaw_right, (180, 255, 180), 3)
        _line(out, jaw_left, brow, (160, 220, 160), 2)
        _line(out, brow, jaw_right, (160, 220, 160), 2)

    # Main construction lines.
    _line(out, (0, eye_y), (w - 1, eye_y), (95, 170, 255), 2)
    _line(out, (0, nose_y), (w - 1, nose_y), (80, 220, 140), 2)
    _line(out, (0, mouth_y), (w - 1, mouth_y), (120, 120, 255), 2)

    # Symmetry axis (brow to chin).
    _line(out, (brow[0], max(0, brow[1] - int(0.10 * h))), (chin[0], min(h - 1, chin[1] + 8)), (80, 255, 255), 2)
    return out


def _eyes_focus_layer(
    image_bgr: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
    feature_groups: Optional[Dict[str, List[Point]]] = None,
) -> np.ndarray:
    out = image_bgr.copy()
    guides = calculate_guidelines(points, image_bgr.shape, eye_guideline_mode=config.eye_guideline_mode)
    eye_style = config.group_styles["eyes"]
    for seg in guides["eyes"]:
        _line(out, seg.p1, seg.p2, eye_style.color, eye_style.thickness)

    if config.show_eye_proportion_line:
        modes = [config.eye_guideline_mode] if config.eye_guideline_mode != "both" else ["horizontal", "diagonal"]
        for mode in modes:
            pdata = calculate_eye_proportions(points, orientation=mode)  # type: ignore[arg-type]
            _line(out, pdata.left_edge, pdata.right_edge, config.eye_proportion_color, config.eye_proportion_thickness)
            cv2.circle(out, pdata.left_eye_point, 4 + config.eye_proportion_thickness, config.eye_proportion_color, -1, cv2.LINE_AA)
            cv2.circle(out, pdata.right_eye_point, 4 + config.eye_proportion_thickness, config.eye_proportion_color, -1, cv2.LINE_AA)
            if config.show_eye_proportion_labels:
                left_mid_x = (pdata.left_edge[0] + pdata.left_eye_point[0]) // 2
                center_mid_x = (pdata.left_eye_point[0] + pdata.right_eye_point[0]) // 2
                right_mid_x = (pdata.right_eye_point[0] + pdata.right_edge[0]) // 2
                labels = [
                    (f"{pdata.left_ratio * 100:.0f}%", left_mid_x),
                    (f"{pdata.center_ratio * 100:.0f}%", center_mid_x),
                    (f"{pdata.right_ratio * 100:.0f}%", right_mid_x),
                ]
                scale = max(10, config.eye_proportion_label_size) / 30.0
                for text, x in labels:
                    cv2.putText(out, text, (max(0, x - 18), max(12, pdata.y - 12)), cv2.FONT_HERSHEY_SIMPLEX, scale, config.eye_proportion_color, 1, cv2.LINE_AA)

    left_eye_outline = (feature_groups or {}).get("left_eye", [])
    right_eye_outline = (feature_groups or {}).get("right_eye", [])
    if len(left_eye_outline) >= 4:
        out = _draw_outline(out, left_eye_outline, eye_style.color, config, eye_style.thickness, closed=True)
    if len(right_eye_outline) >= 4:
        out = _draw_outline(out, right_eye_outline, eye_style.color, config, eye_style.thickness, closed=True)
    _draw_landmarks(out, points, FEATURE_LANDMARKS["eyes"], eye_style.color)

    # Eyes active area.
    x1 = min(points["left_eye_outer"][0], points["right_eye_outer"][0]) - 60
    x2 = max(points["left_eye_outer"][0], points["right_eye_outer"][0]) + 60
    y1 = min(points["left_eye_top"][1], points["right_eye_top"][1]) - 60
    y2 = max(points["left_eye_bottom"][1], points["right_eye_bottom"][1]) + 60
    return _dim_except_rect(out, (x1, y1, x2, y2))


def _nose_focus_layer(
    image_bgr: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
    feature_groups: Optional[Dict[str, List[Point]]] = None,
) -> np.ndarray:
    out = image_bgr.copy()
    guides = calculate_guidelines(points, image_bgr.shape, eye_guideline_mode=config.eye_guideline_mode)
    style = config.group_styles["nose"]
    for seg in guides["nose"]:
        _line(out, seg.p1, seg.p2, style.color, style.thickness)
    nose_bridge = (feature_groups or {}).get("nose_bridge", [])
    nose_nostrils = (feature_groups or {}).get("nose_nostrils", [])
    if len(nose_bridge) >= 3:
        out = _draw_outline(out, nose_bridge, style.color, config, style.thickness, closed=False)
    if len(nose_nostrils) >= 3:
        out = _draw_outline(out, nose_nostrils, style.color, config, style.thickness, closed=False)
    _draw_landmarks(out, points, FEATURE_LANDMARKS["nose"], style.color)
    x1 = min(points["left_eye_inner"][0], points["right_eye_inner"][0]) - 55
    x2 = max(points["left_eye_inner"][0], points["right_eye_inner"][0]) + 55
    y1 = min(points["left_eye_inner"][1], points["right_eye_inner"][1]) - 25
    y2 = points["mouth_upper"][1] + 45
    return _dim_except_rect(out, (x1, y1, x2, y2))


def _mouth_focus_layer(
    image_bgr: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
    feature_groups: Optional[Dict[str, List[Point]]] = None,
) -> np.ndarray:
    out = image_bgr.copy()
    guides = calculate_guidelines(points, image_bgr.shape, eye_guideline_mode=config.eye_guideline_mode)
    style = config.group_styles["mouth"]
    for seg in guides["mouth"]:
        _line(out, seg.p1, seg.p2, style.color, style.thickness)
    mouth_outer = (feature_groups or {}).get("mouth_outer", [])
    mouth_inner = (feature_groups or {}).get("mouth_inner", [])
    if len(mouth_outer) >= 5:
        out = _draw_outline(out, mouth_outer, style.color, config, style.thickness, closed=True)
    if len(mouth_inner) >= 5:
        out = _draw_outline(out, mouth_inner, style.color, config, style.thickness, closed=True)
    # Emphasize mouth vertical split lines.
    if len(guides["mouth"]) >= 5:
        for vseg in guides["mouth"][-2:]:
            _line(out, vseg.p1, vseg.p2, style.color, style.thickness + 1)
    _draw_landmarks(out, points, FEATURE_LANDMARKS["mouth"], style.color)
    x1 = points["mouth_left"][0] - 65
    x2 = points["mouth_right"][0] + 65
    y1 = points["mouth_upper"][1] - 45
    y2 = points["chin"][1] + 35
    return _dim_except_rect(out, (x1, y1, x2, y2))


def _full_feature_layout_layer(image_bgr: np.ndarray, points: Dict[str, Point], config: OverlayConfig) -> np.ndarray:
    out = image_bgr.copy()
    guides = calculate_guidelines(points, image_bgr.shape, eye_guideline_mode=config.eye_guideline_mode)
    for group in ("eyes", "nose", "mouth", "neck"):
        style = config.group_styles[group]
        for seg in guides[group]:
            _line(out, seg.p1, seg.p2, style.color, style.thickness)
    return out


def _shading_preparation_layer(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Major shadow regions: darkest 35% after smoothing.
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    threshold = np.percentile(blur, 35)
    shadow_mask = (blur <= threshold).astype(np.uint8) * 255
    shadow_mask = cv2.GaussianBlur(shadow_mask, (21, 21), 0)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    shadow_overlay = gray_bgr.copy()
    shadow_overlay[:, :, 2] = np.clip(shadow_overlay[:, :, 2] + 60, 0, 255)
    alpha = (shadow_mask.astype(np.float32) / 255.0 * 0.55)[..., None]
    out = (gray_bgr.astype(np.float32) * (1.0 - alpha) + shadow_overlay.astype(np.float32) * alpha).astype(
        np.uint8
    )
    return out


def _step_feature_renderer_map() -> Dict[
    str, Callable[[np.ndarray, Dict[str, Point], OverlayConfig, Optional[Dict[str, List[Point]]]], np.ndarray]
]:
    return {
        "eyes": _eyes_focus_layer,
        "nose": _nose_focus_layer,
        "mouth": _mouth_focus_layer,
    }


def render_step_guidance(
    image_bgr: np.ndarray,
    points: Dict[str, Point],
    config: OverlayConfig,
    step_index: int,
    feature_groups: Optional[Dict[str, List[Point]]] = None,
) -> np.ndarray:
    if step_index == 0:
        return _face_structure_layer(image_bgr, points, config, feature_groups)
    if step_index in (1, 2, 3):
        active = STEP_FEATURES[step_index][0]
        return _step_feature_renderer_map()[active](image_bgr, points, config, feature_groups)
    if step_index == 4:
        return _full_feature_layout_layer(image_bgr, points, config)
    if step_index == 5:
        return _shading_preparation_layer(image_bgr)
    # Step 7: full details + all current settings.
    return render_overlay(image_bgr, points, config)
