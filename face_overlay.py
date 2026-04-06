from __future__ import annotations

import numpy as np

from face_detection import FaceLandmarkDetector
from landmark_groups import LANDMARK_GROUPS
from overlay_config import OverlayConfig
from overlay_drawing import render_overlay
from proportion_analysis import analyze_proportions


class FaceOverlayGenerator:
    """Compose landmark detection and drawing overlay generation."""

    def __init__(self) -> None:
        self.detector = FaceLandmarkDetector()

    def detect_landmarks(self, image_bgr: np.ndarray) -> dict[str, tuple[int, int]]:
        return self.detector.detect(image_bgr)

    def detect_feature_groups(self, image_bgr: np.ndarray) -> dict[str, list[tuple[int, int]]]:
        groups = {name: info.indices for name, info in LANDMARK_GROUPS.items()}
        return self.detector.detect_index_groups(image_bgr, groups)

    def analyze(self, points: dict[str, tuple[int, int]]):
        return analyze_proportions(points)

    def render(self, image_bgr: np.ndarray, points: dict[str, tuple[int, int]], config: OverlayConfig) -> np.ndarray:
        return render_overlay(image_bgr, points, config)

    def generate_overlay(self, image_bgr: np.ndarray, config: OverlayConfig) -> np.ndarray:
        points = self.detect_landmarks(image_bgr)
        return self.render(image_bgr, points, config)
