from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np


Point = Tuple[int, int]


class FaceLandmarkDetector:
    """MediaPipe landmark detector with solutions/tasks compatibility."""

    def __init__(self) -> None:
        self.detector_backend = ""
        self.face_mesh = None
        self.face_landmarker = None
        self._init_detector()
        self.landmark_map = {
            "left_eye_outer": 33,
            "left_eye_inner": 133,
            "right_eye_outer": 263,
            "right_eye_inner": 362,
            "left_eye_top": 159,
            "right_eye_top": 386,
            "left_eye_bottom": 145,
            "right_eye_bottom": 374,
            "nose_tip": 1,
            "nose_left": 98,
            "nose_right": 327,
            "mouth_upper": 13,
            "mouth_center": 14,
            "mouth_lower": 17,
            "mouth_left": 61,
            "mouth_right": 291,
            "mouth_upper_left": 78,
            "mouth_upper_right": 308,
            "mouth_lower_left": 87,
            "mouth_lower_right": 317,
            "chin": 152,
            "jaw_left": 234,
            "jaw_right": 454,
            "brow_center": 9,
        }

    def _init_detector(self) -> None:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.detector_backend = "solutions"
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            return
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except Exception as exc:
            raise RuntimeError(
                "MediaPipe face detector is unavailable. Install mediapipe with tasks "
                "or use `pip install mediapipe==0.10.14`."
            ) from exc

        model_path = self._ensure_tasks_model()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        self.detector_backend = "tasks"

    def _ensure_tasks_model(self) -> Path:
        model_dir = Path(__file__).parent / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "face_landmarker.task"
        if model_path.exists():
            return model_path
        model_url = (
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task"
        )
        with urlopen(model_url, timeout=30) as response:
            model_path.write_bytes(response.read())
        return model_path

    @staticmethod
    def _landmark_to_pixel(landmark: object, width: int, height: int) -> Point:
        x = int(np.clip(getattr(landmark, "x") * width, 0, width - 1))
        y = int(np.clip(getattr(landmark, "y") * height, 0, height - 1))
        return (x, y)

    def detect(self, image_bgr: np.ndarray) -> Dict[str, Point]:
        face_landmarks, w, h = self._detect_raw_landmarks(image_bgr)
        points: Dict[str, Point] = {}
        for name, idx in self.landmark_map.items():
            points[name] = self._landmark_to_pixel(face_landmarks[idx], w, h)
        return points

    def detect_index_groups(
        self, image_bgr: np.ndarray, groups: Dict[str, List[int]]
    ) -> Dict[str, List[Point]]:
        face_landmarks, w, h = self._detect_raw_landmarks(image_bgr)
        out: Dict[str, List[Point]] = {}
        for group_name, indices in groups.items():
            out[group_name] = [
                self._landmark_to_pixel(face_landmarks[idx], w, h)
                for idx in indices
                if 0 <= idx < len(face_landmarks)
            ]
        return out

    def _detect_raw_landmarks(self, image_bgr: np.ndarray) -> tuple[List[object], int, int]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.detector_backend == "solutions" and self.face_mesh is not None:
            results = self.face_mesh.process(rgb)
            if not results.multi_face_landmarks:
                raise ValueError("No face detected. Try a clear frontal portrait image.")
            face_landmarks = results.multi_face_landmarks[0].landmark
        elif self.detector_backend == "tasks" and self.face_landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = self.face_landmarker.detect(mp_image)
            if not results.face_landmarks:
                raise ValueError("No face detected. Try a clear frontal portrait image.")
            face_landmarks = results.face_landmarks[0]
        else:
            raise RuntimeError("Face detector was not initialized correctly.")

        h, w = image_bgr.shape[:2]
        return face_landmarks, w, h
