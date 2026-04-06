from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Tuple


Color = Tuple[int, int, int]  # BGR for OpenCV


@dataclass
class GridConfig:
    enabled: bool = True
    rows: int = 4
    cols: int = 4
    thickness: int = 2
    color: Color = (210, 210, 210)
    alpha: float = 0.55


@dataclass
class GroupStyle:
    enabled: bool = True
    color: Color = (255, 200, 80)
    thickness: int = 2


@dataclass
class OverlayConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    line_alpha: float = 0.95
    show_landmark_points: bool = False
    point_radius: int = 2
    group_styles: Dict[str, GroupStyle] = field(default_factory=dict)
    eye_guideline_mode: Literal["horizontal", "diagonal", "both"] = "horizontal"
    show_eye_proportion_line: bool = True
    show_eye_proportion_labels: bool = True
    eye_proportion_color: Color = (60, 230, 230)
    eye_proportion_thickness: int = 2
    eye_proportion_label_size: int = 18
    smooth_outline_mode: bool = True
    outline_smoothing_samples: int = 12
    outline_alpha: float = 0.95

    @staticmethod
    def default_group_styles() -> Dict[str, GroupStyle]:
        return {
            "eyes": GroupStyle(enabled=True, color=(95, 170, 255), thickness=2),
            "nose": GroupStyle(enabled=True, color=(80, 220, 140), thickness=2),
            "mouth": GroupStyle(enabled=True, color=(120, 120, 255), thickness=2),
            "neck": GroupStyle(enabled=False, color=(200, 220, 255), thickness=2),
        }

    @classmethod
    def create_default(cls) -> "OverlayConfig":
        return cls(group_styles=cls.default_group_styles())
