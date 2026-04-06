# Portrait Proportion Assistant (MVP)

Minimal prototype for helping drawing students replicate realistic faces using classic construction methods.

## Features (Phase 1)

- Upload a portrait image.
- Auto-detect face landmarks with MediaPipe.
- Overlay adjustable grid:
  - Toggle on/off
  - Fixed default 4x4
  - Control rows/cols dynamically
  - Control thickness, opacity, and color
- Overlay landmark-true guideline groups:
  - Eyes: center/top/bottom lines
  - Nose: horizontal line + 2 vertical lines aligned with inner eye corners
  - Mouth: upper/middle/bottom horizontal lines + 2 vertical section lines
- Per-group controls:
  - Enable/disable
  - Thickness
  - Color
- Optional landmark points overlay.
- Proportion analysis panel (numeric metrics + balanced hint):
  - Distance between eyes
  - Eye-to-nose vs nose-to-mouth ratio
  - Nose-to-mouth distance
  - Face height vs width ratio
- Download the processed image.

## Tech Stack

- Python
- Streamlit (UI)
- OpenCV (drawing/image processing)
- MediaPipe Face Mesh (facial landmarks)

## Run

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start app:

```bash
streamlit run app.py
```

4. Open the local URL shown by Streamlit and upload a face image.

## Project Structure

- `app.py`: Streamlit interface and controls.
- `overlay_config.py`: Config dataclasses for grid and guidelines.
- `face_detection.py`: MediaPipe landmark detection (solutions/tasks compatible).
- `guideline_calculation.py`: Dynamic landmark-based guideline generation.
- `overlay_drawing.py`: Grid/guideline rendering.
- `proportion_analysis.py`: Proportion metric calculations.
- `face_overlay.py`: High-level orchestration.
- `requirements.txt`: Python dependencies.

## Notes

- Best results are with clear, frontal or near-frontal faces.
- Current version handles one face per image.
- Guideline formulas are landmark-driven and easy to extend in `overlay_drawing.py`.

## Suggested Next Steps (Phase 2+)

- Shadow/light region segmentation.
- Value mapping (grayscale tonal blocks).
- Edge emphasis layer (Canny/Sobel + adaptive thresholds).
- Guided step-by-step sketch stages.
