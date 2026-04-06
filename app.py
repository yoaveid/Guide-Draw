from __future__ import annotations

import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from face_overlay import FaceOverlayGenerator
from landmark_groups import LANDMARK_GROUPS
from overlay_config import GridConfig, GroupStyle, OverlayConfig
from step_guidance import STEP_TITLES, render_step_guidance


def rgb_hex_to_bgr_tuple(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)


st.set_page_config(page_title="Portrait Proportion Assistant", layout="wide")
st.title("Portrait Proportion Assistant (MVP)")
st.caption("Upload a face image and generate construction overlays for drawing practice.")

with st.sidebar:
    st.header("Step Guidance")
    use_step_guidance = st.checkbox("Enable step-by-step mode", value=True)

    st.header("Grid")
    grid_enabled = st.checkbox("Enable grid", value=True)
    grid_rows = st.slider("Grid rows", min_value=2, max_value=16, value=4, step=1)
    grid_cols = st.slider("Grid cols", min_value=2, max_value=16, value=4, step=1)
    grid_thickness = st.slider("Grid thickness", min_value=1, max_value=8, value=2, step=1)
    grid_alpha = st.slider("Grid opacity", min_value=0.05, max_value=1.0, value=0.55, step=0.05)
    grid_color_hex = st.color_picker("Grid color", value="#D2D2D2")

    st.header("Groups")
    eyes_enabled = st.checkbox("Enable eyes guidelines", value=True)
    eyes_thickness = st.slider("Eyes thickness", min_value=1, max_value=8, value=2, step=1)
    eyes_color_hex = st.color_picker("Eyes color", value="#FFAA5F")
    eye_mode_label = st.selectbox(
        "Eye guideline mode",
        options=["Horizontal", "Diagonal", "Both"],
        index=0,
    )
    eye_mode_value = eye_mode_label.lower()
    eye_proportion_line_enabled = st.checkbox("Show eye proportion line", value=True)
    eye_proportion_labels_enabled = st.checkbox("Show proportion labels", value=True)
    eye_proportion_thickness = st.slider(
        "Proportion line thickness", min_value=1, max_value=8, value=2, step=1
    )
    eye_proportion_label_size = st.slider(
        "Proportion label size", min_value=10, max_value=42, value=18, step=1
    )
    eye_proportion_color_hex = st.color_picker("Proportion line color", value="#E6E63C")

    nose_enabled = st.checkbox("Enable nose guidelines", value=True)
    nose_thickness = st.slider("Nose thickness", min_value=1, max_value=8, value=2, step=1)
    nose_color_hex = st.color_picker("Nose color", value="#8CDC50")

    mouth_enabled = st.checkbox("Enable mouth guidelines", value=True)
    mouth_thickness = st.slider("Mouth thickness", min_value=1, max_value=8, value=2, step=1)
    mouth_color_hex = st.color_picker("Mouth color", value="#FF7878")

    neck_enabled = st.checkbox("Enable neck guideline", value=False)
    neck_thickness = st.slider("Neck thickness", min_value=1, max_value=8, value=2, step=1)
    neck_color_hex = st.color_picker("Neck color", value="#DCD2FF")

    st.header("Rendering")
    line_alpha = st.slider("Guideline opacity", min_value=0.05, max_value=1.0, value=0.95, step=0.05)
    smooth_outline_mode = st.checkbox("Smoothed artistic outlines", value=True)
    outline_smoothing_samples = st.slider("Outline smoothness", min_value=4, max_value=24, value=12, step=1)
    outline_alpha = st.slider("Outline opacity", min_value=0.2, max_value=1.0, value=0.95, step=0.05)
    show_points = st.checkbox("Show key landmark points", value=False)
    point_radius = st.slider("Landmark point radius", min_value=1, max_value=6, value=2)

uploaded = st.file_uploader("Upload portrait image", type=["jpg", "jpeg", "png", "webp"])

if "generator" not in st.session_state:
    st.session_state.generator = FaceOverlayGenerator()
if "step_index" not in st.session_state:
    st.session_state.step_index = 0

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    config = OverlayConfig(
        grid=GridConfig(
            enabled=grid_enabled,
            rows=grid_rows,
            cols=grid_cols,
            thickness=grid_thickness,
            color=rgb_hex_to_bgr_tuple(grid_color_hex),
            alpha=grid_alpha,
        ),
        line_alpha=line_alpha,
        point_radius=point_radius,
        show_landmark_points=show_points,
        group_styles={
            "eyes": GroupStyle(
                enabled=eyes_enabled,
                color=rgb_hex_to_bgr_tuple(eyes_color_hex),
                thickness=eyes_thickness,
            ),
            "nose": GroupStyle(
                enabled=nose_enabled,
                color=rgb_hex_to_bgr_tuple(nose_color_hex),
                thickness=nose_thickness,
            ),
            "mouth": GroupStyle(
                enabled=mouth_enabled,
                color=rgb_hex_to_bgr_tuple(mouth_color_hex),
                thickness=mouth_thickness,
            ),
            "neck": GroupStyle(
                enabled=neck_enabled,
                color=rgb_hex_to_bgr_tuple(neck_color_hex),
                thickness=neck_thickness,
            ),
        },
        eye_guideline_mode=eye_mode_value,  # horizontal | diagonal | both
        show_eye_proportion_line=eye_proportion_line_enabled,
        show_eye_proportion_labels=eye_proportion_labels_enabled,
        eye_proportion_thickness=eye_proportion_thickness,
        eye_proportion_label_size=eye_proportion_label_size,
        eye_proportion_color=rgb_hex_to_bgr_tuple(eye_proportion_color_hex),
        smooth_outline_mode=smooth_outline_mode,
        outline_smoothing_samples=outline_smoothing_samples,
        outline_alpha=outline_alpha,
    )

    try:
        points = st.session_state.generator.detect_landmarks(image_bgr)
        feature_groups = st.session_state.generator.detect_feature_groups(image_bgr)
    except (KeyError, AttributeError):
        # Session may hold an older detector instance after code updates.
        st.session_state.generator = FaceOverlayGenerator()
        points = st.session_state.generator.detect_landmarks(image_bgr)
        feature_groups = st.session_state.generator.detect_feature_groups(image_bgr)

    try:
        if use_step_guidance:
            output_bgr = render_step_guidance(
                image_bgr, points, config, st.session_state.step_index, feature_groups=feature_groups
            )
        else:
            output_bgr = st.session_state.generator.render(image_bgr, points, config)
        output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    except (ValueError, KeyError) as err:
        st.error(str(err))
        st.stop()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Original")
        st.image(image_np, use_container_width=True)
    with col_right:
        st.subheader("Overlay Output")
        st.image(output_rgb, use_container_width=True)

    if use_step_guidance:
        st.caption(STEP_TITLES[st.session_state.step_index])
        nav_col1, nav_col2, nav_col3 = st.columns([1, 1, 3])
        with nav_col1:
            if st.button("Previous step", use_container_width=True, key="step_prev_bottom"):
                st.session_state.step_index = max(0, st.session_state.step_index - 1)
                st.rerun()
        with nav_col2:
            if st.button("Next step", use_container_width=True, key="step_next_bottom"):
                st.session_state.step_index = min(len(STEP_TITLES) - 1, st.session_state.step_index + 1)
                st.rerun()
        with nav_col3:
            selected = st.selectbox(
                "Current step",
                options=list(range(len(STEP_TITLES))),
                index=st.session_state.step_index,
                format_func=lambda i: STEP_TITLES[i],
                key="step_select_bottom",
            )
            if selected != st.session_state.step_index:
                st.session_state.step_index = selected
                st.rerun()

    with st.expander("Landmark groups used (MediaPipe indices)", expanded=False):
        for feature_name, info in LANDMARK_GROUPS.items():
            st.markdown(f"- **{feature_name}**: `{info.indices}`")
            st.caption(info.rationale)

    output_pil = Image.fromarray(output_rgb)
    buffer = io.BytesIO()
    output_pil.save(buffer, format="PNG")
    st.download_button(
        label="Download overlay image",
        data=buffer.getvalue(),
        file_name="portrait_overlay.png",
        mime="image/png",
    )
else:
    st.info("Upload a portrait image to begin.")
