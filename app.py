"""Interactive Streamlit demo for Dog Emotion Classification (PyTorch).

Usage:
    streamlit run app.py
"""

from __future__ import annotations

# Configure Drive-D caches and temp directories before heavy imports.
import src  # noqa: F401
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src import config
from src.dataset import build_transforms
from src.evaluate import GradCAM, overlay_gradcam
from src.models import get_gradcam_target_layer, load_model_for_inference
from src.utils import get_device

st.set_page_config(page_title="Dog Emotion Classifier", layout="wide")
st.title("Dog Emotion Classification (PyTorch)")
st.caption("Compare predictions and Grad-CAM attention maps across trained models.")


@st.cache_resource
def load_available_models():
    device = get_device()
    candidates = [
        ("Fused EfficientNetB0 + ResNet50", "fused_efficientnet_resnet"),
        ("ResNet50", "resnet50"),
        ("EfficientNetB0", "efficientnet_b0"),
        ("DenseNet121", "densenet121"),
        ("MobileNetV2", "mobilenet_v2"),
        ("VGG16", "vgg16"),
        ("Baseline CNN", "baseline_cnn"),
    ]
    loaded = {}
    for label, key in candidates:
        ckpt = config.MODELS_DIR / f"{key}.pt"
        if ckpt.exists():
            loaded[label] = (
                key,
                load_model_for_inference(key, ckpt, len(config.CLASSES), device),
            )
    return loaded, device


models_map, device = load_available_models()
if not models_map:
    st.warning(
        "No trained checkpoints found in `models/`. Run the training scripts first "
        "(`train_baseline.py`, `benchmark.py`, `ensemble.py`)."
    )
    st.stop()

selected_label = st.sidebar.selectbox("Model for Grad-CAM", list(models_map.keys()))
uploaded = st.file_uploader("Upload a dog photo", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    rgb = Image.open(uploaded).convert("RGB")
    rgb_resized = np.asarray(rgb.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
    _, eval_tf = build_transforms(config.IMAGE_SIZE)
    tensor = eval_tf(rgb).unsqueeze(0).to(device)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Image")
        st.image(rgb, use_container_width=True)

    # Grad-CAM for selected model
    sel_key, sel_model = models_map[selected_label]
    cam_engine = GradCAM(sel_model, get_gradcam_target_layer(sel_model, sel_key))
    try:
        cam, pred_idx, conf = cam_engine.generate(tensor)
    finally:
        cam_engine.close()

    with col2:
        st.subheader(f"Grad-CAM — {selected_label}")
        st.image(overlay_gradcam(rgb_resized, cam), use_container_width=True)
        st.metric("Predicted Emotion", config.CLASSES[pred_idx].capitalize(), f"{conf*100:.1f}% confidence")

    # Probability table across all loaded models
    st.subheader("Model Comparison")
    rows = []
    with torch.no_grad():
        for label, (_, model) in models_map.items():
            probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
            row = {"Model": label, "Top Prediction": config.CLASSES[int(np.argmax(probs))].capitalize()}
            for cls, p in zip(config.CLASSES, probs):
                row[cls.capitalize()] = f"{p*100:.1f}%"
            rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
