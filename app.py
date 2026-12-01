import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")

IMG_SIZE = (224, 224)

DEFAULT_CLASS_NAMES = [
    "Brinjal_Fruit_Cracking",
    "Healthy",
    "Phomopsis_Blight",
    "Shoot_and_Fruit_Borer",
    "Wet_Rot",
]

CLASS_DISPLAY_NAMES = {
    "Brinjal_Fruit_Cracking": "Brinjal Fruit Cracking",
    "Healthy": "Healthy",
    "Phomopsis_Blight": "Phomopsis Blight",
    "Shoot_and_Fruit_Borer": "Shoot and Fruit Borer",
    "Wet_Rot": "Wet Rot",
}

CLASS_DESCRIPTIONS = {
    "Healthy": "No visible disease or pest damage detected on the brinjal fruit/plant.",
    "Wet_Rot": "Soft, water-soaked decay often caused by fungal or bacterial rot under humid conditions.",
    "Phomopsis_Blight": "Fungal infection causing sunken, circular brown-to-black lesions with concentric rings.",
    "Shoot_and_Fruit_Borer": "Pest damage characterized by bore holes and internal tunneling in shoots or fruit.",
    "Brinjal_Fruit_Cracking": "Physical splitting or cracking of the fruit skin, often due to moisture fluctuations.",
}

PREFERRED_MODEL_ORDER = ["ResNet50", "EfficientNetB0", "MobileNetV2", "DenseNet121"]


def get_class_names():
    """Return sorted class names from the train directory or default fallback."""
    if os.path.isdir(TRAIN_DIR):
        dirs = sorted(entry.name for entry in os.scandir(TRAIN_DIR) if entry.is_dir())
        if dirs:
            return dirs
    return list(DEFAULT_CLASS_NAMES)


def format_class_name(raw_name):
    """Convert raw folder class label into a readable display label."""
    return CLASS_DISPLAY_NAMES.get(raw_name, raw_name.replace("_", " "))


def discover_models(models_dir=SAVED_MODELS_DIR):
    """Discover saved .keras models and return them in a stable display order."""
    if not os.path.isdir(models_dir):
        return {}

    found = {}
    for entry in os.scandir(models_dir):
        if entry.is_file() and entry.name.endswith(".keras"):
            display_name = entry.name[:-6]
            if display_name.endswith("_best"):
                display_name = display_name[:-5]
            found[display_name] = entry.path

    ordered = {}
    for name in PREFERRED_MODEL_ORDER:
        if name in found:
            ordered[name] = found.pop(name)
    for name in sorted(found):
        ordered[name] = found[name]
    return ordered


@st.cache_resource(show_spinner=False)
def load_keras_model(model_path):
    """Load and cache a saved Keras model for inference."""
    return tf.keras.models.load_model(model_path, compile=False)


def prepare_image(image):
    """Normalize EXIF orientation, convert to RGB, resize to 224x224, and batch."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict_with_model(model, img_batch, use_tta=True):
    """Run single-model inference with optional horizontal-flip Test-Time Augmentation."""
    preds_orig = model.predict(img_batch, verbose=0)[0]
    if not use_tta:
        return preds_orig
    flipped = np.flip(img_batch, axis=2)
    preds_flip = model.predict(flipped, verbose=0)[0]
    return (preds_orig + preds_flip) / 2.0


def run_inference(model_paths, img_batch, class_names, use_tta=True):
    """Run inference across all selected models and return individual + ensemble results."""
    per_model_results = []
    prob_stack = []

    for model_name, model_path in model_paths.items():
        model = load_keras_model(model_path)
        probs = predict_with_model(model, img_batch, use_tta=use_tta)
        top_idx = int(np.argmax(probs))
        raw_label = class_names[top_idx]
        per_model_results.append(
            {
                "model": model_name,
                "raw_label": raw_label,
                "label": format_class_name(raw_label),
                "confidence": float(probs[top_idx]),
                "probabilities": probs,
            }
        )
        prob_stack.append(probs)

    ensemble_probs = np.mean(prob_stack, axis=0)
    ens_idx = int(np.argmax(ensemble_probs))
    ens_raw = class_names[ens_idx]
    ensemble_result = {
        "raw_label": ens_raw,
        "label": format_class_name(ens_raw),
        "confidence": float(ensemble_probs[ens_idx]),
        "probabilities": ensemble_probs,
    }
    return per_model_results, ensemble_result


def list_sample_images(test_dir=TEST_DIR):
    """Collect a few sample test image paths grouped by class for quick demos."""
    samples = {}
    if not os.path.isdir(test_dir):
        return samples
    for cls_dir in sorted(os.scandir(test_dir), key=lambda e: e.name):
        if not cls_dir.is_dir():
            continue
        files = sorted(
            e.path
            for e in os.scandir(cls_dir.path)
            if e.is_file() and e.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        )
        if files:
            samples[f"{format_class_name(cls_dir.name)} ({os.path.basename(files[0])})"] = (
                files[0]
            )
    return samples


def inject_styles():
    """Apply clean card and badge styling to the Streamlit page."""
    st.markdown(
        """
        <style>
        .result-card {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.75rem;
            background-color: rgba(255, 255, 255, 0.03);
        }
        .consensus-card {
            border: 1px solid rgba(76, 175, 80, 0.45);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-top: 0.75rem;
            background-color: rgba(76, 175, 80, 0.08);
        }
        .disease-card {
            border: 1px solid rgba(255, 152, 0, 0.5);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-top: 0.75rem;
            background-color: rgba(255, 152, 0, 0.08);
        }
        .badge-healthy {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background-color: rgba(46, 125, 50, 0.18);
            color: #4caf50;
        }
        .badge-disease {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background-color: rgba(239, 108, 0, 0.18);
            color: #ff9800;
        }
        .model-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .confidence-text {
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0.25rem 0 0.45rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_model_card(res, class_names):
    """Render an individual model prediction card with probability breakdown."""
    is_healthy = res["raw_label"] == "Healthy"
    badge_class = "badge-healthy" if is_healthy else "badge-disease"
    pct = res["confidence"] * 100.0

    st.markdown(
        f"""
        <div class="result-card">
            <div class="model-title">{res["model"]}</div>
            <span class="{badge_class}">{res["label"]}</span>
            <div class="confidence-text">{pct:.2f}% confidence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(res["confidence"], 0.0), 1.0))

    with st.expander(f"{res['model']} — all class scores"):
        prob_df = pd.DataFrame(
            {
                "Class": [format_class_name(c) for c in class_names],
                "Confidence (%)": [float(p) * 100.0 for p in res["probabilities"]],
            }
        ).sort_values("Confidence (%)", ascending=False)
        st.dataframe(
            prob_df.style.format({"Confidence (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )


def main():
    st.set_page_config(
        page_title="Brinjal Disease Classifier",
        page_icon="🍆",
        layout="wide",
    )
    inject_styles()

    st.title("🍆 Brinjal (Eggplant) Disease Classification")
    st.caption(
        "Upload a brinjal image to run multi-model inference across your trained neural networks and compare individual predictions and confidence scores."
    )

    class_names = get_class_names()
    available_models = discover_models(SAVED_MODELS_DIR)

    if not available_models:
        st.error(
            f"No saved `.keras` models found in `{SAVED_MODELS_DIR}`. Train models first using `ml model.py`."
        )
        return

    with st.sidebar:
        st.header("Inference Settings")
        selected_names = st.multiselect(
            "Models to run",
            options=list(available_models.keys()),
            default=list(available_models.keys()),
        )
        use_tta = st.toggle(
            "Use Test-Time Augmentation (TTA)",
            value=True,
            help="Averages predictions from the original image and its horizontal flip.",
        )

        st.divider()
        st.subheader("Saved Models Detected")
        for name, path in available_models.items():
            size_mb = os.path.getsize(path) / (1024 * 1024)
            st.caption(f"• **{name}** ({size_mb:.1f} MB)")

    if not selected_names:
        st.warning("Select at least one model in the sidebar to run predictions.")
        return

    selected_models = {name: available_models[name] for name in selected_names}

    upload_tab, sample_tab = st.tabs(["Upload Image", "Try a Sample from Test Set"])
    image = None
    image_source_label = ""

    with upload_tab:
        uploaded = st.file_uploader(
            "Choose a brinjal image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            image = Image.open(uploaded)
            image_source_label = uploaded.name

    with sample_tab:
        samples = list_sample_images(TEST_DIR)
        if not samples:
            st.info("No local test images found.")
        else:
            choice = st.selectbox(
                "Pick a test sample",
                options=["-- Select a sample --"] + list(samples.keys()),
            )
            if choice != "-- Select a sample --" and image is None:
                image = Image.open(samples[choice])
                image_source_label = choice

    if image is None:
        st.info("Upload a brinjal image above (or choose a test sample) to run inference.")
        return

    img_batch = prepare_image(image)
    with st.spinner(f"Running inference across {len(selected_models)} model(s)..."):
        per_model_results, ensemble_result = run_inference(
            selected_models, img_batch, class_names, use_tta=use_tta
        )

    left_col, right_col = st.columns([1, 1.8], gap="large")

    with left_col:
        st.subheader("Input Image")
        st.image(
            ImageOps.exif_transpose(image),
            caption=f"{image_source_label} ({image.width}×{image.height})",
            use_container_width=True,
        )

        agree_count = sum(
            1
            for r in per_model_results
            if r["raw_label"] == ensemble_result["raw_label"]
        )
        card_cls = (
            "consensus-card"
            if ensemble_result["raw_label"] == "Healthy"
            else "disease-card"
        )
        badge_cls = (
            "badge-healthy"
            if ensemble_result["raw_label"] == "Healthy"
            else "badge-disease"
        )
        desc = CLASS_DESCRIPTIONS.get(ensemble_result["raw_label"], "")
        st.markdown(
            f"""
            <div class="{card_cls}">
                <div class="model-title">Ensemble Consensus ({agree_count}/{len(per_model_results)} models agree)</div>
                <span class="{badge_cls}">{ensemble_result["label"]}</span>
                <div class="confidence-text">{ensemble_result["confidence"] * 100:.2f}% average confidence</div>
                <div style="font-size: 0.9rem; opacity: 0.88;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.subheader("Individual Model Predictions")
        cols = st.columns(2)
        for idx, res in enumerate(per_model_results):
            with cols[idx % 2]:
                render_model_card(res, class_names)

    st.divider()
    st.subheader("Side-by-Side Comparison")

    summary_df = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Prediction": r["label"],
                "Confidence (%)": round(r["confidence"] * 100.0, 2),
            }
            for r in per_model_results
        ]
        + [
            {
                "Model": "Ensemble (Mean)",
                "Prediction": ensemble_result["label"],
                "Confidence (%)": round(ensemble_result["confidence"] * 100.0, 2),
            }
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    prob_matrix = pd.DataFrame(
        {r["model"]: r["probabilities"] * 100.0 for r in per_model_results},
        index=[format_class_name(c) for c in class_names],
    )
    st.caption("Class probability comparison across models (%)")
    st.bar_chart(prob_matrix)


if __name__ == "__main__":
    main()
