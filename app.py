"""
Handwritten Character Recognition — Streamlit App
===================================================
A beautiful, interactive web UI for recognising handwritten
characters (A-Z, 0-9) using a trained CNN model.

Run:  streamlit run app.py
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# ─── Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS for Attractive UI ────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* ── Header ── */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .main-header h1 {
        font-family: 'Inter', sans-serif;
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5, #00d2ff);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmer 3s linear infinite;
    }
    @keyframes shimmer {
        to { background-position: 200% center; }
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1.05rem;
        margin-top: -0.5rem;
    }

    /* ── Glass Card ── */
    .glass-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        margin-bottom: 1rem;
    }
    .glass-card h3 {
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
        margin-bottom: 0.8rem;
    }

    /* ── Prediction Result ── */
    .prediction-box {
        background: linear-gradient(135deg, rgba(56,189,248,0.15), rgba(99,102,241,0.15));
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 0.5rem 0;
    }
    .prediction-char {
        font-size: 5rem;
        font-weight: 700;
        color: #38bdf8;
        line-height: 1.1;
        text-shadow: 0 0 30px rgba(56,189,248,0.4);
    }
    .prediction-label {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }

    /* ── Confidence Bars ── */
    .conf-row {
        display: flex;
        align-items: center;
        margin: 0.6rem 0;
        gap: 0.8rem;
    }
    .conf-label {
        width: 30px;
        font-size: 1.2rem;
        font-weight: 600;
        color: #e2e8f0;
        text-align: center;
    }
    .conf-bar-bg {
        flex: 1;
        height: 28px;
        background: rgba(255,255,255,0.08);
        border-radius: 14px;
        overflow: hidden;
    }
    .conf-bar {
        height: 100%;
        border-radius: 14px;
        display: flex;
        align-items: center;
        padding-left: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #fff;
        transition: width 0.5s ease;
    }
    .conf-1 { background: linear-gradient(90deg, #6366f1, #38bdf8); }
    .conf-2 { background: linear-gradient(90deg, #8b5cf6, #a78bfa); }
    .conf-3 { background: linear-gradient(90deg, #ec4899, #f472b6); }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #38bdf8;
    }

    /* ── Info Badges ── */
    .badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
        margin: 0.2rem;
    }
    .badge-blue  { background: rgba(56,189,248,0.15); color: #38bdf8; border: 1px solid rgba(56,189,248,0.3); }
    .badge-green { background: rgba(52,211,153,0.15); color: #34d399; border: 1px solid rgba(52,211,153,0.3); }
    .badge-purple{ background: rgba(167,139,250,0.15); color: #a78bfa; border: 1px solid rgba(167,139,250,0.3); }

    /* ── Metric Card ── */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }

    /* ── Canvas Area ── */
    .canvas-wrapper {
        background: rgba(255,255,255,0.04);
        border: 2px solid rgba(99,102,241,0.3);
        border-radius: 16px;
        padding: 1rem;
        display: flex;
        justify-content: center;
    }

    /* ── Instruction Steps ── */
    .step {
        display: flex;
        align-items: flex-start;
        gap: 0.8rem;
        margin: 0.7rem 0;
    }
    .step-num {
        width: 28px;
        height: 28px;
        min-width: 28px;
        background: linear-gradient(135deg, #6366f1, #38bdf8);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.8rem;
        font-weight: 700;
        color: #fff;
    }
    .step-text { color: #cbd5e1; font-size: 0.9rem; line-height: 1.6; }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #4a5568;
        padding: 2rem 0 1rem 0;
        font-size: 0.8rem;
    }
    .footer a { color: #6366f1; text-decoration: none; }
</style>
""", unsafe_allow_html=True)


# ─── Constants ───────────────────────────────────────────────────────
CLASS_LABELS = [
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    '0','1','2','3','4','5','6','7','8','9',
]
NUM_CLASSES = 36
MODEL_PATH = "models/best_val_loss_model.h5"


# ─── Model Loading (cached) ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Build CNN architecture and load pre-trained weights."""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (5, 5), input_shape=(28, 28, 1), activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (5, 5), activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.load_weights(MODEL_PATH)
    return model


def predict_character(model, image_array):
    """
    Process a drawn image and return top-3 predictions.

    Parameters
    ----------
    model : tf.keras.Model
    image_array : np.ndarray – RGBA canvas image (H, W, 4)

    Returns
    -------
    list of (label, confidence) tuples, sorted by confidence desc
    """
    # Convert RGBA → Grayscale
    if image_array.shape[-1] == 4:
        # Canvas has black strokes on white bg; convert to grayscale
        gray = cv2.cvtColor(image_array.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    else:
        gray = cv2.cvtColor(image_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Invert so strokes are white on black (matching training data)
    gray = cv2.bitwise_not(gray)

    # Find bounding box of the drawn content
    coords = cv2.findNonZero(gray)
    if coords is None:
        return []

    x, y, w, h = cv2.boundingRect(coords)

    # Crop and add padding
    pad = 30
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(gray.shape[1], x + w + pad)
    y2 = min(gray.shape[0], y + h + pad)
    cropped = gray[y1:y2, x1:x2]

    # Resize to 28x28
    resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalise to [0, 1] and reshape for model
    normalised = resized.astype("float32") / 255.0
    input_img = normalised.reshape(1, 28, 28, 1)

    # Predict
    prediction = model.predict(input_img, verbose=0)[0]

    # Top 3
    top_indices = prediction.argsort()[-3:][::-1]
    results = []
    for idx in top_indices:
        conf = float(prediction[idx])
        if conf > 0.001:
            results.append((CLASS_LABELS[idx], conf))

    return results


# ─── Load Model ──────────────────────────────────────────────────────
with st.spinner("Loading CNN model..."):
    model = load_model()


# ─── Header ──────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>✍️ Handwritten Character Recognition</h1>
    <p>Draw a character on the canvas and watch AI recognise it in real time</p>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    stroke_width = st.slider("Brush Size", 8, 35, 18, help="Adjust the thickness of your drawing stroke")
    stroke_color = st.color_picker("Stroke Color", "#000000")
    bg_color = "#FFFFFF"

    st.markdown("---")

    st.markdown("## 📖 How to Use")
    st.markdown("""
    <div class="step">
        <div class="step-num">1</div>
        <div class="step-text">Draw any letter (A-Z) or digit (0-9) on the canvas</div>
    </div>
    <div class="step">
        <div class="step-num">2</div>
        <div class="step-text">Click <b>Predict</b> to see the AI's prediction</div>
    </div>
    <div class="step">
        <div class="step-num">3</div>
        <div class="step-text">View the top 3 predictions with confidence scores</div>
    </div>
    <div class="step">
        <div class="step-num">4</div>
        <div class="step-text">Click the 🗑️ icon on canvas to clear and try again</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## 🧠 Model Info")
    st.markdown("""
    <span class="badge badge-blue">CNN Architecture</span>
    <span class="badge badge-green">99.04% Accuracy</span>
    <span class="badge badge-purple">36 Classes</span>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## 📊 Architecture")
    st.markdown("""
    <div style="color: #94a3b8; font-size: 0.85rem; line-height: 1.8;">
        Conv2D(32, 5×5) → BN → ReLU<br>
        Conv2D(32, 5×5) → BN → ReLU<br>
        MaxPool(2×2) → Dropout(0.25)<br>
        BN → Flatten<br>
        Dense(256) → ReLU<br>
        Dense(36) → Softmax
    </div>
    """, unsafe_allow_html=True)


# ─── Main Layout ─────────────────────────────────────────────────────
col_canvas, col_spacer, col_results = st.columns([5, 0.5, 4])

with col_canvas:
    st.markdown('<div class="glass-card"><h3>🎨 Drawing Canvas</h3>', unsafe_allow_html=True)

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_color=bg_color,
        height=380,
        width=380,
        drawing_mode="freedraw",
        key="canvas",
        display_toolbar=True,
    )

    st.markdown('</div>', unsafe_allow_html=True)

    # Predict button
    predict_btn = st.button("🔍  Predict Character", use_container_width=True, type="primary")

with col_results:
    st.markdown('<div class="glass-card"><h3>📊 Prediction Results</h3>', unsafe_allow_html=True)

    if predict_btn and canvas_result.image_data is not None:
        image_data = canvas_result.image_data

        # Check if canvas has any drawing
        alpha_channel = image_data[:, :, 3] if image_data.shape[-1] == 4 else None
        gray_check = cv2.cvtColor(image_data.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
        has_drawing = np.any(gray_check < 250)

        if has_drawing:
            results = predict_character(model, image_data)

            if results:
                best_label, best_conf = results[0]

                # Main prediction
                st.markdown(f"""
                <div class="prediction-box">
                    <div class="prediction-char">{best_label}</div>
                    <div class="prediction-label">Predicted Character &nbsp;|&nbsp; {best_conf*100:.1f}% confidence</div>
                </div>
                """, unsafe_allow_html=True)

                # Top 3 confidence bars
                st.markdown("<br>", unsafe_allow_html=True)
                bar_classes = ["conf-1", "conf-2", "conf-3"]

                for i, (label, conf) in enumerate(results):
                    pct = conf * 100
                    st.markdown(f"""
                    <div class="conf-row">
                        <div class="conf-label">{label}</div>
                        <div class="conf-bar-bg">
                            <div class="conf-bar {bar_classes[i]}" style="width: {max(pct, 5):.1f}%;">
                                {pct:.1f}%
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("Could not detect a character. Please draw more clearly.")
        else:
            st.info("Please draw a character on the canvas first.")

    elif predict_btn:
        st.info("Please draw a character on the canvas first.")
    else:
        # Default state
        st.markdown("""
        <div class="prediction-box">
            <div class="prediction-char" style="color: #4a5568;">?</div>
            <div class="prediction-label">Draw a character and click Predict</div>
        </div>
        <br>
        <div style="text-align:center; color: #64748b; font-size: 0.9rem;">
            Waiting for input...
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─── Model Stats Section ────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)

stat_cols = st.columns(4)
stats = [
    ("36", "Character Classes", "A-Z + 0-9"),
    ("99.04%", "Test Accuracy", "On 88,490 samples"),
    ("855K", "Parameters", "Trainable weights"),
    ("442K", "Training Samples", "Letters + Digits"),
]

for col, (value, label, sublabel) in zip(stat_cols, stats):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            <div style="color:#64748b; font-size:0.7rem; margin-top:0.2rem;">{sublabel}</div>
        </div>
        """, unsafe_allow_html=True)


# ─── Upload Image Section ───────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="glass-card"><h3>📁 Or Upload an Image</h3>', unsafe_allow_html=True)

upload_col1, upload_col2 = st.columns([1, 1])

with upload_col1:
    uploaded_file = st.file_uploader(
        "Upload a handwritten character image",
        type=["png", "jpg", "jpeg", "bmp"],
        help="Upload a clear image of a single handwritten character"
    )

with upload_col2:
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGBA")
        img_array = np.array(image)

        # Display uploaded image
        st.image(image, caption="Uploaded Image", width=200)

        # Convert to proper format for prediction
        gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        # Invert if background is white
        if np.mean(gray) > 127:
            gray = cv2.bitwise_not(gray)

        # Find content and crop
        coords = cv2.findNonZero(gray)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            pad = 20
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
            cropped = gray[y1:y2, x1:x2]

            resized = cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)
            normalised = resized.astype("float32") / 255.0
            input_img = normalised.reshape(1, 28, 28, 1)

            prediction = model.predict(input_img, verbose=0)[0]
            top_indices = prediction.argsort()[-3:][::-1]

            st.markdown("**Top Predictions:**")
            for idx in top_indices:
                conf = prediction[idx]
                if conf > 0.001:
                    st.markdown(f"""
                    <div class="conf-row">
                        <div class="conf-label">{CLASS_LABELS[idx]}</div>
                        <div class="conf-bar-bg">
                            <div class="conf-bar conf-1" style="width: {max(conf*100, 5):.1f}%;">{conf*100:.1f}%</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("Could not detect a character in the uploaded image.")

st.markdown('</div>', unsafe_allow_html=True)


# ─── Footer ──────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ using <a>TensorFlow</a> &amp; <a>Streamlit</a> &nbsp;|&nbsp;
    CNN Model — 99.04% Accuracy on 36 Character Classes
</div>
""", unsafe_allow_html=True)
