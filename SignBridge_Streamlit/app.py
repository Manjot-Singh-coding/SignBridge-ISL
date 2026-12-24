import os
import asyncio
import tempfile
import joblib
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
import edge_tts
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Configuration ---
CNN_MODEL_PATH = "/content/drive/MyDrive/SignBridge/Module1_Sign_to_Text/models_36class/signbridge_mobilenetv2_36_finetuned.keras"
RF_MODEL_PATH  = "/content/drive/MyDrive/SignBridge/Module1_Sign_to_Text/models_36class/signbridge_landmark_model.joblib"
TASK_PATH      = "/content/drive/MyDrive/SignBridge/SignBridge_Streamlit/hand_landmarker.task"
DATASET_DIR    = "/content/drive/MyDrive/SignBridge/Module1_Sign_to_Text/dataset_36class_rebuilt/train"
CLASS_NAMES    = [str(i) for i in range(10)] + [chr(c) for c in range(ord('A'), ord('Z') + 1)]
CONFIDENCE_THRESHOLD = 55.0

st.set_page_config(page_title="SignBridge - ISL Assistant", layout="wide")

# --- Cached Model Loaders ---
@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)

@st.cache_resource
def load_rf_model():
    bundle = joblib.load(RF_MODEL_PATH)
    return bundle["model"], bundle["class_names"]

@st.cache_resource
def load_hand_detector():
    base_options = python.BaseOptions(model_asset_path=TASK_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.3
    )
    return vision.HandLandmarker.create_from_options(options)

@st.cache_resource
def load_qwen():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto"
    )
    return tokenizer, model

# --- Inference Helpers ---
def normalize_hand(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    coords -= coords[0].copy()
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten()

def predict_cnn(image: Image.Image):
    model = load_cnn_model()
    img = image.convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    return CLASS_NAMES[idx], float(preds[idx]) * 100.0

def predict_landmarks(image: Image.Image):
    detector = load_hand_detector()
    rgb_np = np.array(image.convert("RGB"), dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_np)
    mp_result = detector.detect(mp_image)

    if not mp_result.hand_landmarks:
        return None, 0.0, 0

    hands = sorted(mp_result.hand_landmarks, key=lambda h: h[0].x)
    feat1 = normalize_hand(hands[0])
    feat2 = normalize_hand(hands[1]) if len(hands) > 1 else np.zeros(63, dtype=np.float32)
    features = np.concatenate([feat1, feat2]).reshape(1, -1)

    rf_model, rf_classes = load_rf_model()
    probs = rf_model.predict_proba(features)[0]
    idx = int(np.argmax(probs))
    return rf_classes[idx], float(probs[idx]) * 100.0, len(hands)

def predict_sign(image: Image.Image, engine_mode: str = "Hybrid (Auto Fallback)"):
    if engine_mode == "MobileNetV2 (CNN Only)":
        label, conf = predict_cnn(image)
        return label, conf, "MobileNetV2 (CNN)", None

    if engine_mode == "MediaPipe + Random Forest":
        label, conf, hands = predict_landmarks(image)
        if label is None:
            return None, 0.0, "MediaPipe + Random Forest (No hands detected)", 0
        return label, conf, "MediaPipe + Random Forest", hands

    # Hybrid (Auto Fallback): try MediaPipe + RF first, fall back to CNN if no hands detected
    label, conf, hands = predict_landmarks(image)
    if label is not None:
        return label, conf, "MediaPipe + Random Forest (Primary)", hands

    cnn_label, cnn_conf = predict_cnn(image)
    return cnn_label, cnn_conf, "MobileNetV2 (Fallback — no hands detected)", 0

async def generate_speech(text: str, output_path: str):
    communicate = edge_tts.Communicate(text, voice="en-IN-NeerjaNeural")
    await communicate.save(output_path)

# --- Sidebar Navigation ---
st.sidebar.title("SignBridge")
page = st.sidebar.radio(
    "Select Module",
    ["Home", "1. Sign-to-Text", "2. Sign-to-Speech", "3. Text-to-Sign", "4. Learning Module (AI Tutor)"]
)

st.sidebar.divider()
engine_mode = st.sidebar.selectbox(
    "Recognition Engine",
    ["Hybrid (Auto Fallback)", "MediaPipe + Random Forest", "MobileNetV2 (CNN Only)"]
)
threshold = st.sidebar.slider("Confidence Threshold (%)", 30, 95, int(CONFIDENCE_THRESHOLD))

# --- Pages ---
if page == "Home":
    st.title("SignBridge: AI-Powered ISL Communication Assistant")
    st.write("Use the sidebar to switch between the four integrated modules:")
    st.markdown("""
    - **Sign-to-Text:** Hybrid recognition using MediaPipe + Random Forest with automatic MobileNetV2 fallback.
    - **Sign-to-Speech:** Converts confident ISL sign predictions into spoken audio using Indian neural voices.
    - **Text-to-Sign:** Type any word or number to view its corresponding ISL sign sequence.
    - **Learning Module:** Ask the Qwen AI tutor questions about Indian Sign Language.
    """)

elif page == "1. Sign-to-Text":
    st.header("Module 1: Sign-to-Text (Hybrid Engine)")
    uploaded = st.file_uploader("Upload an ISL sign image", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, width=250)
        with st.spinner("Recognizing sign..."):
            label, conf, engine_used, hands = predict_sign(img, engine_mode)

        st.caption(f"Engine: **{engine_used}**" + (f" | Hands detected: **{hands}**" if hands is not None else ""))

        if label is None:
            st.error("No hands detected. Switch to Hybrid or MobileNetV2 mode, or upload a clearer image.")
        elif conf < threshold:
            st.warning(f"Uncertain sign (closest guess: **{label}** at {conf:.2f}%). Please retake with clearer hand positioning or lighting.")
        else:
            st.success(f"Predicted Sign: **{label}** ({conf:.2f}% confidence)")

elif page == "2. Sign-to-Speech":
    st.header("Module 2: Sign-to-Speech (Hybrid Engine)")
    uploaded = st.file_uploader("Upload an ISL sign image", type=["jpg", "jpeg", "png"], key="s2s")
    if uploaded:
        img = Image
