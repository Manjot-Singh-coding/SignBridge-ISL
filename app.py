import asyncio
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageEnhance
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional / heavy AI dependencies imported safely so individual tabs degrade gracefully
try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    mp = None
    mp_python = None
    mp_vision = None

try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    torch = None
    AutoModelForCausalLM = None
    AutoTokenizer = None

# ==============================================================================
# PAGE CONFIG & DEFAULT CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="SignBridge — Multimodal ISL AI Suite",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_BASE_DIR = os.environ.get(
    "SIGNBRIDGE_BASE_DIR", "C:/Users/DELL/SignBridge"
)
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
DEFAULT_STATIC_CLASSES = [str(i) for i in range(10)] + [
    chr(c) for c in range(ord("A"), ord("Z") + 1)
]

EDGE_VOICES = {
    "English (India) — Neerja (Female)": "en-IN-NeerjaNeural",
    "English (India) — Prabhat (Male)": "en-IN-PrabhatNeural",
    "Hindi (India) — Swara (Female)": "hi-IN-SwaraNeural",
    "Hindi (India) — Madhur (Male)": "hi-IN-MadhurNeural",
    "English (US) — Aria (Female)": "en-US-AriaNeural",
}

# ==============================================================================
# FEATURE #4 — CURATED ISL KNOWLEDGE BASE FOR TF-IDF RAG TUTOR
# ==============================================================================
ISL_KNOWLEDGE_BASE = [
    {
        "title": "ISL Word Order & Syntax (SOV Structure)",
        "category": "Grammar",
        "content": (
            "Indian Sign Language (ISL) primarily follows a Subject-Object-Verb (SOV) word order, "
            "similar to Hindi, Tamil, and other Indian spoken languages, rather than English's SVO order. "
            "For example, the English sentence 'I eat an apple' is signed as 'I APPLE EAT'. "
            "Time markers such as YESTERDAY, TODAY, or TOMORROW are usually placed at the beginning of a sentence."
        ),
    },
    {
        "title": "WH-Questions in Indian Sign Language",
        "category": "Grammar",
        "content": (
            "In ISL, WH-question words (WHAT, WHERE, WHO, WHEN, WHY, HOW) consistently appear at the "
            "end of the sentence rather than the start. For example, 'What is your name?' is signed as "
            "'YOUR NAME WHAT?' accompanied by specific non-manual markers such as furrowed eyebrows and a slight head tilt."
        ),
    },
    {
        "title": "Negation & Non-Manual Markers (NMFs)",
        "category": "Grammar",
        "content": (
            "Negation signs like NOT, NO, or NEVER typically occur at the end of an ISL clause "
            "(e.g., 'I WATER DRINK NOT' for 'I do not drink water'). Non-manual markers (NMFs)—including "
            "facial expressions, eyebrow raises, head shakes, eye gaze, and shoulder shifts—carry essential "
            "grammatical meaning and distinguish statements, yes/no questions, and intensity."
        ),
    },
    {
        "title": "ISL Fingerspelling Alphabet (Two-Handed System)",
        "category": "Fingerspelling",
        "content": (
            "Unlike American Sign Language (ASL), which uses a one-handed manual alphabet, Indian Sign Language "
            "uses a predominantly two-handed fingerspelling system derived historically from British Sign Language (BSL), "
            "adapted for Indian usage. Fingerspelling is mainly used for proper nouns, names, technical terms, "
            "and words that do not have an established dynamic sign."
        ),
    },
    {
        "title": "Regional Variations in ISL (INCLUDE vs. ISLRTC)",
        "category": "Sociolinguistics",
        "content": (
            "Indian Sign Language exhibits natural regional lexical variation across major hubs such as "
            "Chennai, New Delhi, Mumbai, Bengaluru, and Kolkata. For instance, the INCLUDE dataset (recorded "
            "in Chennai across 263 everyday words) and the ISLRTC Dictionary (New Delhi) sometimes use "
            "different handshapes or sign variants (Sign 1 vs. Sign 2) for words like Mother, Dog, Elephant, or Sorry."
        ),
    },
    {
        "title": "Deaf Culture & Communication Etiquette in India",
        "category": "Culture",
        "content": (
            "When communicating with Deaf ISL users, maintain natural eye contact—looking away breaks the "
            "conversational channel. To get attention politely, wave gently within their field of vision "
            "or lightly tap their shoulder. Avoid exaggerating mouth movements unnaturally; clear, natural "
            "expressions and unobstructed lighting on the hands and face are preferred."
        ),
    },
    {
        "title": "How SignBridge Recognizes Static & Dynamic Signs",
        "category": "System",
        "content": (
            "SignBridge uses a 36-class MobileNetV2 CNN with Test-Time Augmentation (TTA) and Log-Probability "
            "Grad-CAM for static fingerspelling (A-Z, 0-9), and a 263-class MediaPipe Skeleton BiLSTM for "
            "dynamic word videos (79.46% Top-1 / 97.08% Top-5 accuracy on INCLUDE). Best dynamic recognition "
            "occurs on waist-up clips recorded 5-7 feet from the camera in a single clean sign cycle."
        ),
    },
    {
        "title": "Pronouns, Plurals & Tense in ISL",
        "category": "Grammar",
        "content": (
            "ISL does not conjugate verbs for tense (past, present, future) the way English does. Instead, "
            "tense is established once using a temporal adverb at the start of the discourse (e.g., YESTERDAY, "
            "BEFORE, TOMORROW, FINISH). Plurals are shown through numbers, quantifiers like MANY, or sweeping "
            "pointing gestures in signing space."
        ),
    },
    {
        "title": "Common Greetings & Everyday Vocabulary in ISL",
        "category": "Vocabulary",
        "content": (
            "Basic ISL greetings include HELLO (open hand wave), GOOD MORNING (compound gesture combining GOOD "
            "and MORNING), GOOD AFTERNOON, THANK YOU, SORRY, and PLEASE. Compound signs in ISL combine two "
            "distinct root movements into a single fluid temporal cycle."
        ),
    },
    {
        "title": "Spatial Referencing & Classifiers in ISL",
        "category": "Grammar",
        "content": (
            "ISL uses 3D signing space in front of the torso to place people, objects, and locations. Once a "
            "referent is established at a spatial point, pointing back to that location acts as a pronoun. "
            "Handshape classifiers represent physical properties such as vehicles, people walking, or flat surfaces."
        ),
    },
]

# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
if "gloss_buffer" not in st.session_state:
    st.session_state.gloss_buffer = []
if "tutor_messages" not in st.session_state:
    st.session_state.tutor_messages = []
if "selected_learning_word" not in st.session_state:
    st.session_state.selected_learning_word = None
if "reconstructed_sentence" not in st.session_state:
    st.session_state.reconstructed_sentence = ""
if "last_audio_bytes" not in st.session_state:
    st.session_state.last_audio_bytes = None


# ==============================================================================
# CACHED MODEL LOADERS & UTILITY FUNCTIONS
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_static_model(model_path: str, classes_path: str):
    if tf is None or not model_path or not os.path.exists(model_path):
        return None, DEFAULT_STATIC_CLASSES
    model = tf.keras.models.load_model(model_path, compile=False)
    if classes_path and os.path.exists(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = DEFAULT_STATIC_CLASSES
    return model, class_names


@st.cache_resource(show_spinner=False)
def load_dynamic_model_and_classes(model_path: str, classes_path: str):
    if tf is None or not os.path.exists(model_path) or not os.path.exists(classes_path):
        return None, []
    model = tf.keras.models.load_model(model_path, compile=False)
    with open(classes_path, "r", encoding="utf-8") as f:
        word_classes = json.load(f)
    return model, word_classes


@st.cache_resource(show_spinner=False)
def load_mediapipe_detectors():
    if mp is None or mp_python is None or mp_vision is None:
        return None, None, None, None
    task_dir = os.path.join(tempfile.gettempdir(), "signbridge_mp_tasks")
    os.makedirs(task_dir, exist_ok=True)
    pose_path = os.path.join(task_dir, "pose_landmarker_lite.task")
    hand_path = os.path.join(task_dir, "hand_landmarker.task")

    if not os.path.exists(pose_path):
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
            pose_path,
        )
    if not os.path.exists(hand_path):
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task",
            hand_path,
        )

    pose_det = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
        )
    )
    hand_det = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
        )
    )
    return pose_det, hand_det, pose_path, hand_path


@st.cache_resource(show_spinner=False)
def load_qwen_model(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    if torch is None or AutoModelForCausalLM is None or AutoTokenizer is None:
        return None, None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model = model.to("cpu")
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner=False)
def build_rag_index():
    corpus = [
        f"{doc['title']} ({doc['category']}): {doc['content']}"
        for doc in ISL_KNOWLEDGE_BASE
    ]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix


def retrieve_rag_docs(query: str, top_k: int = 3):
    vectorizer, matrix = build_rag_index()
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_indices = np.argsort(scores)[-top_k:][::-1]
    results = []
    for idx in top_indices:
        results.append(
            {
                "title": ISL_KNOWLEDGE_BASE[idx]["title"],
                "category": ISL_KNOWLEDGE_BASE[idx]["category"],
                "content": ISL_KNOWLEDGE_BASE[idx]["content"],
                "score": float(scores[idx]),
            }
        )
    return results


def generate_with_qwen(
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    max_new_tokens: int = 180,
) -> str:
    tokenizer, model = load_qwen_model(model_name)
    if tokenizer is None or model is None:
        return ""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
        )
    output_ids = generated_ids[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()


async def _synthesize_edge_tts(text: str, voice: str, rate: str, out_path: str):
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(out_path)


def run_edge_tts(text: str, voice: str, rate_pct: int = 0) -> bytes:
    if edge_tts is None:
        raise RuntimeError("edge-tts is not installed. Run `pip install edge-tts`.")
    rate_str = f"+{rate_pct}%" if rate_pct >= 0 else f"{rate_pct}%"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        out_path = tmp.name

    def _runner():
        asyncio.run(_synthesize_edge_tts(text, voice, rate_str, out_path))

    # Execute in a dedicated thread so nested event loops (Colab/Tornado) never collide
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(_runner).result()

    with open(out_path, "rb") as af:
        audio_bytes = af.read()
    os.remove(out_path)
    return audio_bytes


# ==============================================================================
# STATIC FINGERSPELLING: PREPROCESSING, FEATURE #2 (TTA), FEATURE #3 (GRAD-CAM)
# ==============================================================================
def _get_static_input_hw(model):
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    h = shape[1] if shape[1] else 224
    w = shape[2] if shape[2] else 224
    return int(h), int(w)


def _model_has_internal_rescaling(model) -> bool:
    for layer in model.layers[:4]:
        cname = layer.__class__.__name__.lower()
        if "rescaling" in cname or "normalization" in cname:
            return True
    return False


def preprocess_static_pil(pil_img: Image.Image, target_hw: tuple[int, int], use_mobilenet_norm: bool):
    img = pil_img.convert("RGB").resize((target_hw[1], target_hw[0]))
    arr = np.asarray(img, dtype=np.float32)
    if use_mobilenet_norm:
        arr = (arr / 127.5) - 1.0
    return arr


def predict_static_with_tta(model, pil_img: Image.Image, enable_tta: bool = True):
    target_hw = _get_static_input_hw(model)
    use_norm = False

    views = [pil_img]
    if enable_tta:
        w, h = pil_img.size
        margin_x, margin_y = int(w * 0.06), int(h * 0.06)
        views.extend(
            [
                pil_img.crop((margin_x, margin_y, w - margin_x, h - margin_y)),
                ImageEnhance.Brightness(pil_img).enhance(1.12),
                ImageEnhance.Brightness(pil_img).enhance(0.88),
                ImageEnhance.Contrast(pil_img).enhance(1.12),
                pil_img.rotate(6, resample=Image.BILINEAR),
                pil_img.rotate(-6, resample=Image.BILINEAR),
            ]
        )

    batch = np.stack(
        [preprocess_static_pil(v, target_hw, use_norm) for v in views], axis=0
    )
    preds = model(batch, training=False).numpy()
    avg_probs = np.mean(preds, axis=0)
    # Normalize in case model outputs logits instead of softmax
    if np.min(avg_probs) < 0 or not np.isclose(np.sum(avg_probs), 1.0, atol=1e-2):
        avg_probs = tf.nn.softmax(avg_probs).numpy()
    return avg_probs, batch[0:1]


def compute_logprob_gradcam(model, img_tensor: np.ndarray, class_idx: int, orig_pil: Image.Image):
    """Feature #3: Log-Probability Grad-CAM supporting both flat and nested MobileNetV2 backbones."""
    try:
        # Locate either a nested Functional backbone or the last 4D conv layer in the top-level model
        nested_backbone = None
        nested_idx = None
        for i, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.Model) and len(layer.output_shape) == 4:
                nested_backbone = layer
                nested_idx = i
                break

        x = tf.convert_to_tensor(img_tensor, dtype=tf.float32)

        if nested_backbone is not None:
            # Find last 4D conv layer inside the nested MobileNetV2 backbone
            last_conv = None
            for sub in reversed(nested_backbone.layers):
                if len(getattr(sub, "output_shape", ())) == 4:
                    last_conv = sub
                    break
            if last_conv is None:
                return None

            backbone_grad_model = tf.keras.Model(
                inputs=nested_backbone.inputs,
                outputs=[last_conv.output, nested_backbone.output],
            )
            with tf.GradientTape() as tape:
                h = x
                for layer in model.layers[:nested_idx]:
                    h = layer(h, training=False)
                conv_outputs, h = backbone_grad_model(h, training=False)
                tape.watch(conv_outputs)
                for layer in model.layers[nested_idx + 1 :]:
                    h = layer(h, training=False)
                probs = tf.nn.softmax(h) if tf.reduce_min(h) < 0 else h
                log_prob = tf.math.log(tf.clip_by_value(probs[:, class_idx], 1e-7, 1.0))
        else:
            last_conv = None
            for layer in reversed(model.layers):
                if len(getattr(layer, "output_shape", ())) == 4:
                    last_conv = layer
                    break
            if last_conv is None:
                return None

            grad_model = tf.keras.Model(
                inputs=model.inputs, outputs=[last_conv.output, model.output]
            )
            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(x, training=False)
                probs = tf.nn.softmax(preds) if tf.reduce_min(preds) < 0 else preds
                log_prob = tf.math.log(tf.clip_by_value(probs[:, class_idx], 1e-7, 1.0))

        grads = tape.gradient(log_prob, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap_np = heatmap.numpy()

        orig_rgb = np.array(orig_pil.convert("RGB"))
        hm_resized = cv2.resize(heatmap_np, (orig_rgb.shape[1], orig_rgb.shape[0]))
        hm_uint8 = np.uint8(255 * hm_resized)
        hm_color = cv2.cvtColor(cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig_rgb, 0.58, hm_color, 0.42, 0)
        return overlay
    except Exception:
        return None


# ==============================================================================
# DYNAMIC WORD RECOGNITION & VIDEO HELPERS
# ==============================================================================
@st.cache_data(show_spinner=False)
def index_sign_dataset(data_dir: str) -> dict[str, list[str]]:
    catalog: dict[str, list[str]] = {}
    if not data_dir or not os.path.isdir(data_dir):
        return catalog
    for entry in sorted(os.listdir(data_dir)):
        folder_path = os.path.join(data_dir, entry)
        if not os.path.isdir(folder_path):
            continue
        videos = sorted(
            os.path.join(folder_path, f)
            for f in os.listdir(folder_path)
            if f.lower().endswith(VIDEO_EXTS)
        )
        if videos:
            clean_label = (
                re.sub(r"^\d+[\.\-\s_]+", "", entry).replace("_", " ").strip().upper()
            )
            catalog[clean_label] = videos
    return catalog


def search_words(query: str, vocabulary: list[str], limit: int = 25) -> list[str]:
    q = query.strip().upper()
    if not q:
        return vocabulary
    exact = [w for w in vocabulary if w == q]
    starts = [w for w in vocabulary if w.startswith(q) and w not in exact]
    contains = [w for w in vocabulary if q in w and w not in exact and w not in starts]
    ranked = exact + starts + contains
    if len(ranked) < limit:
        for match in difflib.get_close_matches(q, vocabulary, n=limit, cutoff=0.55):
            if match not in ranked:
                ranked.append(match)
    return ranked[:limit]


@st.cache_data(show_spinner=False)
def get_browser_playable_video(src_path: str) -> str:
    ext = os.path.splitext(src_path)[1].lower()
    if ext == ".mp4":
        return src_path
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src_path
    cache_dir = os.path.join(tempfile.gettempdir(), "signbridge_video_cache")
    os.makedirs(cache_dir, exist_ok=True)
    file_hash = hashlib.md5(src_path.encode("utf-8")).hexdigest()[:12]
    out_path = os.path.join(cache_dir, f"{file_hash}.mp4")
    if not os.path.exists(out_path):
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            src_path,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            out_path,
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0 or not os.path.exists(out_path):
            return src_path
    return out_path


def get_video_duration(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(total / fps, 0.1)


def download_youtube_video(url: str) -> tuple[str | None, str | None]:
    out_dir = os.path.join(tempfile.gettempdir(), "signbridge_yt")
    os.makedirs(out_dir, exist_ok=True)
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
    out_tpl = os.path.join(out_dir, f"yt_{url_hash}.%(ext)s")
    cmd = [
        "python",
        "-m",
        "yt_dlp",
        "-f",
        "bv*[vcodec^=avc1][ext=mp4]/bv*[ext=mp4]/b[ext=mp4]",
        "-o",
        out_tpl,
        "--no-playlist",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    expected = os.path.join(out_dir, f"yt_{url_hash}.mp4")
    if res.returncode == 0 and os.path.exists(expected):
        return expected, None
    # Fallback check for any file matching prefix
    for f in os.listdir(out_dir):
        if f.startswith(f"yt_{url_hash}") and f.lower().endswith(VIDEO_EXTS):
            return os.path.join(out_dir, f), None
    err = (res.stderr or res.stdout or "yt-dlp failed to download video.").strip()
    return None, err


def predict_dynamic_video(
    video_path: str,
    bilstm_model,
    word_classes: list[str],
    pose_detector,
    hand_detector,
    start_sec: float | None = None,
    end_sec: float | None = None,
    mirror: bool = False,
    seq_len: int = 16,
    max_width: int = 480,
):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    s_f = int(start_sec * fps) if start_sec is not None else 0
    e_f = int(end_sec * fps) if end_sec is not None else total_frames - 1
    s_f = max(0, min(s_f, total_frames - 1))
    e_f = max(s_f, min(e_f, total_frames - 1))

    target_indices = set(np.linspace(s_f, e_f, seq_len, dtype=int))
    seqs = []

    for idx in range(e_f + 1):
        if not cap.grab():
            break
        if idx in target_indices:
            ret, frame = cap.retrieve()
            if not ret:
                continue
            if mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w > max_width:
                frame = cv2.resize(
                    frame, (max_width, int(h * (max_width / w))), interpolation=cv2.INTER_AREA
                )
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            p_res = pose_detector.detect(mp_img)
            h_res = hand_detector.detect(mp_img)

            if p_res.pose_landmarks:
                plm = p_res.pose_landmarks[0]
                cx = (plm[11].x + plm[12].x) / 2.0
                cy = (plm[11].y + plm[12].y) / 2.0
                sc = max(np.hypot(plm[11].x - plm[12].x, plm[11].y - plm[12].y), 1e-4)
                pose = np.array(
                    [
                        [(l.x - cx) / sc, (l.y - cy) / sc, l.z / sc, l.visibility]
                        for l in plm
                    ],
                    dtype=np.float32,
                ).flatten()
            else:
                cx, cy, sc = 0.5, 0.5, 1.0
                pose = np.zeros(132, dtype=np.float32)

            lh = np.zeros(63, dtype=np.float32)
            rh = np.zeros(63, dtype=np.float32)
            if h_res.hand_landmarks and h_res.handedness:
                for hlm, hinfo in zip(h_res.hand_landmarks, h_res.handedness):
                    coords = np.array(
                        [[(l.x - cx) / sc, (l.y - cy) / sc, l.z / sc] for l in hlm],
                        dtype=np.float32,
                    ).flatten()
                    if hinfo[0].category_name.lower() == "left":
                        lh = coords
                    else:
                        rh = coords

            seqs.append(np.concatenate([pose, lh, rh]))
    cap.release()

    if not seqs:
        return []
    while len(seqs) < seq_len:
        seqs.append(seqs[-1])

    seq_arr = np.array(seqs[:seq_len], dtype=np.float32)
    probs = bilstm_model(np.expand_dims(seq_arr, 0), training=False).numpy()[0]
    top_idx = np.argsort(probs)[-5:][::-1]
    return [(word_classes[i], float(probs[i])) for i in top_idx]


# ==============================================================================
# SIDEBAR — PATHS, MODEL SETTINGS & SHARED SENTENCE BUFFER
# ==============================================================================
with st.sidebar:
    st.title("🤟 SignBridge")
    st.caption("Multimodal Indian Sign Language AI Suite")

    st.subheader("Workspace Paths")
    base_dir = st.text_input("SignBridge Base Dir", value=DEFAULT_BASE_DIR)

    # Auto-resolve preferred MobileNetV2 file (robust -> finetuned)
    default_static_robust = os.path.join(
        base_dir, "Module1_Sign_to_Text", "models_36class", "signbridge_mobilenetv2_36_finetuned.keras"
    )
    default_static_ft = os.path.join(
        base_dir, "Module1_Sign_to_Text", "models_36class", "signbridge_mobilenetv2_36_finetuned.keras"
    )
    default_static_path = (
        default_static_robust if os.path.exists(default_static_robust) else default_static_ft
    )

    static_model_path = st.text_input("Static MobileNetV2 (.keras)", value=default_static_path)
    static_classes_path = st.text_input(
        "Static Classes (.json, optional)",
        value=os.path.join(base_dir, "Module1_Sign_to_Text", "models_36class", "class_names_36.json"),
    )
    dynamic_model_path = st.text_input(
        "Dynamic BiLSTM (.keras)",
        value=os.path.join(
            base_dir, "Module_Dynamic_Words", "models", "signbridge_word_bilstm_mediapipe_263.keras"
        ),
    )
    dynamic_classes_path = st.text_input(
        "Dynamic Classes (.json)",
        value=os.path.join(
            base_dir, "Module_Dynamic_Words", "models", "word_classes_mediapipe.json"
        ),
    )
    dataset_dir = st.text_input(
        "INCLUDE Dataset Dir",
        value='G:/My Drive/SignBridge/Module_Dynamic_Words/dataset',
    )
    qwen_model_name = st.text_input("Qwen Model ID", value="Qwen/Qwen2.5-1.5B-Instruct")
    conf_threshold = st.slider(
        "Dynamic Confidence Guardrail", min_value=0.10, max_value=0.90, value=0.40, step=0.05
    )

    st.divider()
    st.subheader("Shared Gloss Buffer")
    if st.session_state.gloss_buffer:
        st.code(" ".join(st.session_state.gloss_buffer))
        c_undo, c_clear = st.columns(2)
        if c_undo.button("Undo Last"):
            st.session_state.gloss_buffer.pop()
            st.rerun()
        if c_clear.button("Clear All"):
            st.session_state.gloss_buffer = []
            st.rerun()
    else:
        st.caption("No tokens added yet. Add predictions from Tab 1 or Tab 2.")


# ==============================================================================
# MAIN HEADER & 6-TAB NAVIGATION
# ==============================================================================
st.title("SignBridge — Indian Sign Language AI Platform")
st.caption(
    "Static Fingerspelling (TTA) • 263-Word Dynamic BiLSTM • "
    "Qwen Sentence Reconstruction + Neural TTS • TF-IDF RAG Tutor • Learning Studio • App Architecture Guide"
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Static Fingerspelling",
        "2. Dynamic Word Recognition",
        "3. Sentence Builder & Voice",
        "4. RAG ISL Tutor",
        "5. Learning Studio",
        "6. App Guide & Architecture",
    ]
)

# ==============================================================================
# TAB 1: STATIC FINGERSPELLING (36-CLASS MOBILENETV2 + FEATURE #2 TTA + FEATURE #3 GRAD-CAM)
# ==============================================================================
with tab1:
    st.header("Static Fingerspelling Recognition (A–Z, 0–9)")
    st.caption("36-Class MobileNetV2 enhanced with Feature #2 (Test-Time Augmentation).")

    static_model, static_classes = load_static_model(static_model_path, static_classes_path)

    if static_model is None:
        st.error(f"Static MobileNetV2 model not found at `{static_model_path}`.")
        st.info("Verify your Google Drive mount or update the Static MobileNetV2 path in the sidebar.")
    else:
        enable_tta = st.toggle('Enable TTA (7 Views)', value=False)

        input_mode = "Upload Image"
        pil_input = None
        img_file = st.file_uploader(
            "Upload hand sign image (.jpg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if img_file:
            pil_input = Image.open(img_file)

        if pil_input is not None:
            with st.spinner("Running MobileNetV2 inference..."):
                probs, base_tensor = predict_static_with_tta(
                    static_model, pil_input, enable_tta=enable_tta
                )
                top5_idx = np.argsort(probs)[-5:][::-1]
                best_idx = int(top5_idx[0])
                best_label = (
                    static_classes[best_idx]
                    if best_idx < len(static_classes)
                    else str(best_idx)
                )
                best_conf = float(probs[best_idx])

            c_orig, c_res = st.columns([1, 1.2])
            with c_orig:
                st.subheader('Input Frame')
                st.image(pil_input, width='stretch')
            with c_res:
                st.subheader("Prediction")
                st.metric("Predicted Character", best_label, f"{best_conf * 100:.2f}% confidence")
                if st.button(f"Add '{best_label}' to Sentence Buffer", key="add_static_btn"):
                    st.session_state.gloss_buffer.append(best_label)
                    st.toast(f"Added '{best_label}' to gloss buffer.")
                    st.rerun()

                st.markdown("**Top-5 Probabilities**")
                for rank, idx in enumerate(top5_idx, 1):
                    lbl = static_classes[idx] if idx < len(static_classes) else str(idx)
                    st.progress(float(probs[idx]), text=f"{rank}. {lbl} — {probs[idx] * 100:.2f}%")


# ==============================================================================
# TAB 2: DYNAMIC WORD RECOGNITION (263-CLASS MEDIAPIPE SKELETON BILSTM)
# ==============================================================================
with tab2:
    st.header("Dynamic ISL Word Recognition (263 Words)")
    st.caption(
        "MediaPipe Tasks (Pose + Hand Landmarker) -> Shoulder-Normalized (16, 258) Skeleton Sequence -> 263-Class BiLSTM "
        "(79.46% Top-1 / 97.08% Top-5 on INCLUDE)."
    )

    bilstm_model, word_classes = load_dynamic_model_and_classes(
        dynamic_model_path, dynamic_classes_path
    )
    pose_det, hand_det, pose_task_path, hand_task_path = load_mediapipe_detectors()
    dataset_catalog = index_sign_dataset(dataset_dir)

    if bilstm_model is None or pose_det is None:
        st.error("Dynamic BiLSTM model or MediaPipe Tasks dependencies are not loaded.")
        st.info(
            f"Check `{dynamic_model_path}`, `{dynamic_classes_path}`, and ensure `mediapipe` is installed."
        )
    else:
        vid_source = st.radio(
            "Select Video Source",
            ["Upload Video", "Built-in INCLUDE Sample", "YouTube URL (yt-dlp)"],
            horizontal=True,
        )

        active_video_path = None
        temp_cleanup = False

        if vid_source == "Upload Video":
            up_vid = st.file_uploader(
                "Upload ISL video (.mp4, .mov, .avi, .mkv)",
                type=["mp4", "mov", "avi", "mkv"],
                key="dyn_upload",
            )
            if up_vid is not None:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=os.path.splitext(up_vid.name)[1]
                ) as tmp:
                    tmp.write(up_vid.read())
                    active_video_path = tmp.name
                    temp_cleanup = True

        elif vid_source == "Built-in INCLUDE Sample":
            if not dataset_catalog:
                st.warning(f"No INCLUDE dataset videos found in `{dataset_dir}`.")
            else:
                c_w, c_c = st.columns(2)
                sample_word = c_w.selectbox(
                    "Choose Ground-Truth Word", sorted(dataset_catalog.keys()), key="dyn_sample_w"
                )
                clips = dataset_catalog[sample_word]
                clip_idx = c_c.selectbox(
                    "Choose Clip",
                    range(len(clips)),
                    format_func=lambda i: f"Clip {i + 1} ({os.path.basename(clips[i])})",
                    key="dyn_sample_c",
                )
                active_video_path = clips[clip_idx]

        else:  # YouTube URL
            yt_url = st.text_input(
                "Paste YouTube Video URL",
                placeholder="https://www.youtube.com/watch?v=L37McuHckSI",
            )
            if st.button("Fetch YouTube Video") and yt_url.strip():
                with st.spinner("Downloading H.264 stream via yt-dlp..."):
                    dl_path, dl_err = download_youtube_video(yt_url.strip())
                if dl_path:
                    st.session_state["last_yt_video"] = dl_path
                    st.success(f"Downloaded: `{os.path.basename(dl_path)}`")
                else:
                    st.error(
                        "YouTube download blocked or failed from this IP. "
                        "Download locally via `python -m yt_dlp -f \"bv*[vcodec^=avc1][ext=mp4]/bv*[ext=mp4]\" <URL>` "
                        "and use Upload Video instead."
                    )
                    with st.expander("Technical Error Log"):
                        st.code(dl_err)
            active_video_path = st.session_state.get("last_yt_video")

        if active_video_path and os.path.exists(active_video_path):
            duration = get_video_duration(active_video_path)
            c_left, c_right = st.columns([1.3, 1])

            with c_left:
                playable = get_browser_playable_video(active_video_path)
                with open(playable, "rb") as vf:
                    st.video(vf.read(), format="video/mp4")

                use_trim = st.checkbox("Manually Trim Start/End Window (Default: Full Clip)", value=False)
                start_s, end_s = None, None
                if use_trim and duration > 0.5:
                    start_s, end_s = st.slider(
                        "Active Sign Window (seconds)",
                        min_value=0.0,
                        max_value=float(round(duration, 2)),
                        value=(0.0, float(round(duration, 2))),
                        step=0.1,
                    )
                mirror_vid = st.checkbox("Mirror Video Horizontally (Selfie Front Camera)", value=False)

            with c_right:
                st.subheader("Recognition Output")
                if st.button("Recognize ISL Word", type="primary", key="run_dyn_btn"):
                    with st.spinner("Extracting 16-frame MediaPipe skeleton & running BiLSTM..."):
                        top5 = predict_dynamic_video(
                            active_video_path,
                            bilstm_model,
                            word_classes,
                            pose_det,
                            hand_det,
                            start_sec=start_s,
                            end_sec=end_s,
                            mirror=mirror_vid,
                        )
                    st.session_state["last_dyn_preds"] = top5

                top5 = st.session_state.get("last_dyn_preds", [])
                if top5:
                    best_word, best_prob = top5[0]
                    if best_prob < conf_threshold:
                        st.warning(
                            f"Low Confidence ({best_prob * 100:.1f}% < {int(conf_threshold * 100)}% guardrail). "
                            f"Closest match: **{best_word}**. This clip may use a regional sign variant, "
                            "tight collarbone cropping, or fall outside the 263-word vocabulary."
                        )
                    else:
                        st.success(f"Recognized Word: **{best_word}** ({best_prob * 100:.2f}%)")

                    if st.button(f"Add '{best_word}' to Sentence Buffer", key="add_dyn_btn"):
                        st.session_state.gloss_buffer.append(best_word)
                        st.toast(f"Added '{best_word}' to gloss buffer.")
                        st.rerun()

                    st.markdown("**Top-5 Candidate Words**")
                    for rank, (w, p) in enumerate(top5, 1):
                        st.progress(p, text=f"{rank}. {w} — {p * 100:.2f}%")

            if temp_cleanup and os.path.exists(active_video_path):
                try:
                    os.remove(active_video_path)
                except OSError:
                    pass


# ==============================================================================
# TAB 3: SENTENCE RECONSTRUCTION (QWEN) & MULTILINGUAL VOICE (EDGE-TTS)
# ==============================================================================
with tab3:
    st.header("Sentence Reconstruction & Multilingual Voice Synthesis")
    st.caption("Phase 3 Pipeline: Qwen2.5-1.5B-Instruct converts ISL gloss sequences into fluent sentences spoken via Neural edge-tts.")

    buffer_str = " ".join(st.session_state.gloss_buffer)
    gloss_input = st.text_area(
        "ISL Gloss Sequence (auto-populated from Tabs 1 & 2, or type manually)",
        value=buffer_str if buffer_str else "MORNING DOCTOR WATER NEED",
        height=90,
    )

    c_lang, c_voice, c_rate = st.columns([1, 1.5, 1])
    with c_lang:
        target_lang = st.selectbox("Output Language", ["English", "Hindi"])
    with c_voice:
        voice_label = st.selectbox("Neural TTS Voice (edge-tts)", list(EDGE_VOICES.keys()))
    with c_rate:
        speech_rate = st.slider("Speech Rate (%)", -40, 40, 0, step=5)

    use_qwen_llm = st.checkbox(
        "Use Qwen2.5-1.5B-Instruct LLM (uncheck for instant lightweight fallback)",
        value=True,
    )

    if st.button("Reconstruct Sentence & Synthesize Speech", type="primary"):
        cleaned_gloss = gloss_input.strip()
        if not cleaned_gloss:
            st.warning("Enter or add at least one ISL word/letter first.")
        else:
            sentence = ""
            if use_qwen_llm:
                with st.spinner(f"Running {qwen_model_name} for grammar reconstruction..."):
                    sys_prompt = (
                        "You are an expert Indian Sign Language (ISL) translator. "
                        f"Convert the raw ISL gloss tokens into a single natural, polite, grammatically correct sentence in {target_lang}. "
                        "Preserve the exact intent without adding extra commentary. Output ONLY the final sentence."
                    )
                    sentence = generate_with_qwen(
                        sys_prompt, f"ISL Glosses: {cleaned_gloss}", qwen_model_name, max_new_tokens=90
                    )

            if not sentence:
                # Lightweight deterministic fallback when LLM is disabled or unavailable
                tokens = [t.replace("_", " ").lower() for t in cleaned_gloss.split()]
                sentence = " ".join(tokens).capitalize() + "."
                if use_qwen_llm:
                    st.info("Qwen LLM unavailable in current environment; used rule-based fallback.")

            st.session_state.reconstructed_sentence = sentence

            with st.spinner("Generating neural audio via edge-tts..."):
                try:
                    audio_bytes = run_edge_tts(
                        sentence, EDGE_VOICES[voice_label], rate_pct=speech_rate
                    )
                    st.session_state.last_audio_bytes = audio_bytes
                except Exception as exc:
                    st.session_state.last_audio_bytes = None
                    st.error(f"TTS generation error: {exc}")

    if st.session_state.reconstructed_sentence:
        st.subheader("Reconstructed Natural Sentence")
        st.success(st.session_state.reconstructed_sentence)

    if st.session_state.last_audio_bytes:
        st.audio(st.session_state.last_audio_bytes, format="audio/mp3")
        st.download_button(
            "Download Speech Audio (.mp3)",
            data=st.session_state.last_audio_bytes,
            file_name="signbridge_speech.mp3",
            mime="audio/mpeg",
        )


# ==============================================================================
# TAB 4: FEATURE #4 — TF-IDF RAG ISL TUTOR
# ==============================================================================
with tab4:
    st.header("TF-IDF RAG ISL Tutor")
    st.caption(
        "Feature #4: Fact-grounded Indian Sign Language assistant combining TF-IDF retrieval "
        f"({len(ISL_KNOWLEDGE_BASE)} curated ISL documents) with {qwen_model_name}."
    )

    c_rag1, c_rag2 = st.columns([2, 1])
    with c_rag1:
        rag_use_qwen = st.checkbox("Synthesize answer with Qwen LLM (uncheck for pure TF-IDF retrieval)", value=True)
    with c_rag2:
        if st.button("Clear Tutor Chat"):
            st.session_state.tutor_messages = []
            st.rerun()

    for msg in st.session_state.tutor_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Knowledge Base Sources"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['title']}** *(Category: {src['category']} | TF-IDF Score: {src['score']:.2f})*  \n"
                            f"{src['content']}"
                        )

    tutor_q = st.chat_input("Ask about ISL grammar, WH-questions, fingerspelling, or regional signs...")
    if tutor_q:
        st.session_state.tutor_messages.append({"role": "user", "content": tutor_q})
        with st.chat_message("user"):
            st.markdown(tutor_q)

        retrieved = retrieve_rag_docs(tutor_q, top_k=3)
        context_block = "\n\n".join(
            f"[{i + 1}] {d['title']}: {d['content']}" for i, d in enumerate(retrieved)
        )

        with st.chat_message("assistant"):
            answer = ""
            if rag_use_qwen:
                with st.spinner("Retrieving ISL facts & generating grounded response..."):
                    sys_prompt = (
                        "You are the SignBridge ISL Tutor. Answer the user's question accurately and concisely "
                        "using ONLY the provided Indian Sign Language reference context. If the context does not "
                        "contain the answer, state that clearly."
                    )
                    user_prompt = f"Reference Context:\n{context_block}\n\nQuestion: {tutor_q}"
                    answer = generate_with_qwen(
                        sys_prompt, user_prompt, qwen_model_name, max_new_tokens=220
                    )

            if not answer:
                top_doc = retrieved[0]
                answer = (
                    f"**{top_doc['title']}**\n\n{top_doc['content']}\n\n"
                    "*(Displayed directly from the top TF-IDF retrieved passage.)*"
                )

            st.markdown(answer)
            with st.expander("Retrieved Knowledge Base Sources"):
                for src in retrieved:
                    st.markdown(
                        f"**{src['title']}** *(Category: {src['category']} | TF-IDF Score: {src['score']:.2f})*  \n"
                        f"{src['content']}"
                    )

        st.session_state.tutor_messages.append(
            {"role": "assistant", "content": answer, "sources": retrieved}
        )


# ==============================================================================
# TAB 5: ISL LEARNING STUDIO (2 SUB-TABS: SEARCH WORD -> VIDEO & UPLOAD VIDEO -> PRACTICE)
# ==============================================================================
with tab5:
    st.header("ISL Learning Studio")
    st.caption("Two interactive learning workflows: browse the 263-word INCLUDE video library, then upload your own sign video for AI verification.")

    sub_dict, sub_practice = st.tabs(
        ["5A. Word-to-Video Dictionary (Search -> Watch)", "5B. Video Practice & AI Verification (Upload -> Check)"]
    )

    catalog = index_sign_dataset(dataset_dir)
    all_vocab = sorted(catalog.keys())

    # ---- SUB-TAB 5A: SEARCH WORD -> GET VIDEO ----
    with sub_dict:
        if not catalog:
            st.error(f"No dataset video folders found in `{dataset_dir}`.")
            st.info("Point `INCLUDE Dataset Dir` in the sidebar to `Module_Dynamic_Words/dataset`.")
        else:
            c_search, c_alpha = st.columns([3, 1])
            with c_search:
                word_query = st.text_input(
                    "Search any ISL word (supports partial & typo-tolerant search)",
                    placeholder="e.g., Mother, Morning, Water, Doctor, Book, Hello...",
                )
            with c_alpha:
                letters = ["All"] + sorted({w[0] for w in all_vocab if w and w[0].isalpha()})
                alpha_filter = st.selectbox("Filter by Letter", letters)

            pool = (
                all_vocab
                if alpha_filter == "All"
                else [w for w in all_vocab if w.startswith(alpha_filter)]
            )
            matches = search_words(word_query, pool)

            if not matches:
                st.warning(f"No match found for **'{word_query}'** in your {len(all_vocab)}-word local INCLUDE catalog.")
                yt_q = urllib.parse.quote(f"Indian Sign Language Dictionary ISLRTC {word_query}")
                st.markdown(
                    f"[Search **'{word_query}'** in the ISLRTC YouTube Dictionary](https://www.youtube.com/results?search_query={yt_q})"
                )
            else:
                chosen_word = st.selectbox(
                    f"Matching Signs ({len(matches)} found)", matches, index=0
                )
                st.session_state.selected_learning_word = chosen_word
                vids = catalog[chosen_word]

                col_v, col_meta = st.columns([2, 1])
                with col_meta:
                    st.subheader(chosen_word.title())
                    st.metric("Signer Reference Clips", len(vids))
                    clip_choice = 0
                    if len(vids) > 1:
                        clip_choice = st.radio(
                            "Switch Signer Example",
                            options=range(len(vids)),
                            format_func=lambda i: f"Signer {i + 1} ({os.path.basename(vids[i])})",
                        )
                    st.markdown(
                        """
                        **Study Checklist:**
                        * Note starting hand height (waist level).
                        * Observe palm orientation and finger spread.
                        * Use `0.5x` playback speed in the player to break down fast arcs.
                        * Switch to **Sub-tab 5B** to test your own recording of this word.
                        """
                    )
                with col_v:
                    playable_ref = get_browser_playable_video(vids[clip_choice])
                    with open(playable_ref, "rb") as vf:
                        st.video(vf.read(), format="video/mp4")

    # ---- SUB-TAB 5B: UPLOAD PRACTICE VIDEO -> AI VERIFICATION ----
    with sub_practice:
        st.subheader("Upload Your Practice Clip for BiLSTM Evaluation")
        if bilstm_model is None or pose_det is None:
            st.error("Load the 263-Class Dynamic BiLSTM model and MediaPipe Tasks to enable AI practice verification.")
        else:
            vocab_for_practice = all_vocab if all_vocab else sorted(
                w.replace("_", " ").upper() for w in word_classes
            )
            default_idx = 0
            if (
                st.session_state.selected_learning_word
                and st.session_state.selected_learning_word in vocab_for_practice
            ):
                default_idx = vocab_for_practice.index(st.session_state.selected_learning_word)

            target_word = st.selectbox(
                "Target ISL Word You Are Practicing",
                vocab_for_practice,
                index=default_idx,
                key="practice_target_word",
            )

            col_ref, col_try = st.columns(2)

            with col_ref:
                st.markdown(f"**Reference Sign: {target_word.title()}**")
                if target_word in catalog and catalog[target_word]:
                    ref_playable = get_browser_playable_video(catalog[target_word][0])
                    with open(ref_playable, "rb") as rf:
                        st.video(rf.read(), format="video/mp4")
                else:
                    st.info("No local reference clip found for this word.")

            with col_try:
                st.markdown("**Your Practice Recording**")
                st.caption("Stand 5–6 ft from the camera (waist-up landscape framing) and perform one clean cycle.")
                practice_file = st.file_uploader(
                    "Upload your practice video (.mp4, .mov, .avi)",
                    type=["mp4", "mov", "avi"],
                    key="practice_uploader",
                )
                p_mirror = st.checkbox("Mirror Selfie Camera", value=False, key="practice_mirror")

                if practice_file is not None:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=os.path.splitext(practice_file.name)[1]
                    ) as tmp:
                        tmp.write(practice_file.read())
                        p_tmp_path = tmp.name

                    p_dur = get_video_duration(p_tmp_path)
                    p_trim = st.checkbox("Trim Practice Window", value=False, key="practice_trim")
                    ps, pe = None, None
                    if p_trim and p_dur > 0.5:
                        ps, pe = st.slider(
                            "Practice Window (seconds)",
                            0.0,
                            float(round(p_dur, 2)),
                            (0.0, float(round(p_dur, 2))),
                            step=0.1,
                            key="practice_slider",
                        )

                    if st.button("Evaluate My Sign", type="primary", key="eval_practice_btn"):
                        with st.spinner("Evaluating your MediaPipe skeleton trajectory..."):
                            p_top5 = predict_dynamic_video(
                                p_tmp_path,
                                bilstm_model,
                                word_classes,
                                pose_det,
                                hand_det,
                                start_sec=ps,
                                end_sec=pe,
                                mirror=p_mirror,
                            )

                        if p_top5:
                            top_lbl, top_prob = p_top5[0]
                            norm_top = top_lbl.replace("_", " ").strip().upper()
                            top3_norms = [
                                lbl.replace("_", " ").strip().upper() for lbl, _ in p_top5[:3]
                            ]

                            if norm_top == target_word and top_prob >= conf_threshold:
                                st.success(
                                    f"Great job! Matched **{target_word}** with **{top_prob * 100:.1f}%** confidence."
                                )
                            elif target_word in top3_norms:
                                st.warning(
                                    f"Almost there! **{target_word}** ranked in the Top-3, while Top-1 was "
                                    f"**{top_lbl}** ({top_prob * 100:.1f}%). Double-check waist-up framing and return stroke."
                                )
                            else:
                                st.error(
                                    f"Predicted **{top_lbl}** ({top_prob * 100:.1f}%) instead of **{target_word}**. "
                                    "Compare your hand trajectory against the reference video on the left."
                                )

                            for rank, (lbl, prob) in enumerate(p_top5, 1):
                                st.progress(prob, text=f"{rank}. {lbl} — {prob * 100:.1f}%")

                    try:
                        os.remove(p_tmp_path)
                    except OSError:
                        pass


# ==============================================================================
# TAB 6 (NEW): SYSTEM ARCHITECTURE, MODULE GUIDE & LIVE DIAGNOSTICS
# ==============================================================================
with tab6:
    st.header("SignBridge — Complete App Guide & System Architecture")
    st.caption("Comprehensive reference covering all 6 modules, 4 core AI models, 5 engineered features, deployment constraints, and live runtime health.")

    # High-level KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Core AI Models", "4 Models")
    k2.metric("Dynamic Vocabulary", "263 ISL Words")
    k3.metric("BiLSTM Validation", "79.46% Top-1 / 97.08% Top-5")
    k4.metric("Static Alphabet", "36 Classes (A–Z, 0–9)")

    st.subheader("End-to-End Multimodal Pipeline")
    st.code(
        """
[Tab 1: Static Image] ---> MobileNetV2 (36-Class) + TTA + Grad-CAM ---+
                                                                             |--> [Shared Gloss Buffer]
[Tab 2: Video/Sample/YouTube] --> MediaPipe Tasks (33 Pose + 42 Hand pts) ---+            |
                                  -> Shoulder-Normalized (16, 258) Sequence               v
                                  -> 263-Class Skeleton BiLSTM (40% Guardrail)   [Tab 3: Qwen2.5-1.5B-Instruct]
                                                                                          |
[Tab 4: User ISL Question] -----> TF-IDF Retriever -> Qwen2.5-1.5B-Instruct               v
                                                                                 [Neural edge-tts Speech]
[Tab 5: Learning Studio] -------> 5A: Fuzzy Word Search -> H.264 Reference Clips
                               -> 5B: Practice Upload -> BiLSTM Feedback Loop
        """.strip(),
        language="text",
    )

    st.subheader("Master Inventory of All Modules & AI Models")
    inventory_df = pd.DataFrame(
        [
            {
                "Module": "1. Static Fingerspelling",
                "Core Model / Engine": "36-Class MobileNetV2 (.keras)",
                "Engineered Features": "Feature #2 (7-View TTA), Feature #3 (Log-Probability Grad-CAM)",
                "Inputs / Outputs": "Image -> Character (A–Z, 0–9) + Heatmap + Gloss Buffer",
            },
            {
                "Module": "2. Dynamic Word Recognition",
                "Core Model / Engine": "263-Class Skeleton BiLSTM + MediaPipe Tasks (Pose & Hand)",
                "Engineered Features": "Feature #1 (Python 3.13 MediaPipe Tasks, Full-Clip + Trim, yt-dlp, 40% Guardrail)",
                "Inputs / Outputs": "Video / INCLUDE Sample / YouTube URL -> Top-5 ISL Words + Gloss Buffer",
            },
            {
                "Module": "3. Sentence Builder & Voice",
                "Core Model / Engine": "Qwen/Qwen2.5-1.5B-Instruct + Microsoft edge-tts",
                "Engineered Features": "Shared cross-tab gloss buffer, EN/HI grammar reconstruction, neural speech MP3",
                "Inputs / Outputs": "ISL Gloss Sequence -> Natural Sentence + Playable/Downloadable Audio",
            },
            {
                "Module": "4. RAG ISL Tutor",
                "Core Model / Engine": "Scikit-learn TF-IDF Retriever + Qwen/Qwen2.5-1.5B-Instruct",
                "Engineered Features": "Feature #4 (Fact-grounded RAG over curated ISL knowledge base + citations)",
                "Inputs / Outputs": "User Question -> Grounded Answer + Expandable Source Passages",
            },
            {
                "Module": "5A. Learning Studio — Dictionary",
                "Core Model / Engine": "263-Word INCLUDE Indexer + difflib Fuzzy Search + ffmpeg",
                "Engineered Features": "Feature #5A (Substring/typo search, A–Z filter, multi-signer H.264 cache, ISLRTC fallback)",
                "Inputs / Outputs": "Word Query -> Multi-Signer Reference Video Playback",
            },
            {
                "Module": "5B. Learning Studio — Practice",
                "Core Model / Engine": "263-Class MediaPipe Skeleton BiLSTM",
                "Engineered Features": "Feature #5B (Side-by-side reference + upload verification + Pass/Close/Retry scoring)",
                "Inputs / Outputs": "Target Word + User Practice Video -> AI Accuracy Feedback + Top-5 Bars",
            },
            {
                "Module": "6. App Guide & Architecture",
                "Core Model / Engine": "Built-in Documentation & Runtime Diagnostics",
                "Engineered Features": "Full pipeline map, model cards, cross-dataset study notes, live path health checks",
                "Inputs / Outputs": "Interactive Documentation + Environment Health Matrix",
            },
        ]
    )
    st.dataframe(inventory_df, width="stretch", hide_index=True)

    st.subheader("Detailed Module Specifications")
    with st.expander("Module 1 — Static Fingerspelling (MobileNetV2 + TTA + Grad-CAM)", expanded=False):
        st.markdown(
            """
            * **Model:** Fine-tuned 36-class MobileNetV2 (`signbridge_mobilenetv2_36_finetuned.keras` / `signbridge_mobilenetv2_36_finetuned.keras`) covering `0–9` and `A–Z`.
            * **Feature #2 — Test-Time Augmentation (TTA):** Averages predictions across 7 views (original, 6% center crop, brightness ±12%, contrast +12%, rotation ±6°) to stabilize predictions under real-world lighting and camera shifts.
            * **Feature #3 — Log-Probability Grad-CAM:** Computes spatial gradients of $\\log(p_c)$ with respect to the final 4D convolutional feature map, overlaying a JET heatmap onto the hand image for transparent visual explainability.
            """
        )

    with st.expander("Module 2 — Dynamic Word Recognition (MediaPipe Tasks + 263-Class BiLSTM)", expanded=False):
        st.markdown(
            """
            * **Skeleton Extraction:** Uses MediaPipe Tasks (`pose_landmarker_lite.task` for 33 pose landmarks + `hand_landmarker.task` for 21 landmarks per hand + handedness).
            * **Spatial Normalization:** Every landmark is centered on the midpoint of the left/right shoulders (`plm[11]`, `plm[12]`) and divided by Euclidean shoulder width (`sc`), producing a camera-translation-invariant `(16, 258)` temporal sequence.
            * **Benchmark Accuracy:** **79.46% Top-1** and **97.08% Top-5** validation accuracy across 263 ISL classes from the INCLUDE dataset.
            * **Real-World Deployment & Cross-Dataset Generalization Study:**
              * Training data (INCLUDE, Chennai) features waist-up framing (5–7 ft) and single-cycle gestures.
              * External New Delhi (ISLRTC) YouTube clips often exhibit regional lexical differences (`sign 1` vs `sign 2`), tight collarbone-level cropping (which compresses shoulder-width normalization), or repeated cycles.
              * **Mitigations Built In:** Full-Clip default inference (preventing compound sign truncation like *Good Morning*), optional Start/End trim slider, selfie mirror toggle, and a **40% confidence guardrail** to flag out-of-distribution inputs.
            """
        )

    with st.expander("Module 3 — Sentence Reconstruction (Qwen2.5) & Neural Voice (edge-tts)", expanded=False):
        st.markdown(
            """
            * **Gloss-to-Sentence LLM:** Uses `Qwen/Qwen2.5-1.5B-Instruct` to translate ISL SOV gloss streams (e.g., `MORNING DOCTOR WATER NEED`) into grammatically natural English or Hindi sentences.
            * **Neural Speech Synthesis:** Integrates `edge-tts` with Indian English (`NeerjaNeural`, `PrabhatNeural`), Hindi (`SwaraNeural`, `MadhurNeural`), and US English voices with adjustable speaking rate and MP3 export.
            """
        )

    with st.expander("Module 4 — Feature #4: TF-IDF RAG ISL Tutor", expanded=False):
        st.markdown(
            """
            * **Retrieval Engine:** Scikit-learn `TfidfVectorizer` (unigrams + bigrams) with cosine similarity over the curated `ISL_KNOWLEDGE_BASE` covering SOV grammar, WH-questions, negation, NMFs, two-handed fingerspelling, regional variations, and Deaf etiquette.
            * **Grounded Generation:** Feeds Top-3 retrieved passages into `Qwen/Qwen2.5-1.5B-Instruct` with strict grounding instructions and surfaces expandable source cards with TF-IDF similarity scores.
            """
        )

    with st.expander("Module 5 — ISL Learning Studio (5A Dictionary + 5B Practice Verification)", expanded=False):
        st.markdown(
            """
            * **5A Word-to-Video Dictionary:** Scans all 263 folders in `Module_Dynamic_Words/dataset`, provides ranked exact/prefix/substring/fuzzy (`difflib`) search plus A–Z filtering, supports switching between multiple signers, auto-transcodes `.MOV`/`.AVI` clips into cached H.264 `.mp4` via `ffmpeg`, and provides a direct ISLRTC YouTube fallback link for out-of-vocabulary words.
            * **5B Practice & AI Verification:** Displays the target word's reference video alongside a user practice clip uploader, running the BiLSTM to deliver **Matched**, **Close (Top-3)**, or **Try Again** feedback.
            """
        )

    st.subheader("Live Runtime Health & Dependency Check")
    health_rows = [
        {"Component": "Static MobileNetV2 (.keras)", "Status": "Ready" if os.path.exists(static_model_path) else "Missing", "Path / Detail": static_model_path},
        {"Component": "Dynamic BiLSTM (.keras)", "Status": "Ready" if os.path.exists(dynamic_model_path) else "Missing", "Path / Detail": dynamic_model_path},
        {"Component": "Dynamic Word Classes (.json)", "Status": "Ready" if os.path.exists(dynamic_classes_path) else "Missing", "Path / Detail": dynamic_classes_path},
        {"Component": "INCLUDE Dataset Folder", "Status": f"Ready ({len(dataset_catalog)} words)" if dataset_catalog else "Missing", "Path / Detail": dataset_dir},
        {"Component": "MediaPipe Tasks (Pose & Hand)", "Status": "Ready" if pose_det is not None else "Missing", "Path / Detail": pose_task_path or "Install mediapipe"},
        {"Component": "Qwen LLM (Transformers + PyTorch)", "Status": "Available" if AutoModelForCausalLM is not None else "Missing", "Path / Detail": qwen_model_name},
        {"Component": "Neural TTS (edge-tts)", "Status": "Available" if edge_tts is not None else "Missing", "Path / Detail": "Microsoft Edge Neural Voices"},
        {"Component": "FFmpeg (H.264 Video Cache)", "Status": "Available" if shutil.which("ffmpeg") else "Not Found", "Path / Detail": shutil.which("ffmpeg") or "Optional for .MOV transcoding"},
        {"Component": "yt-dlp (YouTube Downloader)", "Status": "Available" if shutil.which("yt-dlp") else "Check Python Module", "Path / Detail": "Invoked via `python -m yt_dlp`"},
    ]
    st.dataframe(pd.DataFrame(health_rows), width="stretch", hide_index=True)
