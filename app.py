import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import json
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage, ImageFormat
import os
import urllib.request
from PIL import Image
import time
import base64

# Configuration
MODEL_PATH = "asl_landmarks_mlp_v3.h5"
LABEL_MAP_PATH = "asl_label_map_v1.json"
TASK_MODEL_PATH = "models/hand_landmarker.task"
SMOOTHING = 7

# Page config
st.set_page_config(
    page_title="HandSign - AI Sign Language to Text",
    # page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS matching your HTML design
st.markdown("""
<style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
    
    /* Global styles */
    * {
        font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
        box-sizing: border-box;
    }
    
    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Dark background with gradient */
    .stApp {
        background: radial-gradient(ellipse at center, #0b0b0f 0%, #1a0f0a 100%);
        color: #eaeaea;
        overflow-x: hidden;
    }
    
    /* Background stripes overlay */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background-image: repeating-linear-gradient(
            90deg,
            transparent,
            transparent 2px,
            rgba(255, 122, 24, 0.03) 2px,
            rgba(255, 122, 24, 0.03) 4px
        );
        pointer-events: none;
        z-index: 0;
    }
    
    /* Glass effect */
    .glass {
        background: rgba(18, 18, 18, 0.8);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }
    
    .glass-card, .card-glass {
        background: rgba(18, 18, 18, 0.8);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 1rem;
        border: 1px solid rgba(255, 122, 24, 0.1);
        padding: 2rem;
        box-shadow: inset 0 1px 0 0 rgba(255, 255, 255, 0.05),
                    0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    
    /* Header navigation */
    .nav-header {
        background: rgba(18, 18, 18, 0.8);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        padding: 1rem 0;
        border-bottom: 1px solid rgba(251, 191, 36, 0.2);
        margin-bottom: 2rem;
        position: sticky;
        top: 0;
        z-index: 50;
        width: 100%;
        left: 0;
        right: 0;
    }
    
    .nav-header .container {
        max-width: 1400px;
        margin: 0 auto;
        padding: 0 2rem;
        display: flex !important;
        flex-direction: row !important;
        justify-content: space-between !important;
        align-items: center !important;
        width: 100%;
    }
    
    .nav-logo {
        display: flex !important;
        align-items: center !important;
        gap: 0.75rem;
        font-size: 1.5rem;
        font-weight: 700;
        color: #ff7a18;
        flex-shrink: 0;
    }
    
    .nav-logo img {
        height: 60px !important;
        width: auto !important;
        object-fit: contain;
        display: block !important;
    }
    
    .nav-links {
        display: flex !important;
        align-items: center !important;
        gap: 2rem;
        flex-shrink: 0;
        margin-left: auto;
    }
    
    .nav-links a {
        color: #9ca3af;
        text-decoration: none;
        transition: color 0.3s;
        font-size: 0.95rem;
    }
    
    .nav-links a:hover {
        color: #fbbf24;
    }
    
    /* Style button inside nav-links to look like part of navbar */
    .nav-links .stButton {
        margin: 0 !important;
        padding: 0 !important;
        display: inline-block !important;
        width: auto !important;
    }
    
    /* Ensure button container doesn't break layout */
    .nav-header .stButton {
        display: inline-block !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    
    .nav-links .stButton > button {
        background: rgba(255, 122, 24, 0.15) !important;
        border: 1px solid rgba(255, 122, 24, 0.3) !important;
        color: #ffb347 !important;
        padding: 0.5rem 1.5rem !important;
        border-radius: 9999px !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }
    
    .nav-links .stButton > button:hover {
        background: rgba(255, 122, 24, 0.25) !important;
        border-color: rgba(255, 122, 24, 0.5) !important;
        box-shadow: 0 0 20px rgba(255, 122, 24, 0.4) !important;
        color: #ffb347 !important;
    }
    
    /* Ensure nav-links container handles button properly */
    .nav-header .container .nav-links {
        display: flex !important;
        align-items: center !important;
        gap: 2rem;
    }
    
    @media (max-width: 768px) {
        .nav-header .container {
            flex-direction: column;
            gap: 1rem;
        }
        
        .nav-links {
            gap: 1rem;
            flex-wrap: wrap;
            justify-content: center;
        }
        
        .nav-logo img {
            height: 40px !important;
        }
    }
    
    /* Amber gradient text */
    .text-gradient-amber {
        background: linear-gradient(135deg, #ff7a18 0%, #ffb347 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Hero title */
    .hero-title {
        font-size: 3rem;
        font-weight: 900;
        line-height: 1.2;
        margin-bottom: 1.5rem;
    }
    
    @media (min-width: 768px) {
        .hero-title {
            font-size: 4rem;
        }
    }
    
    @media (min-width: 1024px) {
        .hero-title {
            font-size: 5rem;
        }
    }
    
    /* Subtitle */
    .hero-subtitle {
        font-size: 1.125rem;
        color: #d1d5db;
        line-height: 1.75;
        margin-bottom: 1.5rem;
    }
    
    @media (min-width: 768px) {
        .hero-subtitle {
            font-size: 1.25rem;
        }
    }
    
    /* Hero image glow */
    .hero-image {
        position: relative;
    }
    
    .hero-image::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 120%;
        height: 120%;
        background: radial-gradient(circle, rgba(255, 122, 24, 0.3) 0%, transparent 70%);
        filter: blur(40px);
        z-index: -1;
    }
    
    /* Button styles */
    .stButton > button {
        background: rgba(255, 122, 24, 0.15) !important;
        border: 1px solid rgba(255, 122, 24, 0.3) !important;
        color: #ffb347 !important;
        border-radius: 9999px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        background: rgba(255, 122, 24, 0.25) !important;
        border-color: rgba(255, 122, 24, 0.5) !important;
        box-shadow: 0 0 20px rgba(255, 122, 24, 0.4) !important;
    }
    
    .btn-secondary {
        background: rgba(234, 234, 234, 0.1) !important;
        border: 1px solid rgba(234, 234, 234, 0.2) !important;
        color: #eaeaea !important;
    }
    
    .btn-secondary:hover {
        background: rgba(234, 234, 234, 0.15) !important;
        border-color: rgba(234, 234, 234, 0.3) !important;
    }
    
    /* Prediction box */
    .prediction-display {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    
    .prediction-letter {
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
        color: #fbbf24;
    }
    
    .confidence-text {
        font-size: 1.25rem;
        margin-top: 0.5rem;
        color: #eaeaea;
    }
    
    /* SDG badge */
    .sdg-badge {
        background: rgba(251, 191, 36, 0.2);
        border: 1px solid rgba(251, 191, 36, 0.3);
        padding: 0.5rem 1rem;
        border-radius: 9999px;
        color: #fbbf24;
        font-size: 0.875rem;
        display: inline-block;
        margin-top: 1rem;
    }
    
    /* Badge styles */
    .status-badge {
        padding: 0.5rem 1rem;
        border-radius: 9999px;
        font-size: 0.875rem;
        display: inline-block;
        margin: 0.25rem;
    }
    
    /* Card hover effect */
    .demo-card {
        background: rgba(18, 18, 18, 0.8);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 1rem;
        border: 1px solid rgba(255, 122, 24, 0.1);
        padding: 2rem;
        transition: all 0.3s ease;
    }
    
    .demo-card:hover {
        border-color: rgba(255, 122, 24, 0.3);
        box-shadow: 0 0 30px rgba(255, 122, 24, 0.2);
    }
    
    /* Status text */
    .status-text {
        color: #9ca3af;
        font-size: 0.875rem;
        margin-top: 1rem;
    }
    
    /* Output textarea */
    .stTextArea textarea {
        background: rgba(17, 24, 39, 0.5) !important;
        border: 1px solid #374151 !important;
        color: #e5e7eb !important;
        font-family: 'Courier New', monospace !important;
        border-radius: 0.5rem !important;
    }
    
    /* Amber glow effect */
    .amber-glow {
        filter: drop-shadow(0 0 20px rgba(255, 122, 24, 0.5));
        box-shadow: 0 0 30px rgba(255, 122, 24, 0.3);
    }
    
    .amber-glow-strong {
        filter: drop-shadow(0 0 30px rgba(255, 122, 24, 0.8));
        box-shadow: 0 0 40px rgba(255, 122, 24, 0.5);
    }
    
    /* Remove padding from main container */
    .block-container {
        padding-top: 0 !important;
        max-width: 1400px !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }
    
    /* Full width for main content */
    .main .block-container {
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        padding-top: 0;
        max-width: 1400px !important;
    }
    
    /* Ensure full width layout */
    #MainContent {
        padding-top: 0 !important;
    }
    
    /* Override Streamlit default padding */
    .stApp > header {
        display: none;
    }
    
    /* Container class for content */
    .container {
        max-width: 1400px;
        margin: 0 auto;
        padding: 0 2rem;
        width: 100%;
    }
    
    @media (max-width: 768px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        
        .container {
            padding: 0 1rem;
        }
    }
    
    /* Make navbar truly full width - break out of container */
    .nav-header {
        width: 100vw !important;
        position: relative;
        left: 50% !important;
        right: 50% !important;
        margin-left: -50vw !important;
        margin-right: -50vw !important;
        display: block !important;
        clear: both;
    }
    
    /* Remove Streamlit wrapper spacing around navbar */
    div[data-testid="stMarkdown"]:has(.nav-header),
    div[data-testid="stMarkdownContainer"]:has(.nav-header) {
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
    }
    
    /* Ensure navbar container is centered and horizontal */
    .nav-header .container {
        width: 100%;
        max-width: 1400px;
        margin: 0 auto;
        padding: 0 2rem;
        display: flex !important;
        flex-direction: row !important;
        justify-content: space-between !important;
        align-items: center !important;
    }
    
    /* Force horizontal layout for nav elements */
    .nav-header .container > * {
        display: flex !important;
    }
    
    @media (max-width: 768px) {
        .nav-header .container {
            padding: 0 1rem;
            flex-direction: column !important;
            gap: 1rem;
        }
    }
    
    /* Ensure content doesn't overflow */
    .stApp {
        overflow-x: hidden;
    }
    
    /* Emoji size in cards */
    .card-emoji {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    
    /* Section spacing */
    section {
        position: relative;
        z-index: 1;
        padding: 2rem 0;
    }
    
    /* Container */
    .container {
        max-width: 1200px;
        margin: 0 auto;
        padding: 0 1rem;
    }
    
    /* Video container */
    .video-container {
        position: relative;
        width: 100%;
        min-height: 400px;
        background: #000;
        border-radius: 1rem;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    /* Hide Streamlit wrapper around video-container */
    /* Target the wrapper created by st.markdown */
    .stMarkdown:has(#camera-video-container),
    .stMarkdown:has(.video-container),
    div[data-testid="stMarkdown"]:has(.video-container),
    div[data-testid="stMarkdownContainer"]:has(.video-container) {
        width: 100% !important;
        max-width: 100% !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Remove default Streamlit styling from video container parent */
    div[data-testid="stElementContainer"]:has(.video-container),
    div[data-testid="stElementContainer"]:has(#camera-video-container) {
        width: 100% !important;
        max-width: 100% !important;
        padding: 0 !important;
    }
    
    /* Ensure video-container itself is full width */
    #camera-video-container,
    .video-container {
        width: 100% !important;
        max-width: 100% !important;
    }
    
    /* Focus states */
    button:focus-visible,
    a:focus-visible {
        outline: 2px solid #ff7a18;
        outline-offset: 2px;
    }
    
    /* Responsive adjustments */
    @media (max-width: 768px) {
        .hero-title {
            font-size: 2.5rem;
        }
        .glass-card, .card-glass {
            padding: 1.5rem;
        }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_detector():
    """Load ML model and MediaPipe detector"""
    if not os.path.exists(TASK_MODEL_PATH):
        os.makedirs("models", exist_ok=True)
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/0.4.0/hand_landmarker.task")
        urllib.request.urlretrieve(url, TASK_MODEL_PATH)
    
    model = tf.keras.models.load_model(MODEL_PATH)
    
    with open(LABEL_MAP_PATH, "r") as f:
        char_to_idx = json.load(f)["char_to_idx"]
    idx_to_char = {v: k for k, v in char_to_idx.items()}
    
    base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    return model, idx_to_char, detector

def normalize_landmarks(landmarks):
    """Normalize hand landmarks"""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    origin = pts[0].copy()
    pts -= origin
    max_dist = np.max(np.linalg.norm(pts, axis=1))
    if max_dist > 0:
        pts /= max_dist
    return pts.flatten()

def draw_landmarks(image, landmarks):
    """Draw hand landmarks on image"""
    img = image.copy()
    h, w = img.shape[:2]
    
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(img, (cx, cy), 5, (0, 255, 0), -1)
    
    connections = [
        [0, 1], [1, 2], [2, 3], [3, 4],
        [0, 5], [5, 6], [6, 7], [7, 8],
        [0, 9], [9, 10], [10, 11], [11, 12],
        [0, 13], [13, 14], [14, 15], [15, 16],
        [0, 17], [17, 18], [18, 19], [19, 20]
    ]
    
    for connection in connections:
        start_idx, end_idx = connection
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        start_point = (int(start.x * w), int(start.y * h))
        end_point = (int(end.x * w), int(end.y * h))
        cv2.line(img, start_point, end_point, (0, 0, 255), 2)
    
    return img

def get_logo_base64():
    """Get logo as base64 string"""
    try:
        if os.path.exists("image/logo.png"):
            with open("logo.png", "rb") as img_file:
                return base64.b64encode(img_file.read()).decode()
    except:
        pass
    return None

def show_home_page():
    """Display home/dashboard page"""
    
    # Get logo as base64
    logo_b64 = get_logo_base64()
    logo_html = ""
    if logo_b64:
        logo_html = f'<img image="data:image/png;base64,{logo_b64}" alt="HandSign Logo" style="height: 60px; width: auto; object-fit: contain;">'
    else:
        logo_html = '<img src="data:image/png;base64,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" alt="HandSign Logo" style="height: 60px; width: auto; object-fit: contain;">'
    
    # Navigation Header - Full Width Horizontal Layout
    st.markdown(f"""
    <div class="nav-header">
        <div class="container">
            <div class="nav-logo">
                {logo_html}
            </div>
            <div class="nav-links">
                <a href="#home">Home</a>
                <a href="#about">About</a>
                <a href="#technology">Technology</a>
                <a href="#demo">View demo</a>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Hero Section
    st.markdown('<div class="container">', unsafe_allow_html=True)
    col1, col2 = st.columns([1.2, 1], gap="large")
    
    with col1:
        st.markdown("""
        <div style="display: flex; flex-direction: column; gap: 1.5rem;">
            <h1 class="hero-title">
                AI Sign  <span class="text-gradient-amber">Language</span><br>
                to Text
            </h1>
            <p class="hero-subtitle">
                Make communication effortless—AI powered by MediaPipe and Deep Learning translates your hand gestures instantly.
            </p>
            <div style="display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap;">
                <span class="status-badge" style="background: rgba(251, 191, 36, 0.2); border: 1px solid rgba(251, 191, 36, 0.3); color: #fbbf24;">
                    One Sign, One Meaning
                </span>
            </div>
            <div style="display: flex; align-items: center; gap: 1rem; padding-top: 1rem;">
        """, unsafe_allow_html=True)
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🚀 Try AI Now", key="hero_try_ai", use_container_width=True):
                st.session_state.page = "camera"
                st.rerun()
        with col_btn2:
            if st.button("View demo", key="hero_demo", use_container_width=True):
                st.session_state.page = "camera"
                st.rerun()
        
        st.markdown("</div></div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="hero-image" style="display: flex; justify-content: center; align-items: center;">', unsafe_allow_html=True)
        try:
            if os.path.exists("image/handsign.png"):
                st.image("image/handsign.png", use_container_width=True)
            elif os.path.exists("handsign.png"):
                st.image("handsign.png", use_container_width=True)
            else:
                st.markdown("""
                <div style="text-align: center; padding: 3rem; color: #666;">
                    <div style="font-size: 5rem></div>
                    <p>Hero Image</p>
                </div>
                """, unsafe_allow_html=True)
        except:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #666;">
                <div style="font-size: 5rem;">🤟</div>
                <p>Hero Image</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # SDG Section
    
    col_sdg1, col_sdg2, col_sdg3 = st.columns([1, 1.5, 1])
    
    with col_sdg1:
        try:
            if os.path.exists("image/gambar 1.png"):
                st.image("image/gambar 1.png", use_container_width=True)
            else:
                st.markdown('<div style="width: 192px; height: 192px; border-radius: 50%; background: rgba(255, 122, 24, 0.1); display: flex; align-items: center; justify-content: center; margin: 0 auto;">🤟</div>', unsafe_allow_html=True)
        except:
            st.markdown('<div style="width: 192px; height: 192px; border-radius: 50%; background: rgba(255, 122, 24, 0.1); display: flex; align-items: center; justify-content: center; margin: 0 auto;">🤟</div>', unsafe_allow_html=True)
    
    with col_sdg2:
        st.markdown("""
        <div style="text-align: center;">
            <p style="color: #e5e7eb; font-size: 1.125rem; line-height: 1.75; margin-bottom: 1rem;">
                Deaf people still experience barriers in communicating due to the low level of understanding of sign language in the general public
            </p>
            <div style="border-top: 1px solid rgba(251, 191, 36, 0.3); padding-top: 1rem; margin-top: 1rem;">
                <p style="color: #fbbf24; font-weight: 600; font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.05em;">
                    SDG 10 - Reduced Inequalities
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_sdg3:
        try:
            if os.path.exists("image/gambar 2.png"):
                st.image("image/gambar 2.png", use_container_width=True)
            else:
                st.markdown('<div style="width: 192px; height: 192px; border-radius: 50%; background: rgba(255, 122, 24, 0.1); display: flex; align-items: center; justify-content: center; margin: 0 auto;">🤟</div>', unsafe_allow_html=True)
        except:
            st.markdown('<div style="width: 192px; height: 192px; border-radius: 50%; background: rgba(255, 122, 24, 0.1); display: flex; align-items: center; justify-content: center; margin: 0 auto;">🤟</div>', unsafe_allow_html=True)
    
    st.markdown("</div></div>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Technology Section
    st.markdown('<div class="container">', unsafe_allow_html=True)
    st.markdown("""
    <h2 style="font-size: 2.5rem; font-weight: 900; text-align: center; margin-bottom: 3rem;">
        Powered by <span class="text-gradient-amber">Advanced AI</span>
    </h2>
    """, unsafe_allow_html=True)
    
    col_tech1, col_tech2, col_tech3 = st.columns(3)
    
    with col_tech1:
        st.markdown("""
        <div class="card-glass" style="text-align: center; padding: 1.5rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🤖</div>
            <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem;">MLP Machine Learning</h3>
            <p style="color: #9ca3af; font-size: 0.875rem;">
                 Multi-Layer Perceptron classifier trained on ASL alphabet dataset with 99% accuracy
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_tech2:
        st.markdown("""
        <div class="card-glass" style="text-align: center; padding: 1.5rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">✋</div>
            <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem;">MediaPipe Hands</h3>
            <p style="color: #9ca3af; font-size: 0.875rem;">
                Real-time hand landmark detection with 21 keypoints for precise gesture recognition
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_tech3:
        st.markdown("""
        <div class="card-glass" style="text-align: center; padding: 1.5rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">📊</div>
            <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem;">29 Classes</h3>
            <p style="color: #9ca3af; font-size: 0.875rem;">
                Supports A-Z alphabet, space, delete, and nothing gestures for complete communication
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Try AI Demo Section
    st.markdown("""
    <h2 style="font-size: 2.5rem; font-weight: 900; text-align: center; margin-bottom: 3rem;">
        Try the <span class="text-gradient-amber">AI Sign</span> Language Demo
    </h2>
    """, unsafe_allow_html=True)
    
    col_demo1, col_demo2 = st.columns(2)
    # AI Sign Recognition Output Panel
    st.markdown("""
    <div class="card-glass" style="max-width: 672px; margin: 0 auto; padding: 1.5rem;">
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem;">
            <h3 style="font-size: 1.25rem; font-weight: 700;">AI Sign Recognition</h3>
            <div style="font-size: 0.75rem; padding: 0.25rem 0.75rem; border-radius: 9999px; background: rgba(31, 41, 55, 0.5); color: #9ca3af;">
                Ready
            </div>
        </div>
        <p style="color: #9ca3af; font-size: 0.875rem; margin-bottom: 1rem;">
            Powered by MLP Machine Learning model trained on ASL alphabet dataset. Detects 29 classes including A-Z, space, delete, and nothing gestures.
        </p>
        <div style="display: flex; gap: 1rem; margin-bottom: 1rem;">
    """, unsafe_allow_html=True)


    if st.button("📷 Start AI Detection", key="ai_start", use_container_width=True):
        st.session_state.page = "camera"
        st.rerun()
    
    st.markdown("""
        </div>
        <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid rgba(251, 191, 36, 0.3);">
            <p style="font-size: 0.75rem; color: #6b7280;">
                <strong>Note:</strong> Make sure Flask API server is running on <code style="background: rgba(31, 41, 55, 0.5); padding: 0.125rem 0.25rem; border-radius: 0.25rem;">localhost:5000</code> for AI model detection. 
                The app will use simple detection mode if API is unavailable.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div style="padding: 3rem 1rem; border-top: 1px solid rgba(251, 191, 36, 0.2); margin-top: 4rem;">
        <div class="container">
            <div style="display: grid; grid-template-columns: 1fr; gap: 2rem; margin-bottom: 2rem;">
                <div style="display: flex; flex-direction: column; gap: 1rem;">
                    <p style="color: #6b7280; font-size: 0.875rem;">©2025 HandSign. All rights reserved.</p>
                </div>
                <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem;">
                    <div style="display: flex; flex-direction: column; gap: 0.5rem;">
                        <a href="#home" style="color: #9ca3af; text-decoration: none; transition: color 0.3s;" onmouseover="this.style.color='#fbbf24'" onmouseout="this.style.color='#9ca3af'">Home</a>
                        <a href="#about" style="color: #9ca3af; text-decoration: none; transition: color 0.3s;" onmouseover="this.style.color='#fbbf24'" onmouseout="this.style.color='#9ca3af'">About</a>
                        <a href="#camera" style="color: #9ca3af; text-decoration: none; transition: color 0.3s;" onmouseover="this.style.color='#fbbf24'" onmouseout="this.style.color='#9ca3af'">Camera</a>
                    </div>
                    <div style="display: flex; flex-direction: column; gap: 0.5rem;">
                        <a href="#" style="color: #9ca3af; text-decoration: none; transition: color 0.3s;" onmouseover="this.style.color='#fbbf24'" onmouseout="this.style.color='#9ca3af'">Instagram</a>
                        <a href="#" style="color: #9ca3af; text-decoration: none; transition: color 0.3s;" onmouseover="this.style.color='#fbbf24'" onmouseout="this.style.color='#9ca3af'">Tiktok</a>
                        <a href="#" style="color: #9ca3af; text-decoration: none; transition: color 0.3s;" onmouseover="this.style.color='#fbbf24'" onmouseout="this.style.color='#9ca3af'">WhatsApp</a>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def show_camera_page():
    """Display camera detection page"""
    
    # Get logo as base64
    logo_b64 = get_logo_base64()
    logo_html = ""
    if logo_b64:
        logo_html = f'<img image="data:image/png;base64,{logo_b64}" alt="HandSign Logo" style="height: 60px; width: auto; object-fit: contain;">'
    else:
        logo_html = '<div style="font-size: 1.75rem; font-weight: 700; color: #ff7a18;">🤟 HandSign</div>'
    
    # Navigation Header - Full Width Horizontal Layout with Back Button in Navbar
    st.markdown(f"""
    <div class="nav-header">
        <div class="container">
            <div class="nav-logo">
                {logo_html}
            </div>
            <div class="nav-links">
    """, unsafe_allow_html=True)
    
    # Button in navbar - styled to match navbar
    if st.button("← Back to Home", key="back_home", use_container_width=False):
        st.session_state.page = "home"
        st.rerun()
    
    st.markdown("""
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Title
    st.markdown("""
    <div class="container" style="text-align: center; margin-bottom: 2rem;">
        <h1 style="font-size: 2.5rem; font-weight: 900; margin-bottom: 1rem;">
            AI Sign Language Detection
        </h1>
        <p style="color: #9ca3af; max-width: 672px; margin: 0 auto;">
            Real-time ASL alphabet detection (A-Z) powered by MLP Machine Learning and MediaPipe Hands
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    try:
        model, idx_to_char, detector = load_model_and_detector()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return
    
    # Two column layout
    st.markdown('<div class="container">', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        # Camera Panel
        st.markdown("""
        <h2 style="font-size: 1.5rem; font-weight: 700; margin-bottom: 1rem;">Live Camera Feed</h2>
        """, unsafe_allow_html=True)
        
        # Video container - camera will be placed inside
        camera_placeholder = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
        
        status_placeholder = st.empty()
        stats_placeholder = st.empty()
        
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Control Buttons
        st.markdown("""
        <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 1rem;">Controls</h3>
        """, unsafe_allow_html=True)
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            start_button = st.button("Start detection", key="start", use_container_width=True)
            stop_button = st.button("Stop", key="stop", use_container_width=True)
        with col_btn2:
            show_landmarks = st.checkbox("Show Landmarks", value=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        
        
        # Current Gesture Display
        st.markdown("""
        <h3 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 1rem;">Current Gesture</h3>
        """, unsafe_allow_html=True)
        gesture_placeholder = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'camera_running' not in st.session_state:
        st.session_state.camera_running = False
    if 'pred_buffer' not in st.session_state:
        st.session_state.pred_buffer = deque(maxlen=SMOOTHING)
    if 'output_text' not in st.session_state:
        st.session_state.output_text = ""
    if 'last_char' not in st.session_state:
        st.session_state.last_char = None
    if 'char_count' not in st.session_state:
        st.session_state.char_count = 0
    
    if start_button:
        st.session_state.camera_running = True
    if stop_button:
        st.session_state.camera_running = False
    

    
    # Camera loop
    if st.session_state.camera_running:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            status_placeholder.error("❌ Cannot access camera")
            st.session_state.camera_running = False
            return
        
        fps_time = time.time()
        frame_count = 0
        
        while st.session_state.camera_running:
            ret, frame = cap.read()
            if not ret:
                break
                  
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)
            
            label_to_show = None
            conf_to_show = None
            hands_detected = 0
            
            if result.hand_landmarks:
                hands_detected = len(result.hand_landmarks)
                lm = result.hand_landmarks[0]

                if show_landmarks:
                    frame = draw_landmarks(frame, lm)
                
                vec = normalize_landmarks(lm)
                vec = np.expand_dims(vec, axis=0)
                pred = model.predict(vec, verbose=0)[0]
                cls = int(np.argmax(pred))
                conf = float(pred[cls])
                
                st.session_state.pred_buffer.append(cls)
                stable_cls = max(set(st.session_state.pred_buffer), 
                                key=st.session_state.pred_buffer.count)
                stable_label = idx_to_char.get(stable_cls, "?")
                
                if conf >= 0.7:
                    label_to_show = stable_label
                    conf_to_show = conf * 100.0
                    
                    # Add to output if stable
                    if stable_label != st.session_state.last_char:
                        st.session_state.char_count = 1
                        st.session_state.last_char = stable_label
                    else:
                        st.session_state.char_count += 1
                        if st.session_state.char_count == 5:  # Add after 5 stable frames
                            st.session_state.output_text += stable_label
                    
                    text = f"{label_to_show} ({conf_to_show:.1f}%)"
                    cv2.putText(frame, text, (30, 60),
                              cv2.FONT_HERSHEY_SIMPLEX, 2,
                              (0, 255, 0), 3)
                else:
                    cv2.putText(frame, "LOW CONFIDENCE", (30, 60),
                              cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                              (0, 165, 255), 3)
            else:
                cv2.putText(frame, "NO HAND DETECTED", (30, 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                          (0, 0, 255), 3)
                st.session_state.last_char = None
                st.session_state.char_count = 0
                
            # Calculate FPS
            frame_count += 1
            if frame_count % 10 == 0:
                fps = 10 / (time.time() - fps_time)
                fps_time = time.time()
            else:
                fps = 0
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            camera_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Update status
            if label_to_show:
                status_placeholder.success(f"✓ Detecting: {label_to_show}")
            else:
                status_placeholder.info("⏳ Waiting for hand sign...")
            
            if fps > 0:
                stats_placeholder.text(f"FPS: {fps:.1f} | Hands: {hands_detected}")
            
            # Update gesture display
            if label_to_show:
                gesture_placeholder.markdown(f"""
                <div style="font-size: 2rem; font-weight: 700; color: #fbbf24; margin-bottom: 0.5rem;">
                    {label_to_show}
                </div>
                <p style="color: #9ca3af; font-size: 0.875rem;">
                    Confidence: {conf_to_show:.1f}%
                </p>
                """, unsafe_allow_html=True)
            else:
                gesture_placeholder.markdown("""
                <div style="font-size: 2rem; font-weight: 700; color: #9ca3af; margin-bottom: 0.5rem;">
                    -
                </div>
                <p style="color: #9ca3af; font-size: 0.875rem;">
                    No gesture detected
                </p>
                """, unsafe_allow_html=True)
            
            time.sleep(0.03)  # ~30 FPS
        
        cap.release()
    else:
        camera_placeholder.info("👆 Click 'Start Detection' to begin")
        status_placeholder.text("Waiting to start...")
        stats_placeholder.text("FPS: 0 | Hands: 0")
        gesture_placeholder.markdown("""
        <div style="font-size: 2rem; font-weight: 700; color: #9ca3af; margin-bottom: 0.5rem;">
            -
        </div>
        <p style="color: #9ca3af; font-size: 0.875rem;">
            No gesture detected
        </p>
        """, unsafe_allow_html=True)

def main():
    # Initialize page state
    if 'page' not in st.session_state:
        st.session_state.page = "home"
    
    # Route to appropriate page
    if st.session_state.page == "home":
        show_home_page()
    else:
        show_camera_page()

if __name__ == "__main__":
    main()