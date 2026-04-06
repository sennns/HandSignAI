import cv2
import numpy as np
import tensorflow as tf
import json
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage, ImageFormat

MODEL_PATH = "asl_landmarks_mlp_v3.h5"
LABEL_MAP_PATH = "asl_label_map_v1.json"
TASK_MODEL_PATH = "models/hand_landmarker.task"

SMOOTHING = 7
pred_buffer = deque(maxlen=SMOOTHING)

# Load model & label map
print("[INFO] Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_MAP_PATH, "r") as f:
    char_to_idx = json.load(f)["char_to_idx"]
idx_to_char = {v: k for k, v in char_to_idx.items()}
print("[INFO] Classes:", idx_to_char)

# Download task model
import os, urllib.request
if not os.path.exists(TASK_MODEL_PATH):
    print("[INFO] Downloading hand_landmarker.task...")
    os.makedirs("models", exist_ok=True)
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "hand_landmarker/hand_landmarker/0.4.0/hand_landmarker.task")
    urllib.request.urlretrieve(url, TASK_MODEL_PATH)

# Setup mediapipe hand landmarker
base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)

def normalize_landmarks(landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    origin = pts[0].copy()
    pts -= origin
    max_dist = np.max(np.linalg.norm(pts, axis=1))
    if max_dist > 0:
        pts /= max_dist
    return pts.flatten()   # (63,)

# Function to draw landmarks
def draw_landmarks(image, landmarks):
    # Gambar titik untuk setiap landmark tangan
    for lm in landmarks:
        h, w, _ = image.shape
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), 5, (0, 255, 0), -1)
    
    # Menyambungkan landmarks untuk menampilkan struktur tangan
    connections = [
        [0, 1], [1, 2], [2, 3], [3, 4],  # Thumb
        [0, 5], [5, 6], [6, 7], [7, 8],  # Index
        [0, 9], [9, 10], [10, 11], [11, 12],  # Middle
        [0, 13], [13, 14], [14, 15], [15, 16],  # Ring
        [0, 17], [17, 18], [18, 19], [19, 20]  # Pinky
    ]
    
    # Gambar garis antar sendi
    for connection in connections:
        start_idx, end_idx = connection
        start = landmarks[start_idx]
        end = landmarks[end_idx]
        
        start_point = int(start.x * image.shape[1]), int(start.y * image.shape[0])
        end_point = int(end.x * image.shape[1]), int(end.y * image.shape[0])
        
        cv2.line(image, start_point, end_point, (0, 0, 255), 2)

# Webcam loop 
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Kamera tidak ditemukan.")
    exit()

print("[INFO] Webcam started. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    label_to_show = None
    conf_to_show = None

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        vec = normalize_landmarks(lm)
        vec = np.expand_dims(vec, axis=0)

        pred = model.predict(vec, verbose=0)[0]
        cls = int(np.argmax(pred))
        conf = float(pred[cls])

        pred_buffer.append(cls)
        stable_cls = max(set(pred_buffer), key=pred_buffer.count)
        stable_label = idx_to_char.get(stable_cls, "?")

        label_to_show = stable_label
        conf_to_show = conf * 100.0
        
        # Draw landmarks
        draw_landmarks(frame, lm)

    if label_to_show is not None:
        text = f"{label_to_show} ({conf_to_show:.1f}%)"
        cv2.putText(frame, text, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2,
                    (0, 255, 0), 3)
    else:
        cv2.putText(frame, "NO HAND",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2,
                    (0, 0, 255), 3)

    cv2.imshow("ASL Landmarks - Realtime", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
