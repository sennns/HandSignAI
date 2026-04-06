import os
import cv2
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage, ImageFormat

DATASET_DIR = "datasets/asl_alphabet_train"  # path dataset 
OUT_PATH = "asl_landmarks_dataset_v2.npz"  # Nama output file (versi sederhana)
TASK_MODEL_PATH = "models/hand_landmarker.task"

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# DOWNLOAD MODEL JIKA BELUM ADA
if not os.path.exists(TASK_MODEL_PATH):
    print("[INFO] Downloading hand_landmarker...")
    import urllib.request
    os.makedirs("models", exist_ok=True)
    url = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/0.4.0/hand_landmarker.task"
    )
    urllib.request.urlretrieve(url, TASK_MODEL_PATH)

# INISIASI MEDIAPIPE
base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

def normalize_landmarks(landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    origin = pts[0].copy()
    pts -= origin
    max_dist = np.max(np.linalg.norm(pts, axis=1))
    if max_dist > 0:
        pts /= max_dist
    return pts.flatten()

X = []
Y = []

total = 0
detected = 0
missing = 0

print(f"[INFO] Mulai ekstraksi landmark dari: {DATASET_DIR}")

# Proses setiap folder dalam dataset
for label in sorted(os.listdir(DATASET_DIR)):
    label_path = os.path.join(DATASET_DIR, label)
    
    # Pastikan ini adalah folder yang valid
    if not os.path.isdir(label_path):
        continue
    
    # Label folder bisa lebih dari satu huruf, pastikan nama folder diubah sesuai
    label_char = label.lower()

    print(f"[INFO] Proses folder '{label_char}' ...")  # Menampilkan nama folder yang sedang diproses

    # Proses setiap file dalam folder
    for fname in os.listdir(label_path):
        ext = os.path.splitext(fname)[1].lower()
        
        if ext not in VALID_EXT:
            continue

        total += 1
        img_path = os.path.join(label_path, fname)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Konversi gambar ke RGB untuk MediaPipe
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
        
        # Deteksi landmark tangan
        result = detector.detect(mp_image)

        if result.hand_landmarks:
            vec = normalize_landmarks(result.hand_landmarks[0])
            X.append(vec)
            Y.append(label_char)
            detected += 1
        else:
            missing += 1
            print(f"[INFO] Tidak ada tangan terdeteksi di gambar: {img_path}")

# Informasi tentang jumlah gambar yang diproses
print(f"[INFO] Total gambar:    {total}")
print(f"[INFO] Landmark sukses: {detected}")
print(f"[INFO] Tanpa tangan:    {missing}")

# Konversi X dan Y menjadi numpy array
X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=object)

# Simpan dataset ke file dengan nama unik
np.savez(OUT_PATH, X=X, y=Y)
print(f"[INFO] Dataset landmark tersimpan di: {OUT_PATH}")
print("[DONE]")
