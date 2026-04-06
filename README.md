# ASL Sign Language Detection

Real-time American Sign Language (ASL) alphabet detection using deep learning.

## Project Overview

- **Goal**: Detect ASL alphabet (A-Z) in real-time using webcam
- **Model**: MobileNetV2 with Transfer Learning
- **Dataset**: ASL Alphabet (87,000 images)
- **Expected Accuracy**: 95%+
- **Deployment**: Flask web application

## System Requirements

- **OS**: Windows 10/11, Linux, or macOS
- **Python**: 3.8 - 3.10
- **RAM**: 8GB minimum (16GB recommended)
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)
  - RTX 3050 or better
  - 4GB VRAM minimum

## Hardware Specs (Development)

- CPU: Intel Core i5-12500H
- GPU: NVIDIA RTX 3050 (4GB VRAM)
- RAM: 16GB

---

## Setup Instructions

### 1. Clone/Create Project
```bash
mkdir ASL_SignLanguage
cd ASL_SignLanguage
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify GPU Support (Optional)
```bash
python -c "import tensorflow as tf; print('GPU Available:', tf.config.list_physical_devices('GPU'))"
```

Expected output: