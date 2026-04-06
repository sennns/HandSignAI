# GPU Setup Guide for TensorFlow

## Check Current GPU Status
```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## Windows Setup (RTX 3050)

### 1. Check NVIDIA Driver
```bash
nvidia-smi
```

Should show your GPU info. If not, install NVIDIA drivers:
- Download from: https://www.nvidia.com/Download/index.aspx
- Select: RTX 3050 Laptop GPU

### 2. Install CUDA Toolkit 11.8

TensorFlow 2.13 requires CUDA 11.8:

1. Download: https://developer.nvidia.com/cuda-11-8-0-download-archive
2. Select: Windows > x86_64 > 11 > exe (local)
3. Install with default settings

### 3. Install cuDNN 8.6

1. Create NVIDIA account: https://developer.nvidia.com/cudnn
2. Download cuDNN 8.6 for CUDA 11.8
3. Extract ZIP file
4. Copy files to CUDA directory: