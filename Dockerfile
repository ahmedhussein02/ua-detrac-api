FROM nvidia/cuda:12.6.0-runtime-ubuntu22.04

WORKDIR /app

# --- Install system dependencies ---
RUN apt-get update && apt-get install -y \
    python3-dev python3-pip python3-venv \
    build-essential cmake git curl wget unzip \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# --- Upgrade pip ---
RUN python3 -m pip install --upgrade pip

# --- Install PyTorch (CUDA 12.6 build) ---
RUN pip install torch==2.8.0+cu126 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# --- Install Detectron2 ---
RUN pip install 'git+https://github.com/facebookresearch/detectron2.git'

# --- Copy only requirements first (caches deps if code changes) ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Copy the rest of the app ---
COPY . .

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
