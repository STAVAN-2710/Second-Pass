#!/usr/bin/env bash
# cloud_setup.sh — Run this on a fresh Vast.ai / RunPod instance (Ubuntu + CUDA 12.x)
# Expected instance: RTX 3090 or RTX 4090, CUDA 12.1+, Python 3.11

set -e

echo "=== Second Pass — Cloud GPU Setup ==="
echo "Target: RTX 3090/4090, CUDA 12.1, Python 3.11"
echo ""

# --- 1. System Python ---
echo "--- Python version ---"
python3 --version || { echo "ERROR: python3 not found"; exit 1; }

# --- 2. Install pip deps (CUDA torch) ---
echo ""
echo "--- Installing PyTorch (CUDA 12.1) ---"
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo ""
echo "--- Installing other deps ---"
pip install transformers accelerate sentence-transformers datasets evaluate tqdm

# --- 3. Clone repo (if not already there) ---
echo ""
echo "--- Cloning RAG-Retrieval ---"
if [ ! -d "vendor/RAG-Retrieval" ]; then
    mkdir -p vendor
    git clone https://github.com/NovaSearch-Team/RAG-Retrieval.git vendor/RAG-Retrieval
else
    echo "vendor/RAG-Retrieval already exists, skipping"
fi

# Install RAG-Retrieval deps
pip install -r vendor/RAG-Retrieval/requirements.txt

# --- 4. Verify GPU ---
echo ""
echo "--- GPU check ---"
python3 -c "
import torch
print(f'torch version:  {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU:            {torch.cuda.get_device_name(0)}')
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'VRAM:           {mem:.1f} GB')
else:
    print('ERROR: CUDA not available — check CUDA version and torch wheel')
    exit(1)
"

# --- 5. Run smoke test ---
echo ""
echo "--- Running smoke test ---"
python3 smoke_test.py

echo ""
echo "=== Setup complete. GPU verified. ==="
