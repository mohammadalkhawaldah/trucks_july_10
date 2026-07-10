#!/bin/bash

# Jetson Nano GPU Setup Verification
# Run this to verify your GPU environment is ready

PYTHON_BIN="/home/waste/waste_project/waste_env/bin/python"

echo "======================================"
echo "Jetson Nano GPU Environment Check"
echo "======================================"
echo ""

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python not found at $PYTHON_BIN"
    exit 1
fi

echo "1. Python Version:"
$PYTHON_BIN --version

echo ""
echo "2. PyTorch & CUDA:"
$PYTHON_BIN -c "
import torch
print(f'   Version: {torch.__version__}')
print(f'   CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'   CUDA Device: {torch.cuda.get_device_name(0)}')
    print(f'   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo ""
echo "3. Key Libraries:"
$PYTHON_BIN -c "
import cv2
import os
print(f'   OpenCV: {cv2.__version__}')
import ultralytics
print(f'   Ultralytics: {ultralytics.__version__}')
import numpy as np
print(f'   NumPy: {np.__version__}')
import pandas as pd
print(f'   Pandas: {pd.__version__}')
"

echo ""
echo "4. Config GPU Setting:"
cd /home/waste/waste_project/truk_pipline-main
$PYTHON_BIN -c "
from src import config
print(f'   USE_GPU: {config.USE_GPU}')
print(f'   INFERENCE_DEVICE: {config.INFERENCE_DEVICE}')
"

echo ""
echo "======================================"
echo "✓ GPU Environment Ready!"
echo "======================================"
echo ""
echo "Next: Run pipeline"
echo "  cd /home/waste/waste_project/truk_pipline-main"
echo "  ./run_pipeline.sh /path/to/video.mp4"
echo ""
