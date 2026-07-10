#!/bin/bash

# Jetson Orin GPU Cleanup & Diagnostics
# Clears GPU cache and resets CUDA state for reliable execution
# Usage: ./gpu_reset.sh

set -e

echo "========================================"
echo "Jetson Orin GPU Cleanup & Reset"
echo "========================================"
echo ""

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Find venv
find_venv() {
    local parent_dir=$(dirname "$REPO_ROOT")
    if [[ -d "$parent_dir/waste_env/bin" ]]; then
        echo "$parent_dir/waste_env"
    elif [[ -d "$HOME/waste_env/bin" ]]; then
        echo "$HOME/waste_env"
    elif [[ -d "$HOME/.venv/bin" ]]; then
        echo "$HOME/.venv"
    fi
}

VENV_PATH=$(find_venv)
PYTHON_BIN="$VENV_PATH/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python not found"
    exit 1
fi

echo "[1/5] GPU Status Before Cleanup..."
$PYTHON_BIN -c "
import torch
if torch.cuda.is_available():
    print(f'Device: {torch.cuda.get_device_name(0)}')
    print(f'Memory Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB')
    print(f'Memory Reserved: {torch.cuda.memory_reserved(0) / 1e9:.2f}GB')
    print(f'Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB')
else:
    print('GPU NOT AVAILABLE')
"

echo ""
echo "[2/5] Clearing Python cache..."
find "$REPO_ROOT" -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find "$REPO_ROOT" -type f -name "*.pyc" -delete 2>/dev/null || true

echo "[3/5] Clearing GPU memory (CUDA cache)..."
$PYTHON_BIN -c "
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print('✓ CUDA cache cleared')
    print(f'Memory After Clear: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB / {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB')
else:
    print('GPU NOT AVAILABLE')
"

echo ""
echo "[4/5] Clearing temporary files..."
rm -rf "$REPO_ROOT/outputs/*.jsonl" 2>/dev/null || true
rm -rf "$REPO_ROOT/truck_size_2/auto_outputs" 2>/dev/null || true
echo "✓ Temp files cleared"

echo ""
echo "[5/5] GPU Status After Cleanup..."
$PYTHON_BIN -c "
import torch
if torch.cuda.is_available():
    print(f'Device: {torch.cuda.get_device_name(0)}')
    print(f'Memory Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB')
    print(f'Memory Reserved: {torch.cuda.memory_reserved(0) / 1e9:.2f}GB')
    print(f'Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB')
    print('✓ GPU READY FOR USE')
else:
    print('GPU NOT AVAILABLE')
"

echo ""
echo "========================================"
echo "✓ GPU Reset Complete!"
echo "========================================"
echo ""
echo "Next: Run pipeline with:"
echo "  ./run_preview_integrated_fast.sh <video.mp4>"
echo ""
