#!/bin/bash

# Jetson Orin GPU Diagnostics
# Monitors GPU health and identifies issues
# Usage: ./gpu_diagnostics.sh

set -e

echo "========================================"
echo "Jetson Orin GPU Diagnostics"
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

echo "═══════════════════════════════════════"
echo "CUDA & PyTorch Status"
echo "═══════════════════════════════════════"
$PYTHON_BIN -c "
import torch
import sys

print(f'PyTorch Version: {torch.__version__}')
print(f'CUDA Version: {torch.version.cuda}')
print(f'GPU Available: {torch.cuda.is_available()}')

if torch.cuda.is_available():
    print(f'GPU Count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  Device {i}: {torch.cuda.get_device_name(i)}')
        print(f'    Total Memory: {props.total_memory / 1e9:.2f}GB')
        print(f'    Compute Capability: {props.major}.{props.minor}')
"

echo ""
echo "═══════════════════════════════════════"
echo "GPU Memory Status"
echo "═══════════════════════════════════════"
$PYTHON_BIN -c "
import torch

if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated(0) / 1e9
    reserved = torch.cuda.memory_reserved(0) / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    available = total - allocated
    
    print(f'Total Memory:      {total:.2f}GB')
    print(f'Allocated:         {allocated:.2f}GB ({allocated/total*100:.1f}%)')
    print(f'Reserved:          {reserved:.2f}GB ({reserved/total*100:.1f}%)')
    print(f'Available:         {available:.2f}GB ({available/total*100:.1f}%)')
    
    if available < 1.0:
        print('')
        print('⚠️  WARNING: Low GPU memory available!')
        print('   Run: gpu_reset.sh')
    elif available < 2.0:
        print('')
        print('⚠️  CAUTION: Limited GPU memory')
    else:
        print('')
        print('✓ GPU Memory Status: OK')
else:
    print('GPU NOT AVAILABLE')
"

echo ""
echo "═══════════════════════════════════════"
echo "OpenCV CUDA Support"
echo "═══════════════════════════════════════"
$PYTHON_BIN -c "
import cv2

if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
    print(f'✓ OpenCV CUDA Enabled')
    print(f'  CUDA Devices: {cv2.cuda.getCudaEnabledDeviceCount()}')
    print(f'  Device Name: {cv2.cuda.printCudaDeviceInfo(0)}')
else:
    print('⚠️  OpenCV CUDA NOT available')
"

echo ""
echo "═══════════════════════════════════════"
echo "Model Files Check"
echo "═══════════════════════════════════════"
WEIGHTS_DIR="$REPO_ROOT/weights"
if [[ -d "$WEIGHTS_DIR" ]]; then
    model_count=$(find "$WEIGHTS_DIR" -name "*.pt" 2>/dev/null | wc -l)
    echo "✓ Found $model_count YOLO model files"
    du -sh "$WEIGHTS_DIR" 2>/dev/null | awk '{print "  Total size: " $1}'
else
    echo "⚠️  Weights directory not found"
fi

echo ""
echo "═══════════════════════════════════════"
echo "System Information"
echo "═══════════════════════════════════════"

if [[ -f /proc/cpuinfo ]]; then
    cpu_model=$(grep "^Hardware" /proc/cpuinfo | head -1 | awk -F': ' '{print $2}')
    cpu_count=$(grep -c "^processor" /proc/cpuinfo)
    echo "CPU: $cpu_model ($cpu_count cores)"
fi

if [[ -f /proc/meminfo ]]; then
    total_ram=$(grep "^MemTotal" /proc/meminfo | awk '{print int($2/1024/1024) "GB"}')
    echo "RAM: $total_ram"
fi

if [[ -f /sys/class/thermal/thermal_zone0/temp ]]; then
    temp_c=$(cat /sys/class/thermal/thermal_zone0/temp | awk '{print int($1/1000)}')
    echo "GPU Temp: ${temp_c}°C"
    if [[ $temp_c -gt 60 ]]; then
        echo "  ⚠️  GPU running warm - may cause throttling"
    fi
fi

echo ""
echo "═══════════════════════════════════════"
echo "Recommendations"
echo "═══════════════════════════════════════"
$PYTHON_BIN -c "
import torch

if torch.cuda.is_available():
    available = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)) / 1e9
    
    if available < 1.0:
        print('🔴 CRITICAL: Run gpu_reset.sh before next pipeline')
    elif available < 2.0:
        print('🟡 WARNING: Limited memory - may have intermittent issues')
        print('          Run: gpu_reset.sh')
    else:
        print('🟢 GPU Status: Ready for processing')
        print('          Run: ./run_preview_integrated_fast.sh <video>')
"

echo ""
