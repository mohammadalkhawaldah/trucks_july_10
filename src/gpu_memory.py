"""
GPU Memory Management Utilities
Provides functions for efficient GPU memory management and frame processing.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional

import cv2
import torch


def clear_gpu_cache() -> None:
    """Clear GPU cache and collect garbage."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception as e:
            logging.debug(f"GPU cache clear error: {e}")


def aggressive_gc_collect() -> None:
    """Perform aggressive garbage collection for memory-constrained devices (Orin)."""
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception as e:
        logging.debug(f"Aggressive GC failed: {e}")


def get_gpu_memory_usage() -> dict[str, float]:
    """Get current GPU memory usage in MB and GB."""
    if not torch.cuda.is_available():
        return {"used_mb": 0, "total_mb": 0, "used_gb": 0, "total_gb": 0}
    
    try:
        allocated = torch.cuda.memory_allocated(0) / 1024 / 1024  # MB
        total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024  # MB
        return {
            "used_mb": allocated,
            "total_mb": total,
            "used_gb": allocated / 1024,
            "total_gb": total / 1024,
            "usage_percent": (allocated / total * 100) if total > 0 else 0,
        }
    except Exception as e:
        logging.debug(f"GPU memory query error: {e}")
        return {"used_mb": 0, "total_mb": 0, "used_gb": 0, "total_gb": 0, "usage_percent": 0}


def log_gpu_memory(logger: Optional[logging.Logger] = None, prefix: str = "") -> None:
    """Log current GPU memory usage."""
    mem = get_gpu_memory_usage()
    msg = f"{prefix} GPU Memory: {mem['used_mb']:.1f}MB / {mem['total_mb']:.1f}MB ({mem['usage_percent']:.1f}%)"
    if logger:
        logger.info(msg)
    else:
        print(msg)


def resize_frame_for_gpu(
    frame: cv2.Mat,
    target_width: int = 640,
    target_height: int = 360,
    preserve_aspect: bool = True,
) -> tuple[cv2.Mat, tuple[float, float]]:
    """
    Resize frame for GPU processing to reduce memory usage.
    
    Args:
        frame: Input frame (BGR)
        target_width: Target width
        target_height: Target height
        preserve_aspect: Preserve aspect ratio
    
    Returns:
        Tuple of (resized_frame, scale_factors)
    """
    orig_h, orig_w = frame.shape[:2]
    
    if preserve_aspect:
        scale = min(target_width / orig_w, target_height / orig_h, 1.0)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
    else:
        new_w = target_width
        new_h = target_height
        scale = 1.0
    
    if new_w == orig_w and new_h == orig_h:
        return frame, (1.0, 1.0)
    
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, (scale, scale)


def setup_gpu_for_inference(device: str, logger: Optional[logging.Logger] = None) -> None:
    """Setup GPU for inference mode."""
    if device == "cpu" or not torch.cuda.is_available():
        return
    
    try:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if logger:
            logger.info("GPU prepared for inference")
    except Exception as e:
        if logger:
            logger.warning(f"GPU setup error: {e}")


def cleanup_gpu_after_inference(logger: Optional[logging.Logger] = None) -> None:
    """Cleanup GPU memory after inference."""
    clear_gpu_cache()
    if logger:
        mem = get_gpu_memory_usage()
        logger.debug(f"GPU cleanup done. Memory: {mem['used_mb']:.1f}MB / {mem['total_mb']:.1f}MB")


class GPUMemoryContext:
    """Context manager for GPU memory management."""
    
    def __init__(self, device: str, clear_before: bool = True, clear_after: bool = True):
        """
        Initialize GPU memory context.
        
        Args:
            device: Device to use ("cuda", "0", "cpu")
            clear_before: Clear GPU cache before operation
            clear_after: Clear GPU cache after operation
        """
        self.device = device
        self.clear_before = clear_before and torch.cuda.is_available()
        self.clear_after = clear_after and torch.cuda.is_available()
    
    def __enter__(self):
        if self.clear_before:
            clear_gpu_cache()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.clear_after:
            clear_gpu_cache()
        return False


class FrameResizer:
    """Utility for consistent frame resizing with scale tracking."""
    
    def __init__(self, target_width: int = 640, target_height: int = 360):
        """Initialize frame resizer."""
        self.target_width = target_width
        self.target_height = target_height
    
    def resize(self, frame: cv2.Mat) -> tuple[cv2.Mat, tuple[float, float]]:
        """Resize frame."""
        return resize_frame_for_gpu(
            frame,
            self.target_width,
            self.target_height,
            preserve_aspect=True
        )
    
    def scale_boxes(self, boxes: list[tuple], scale_x: float, scale_y: float) -> list[tuple]:
        """Scale bounding boxes back to original frame size."""
        scaled = []
        for box in boxes:
            if len(box) >= 4:
                x1, y1, x2, y2 = box[:4]
                scaled_box = (
                    x1 / scale_x,
                    y1 / scale_y,
                    x2 / scale_x,
                    y2 / scale_y,
                ) + box[4:]
                scaled.append(scaled_box)
            else:
                scaled.append(box)
        return scaled
