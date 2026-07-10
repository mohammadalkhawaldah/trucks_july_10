from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# Import config for CUDA settings
from . import config


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_file: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def list_image_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files)


def load_image_bgr(image_path: Path):
    """Load image with CUDA acceleration if available."""
    if config.USE_OPENCV_CUDA:
        try:
            # Load image on GPU using CUDA-accelerated decoder
            gpu_mat = cv2.cuda_GpuMat()
            gpu_mat = cv2.cuda.imread(str(image_path))
            if gpu_mat.empty():
                raise ValueError(f"Failed to load image: {image_path}")
            # Download from GPU to CPU for processing
            image = gpu_mat.download()
            return image
        except Exception as e:
            # Fallback to CPU if CUDA imread fails
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            return image
    else:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        return image


def save_image_bgr(image_path: Path, image_array) -> bool:
    """Save image with CUDA acceleration if available."""
    try:
        if config.USE_OPENCV_CUDA and hasattr(image_array, 'upload'):
            # If already a GPU matrix, download first
            image_array = image_array.download() if hasattr(image_array, 'download') else image_array
        return cv2.imwrite(str(image_path), image_array)
    except Exception:
        # Fallback to regular save
        return cv2.imwrite(str(image_path), image_array)


def clamp_xyxy(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[int, int, int, int]:
    x1_i = max(0, min(int(round(x1)), width - 1))
    y1_i = max(0, min(int(round(y1)), height - 1))
    x2_i = max(0, min(int(round(x2)), width))
    y2_i = max(0, min(int(round(y2)), height))
    if x2_i <= x1_i:
        x2_i = min(width, x1_i + 1)
    if y2_i <= y1_i:
        y2_i = min(height, y1_i + 1)
    return x1_i, y1_i, x2_i, y2_i


def resize_frame_for_gpu(
    frame: np.ndarray,
    target_width: int = 640,
    target_height: int = 360,
    use_cuda: bool | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Resize frame to smaller dimensions before GPU processing.
    
    This reduces GPU memory usage and improves inference speed on Jetson Orin.
    
    Args:
        frame: Input frame (BGR numpy array)
        target_width: Target width in pixels (default: 640)
        target_height: Target height in pixels (default: 360)
        use_cuda: Use CUDA resize if True. If None, auto-detect from config.
    
    Returns:
        Tuple of (resized_frame, (original_h, original_w))
    """
    if use_cuda is None:
        use_cuda = config.USE_OPENCV_CUDA and config.ENABLE_FRAME_RESIZING
    
    orig_h, orig_w = frame.shape[:2]
    
    # Already small enough
    if orig_h <= target_height and orig_w <= target_width:
        return frame, (orig_h, orig_w)
    
    if use_cuda:
        try:
            # GPU-based resize using CUDA
            gpu_frame = cv2.cuda_GpuMat()
            gpu_frame.upload(frame)
            gpu_resized = cv2.cuda.resize(
                gpu_frame,
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR
            )
            resized = gpu_resized.download()
            return resized, (orig_h, orig_w)
        except Exception as e:
            # Fall through to CPU resize if GPU fails
            pass
    
    # CPU-based resize
    resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    return resized, (orig_h, orig_w)


def scale_boxes_to_original(
    boxes: list[tuple[int, int, int, int]] | np.ndarray,
    resized_h: int,
    resized_w: int,
    original_h: int,
    original_w: int,
) -> list[tuple[int, int, int, int]] | np.ndarray:
    """
    Scale bounding boxes from resized image back to original image size.
    
    Args:
        boxes: Bounding boxes in [x1, y1, x2, y2] format
        resized_h, resized_w: Dimensions of resized frame
        original_h, original_w: Dimensions of original frame
    
    Returns:
        Scaled bounding boxes
    """
    if resized_h == original_h and resized_w == original_w:
        return boxes
    
    scale_x = original_w / resized_w
    scale_y = original_h / resized_h
    
    if isinstance(boxes, np.ndarray):
        boxes_scaled = boxes.copy()
        boxes_scaled[:, [0, 2]] = boxes_scaled[:, [0, 2]] * scale_x
        boxes_scaled[:, [1, 3]] = boxes_scaled[:, [1, 3]] * scale_y
        return boxes_scaled
    
    scaled_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        scaled_box = (
            int(x1 * scale_x),
            int(y1 * scale_y),
            int(x2 * scale_x),
            int(y2 * scale_y)
        )
        scaled_boxes.append(scaled_box)
    
    return scaled_boxes

