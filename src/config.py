from __future__ import annotations

import os
from pathlib import Path
import torch
import cv2
import gc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
INPUT_IMAGES_DIR = PROJECT_ROOT / "data" / "images"
MARCH25_WEIGHTS_DIR = WEIGHTS_DIR / "weights_March_25"

CURRENT_DEFAULT_WEIGHTS_DIR = WEIGHTS_DIR / "current_defaults"
DEFAULT_DETECT_MODEL_PATH = CURRENT_DEFAULT_WEIGHTS_DIR / "best_Truk_BOX_NotTruck_Machinery_june_28.pt"
DEFAULT_CLS1_MODEL_PATH = CURRENT_DEFAULT_WEIGHTS_DIR / "best_Phase2_covered_uncovered_june-29.pt"
DEFAULT_CLS2_MODEL_PATH = CURRENT_DEFAULT_WEIGHTS_DIR / "best_Phase3_regular_irregular_june-29.pt"
DEFAULT_CLS3_MODEL_PATH = CURRENT_DEFAULT_WEIGHTS_DIR / "best_Phase4_Demlition_sand_ScrapMetal_Unknown.pt"
DEFAULT_PHASE5_MODEL_PATH = CURRENT_DEFAULT_WEIGHTS_DIR / "best_detection_phase_5_8classes_from_scratch_july1st.pt"

# ============= GPU CONFIGURATION (Jetson Nano) =============
# Auto-detect and use GPU if available, otherwise fall back to CPU
try:
    USE_GPU = torch.cuda.is_available()
except Exception as e:
    print(f"[⚠ CUDA check failed, forcing CPU] {e}")
    USE_GPU = False

DEVICE_GPU = "0" if USE_GPU else "cpu"
DEVICE_CPU = "cpu"

# Device assignments for each phase (GPU/CPU optimization strategy)
# OPTIMIZED: Detection uses GPU, Classification uses CPU, Segmentation uses GPU
# Phase 1 (Detection - Fast, Needs GPU): GPU
PHASE1_DEVICE = DEVICE_GPU

# Phase 2, 3, 4 (Classification - Lower memory, CPU-compatible): CPU (OPTIMIZED)
PHASE2_DEVICE = DEVICE_CPU
PHASE3_DEVICE = DEVICE_CPU
PHASE4_DEVICE = DEVICE_CPU

# Phase 5 (Segmentation - Heavy computation): GPU
PHASE5_DEVICE = DEVICE_GPU

# Size Estimation (Truck Size 2 - Heavy computation): GPU
SIZE_ESTIMATION_DEVICE = DEVICE_GPU

# Default inference device (used as fallback)
INFERENCE_DEVICE = DEVICE_GPU

# OpenCV CUDA Support
def _safe_check_opencv_cuda() -> bool:
    """Return True if OpenCV CUDA is available; never raise if driver is missing."""
    if not hasattr(cv2, "cuda"):
        return False
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except cv2.error as e:
        # On systems without a loaded NVIDIA driver, OpenCV can throw here; fall back to CPU.
        print(f"[⚠ OpenCV CUDA disabled] {e}")
        return False
    except Exception as e:
        print(f"[⚠ OpenCV CUDA disabled] {e}")
        return False


USE_OPENCV_CUDA = _safe_check_opencv_cuda()

# ========== MEMORY OPTIMIZATION SETTINGS ==========
# Frame resizing parameters for GPU efficiency
GPU_FRAME_WIDTH = 640
GPU_FRAME_HEIGHT = 360

# Memory management settings
ENABLE_FRAME_RESIZING = True          # Resize frames before GPU processing
ENABLE_GPU_MEMORY_CLEAR = True        # Clear GPU cache after operations
ENABLE_NO_GRAD_MODE = True            # Disable gradient computation for inference
ENABLE_GC_COLLECTION = True           # Periodic garbage collection
GC_COLLECTION_INTERVAL = 5            # Collect garbage every N frames

# GPU memory cleanup thresholds
GPU_MEMORY_CLEAR_AFTER_PHASE = True   # Clear GPU memory after each phase
GPU_MEMORY_CLEAR_AFTER_INFERENCE = True  # Clear GPU memory after inference

# AGGRESSIVE Memory management for Jetson Orin (8GB RAM)
FORCE_FP16_MODE = True                # Use half precision for reduced memory
DISABLE_MODEL_WARMUP = True           # Disable YOLO warmup to save memory
GPU_MEMORY_RESERVE = 512              # Reserve 512MB for system
AGGRESSIVE_GC_INTERVAL = 3            # Aggressive GC every 3 frames
# ========================================

# Force initial garbage collection and CUDA cache cleanup
gc.collect()
if USE_GPU:
    try:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except:
        pass

# Print GPU status on import
if USE_GPU:
    try:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[✓ GPU ENABLED] {gpu_name} - {gpu_mem:.1f}GB VRAM")
    except:
        print("[✓ GPU ENABLED] CUDA device available")
else:
    print("[⚠ CPU MODE] CUDA not available")

if USE_OPENCV_CUDA:
    print("[✓ OpenCV CUDA] Image I/O acceleration enabled")

print(f"[DEVICE ASSIGNMENT] Phase1(Detect):{PHASE1_DEVICE} | Phase2-4(Classify):{PHASE2_DEVICE} | Phase5(Seg):{PHASE5_DEVICE} | SizeEst:{SIZE_ESTIMATION_DEVICE}")
print(f"[MEMORY OPTIMIZATION] FrameResize:{ENABLE_FRAME_RESIZING} | GPUClean:{ENABLE_GPU_MEMORY_CLEAR} | no_grad:{ENABLE_NO_GRAD_MODE} | GC:{ENABLE_GC_COLLECTION}")
# ============================================================

# Phase 1 defaults
TOP1_ONLY = True
MIN_CROP_AREA = 5_000
DETECT_CONF_THRESHOLD = 0.50

# Class mapping defaults (can be overridden via CLI)
TRUCK_CLASS_IDS: list[int] = []
BED_CLASS_IDS: list[int] = []
BED_CLASS_NAMES = [
    "box",
    "bed",
    "truck bed",
    "truck_bed",
    "cargo bed",
    "cargo_area",
]
TRUCK_FALLBACK_CLASS_NAMES = [
    "truck",
    "lorry",
    "pickup",
    "vehicle",
]

# Phase 2 defaults
PHASE1_CROPS_DIR = OUTPUT_DIR / "phase1_crops"
PHASE2_OUTPUT_DIR = OUTPUT_DIR / "phase2_classification"
PHASE2_SUMMARY_CSV = OUTPUT_DIR / "phase2_summary.csv"
PHASE2_IMAGE_GATE_CSV = OUTPUT_DIR / "phase2_image_gate.csv"

# Phase 3 defaults
PHASE3_OUTPUT_DIR = OUTPUT_DIR / "phase3_classification"
PHASE3_SUMMARY_CSV = OUTPUT_DIR / "phase3_summary.csv"
PHASE3_IMAGE_GATE_CSV = OUTPUT_DIR / "phase3_image_gate.csv"

# Phase 4 defaults
PHASE4_OUTPUT_DIR = OUTPUT_DIR / "phase4_classification"
PHASE4_SUMMARY_CSV = OUTPUT_DIR / "phase4_summary.csv"
PHASE4_IMAGE_GATE_CSV = OUTPUT_DIR / "phase4_image_gate.csv"

# Phase 5 defaults
PHASE5_OUTPUT_DIR = OUTPUT_DIR / "phase5_segmentation"
PHASE5_MASKS_DIR = OUTPUT_DIR / "phase5_masks"
PHASE5_SUMMARY_CSV = OUTPUT_DIR / "phase5_summary.csv"
PHASE5_IMAGE_GATE_CSV = OUTPUT_DIR / "phase5_image_gate.csv"
PHASE5_SEG_CONF_THRESHOLD = 0.25

# Stream-event defaults
STREAM_EVENTS_JSONL = OUTPUT_DIR / "events.jsonl"
STREAM_EVENTS_IMAGES_DIR = OUTPUT_DIR / "events_images"
MISSED_M = 15
IOU_THRESHOLD = 0.25
MERGE_WINDOW_FRAMES = 10
MERGE_IOU_THRESHOLD = 0.2
MERGE_MAX_CENTER_DIST_RATIO = 0.15
EDGE_GUARD = True
EDGE_MARGIN = 80
EXPAND_BED_TO_TRUCK_X = 1.25
EXPAND_BED_TO_TRUCK_Y = 1.60

STREAM_IOU_THRESHOLD = IOU_THRESHOLD
STREAM_MISSED_M = MISSED_M
STREAM_MERGE_WINDOW = MERGE_WINDOW_FRAMES
STREAM_MERGE_IOU = MERGE_IOU_THRESHOLD
STREAM_MERGE_CENTER_RATIO = MERGE_MAX_CENTER_DIST_RATIO
STREAM_EDGE_GUARD = EDGE_GUARD
STREAM_EDGE_MARGIN = EDGE_MARGIN
STREAM_EVERY_N = 3
STREAM_CROP_EVERY_N_FRAMES = 4
STREAM_EVENT_INFER_MODE = "finalize"
STREAM_TOP2 = False
STREAM_MIN_BEST_AREA = 10_000
STREAM_STABLE_FRAMES = 3
STREAM_SCORE_AREA_WEIGHT = 0.7
STREAM_SCORE_CONF_WEIGHT = 0.3
STREAM_SCORE_CENTER_WEIGHT = 0.05
STREAM_MIN_EVENT_HITS = 3
STREAM_MIN_BED_PERSIST_FRAMES = 10
STREAM_VOTE_ENABLE = False
STREAM_VOTE_EVERY_N_FRAMES = 5
STREAM_VOTE_MAX_SAMPLES = 80
STREAM_TRACK_CONFIRM_HITS = 4
STREAM_TRACK_SMOOTH_ALPHA = 0.20
STREAM_TRACK_DEADBAND_PX = 4.0
STREAM_TRACK_MAX_STEP_PX = 12.0
STREAM_MAX_DETECT_FPS = 0.0
STREAM_ACTIVE_MATCH_CENTER_RATIO = 0.08
STREAM_DUPLICATE_IOU_THRESHOLD = 0.85
STREAM_ACTIVE_DUPLICATE_IOU_THRESHOLD = 0.45
STREAM_ACTIVE_DUPLICATE_BED_IOU_THRESHOLD = 0.25
STREAM_STARTUP_DUPLICATE_WINDOW_FRAMES = 12
STREAM_STARTUP_DUPLICATE_IOU_THRESHOLD = 0.30
STREAM_STARTUP_DUPLICATE_BED_IOU_THRESHOLD = 0.20
STREAM_STARTUP_DUPLICATE_CENTER_RATIO = 0.18
STREAM_STARTUP_DUPLICATE_OVERLAP_RATIO = 0.60
STREAM_EXIT_DUPLICATE_IOU_THRESHOLD = 0.35
STREAM_EXIT_DUPLICATE_BED_IOU_THRESHOLD = 0.25
STREAM_EVENT_DEDUP_ENABLE = True
STREAM_EVENT_DEDUP_WINDOW_FRAMES = 45
STREAM_EVENT_DEDUP_IOU_THRESHOLD = 0.55
STREAM_EVENT_DEDUP_CENTER_DIST_RATIO = 0.05
STREAM_NEW_TRACK_IGNORE_LOWER_RATIO = 0.0

# Dashboard API defaults. Credentials are read from environment/CLI and are never logged.
API_ENABLED = False
API_TOKEN_URL = "https://wd.ead.ae/tokens/issue?"
API_EVENT_URL = "https://wd.ead.ae/edge/fixedlocationevent"
# Temporary per-device test credentials. Explicit CLI credentials may override
# these defaults at runtime.
API_DEVICE_ID = "b5160aa5-741f-4af6-9428-6f07f2d225f5"
API_DEVICE_SECRET = "test123"
API_CAMERA_ID = "256ac522-b105-440a-ba1f-a7de8441df9d"
API_CAMERA_AREA_NAME = "North Gate"
API_FACILITY_NAME = "Abu Dhabi Transfer Station - Mussafah"
API_FACILITY_TYPE_NAME = "Transfer Station"
API_EVENT_TYPE_NAME = "Arrival"
API_VIOLATION_TYPE_NAME = "Unlicensed area entry"
API_DEFAULT_VEHICLE_PLATE_NUMBER = "AUH-12345"
API_LATITUDE = 24.36
API_LONGITUDE = 54.48
API_TIMEOUT_SECONDS = 8.0
API_QUEUE_SIZE = 100
API_FAILED_DIR = OUTPUT_DIR / "api_failed"
API_DRY_RUN_DIR = OUTPUT_DIR / "api_dry_run"
API_EVENT_TIMEZONE = "Asia/Amman"
API_COVER_STATUS_FALLBACK = "Irregular"
API_WASTE_TYPE_FALLBACK = "Unknown"
API_UPLOAD_VIOLATION_VIDEO = True
API_MEDIA_VIDEO_URL_TEMPLATE = "https://wd.ead.ae/edge/events/{event_id}/media/video?file"
API_MEDIA_STORAGE_TIER = "HOT"
API_MEDIA_WAIT_TIMEOUT_SECONDS = 120.0
API_MEDIA_POLL_SECONDS = 0.5
API_MEDIA_FAILED_DIR = OUTPUT_DIR / "api_media_failed"
API_MEDIA_DRY_RUN_DIR = OUTPUT_DIR / "api_media_dry_run"
VIDEO_UPLOAD_HARD_LIMIT_BYTES = 4_000_000
VIDEO_COMPRESSION_TARGET_BYTES = 3_500_000
VIDEO_COMPRESSION_PAYLOAD_BYTES = 3_350_000
VIDEO_COMPRESSION_ENABLED = True
VIDEO_COMPRESSION_ENCODER = "libx264"
VIDEO_COMPRESSION_MAX_WIDTH = 640
VIDEO_COMPRESSION_MAX_HEIGHT = 360
VIDEO_COMPRESSION_MAX_FPS = 15.0
VIDEO_COMPRESSION_TIMEOUT_SECONDS = 60.0
VIDEO_COMPRESSION_MAX_RETRIES = 1
API_DEVICE_HEALTH_URL = "https://wd.ead.ae/edge/devices/health"
API_HEALTH_BODY_VARIANT = "json"
API_HEALTH_ENABLED = True
API_HEALTH_INTERVAL_SECONDS = 60
API_HEALTH_DEBUG = True
API_HEALTH_DEVICE_STATUS = "service_down"
API_HEALTH_SERVICE_STATUS = "inactive"
API_HEALTH_LOCAL_CAMERA_NETWORK_STATUS = True
API_HEALTH_DISK_PATH = "/"
API_HEALTH_SERVICE_NAME = ""
API_HEALTH_DYNAMIC_SERVICE_STATUS_ENABLED = False

API_CAMERA_HEALTH_URL = "https://wd.ead.ae/edge/cameras/health"
API_CAMERA_HEALTH_ENABLED = True
API_CAMERA_HEALTH_INTERVAL_SECONDS = 60
API_CAMERA_HEALTH_DEBUG = True
API_CAMERA_CODE = "cam_003"
API_CAMERA_TYPE = "standard"
API_CAMERA_IP = "192.168.1.108"
API_CAMERA_STATUS_HEALTHY = "healthy"
API_CAMERA_STATUS_OFFLINE = "offline"
API_CAMERA_STATUS_RTSP_DOWN = "rtsp_down"
API_CAMERA_STATUS_READ_FAILED = "read_failed"
API_CAMERA_STATUS_BLACK_FRAME = "black_frame"
API_CAMERA_STATUS_FROZEN_FRAME = "frozen_frame"
API_CAMERA_BLACK_FRAME_MEAN_THRESHOLD = 10.0
API_CAMERA_FROZEN_DIFF_THRESHOLD = 2.0
API_CAMERA_FROZEN_SECONDS = 10.0

# Dahua ANPR integration is opt-in. The Dashboard plate above remains the
# permanent fallback and is never mutated by Dahua matching.
DAHUA_ENABLED = False
DAHUA_USE_PLATE_IN_API = False
DAHUA_REQUIRE_LIVE_INPUT = True
DAHUA_IP = "192.168.1.108"
DAHUA_PORT = 80
DAHUA_USER = "admin"
DAHUA_PASS = os.getenv("DAHUA_PASS", "")
DAHUA_CHANNEL = 1
DAHUA_SNAP_EVENTS = "TrafficJunction"
DAHUA_OUTPUT_DIR = "outputs/dahua_original_snapshots"
DAHUA_MATCH_PRE_SECONDS = 5.0
DAHUA_MATCH_POST_SECONDS = 10.0
DAHUA_RECENT_BUFFER_SECONDS = 120
DAHUA_ALLOWED_VEHICLE_TYPES = ["LargeTruck", "MidTruck", "MicroTruck"]
DAHUA_DEBUG = True

# Class mapping for coverage decision.
PHASE2_COVERED_CLASS_NAMES = [
    "covered",
    "fully covered",
    "fully_covered",
    "full_cover",
]
PHASE2_UNCOVERED_CLASS_NAMES = [
    "uncovered_or_partial",
    "uncovered",
    "partially covered",
    "partially_covered",
    "partial",
]

# Class mapping for regularity decision.
PHASE3_IRREGULAR_CLASS_NAMES = [
    "irregular",
    "not_regular",
]
PHASE3_REGULAR_CLASS_NAMES = [
    "regular",
]

# Class mapping for irregular subtype (Phase 4).
PHASE4_SANDLIKE_CLASS_NAMES = [
    "sand_like",
    "sand like",
    "covered_sand_like",
]
PHASE4_IRONBARS_CLASS_NAMES = [
    "iron_bars_like",
    "iron bars like",
    "covered_iron_bars_like",
]
PHASE4_UNKNOWN_CLASS_NAMES = [
    "unknown",
    "covered_irregular",
    "irregular",
    "other",
]

# Heuristic bed crop from a truck box, if no direct bed class is detected.
# Coordinates are relative to the detected truck box.
HEURISTIC_X_START_RATIO = 0.30
HEURISTIC_X_END_RATIO = 0.98
HEURISTIC_Y_START_RATIO = 0.15
HEURISTIC_Y_END_RATIO = 0.85


def _score_detect_candidate(path: Path) -> int:
    lower = str(path).lower()
    score = 0
    if path.suffix.lower() == ".engine":
        score -= 100
    if path.suffix.lower() == ".pt":
        score += 20
    if "weights_march_25" in lower:
        score += 40
    if "best_truck_box_extraction_march_25" in lower:
        score += 40
    if "bed_detection" in lower:
        score += 12
    if "bed" in lower:
        score += 6
    if "detect" in lower or "detection" in lower:
        score += 4
    if path.name.lower() == "best.pt":
        score += 2
    if "class" in lower:
        score -= 6
    if "seg" in lower:
        score -= 6
    return score


def _auto_discover_detect_model_path() -> Path | None:
    if not WEIGHTS_DIR.exists():
        return None

    model_files = sorted(WEIGHTS_DIR.rglob("*.pt"))
    if not model_files:
        return None

    ranked = sorted(
        model_files,
        key=lambda p: (_score_detect_candidate(p), str(p).lower()),
        reverse=True,
    )
    return ranked[0]


def _score_cls1_candidate(path: Path) -> int:
    lower = str(path).lower()
    score = 0
    if path.suffix.lower() == ".engine":
        score -= 100
    if path.suffix.lower() == ".pt":
        score += 20
    if "weights_march_25" in lower:
        score += 40
    if "best_1st_cls_march_25" in lower:
        score += 40
    if "classification#1_new1" in lower:
        score += 24
    if "covered_uncovered_cls_best" in lower:
        score += 20
    if "new1" in lower:
        score += 8
    if "classification#1" in lower or "classification1" in lower:
        score += 12
    if "cls1" in lower:
        score += 8
    if "cover" in lower or "coverage" in lower:
        score += 6
    if "class" in lower:
        score += 3
    if path.name.lower() == "best.pt":
        score += 2
    if "seg" in lower:
        score -= 5
    if "detect" in lower or "detection" in lower:
        score -= 5
    return score


def _auto_discover_cls1_model_path() -> Path | None:
    if not WEIGHTS_DIR.exists():
        return None

    model_files = sorted(WEIGHTS_DIR.rglob("*.pt"))
    if not model_files:
        return None

    ranked = sorted(
        model_files,
        key=lambda p: (_score_cls1_candidate(p), str(p).lower()),
        reverse=True,
    )
    return ranked[0]


def _score_cls2_candidate(path: Path) -> int:
    lower = str(path).lower()
    score = 0
    if path.suffix.lower() == ".engine":
        score -= 100
    if path.suffix.lower() == ".pt":
        score += 20
    if "classification#2" in lower or "classification2" in lower:
        score += 12
    if "cls2" in lower:
        score += 8
    if "shape" in lower:
        score += 6
    if "regular" in lower or "irregular" in lower:
        score += 6
    if "class" in lower:
        score += 3
    if path.name.lower() == "best.pt":
        score += 2
    if "seg" in lower:
        score -= 5
    if "detect" in lower or "detection" in lower:
        score -= 5
    return score


def _auto_discover_cls2_model_path() -> Path | None:
    if not WEIGHTS_DIR.exists():
        return None

    model_files = sorted(WEIGHTS_DIR.rglob("*.pt"))
    if not model_files:
        return None

    ranked = sorted(
        model_files,
        key=lambda p: (_score_cls2_candidate(p), str(p).lower()),
        reverse=True,
    )
    return ranked[0]


def _score_cls3_candidate(path: Path) -> int:
    lower = str(path).lower()
    score = 0
    if path.suffix.lower() == ".engine":
        score -= 100
    if path.suffix.lower() == ".pt":
        score += 20
    if "classification#3_new1" in lower:
        score += 24
    if "5classes" in lower:
        score += 16
    if "new1" in lower:
        score += 8
    if "classification#3" in lower or "classification3" in lower:
        score += 12
    if "cls3" in lower:
        score += 8
    if "irregular_type" in lower or "irregulartype" in lower:
        score += 6
    if "sand" in lower or "iron" in lower or "bars" in lower:
        score += 5
    if "class" in lower:
        score += 3
    if path.name.lower() == "best.pt":
        score += 2
    if "seg" in lower:
        score -= 5
    if "detect" in lower or "detection" in lower:
        score -= 5
    return score


def _auto_discover_cls3_model_path() -> Path | None:
    if not WEIGHTS_DIR.exists():
        return None

    model_files = sorted(WEIGHTS_DIR.rglob("*.pt"))
    if not model_files:
        return None

    ranked = sorted(
        model_files,
        key=lambda p: (_score_cls3_candidate(p), str(p).lower()),
        reverse=True,
    )
    return ranked[0]


def _score_seg_candidate(path: Path) -> int:
    lower = str(path).lower()
    score = 0
    if path.suffix.lower() == ".engine":
        score -= 100
    if path.suffix.lower() == ".pt":
        score += 20
    if "weights_march_25" in lower:
        score += 40
    if "best_yolo11_seg_march_26v2" in lower:
        score += 50
    if "best_segmentation_march_25" in lower:
        score += 40
    if "segmentation" in lower or "seg" in lower:
        score += 12
    if "yolo_segmentation" in lower:
        score += 10
    if "load" in lower:
        score += 6
    if path.name.lower() == "best.pt":
        score += 2
    if "class" in lower:
        score -= 5
    if "detect" in lower or "detection" in lower:
        score -= 5
    return score


def _auto_discover_seg_model_path() -> Path | None:
    if not WEIGHTS_DIR.exists():
        return None

    model_files = sorted(WEIGHTS_DIR.rglob("*.pt"))
    if not model_files:
        return None

    ranked = sorted(
        model_files,
        key=lambda p: (_score_seg_candidate(p), str(p).lower()),
        reverse=True,
    )
    return ranked[0]


_env_detect_model = os.getenv("DETECT_MODEL_PATH")
if _env_detect_model:
    _candidate = Path(_env_detect_model).expanduser()
    if not _candidate.is_absolute():
        _candidate = PROJECT_ROOT / _candidate
    DETECT_MODEL_PATH = _candidate.resolve()
else:
    DETECT_MODEL_PATH = DEFAULT_DETECT_MODEL_PATH.resolve()

_env_cls1_model = os.getenv("CLS1_MODEL_PATH")
if _env_cls1_model:
    _candidate = Path(_env_cls1_model).expanduser()
    if not _candidate.is_absolute():
        _candidate = PROJECT_ROOT / _candidate
    CLS1_MODEL_PATH = _candidate.resolve()
else:
    CLS1_MODEL_PATH = DEFAULT_CLS1_MODEL_PATH.resolve()

_env_cls2_model = os.getenv("CLS2_MODEL_PATH")
if _env_cls2_model:
    _candidate = Path(_env_cls2_model).expanduser()
    if not _candidate.is_absolute():
        _candidate = PROJECT_ROOT / _candidate
    CLS2_MODEL_PATH = _candidate.resolve()
else:
    CLS2_MODEL_PATH = DEFAULT_CLS2_MODEL_PATH.resolve()

_env_cls3_model = os.getenv("CLS3_MODEL_PATH")
if _env_cls3_model:
    _candidate = Path(_env_cls3_model).expanduser()
    if not _candidate.is_absolute():
        _candidate = PROJECT_ROOT / _candidate
    CLS3_MODEL_PATH = _candidate.resolve()
else:
    CLS3_MODEL_PATH = DEFAULT_CLS3_MODEL_PATH.resolve()

_env_seg_model = os.getenv("SEG_MODEL_PATH")
if _env_seg_model:
    _candidate = Path(_env_seg_model).expanduser()
    if not _candidate.is_absolute():
        _candidate = PROJECT_ROOT / _candidate
    SEG_MODEL_PATH = _candidate.resolve()
else:
    SEG_MODEL_PATH = DEFAULT_PHASE5_MODEL_PATH.resolve()
