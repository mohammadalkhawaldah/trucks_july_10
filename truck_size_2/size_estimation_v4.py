import cv2
import torch
import gc
import sys
import os
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# ============================
# GPU Memory Management
# ============================
def clear_gpu_cache():
    """Clear GPU cache and collect garbage."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except:
            pass


def log_gpu_memory(prefix=""):
    """Log GPU memory usage."""
    if not torch.cuda.is_available():
        return
    try:
        allocated = torch.cuda.memory_allocated(0) / 1024 / 1024  # MB
        total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024  # MB
        usage_percent = (allocated / total * 100) if total > 0 else 0
        print(f"{prefix} GPU: {allocated:.1f}MB / {total:.1f}MB ({usage_percent:.1f}%)")
    except:
        pass


# ============================
# Helper: resize YOLO mask
# ============================
def resize_mask(mask, target_shape):
    return cv2.resize(
        mask.astype(np.uint8),
        (target_shape[1], target_shape[0]),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def resize_for_display(image, max_width=960, max_height=540):
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)

    if scale == 1.0:
        return image

    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def load_frame(input_path):
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}

    if input_path.suffix.lower() in video_extensions:
        cap = cv2.VideoCapture(str(input_path))
        success, frame = cap.read()
        cap.release()
        return frame if success else None

    return cv2.imread(str(input_path))


# ============================
# Fill calculation
# ============================
def calculate_fill_percentage(box_mask, content_mask):

    # keep content inside box
    content_mask = content_mask & box_mask

    # clean noise
    kernel = np.ones((5,5), np.uint8)
    content_mask = cv2.morphologyEx(
        content_mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel
    ).astype(bool)

    box_rows = np.any(box_mask, axis=1)
    content_rows = np.any(content_mask, axis=1)

    if not np.any(box_rows):
        return 0

    box_top = np.argmax(box_rows)
    box_bottom = len(box_rows) - 1 - np.argmax(box_rows[::-1])

    if not np.any(content_rows):
        return 0

    content_top = np.argmax(content_rows)

    # clamp
    content_top = max(content_top, box_top)

    box_height = box_bottom - box_top
    content_height = box_bottom - content_top

    if box_height <= 0:
        return 0

    fill = (content_height / box_height) * 100

    return max(0, min(fill, 100))


# ============================
# Load models
# ============================
BASE_DIR = Path(__file__).resolve().parent


INFERENCE_IMGSZ = 416


DEFAULT_TRUCK_CLASSES = {0: "truck"}
DEFAULT_SIZE_CLASSES = {0: "Box", 1: "content"}


def _warmup_model(model, device: str, imgsz: int, task_name: str):
    sample = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    with torch.inference_mode():
        _ = model(sample, device=device, imgsz=imgsz, verbose=False)[0]
    print(f"[INFO] {task_name} warmup passed on {device} with imgsz={imgsz}")


def _load_yolo_with_fallback(model_pt_path: Path, task: str, preferred_device: str, task_name: str):
    if not model_pt_path.exists():
        raise FileNotFoundError(f"{task_name} weights were not found: {model_pt_path}")

    attempts: list[str] = ["cuda", "cpu"] if preferred_device == "cuda" else ["cpu"]
    last_error = None

    for run_device in attempts:
        print(f"[INFO] Trying {task_name} weights: {model_pt_path.name} on {run_device}")
        model = YOLO(str(model_pt_path), task=task)
        if run_device == "cuda":
            try:
                _warmup_model(model, "cuda", INFERENCE_IMGSZ, task_name)
                return model, "cuda", model_pt_path
            except Exception as exc:
                last_error = exc
                print(f"[WARN] {task_name} failed on CUDA with {model_pt_path.name}: {str(exc)[:180]}")
                del model
                clear_gpu_cache()
                continue
        return model, "cpu", model_pt_path

    raise RuntimeError(f"Unable to load {task_name} model on GPU or CPU") from last_error

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Using device:", device)

if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    log_gpu_memory("[INIT]")

truck_model, truck_device, truck_path = _load_yolo_with_fallback(
    BASE_DIR / "Yolo-wight" / "truck.pt",
    "detect",
    device,
    "truck detector",
)
size_model, seg_device, size_path = _load_yolo_with_fallback(
    BASE_DIR / "Yolo-wight" / "best_size_March_25.pt",
    "segment",
    "cpu",
    "size segmentation",
)

truck_classes = DEFAULT_TRUCK_CLASSES
size_classes = DEFAULT_SIZE_CLASSES

print(f"Truck model: {truck_path.name} on {truck_device}")
print(f"Segmentation model: {size_path.name} on {seg_device}")
print("Segmentation classes:", size_classes)

CONF_THRESHOLD = 0.4
SHOW_RESULT = os.environ.get("YOLO_NO_DISPLAY") != "1"
SAVE_RESULT = os.environ.get("YOLO_NO_SAVE") != "1"


# ============================
# Load IMAGE
# ============================
default_image_path = BASE_DIR / "baselinevid" / "imag_68.jpg"
image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_image_path
frame = load_frame(image_path)

if frame is None:
    print("Error loading image")
    exit()

print("\nProcessing Image...\n")

all_fills = []


# ============================
# Detect trucks (GPU)
# ============================
print(f"[TRUCK DETECTION] Starting on {truck_device.upper()}...")
with torch.no_grad():
    results = truck_model(frame, device=truck_device, imgsz=INFERENCE_IMGSZ)[0]

log_gpu_memory("[TRUCK DETECT]")

for det in results.boxes:

    conf = float(det.conf[0])
    if conf < CONF_THRESHOLD:
        continue

    cls_id = int(det.cls[0])
    if truck_classes[cls_id] != "truck":
        continue

    x1, y1, x2, y2 = map(int, det.xyxy[0])

    cv2.rectangle(frame, (x1,y1),(x2,y2),(255,0,0),3)

    truck_crop = frame[y1:y2, x1:x2]
    if truck_crop.size == 0:
        continue

    # ============================
    # Segmentation (GPU with memory management)
    # ============================
    print(f"[SEGMENTATION] Starting on {seg_device.upper()}...")
    
    try:
        with torch.no_grad():
            seg_result = size_model(truck_crop, device=seg_device, imgsz=INFERENCE_IMGSZ)[0]
    except RuntimeError as e:
        if "CUDA" in str(e) or "memory" in str(e).lower():
            print("[MEMORY WARNING] GPU memory error, falling back to CPU")
            clear_gpu_cache()
            with torch.no_grad():
                seg_result = size_model(truck_crop, device='cpu', imgsz=INFERENCE_IMGSZ)[0]
        else:
            raise
    
    log_gpu_memory("[SEGMENTATION]")

    truck_box_mask = None
    content_mask = None

    if seg_result.masks is not None:

        masks = seg_result.masks.data.cpu().numpy()
        classes = seg_result.boxes.cls.cpu().numpy()

        for i, cls in enumerate(classes):

            class_name = size_classes[int(cls)]

            # IMPORTANT: match your yaml names
            if class_name.lower() == "box":
                truck_box_mask = masks[i]

            elif class_name.lower() == "content":
                content_mask = masks[i]

    if truck_box_mask is None:
        print("No box detected")
        continue

    box_mask_resized = resize_mask(truck_box_mask, truck_crop.shape)

    if content_mask is not None:
        content_mask_resized = resize_mask(content_mask, truck_crop.shape)

        fill_percentage = calculate_fill_percentage(
            box_mask_resized,
            content_mask_resized
        )
    else:
        fill_percentage = 0

    all_fills.append(fill_percentage)

    print(f"Fill: {fill_percentage:.2f}%")

    # ============================
    # Draw overlay
    # ============================
    overlay = truck_crop.copy()

    overlay[box_mask_resized] = (255,0,0)

    if content_mask is not None:
        overlay[content_mask_resized] = (0,255,0)

    truck_crop[:] = cv2.addWeighted(
        overlay, 0.4, truck_crop, 0.6, 0
    )

    # ============================
    # Show percentage on image
    # ============================
    cv2.putText(
        frame,
        f"{fill_percentage:.1f}%",
        (x1, y2 + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        3
    )
    
    # Clear GPU memory after each truck
    print("[CLEANUP] Clearing GPU cache...")
    clear_gpu_cache()
    log_gpu_memory("[POST-CLEANUP]")


# ============================
# FINAL RESULT
# ============================
print("\n==============================")

if len(all_fills) > 0:
    avg_fill = sum(all_fills) / len(all_fills)
    print(f"FINAL FILL: {avg_fill:.2f}%")
else:
    print("No fill detected")

print("==============================")


# ============================
# Show + Save result
# ============================
if SHOW_RESULT:
    display_frame = resize_for_display(frame)
    cv2.imshow("Result", display_frame)
    cv2.waitKey(0)

if SAVE_RESULT:
    cv2.imwrite(str(BASE_DIR / "result.jpg"), frame)

if SHOW_RESULT:
    cv2.destroyAllWindows()

# Final cleanup
print("[FINAL] Cleaning up GPU memory...")
clear_gpu_cache()
log_gpu_memory("[FINAL]")
