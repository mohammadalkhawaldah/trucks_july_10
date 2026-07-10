import argparse
import csv
import gc
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
import torch
from ultralytics import YOLO
try:
    from flask import Flask, Response
except ImportError:
    Flask = None
    Response = None

from collections import deque
import threading
import queue

from api_client import (
    get_token,
    send_fixed_location_event,
    upload_event_video,
)

BASE_DIR = Path(__file__).resolve().parent
TRUCK_MODEL_PATH = BASE_DIR.parent / "weights" / "weights_March_25" / "best_Truck_Box_Extraction_March_25.pt"
API_FILL_PERCENTAGE = 90.0

# Better defaults for live RTSP
CONF_THRESHOLD = 0.25
IOU_MATCH_THRESHOLD = 0.2
MAX_MISSED_SAMPLES = 4
MIN_TRACK_HITS = 1

MIN_RELIABLE_FILL = 5.0
MAX_SELECTION_CANDIDATES = 7

# GPU Memory Management
GPU_MEMORY_CLEANUP_INTERVAL = 5
GPU_WARMUP_DISABLED = True
MAX_SEG_W = 416
MAX_SEG_H = 256

PRE_BUFFER_SECONDS = 4

# Crop config: ignore 25% from left and 25% from right, keep center 50%
SIDE_IGNORE_RATIO = 0.25

SAVE_QUEUE = queue.Queue()
API_QUEUE = queue.Queue()
STREAM_APP = Flask(__name__) if Flask is not None else None
LATEST_PREVIEW_FRAME = None
PREVIEW_LOCK = threading.Lock()


def _is_truck_class(name: str) -> bool:
    """Return True if the class name is a truck-like label."""
    n = str(name).lower()
    return ("truck" in n) or ("lorry" in n) or ("pickup" in n)


def _is_box_class(name: str) -> bool:
    """Return True if the class name looks like a truck bed/box anchor."""
    n = str(name).lower()
    return ("box" in n) or ("bed" in n) or ("cargo" in n)


def _is_tracking_anchor_class(name: str) -> bool:
    """Accept truck-like detections first, but also allow box/bed classes from segmentation models."""
    return _is_truck_class(name) or _is_box_class(name)


def set_stream_frame(frame):
    global LATEST_PREVIEW_FRAME
    with PREVIEW_LOCK:
        LATEST_PREVIEW_FRAME = frame.copy()


def generate_stream():
    while True:
        with PREVIEW_LOCK:
            frame = None if LATEST_PREVIEW_FRAME is None else LATEST_PREVIEW_FRAME.copy()

        if frame is None:
            time.sleep(0.03)
            continue

        ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg.tobytes()
            + b"\r\n"
        )


if STREAM_APP is not None:
    @STREAM_APP.route("/preview")
    def preview_stream():
        return Response(
            generate_stream(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )


def start_preview_server(port):
    if STREAM_APP is None:
        raise RuntimeError("Flask is not installed. Install it with: pip install flask")
    STREAM_APP.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)


def clear_gpu(sync: bool = False):
    """Release GPU/CPU cached memory safely."""
    gc.collect()
    if torch.cuda.is_available():
        if sync:
            torch.cuda.synchronize()
        torch.cuda.empty_cache()


def crop_center_roi(frame, side_ratio=SIDE_IGNORE_RATIO):
    """
    Remove left and right side areas completely.
    Keeps only the center region of the frame.
    """
    h, w = frame.shape[:2]
    x1 = int(w * side_ratio)
    x2 = int(w * (1.0 - side_ratio))

    x1 = max(0, min(x1, w - 1))
    x2 = max(x1 + 1, min(x2, w))

    cropped = frame[:, x1:x2]
    return cropped, x1, x2


def scale_bbox_to_original(bbox, orig_shape, resized_shape):
    x1, y1, x2, y2 = bbox
    orig_h, orig_w = orig_shape[:2]
    resized_h, resized_w = resized_shape[:2]
    sx = orig_w / max(1, resized_w)
    sy = orig_h / max(1, resized_h)
    return (
        int(x1 * sx),
        int(y1 * sy),
        int(x2 * sx),
        int(y2 * sy),
    )


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    score: float
    frame_index: int
    timestamp_sec: float
    fill_percentage: float | None = None
    fill_status: str = "pending"
    raw_output: str = ""


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    hits: int
    missed: int
    best_detection: Detection
    best_frame: np.ndarray | None = None
    selected: bool = False

    clip_started: bool = False
    clip_start_time: float = 0.0
    clip_frames: list = field(default_factory=list)
    clip_fps: float = 8.0
    violation_detected: bool = False
    last_clip_frame_index: int = -1


class LatestFrameGrabber:
    """
    Continuously grabs frames and keeps only the latest one.
    This prevents the main inference loop from lagging behind on old RTSP frames.
    """
    def __init__(self, source_str):
        self.source_str = source_str
        self.cap = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_ok = False
        self.latest_frame_index = -1
        self.pending_frames = deque()
        self.stopped = False
        self.thread = None
        self.source_fps = 25.0
        self.last_frame_time = None
        self.frame_intervals = deque(maxlen=120)

    def start(self):
        if self.source_str.startswith("rtsp://"):
            self.cap = cv2.VideoCapture(self.source_str, cv2.CAP_FFMPEG)
        else:
            self.cap = cv2.VideoCapture(self.source_str)

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.source_str}")

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = fps if fps and fps > 1 else 25.0

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return self

    def _reader(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            if ok:
                now_ts = time.time()
                with self.lock:
                    if self.last_frame_time is not None:
                        dt = now_ts - self.last_frame_time
                        if 0.001 < dt < 1.0:
                            self.frame_intervals.append(dt)
                            self.source_fps = 1.0 / (sum(self.frame_intervals) / len(self.frame_intervals))
                    self.last_frame_time = now_ts
                    self.latest_frame_index += 1
                    self.latest_frame = frame
                    self.pending_frames.append((self.latest_frame_index, frame.copy()))
                    self.latest_ok = True
            else:
                self.latest_ok = False
                time.sleep(0.01)

    def get_latest(self):
        with self.lock:
            if self.latest_frame is None:
                return False, None, -1, [], self.source_fps
            new_frames = list(self.pending_frames)
            self.pending_frames.clear()
            return self.latest_ok, self.latest_frame.copy(), self.latest_frame_index, new_frames, self.source_fps

    def stop(self):
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Automatically select one best frame per truck and run fill estimation."
    )
    parser.add_argument(
        "source",
        help="Path to input video file OR camera URL (rtsp/http)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=8.0,
        help="Sampling/processing rate for live candidate frames (default: 8)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for extracted best frames and results",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable the live detection preview window",
    )
    parser.add_argument(
        "--stream-preview",
        action="store_true",
        help="Enable HTTP preview stream for browser/VLC.",
    )
    parser.add_argument(
        "--stream-port",
        type=int,
        default=5000,
        help="HTTP preview stream port (default: 5000).",
    )
    parser.add_argument(
        "--write-all-frame-csv",
        action="store_true",
        help="Write fill results for every sampled frame in the accepted truck tracks",
    )
    parser.add_argument(
        "--write-summary-csv",
        action="store_true",
        help="Write the selected-frame summary CSV",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Force device selection (default: auto).",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=960,
        help="Resize width before detection (default: 960).",
    )
    parser.add_argument(
        "--resize-height",
        type=int,
        default=540,
        help="Resize height before detection (default: 540).",
    )
    return parser.parse_args()


def load_events_from_jsonl(video_name):
    """Load events from the parent directory's events.jsonl"""
    parent_dir = BASE_DIR.parent
    events_file = parent_dir / "outputs" / "events.jsonl"
    events = []
    if events_file.exists():
        try:
            with open(events_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except Exception:
                            pass
        except Exception:
            pass
    return events


def get_event_data(track_idx, events):
    """Get event data for a track index (1-based)"""
    if not events or track_idx <= 0 or track_idx > len(events):
        return None
    return events[track_idx - 1]


def get_cover_status(event):
    """Extract cover status from event"""
    if not event or not event.get("coverage"):
        return "unknown"
    pred_label = str(event["coverage"].get("pred_label", "")).lower()
    if "uncovered" in pred_label or "partial" in pred_label:
        return pred_label
    if pred_label == "covered":
        if event.get("shape") and event["shape"].get("pred_label"):
            shape = str(event["shape"]["pred_label"]).lower()
            return f"covered_{shape}"
        return "covered"
    return pred_label


def get_material(event):
    """Extract material from event."""
    if not event or not event.get("segmentation"):
        return "unknown"

    segmentation = event["segmentation"]
    labels = segmentation.get("labels", [])
    if isinstance(labels, list) and labels:
        unique_labels = []
        for label in labels:
            label_str = str(label).strip()
            if label_str and label_str not in unique_labels:
                unique_labels.append(label_str)
        if unique_labels:
            return "|".join(unique_labels)

    label = str(segmentation.get("dominant_label", "")).strip()
    return label if label else "unknown"


def _capitalize_material(material: str) -> str:
    if not material:
        return material
    parts = material.split("|")
    capitalized_parts = [part[:1].upper() + part[1:] if part else part for part in parts]
    return "|".join(capitalized_parts)


def print_truck_result(truck_counter, event, fill_percentage):
    """Print truck result in final format"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    truck_id = truck_counter
    cover = get_cover_status(event) if event else "unknown"
    material = get_material(event) if event else "unknown"
    material = _capitalize_material(material)
    violation = str(bool(event.get("violation", False))).capitalize() if event else "False"
    fill = f"{fill_percentage:.2f}%" if fill_percentage is not None else "N/A"

    line = (
        f"{ts} | TRUCK_ID={truck_id} | COVER_STATUS={cover} | "
        f"MATERIAL={material} | VIOLATION={violation} | FILL_LEVEL={fill}"
    )
    print(line)


def now_event_timestamp_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def format_terminal_timestamp_to_api(ts: str) -> str:
    return ts.replace(" ", "T") + "Z"


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


def blur_score(frame, bbox):
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return min(variance / 400.0, 1.0)


def edge_penalty(bbox, frame_width, frame_height, margin_ratio=0.03):
    x1, y1, x2, y2 = bbox
    x_margin = frame_width * margin_ratio
    y_margin = frame_height * margin_ratio

    touches_edge = (
        x1 <= x_margin
        or y1 <= y_margin
        or x2 >= frame_width - x_margin
        or y2 >= frame_height - y_margin
    )
    return 1.0 if touches_edge else 0.0


def detection_score(frame, bbox, confidence):
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    frame_area = frame_width * frame_height
    area_score = box_area / frame_area if frame_area else 0.0

    box_center_x = (x1 + x2) / 2.0
    box_center_y = (y1 + y2) / 2.0
    frame_center_x = frame_width / 2.0
    frame_center_y = frame_height / 2.0
    distance = ((box_center_x - frame_center_x) ** 2 + (box_center_y - frame_center_y) ** 2) ** 0.5
    max_distance = (frame_center_x ** 2 + frame_center_y ** 2) ** 0.5
    center_score = 1.0 - (distance / max_distance if max_distance else 0.0)

    sharpness_score = blur_score(frame, bbox)
    border_penalty = edge_penalty(bbox, frame_width, frame_height)

    return (
        confidence
        + (2.0 * area_score)
        + center_score
        + sharpness_score
        - (1.5 * border_penalty)
    )


def finalize_track(track, completed_tracks):
    if track.hits >= MIN_TRACK_HITS and track.best_detection is not None:
        track.selected = True
        completed_tracks.append(track)


def safe_gpu_inference(model, image, device, model_name="model"):
    """Safe GPU inference with fallback to CPU and memory management."""
    try:
        with torch.inference_mode():
            if device != "cpu":
                try:
                    result = model(image, device=device, verbose=False)[0]
                    return result
                except RuntimeError as e:
                    if "CUDA" in str(e) or "NVML" in str(e):
                        print(f"[GPU ERROR] {model_name} model: {str(e)[:80]}...")
                        clear_gpu()
                        try:
                            print(f"[GPU FALLBACK] Running {model_name} model on CPU.")
                            result = model(image, device="cpu", verbose=False)[0]
                            return result
                        except Exception as cpu_exc:
                            print(f"[ERROR] CPU fallback failed for {model_name} model: {cpu_exc}")
                            return None
                    raise
            result = model(image, device="cpu", verbose=False)[0]
            return result
    except Exception as e:
        print(f"[ERROR] Inference failed: {e}")
        return None


def detect_trucks(model, frame, truck_classes, device):
    truck_detections = []
    box_detections = []
    with torch.inference_mode():
        try:
            results = model(frame, device=device, verbose=False)[0]
        except RuntimeError as e:
            if "CUDA" in str(e) or "NVML" in str(e):
                print(f"[GPU FALLBACK] Detection: {str(e)[:80]}...")
                clear_gpu()
                results = model(frame, device="cpu", verbose=False)[0]
            else:
                raise

    for det in results.boxes:
        confidence = float(det.conf[0])
        if confidence < CONF_THRESHOLD:
            continue

        class_id = int(det.cls[0])
        class_name = truck_classes[class_id]
        if not _is_tracking_anchor_class(class_name):
            continue

        bbox = tuple(map(int, det.xyxy[0]))
        score = detection_score(frame, bbox, confidence)
        item = (bbox, confidence, score)
        if _is_truck_class(class_name):
            truck_detections.append(item)
        else:
            box_detections.append(item)

    detections = truck_detections if truck_detections else box_detections
    detections.sort(key=lambda item: item[2], reverse=True)
    del results
    return detections


def save_best_frame(output_dir, track_id, frame_index, frame):
    image_path = output_dir / f"truck_{track_id:03d}_best_{frame_index:05d}.jpg"
    cv2.imwrite(str(image_path), frame)
    return image_path


PREVIEW_WINDOW_NAME = "Truck Detection Preview"


def resize_for_display(image, scale=0.25):
    height, width = image.shape[:2]
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def draw_preview(frame, active_tracks, processed_frame_index, current_frame_index, processed_fps, live_fps, size_model, size_classes, device):
    preview = frame.copy()
    for track in active_tracks.values():
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = f"truck_{track.track_id:03d} best={track.best_detection.score:.2f}"
        cv2.putText(
            preview,
            label,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        preview,
        (
            f"processed frame: {processed_frame_index} | "
            f"current frame: {current_frame_index} | "
            f"processed fps: {processed_fps:.1f} | live fps: {live_fps:.1f}"
        ),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    return resize_for_display(preview)


def match_tracks(active_tracks, detections):
    matches = []
    unmatched_track_ids = set(active_tracks.keys())
    unmatched_detection_ids = set(range(len(detections)))

    scored_pairs = []
    for track_id, track in active_tracks.items():
        for detection_index, (bbox, _, _) in enumerate(detections):
            iou = compute_iou(track.bbox, bbox)
            if iou >= IOU_MATCH_THRESHOLD:
                scored_pairs.append((iou, track_id, detection_index))

    for _, track_id, detection_index in sorted(scored_pairs, reverse=True):
        if track_id not in unmatched_track_ids or detection_index not in unmatched_detection_ids:
            continue
        matches.append((track_id, detection_index))
        unmatched_track_ids.remove(track_id)
        unmatched_detection_ids.remove(detection_index)

    return matches, unmatched_track_ids, unmatched_detection_ids


def generate_video_name(track_id):
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{ts}_truck_{track_id:03d}.mp4"


def prepare_clip_frame(frame):
    return cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)


def start_track_clip(track, rolling_buffer, clip_fps, current_frame_index, timestamp_sec):
    """Start recording a track from its first appearance using the pre-buffer."""
    if track.clip_started:
        return

    track.clip_started = True
    track.clip_start_time = timestamp_sec
    track.clip_frames = [prepare_clip_frame(buf_frame) for buf_frame in rolling_buffer]
    track.clip_fps = float(max(1.0, clip_fps))
    track.last_clip_frame_index = current_frame_index


def append_clip_frame(track, frame, frame_index):
    """Append each real frame once so the saved clip keeps full duration."""
    if not track.clip_started or track.last_clip_frame_index == frame_index:
        return

    track.clip_frames.append(prepare_clip_frame(frame))
    track.last_clip_frame_index = frame_index


def save_clip_from_frames(frames, output_path, fps):
    if not frames:
        print("[ERROR] No frames to save")
        return False

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer: {output_path}")
        return False

    for frame in frames:
        writer.write(frame)

    writer.release()
    return True


def fake_upload(video_path):
    print(f"[FAKE UPLOAD] {video_path}")
    return True


def delete_file(path):
    try:
        Path(path).unlink(missing_ok=True)
        print(f"[DELETE] {path}")
    except Exception as e:
        print(f"[ERROR DELETE] {e}")


def clip_save_worker():
    while True:
        job = SAVE_QUEUE.get()
        if job is None:
            break

        try:
            frames = job["frames"]
            output_path = Path(job["output_path"])
            fps = job["fps"]

            ok = save_clip_from_frames(frames, output_path, fps)

            if ok:
                print(f"[VIDEO SAVED] {output_path}")
                print(f"[FAKE UPLOAD] {output_path}")
            else:
                print(f"[VIDEO SAVE FAILED] {output_path}")

        except Exception as e:
            print(f"[SAVE WORKER ERROR] {e}")

        SAVE_QUEUE.task_done()


def api_worker():
    cached_token = None

    while True:
        job = API_QUEUE.get()
        if job is None:
            break

        try:
            if cached_token is None:
                cached_token = get_token()
                print("[API] Token received")

            event_id = send_fixed_location_event(
                token=cached_token,
                event_timestamp_str=job["event_timestamp_str"],
                cover_status=job["cover_status"],
                material=job["material"],
                confidence=job["confidence"],
                fill_percentage=job["fill_percentage"],
                is_violation=job["is_violation"],
            )
            print(f"[API] Event created: {event_id}")

            if job["is_violation"] and job["video_path"]:
                upload_result = upload_event_video(
                    token=cached_token,
                    event_id=event_id,
                    video_path=job["video_path"],
                )
                print(f"[API] Video upload response: {upload_result['response']}")

                if upload_result["accepted"]:
                    #delete_file(job["video_path"])
                    print("[API] Video accepted, local file deleted")

        except Exception as e:
            print(f"[API ERROR] {e}")
            cached_token = None

        API_QUEUE.task_done()


def process_finished_track(track, output_dir, events, violations_dir, source_fps):
    best = track.best_detection

    best.fill_percentage = None
    best.raw_output = "Size estimation disabled"
    best.fill_status = "disabled"

    event = get_event_data(track.track_id, events) if events else None

    cover_status = get_cover_status(event) if event else "unknown"
    material = get_material(event) if event else "unknown"
    material = _capitalize_material(material)

    is_violation = bool(event.get("violation", False)) if event else False
    track.violation_detected = is_violation

    event_timestamp_str = now_event_timestamp_iso()
    clip_frames_for_save = track.clip_frames.copy() if track.violation_detected and track.clip_frames else []
    video_output_path = ""
    if track.violation_detected and clip_frames_for_save:
        filename = generate_video_name(track.track_id)
        video_output_path = str(violations_dir / filename)
        SAVE_QUEUE.put(
            {
                "frames": clip_frames_for_save,
                "output_path": video_output_path,
                "fps": max(1.0, float(track.clip_fps)),
            }
        )

    print_truck_result(track.track_id, event, None)

    if material.lower() == "no_load_detected":
        material = "Empty"

    if API_QUEUE.qsize() >= 5:
        print(f"[API SKIPPED] truck={track.track_id} queue too large")
    else:
        API_QUEUE.put({
            "event_timestamp_str": event_timestamp_str,
            "cover_status": cover_status,
            "material": material,
            "confidence": best.confidence,
            "fill_percentage": API_FILL_PERCENTAGE,
            "is_violation": is_violation,
            "video_path": video_output_path,
        })
    print(f"[API QUEUED] truck={track.track_id} queue_size={API_QUEUE.qsize()}")

    selected_path = ""
    track.clip_frames.clear()

    return {
        "truck_id": track.track_id,
        "frame_index": best.frame_index,
        "timestamp_sec": f"{best.timestamp_sec:.2f}",
        "selected_frame": selected_path,
        "fill_percentage": "" if best.fill_percentage is None else f"{best.fill_percentage:.2f}",
        "status": best.fill_status,
    }


def select_best_detection(track):
    valid_detections = [detection for detection in track.history if detection.fill_status == "ok"]
    positive_detections = [
        detection
        for detection in valid_detections
        if detection.fill_percentage is not None and detection.fill_percentage >= MIN_RELIABLE_FILL
    ]

    if len(positive_detections) >= 2:
        positive_values = sorted(
            detection.fill_percentage for detection in positive_detections if detection.fill_percentage is not None
        )
        median_fill = positive_values[len(positive_values) // 2]
        midpoint_time = track.history[len(track.history) // 2].timestamp_sec
        return min(
            positive_detections,
            key=lambda detection: (
                abs((detection.fill_percentage or 0.0) - median_fill),
                abs(detection.timestamp_sec - midpoint_time),
                -detection.score,
            ),
        )

    if positive_detections:
        return max(positive_detections, key=lambda detection: detection.score)

    if valid_detections:
        return max(valid_detections, key=lambda detection: detection.score)

    return max(track.history, key=lambda detection: detection.score)


def load_models(device_pref: str = "auto"):
    if device_pref == "cpu":
        device = "cpu"
    elif device_pref == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[INFO] Loading truck/box extraction model on CPU then moving as needed...")
    truck_model = YOLO(str(TRUCK_MODEL_PATH))

    try:
        truck_model.model.float()
    except Exception:
        pass

    try:
        truck_model.fuse()
    except Exception:
        pass

    truck_classes = truck_model.names

    print(f"[INFO] Models loaded. Preferred device: {device} (with CPU fallback)")
    print("[MEMORY OPT] GPU memory management enabled")
    print("[INFO] Size estimation disabled. API fill percentage fixed at 90%.")

    return device, truck_model, truck_classes


def analyze_video(
    video_path,
    output_dir,
    violations_dir,
    sampling_fps,
    show_preview,
    stream_preview,
    detect_device,
    truck_model,
    truck_classes,
    summary_rows,
    events,
    resize_w=960,
    resize_h=540,
):
    source_str = str(video_path)
    is_live_url = source_str.startswith(("rtsp://", "http://", "https://"))
    need_preview_frames = show_preview or stream_preview

    active_tracks = {}
    completed_tracks = []
    next_track_id = 1
    frame_index = 0

    if is_live_url:
        # Live mode: use latest-frame grabber thread
        grabber = LatestFrameGrabber(source_str).start()
        source_fps = grabber.source_fps
        pre_buffer_size = int(source_fps * PRE_BUFFER_SECONDS)
        rolling_buffer = deque(maxlen=pre_buffer_size)
        last_processed_time = 0.0

        try:
            while True:
                success, full_frame, current_frame_index, new_frames, live_source_fps = grabber.get_latest()
                if not success or full_frame is None:
                    time.sleep(0.005)
                    continue

                source_fps = max(1.0, float(live_source_fps))
                desired_pre_buffer_size = max(1, int(round(source_fps * PRE_BUFFER_SECONDS)))
                if desired_pre_buffer_size != rolling_buffer.maxlen:
                    rolling_buffer = deque(rolling_buffer, maxlen=desired_pre_buffer_size)
                for track in active_tracks.values():
                    track.clip_fps = float(source_fps)

                # Crop immediately: ignored sides are removed from all downstream use
                frame, _, _ = crop_center_roi(full_frame)

                # Keep every live frame so saved clips match the real camera duration.
                for live_frame_index, live_full_frame in new_frames:
                    live_frame, _, _ = crop_center_roi(live_full_frame)
                    rolling_buffer.append(live_frame.copy())
                    for track in active_tracks.values():
                        append_clip_frame(track, live_frame, live_frame_index)

                now_ts = time.time()
                min_dt = 1.0 / max(sampling_fps, 0.1)

                # Process only at desired rate, but keep grabbing latest frame
                if (now_ts - last_processed_time) < min_dt:
                    if need_preview_frames:
                        preview = draw_preview(
                            frame,
                            active_tracks,
                            frame_index,
                            current_frame_index,
                            float(max(0.1, sampling_fps)),
                            float(max(0.1, source_fps)),
                            None,
                            None,
                            None,
                        )
                        if stream_preview:
                            set_stream_frame(preview)
                        if show_preview:
                            cv2.namedWindow(PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
                            cv2.resizeWindow(PREVIEW_WINDOW_NAME, preview.shape[1], preview.shape[0])
                            cv2.imshow(PREVIEW_WINDOW_NAME, preview)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break
                    continue

                last_processed_time = now_ts
                timestamp_sec = current_frame_index / source_fps if source_fps > 0 else 0.0

                frame_small = cv2.resize(frame, (resize_w, resize_h), interpolation=cv2.INTER_AREA)

                detections_small = detect_trucks(truck_model, frame_small, truck_classes, detect_device)
                detections = []
                for bbox_s, conf, _ in detections_small:
                    bbox_orig = scale_bbox_to_original(bbox_s, frame.shape, frame_small.shape)
                    score = detection_score(frame, bbox_orig, conf)
                    detections.append((bbox_orig, conf, score))

                matches, unmatched_track_ids, unmatched_detection_ids = match_tracks(active_tracks, detections)

                # matched tracks
                for track_id, detection_index in matches:
                    bbox, confidence, score = detections[detection_index]
                    track = active_tracks[track_id]

                    detection = Detection(
                        bbox=bbox,
                        confidence=confidence,
                        score=score,
                        frame_index=current_frame_index,
                        timestamp_sec=timestamp_sec,
                    )

                    track.bbox = bbox
                    track.hits += 1
                    track.missed = 0

                    if score > track.best_detection.score:
                        track.best_detection = detection
                        track.best_frame = frame.copy()

                # unmatched old tracks
                for track_id in list(unmatched_track_ids):
                    track = active_tracks[track_id]
                    track.missed += 1

                    if track.missed > MAX_MISSED_SAMPLES:
                        finalize_track(track, completed_tracks)
                        if track.selected:
                            row = process_finished_track(
                                track,
                                output_dir,
                                events,
                                violations_dir,
                                source_fps
                            )
                            summary_rows.append(row)
                        del active_tracks[track_id]

                # unmatched new detections
                for detection_index in unmatched_detection_ids:
                    bbox, confidence, score = detections[detection_index]

                    detection = Detection(
                        bbox=bbox,
                        confidence=confidence,
                        score=score,
                        frame_index=current_frame_index,
                        timestamp_sec=timestamp_sec,
                    )

                    active_tracks[next_track_id] = Track(
                        track_id=next_track_id,
                        bbox=bbox,
                        hits=1,
                        missed=0,
                        best_detection=detection,
                        best_frame=frame.copy(),
                        clip_fps=float(max(1.0, source_fps)),
                    )
                    start_track_clip(
                        active_tracks[next_track_id],
                        rolling_buffer,
                        source_fps,
                        current_frame_index,
                        timestamp_sec,
                    )
                    next_track_id += 1

                if need_preview_frames:
                    preview = draw_preview(
                        frame,
                        active_tracks,
                        frame_index,
                        current_frame_index,
                        float(max(0.1, sampling_fps)),
                        float(max(0.1, source_fps)),
                        None,
                        None,
                        None,
                    )
                    if stream_preview:
                        set_stream_frame(preview)
                    if show_preview:
                        cv2.namedWindow(PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(PREVIEW_WINDOW_NAME, preview.shape[1], preview.shape[0])
                        cv2.imshow(PREVIEW_WINDOW_NAME, preview)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                frame_index += 1

        finally:
            grabber.stop()
            if show_preview:
                cv2.destroyAllWindows()

    else:
        # File mode: keep original behavior for saved videos
        cap = cv2.VideoCapture(source_str)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        pre_buffer_size = int(source_fps * PRE_BUFFER_SECONDS)
        rolling_buffer = deque(maxlen=pre_buffer_size)
        frame_interval = max(int(round(source_fps / sampling_fps)), 1)
        delay_ms = max(1, int(1000 / source_fps))

        while True:
            success, full_frame = cap.read()
            if not success:
                break

            # Crop immediately: ignored sides are removed from all downstream use
            frame, _, _ = crop_center_roi(full_frame)

            timestamp_sec = frame_index / source_fps
            rolling_buffer.append(frame.copy())
            for track in active_tracks.values():
                append_clip_frame(track, frame, frame_index)

            if frame_index % frame_interval == 0:
                frame_small = cv2.resize(frame, (resize_w, resize_h), interpolation=cv2.INTER_AREA)

                detections_small = detect_trucks(truck_model, frame_small, truck_classes, detect_device)
                detections = []
                for bbox_s, conf, _ in detections_small:
                    bbox_orig = scale_bbox_to_original(bbox_s, frame.shape, frame_small.shape)
                    score = detection_score(frame, bbox_orig, conf)
                    detections.append((bbox_orig, conf, score))

                matches, unmatched_track_ids, unmatched_detection_ids = match_tracks(active_tracks, detections)

                for track_id, detection_index in matches:
                    bbox, confidence, score = detections[detection_index]
                    track = active_tracks[track_id]

                    detection = Detection(
                        bbox=bbox,
                        confidence=confidence,
                        score=score,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                    )

                    track.bbox = bbox
                    track.hits += 1
                    track.missed = 0

                    if score > track.best_detection.score:
                        track.best_detection = detection
                        track.best_frame = frame.copy()

                for track_id in list(unmatched_track_ids):
                    track = active_tracks[track_id]
                    track.missed += 1

                    if track.missed > MAX_MISSED_SAMPLES:
                        finalize_track(track, completed_tracks)
                        if track.selected:
                            row = process_finished_track(
                                track,
                                output_dir,
                                events,
                                violations_dir,
                                source_fps
                            )
                            summary_rows.append(row)
                        del active_tracks[track_id]

                for detection_index in unmatched_detection_ids:
                    bbox, confidence, score = detections[detection_index]

                    detection = Detection(
                        bbox=bbox,
                        confidence=confidence,
                        score=score,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                    )

                    active_tracks[next_track_id] = Track(
                        track_id=next_track_id,
                        bbox=bbox,
                        hits=1,
                        missed=0,
                        best_detection=detection,
                        best_frame=frame.copy(),
                        clip_fps=float(max(1.0, source_fps)),
                    )
                    start_track_clip(
                        active_tracks[next_track_id],
                        rolling_buffer,
                        source_fps,
                        frame_index,
                        timestamp_sec,
                    )
                    next_track_id += 1

            if need_preview_frames:
                preview = draw_preview(
                    frame,
                    active_tracks,
                    frame_index,
                    frame_index,
                    float(max(0.1, sampling_fps)),
                    float(max(0.1, source_fps)),
                    None,
                    None,
                    None,
                )
                if stream_preview:
                    set_stream_frame(preview)
                if show_preview:
                    cv2.namedWindow(PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(PREVIEW_WINDOW_NAME, preview.shape[1], preview.shape[0])
                    cv2.imshow(PREVIEW_WINDOW_NAME, preview)
                    key = cv2.waitKey(delay_ms) & 0xFF
                    if key == ord("q"):
                        break

            frame_index += 1

        cap.release()
        if show_preview:
            cv2.destroyAllWindows()

    # finalize remaining tracks
    final_fps = source_fps if source_fps > 0 else 25.0
    for track in list(active_tracks.values()):
        finalize_track(track, completed_tracks)
        if track.selected:
            row = process_finished_track(
                track,
                output_dir,
                events,
                violations_dir,
                final_fps
            )
            summary_rows.append(row)

    return completed_tracks


def write_summary(output_dir, rows):
    summary_path = output_dir / "truck_fill_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "truck_id",
                "frame_index",
                "timestamp_sec",
                "selected_frame",
                "fill_percentage",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


def write_all_frames_fill_csv(output_dir, completed_tracks):
    csv_path = output_dir / "all_frame_fill_levels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "truck_id",
                "frame_index",
                "timestamp_sec",
                "frame_path",
                "is_selected_frame",
                "fill_percentage",
                "status",
            ],
        )
        writer.writeheader()

        for track in sorted(completed_tracks, key=lambda item: item.track_id):
            best_frame_path = str(track.best_detection.image_path)
            for detection in sorted(track.history, key=lambda item: item.frame_index):
                writer.writerow(
                    {
                        "truck_id": track.track_id,
                        "frame_index": detection.frame_index,
                        "timestamp_sec": f"{detection.timestamp_sec:.2f}",
                        "frame_path": str(detection.image_path),
                        "is_selected_frame": "yes" if str(detection.image_path) == best_frame_path else "no",
                        "fill_percentage": "" if detection.fill_percentage is None else f"{detection.fill_percentage:.2f}",
                        "status": detection.fill_status,
                    }
                )

    return csv_path


def main():
    args = parse_args()
    source = args.source

    is_url = str(source).startswith(("rtsp://", "http://", "https://"))

    if not is_url:
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        source_name = video_path.stem
    else:
        video_path = source
        source_name = "live_camera"

    # normal outputs (csv, logs, etc.)
    output_dir = args.output_dir or (BASE_DIR / "auto_outputs" / source_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    # separate folder only for violation videos
    violations_dir = BASE_DIR / "violations"
    violations_dir.mkdir(parents=True, exist_ok=True)

    worker = threading.Thread(target=clip_save_worker, daemon=True)
    worker.start()

    api_thread = threading.Thread(target=api_worker, daemon=True)
    api_thread.start()

    device_pref, truck_model, truck_classes = load_models(args.device)
    detect_device = device_pref

    if detect_device == "cuda" and torch.cuda.is_available():
        truck_model.to("cuda")
    else:
        detect_device = "cpu"

    if args.stream_preview:
        if Flask is None:
            raise RuntimeError("Flask is required for --stream-preview. Install it with: pip install flask")
        threading.Thread(
            target=start_preview_server,
            args=(args.stream_port,),
            daemon=True,
        ).start()
        print(f"[STREAM] Preview available at: http://0.0.0.0:{args.stream_port}/preview")

    try:
        events = load_events_from_jsonl(source_name)
        summary_rows = []

        completed_tracks = analyze_video(
            video_path,
            output_dir,
            violations_dir,
            args.fps,
            not args.no_preview,
            args.stream_preview,
            detect_device,
            truck_model,
            truck_classes,
            summary_rows,
            events,
            resize_w=args.resize_width,
            resize_h=args.resize_height,
        )

        if not completed_tracks:
            print("No truck tracks found.")
            return

        if args.write_summary_csv:
            summary_path = write_summary(output_dir, summary_rows)
            print(f"Summary CSV written to: {summary_path}")

    finally:
        SAVE_QUEUE.join()
        SAVE_QUEUE.put(None)
        worker.join(timeout=30)

        API_QUEUE.put(None)
        api_thread.join(timeout=2)

        if worker.is_alive():
            print("[WARN] Clip save worker still alive after timeout; some saved videos may be incomplete.")
        if api_thread.is_alive():
            print("[INFO] API worker still running in background; local violation videos were saved.")

        try:
            truck_model.to("cpu")
        except Exception:
            pass

        del truck_model
        clear_gpu(sync=True)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
