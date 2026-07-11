from __future__ import annotations

import gc
import json
import logging
import math
import os
import queue
import re
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import torch
from ultralytics import YOLO

from src import config
from src.api_client import DashboardApiSender, DashboardApiSettings
from src.camera_health import CameraHealthState, is_same_camera_rtsp_source
from src.video_compression import process_violation_video
from src.dahua_listener import DahuaSnapshotListener
from src.dahua_matcher import (
    DahuaRecentEventBuffer,
    append_combined_debug_record,
    choose_api_vehicle_plate,
    find_best_dahua_window_match,
    is_same_dahua_rtsp_source,
)
from src.tracker import (
    CropCandidate,
    Detection,
    IoUTracker,
    TrackState,
    expand_box_xyxy,
    iou_xyxy,
    overlap_over_min_area_xyxy,
)
from src.utils import clamp_xyxy, ensure_dirs, save_image_bgr, setup_logger, resize_frame_for_gpu, scale_boxes_to_original


def _is_live_source(source: Path | str) -> bool:
    source_str = str(source).strip()
    return source_str.startswith(("rtsp://", "rtsp:/", "http://", "https://", "http:/", "https:/"))


def _normalize_live_source(source: Path | str) -> str:
    source_str = str(source).strip()
    if source_str.startswith("rtsp:/") and not source_str.startswith("rtsp://"):
        return "rtsp://" + source_str[len("rtsp:/"):].lstrip("/")
    if source_str.startswith("http:/") and not source_str.startswith("http://"):
        return "http://" + source_str[len("http:/"):].lstrip("/")
    if source_str.startswith("https:/") and not source_str.startswith("https://"):
        return "https://" + source_str[len("https:/"):].lstrip("/")
    return source_str


def _resolve_runtime_device(device_pref: str, default_device: str) -> str:
    pref = str(device_pref or "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "0" if torch.cuda.is_available() else "cpu"
    return default_device


def _is_cuda_runtime_device(device: str) -> bool:
    dev = str(device or "").strip().lower()
    return torch.cuda.is_available() and dev not in {"", "cpu"} and (
        dev == "cuda" or dev.startswith("cuda:") or dev.isdigit()
    )


def _torch_device_for_runtime(device: str) -> str:
    dev = str(device or "").strip().lower()
    if dev.isdigit():
        return f"cuda:{dev}"
    if dev == "cuda":
        return "cuda"
    return dev or "cpu"


def _stride_aligned_imgsz(height: int, width: int, stride: int = 32) -> tuple[int, int]:
    stride = max(1, int(stride))
    h = max(stride, int(math.ceil(max(1, int(height)) / stride) * stride))
    w = max(stride, int(math.ceil(max(1, int(width)) / stride) * stride))
    return h, w


def _resolve_dashboard_api_credentials(
    cli_device_id: str | None,
    cli_device_secret: str | None,
) -> tuple[str, str, str]:
    cli_id = str(cli_device_id or "").strip()
    cli_secret = str(cli_device_secret or "").strip()
    if cli_id or cli_secret:
        return cli_id, cli_secret, "CLI"
    return str(config.API_DEVICE_ID).strip(), str(config.API_DEVICE_SECRET).strip(), "config.py"


def _safe_video_fps(value: float) -> float:
    try:
        fps = float(value)
    except (TypeError, ValueError):
        return 25.0
    if not math.isfinite(fps) or fps < 1.0 or fps > 120.0:
        return 25.0
    return fps


def _save_violation_clip(frames: list, output_path: Path, fps: float, logger) -> bool:
    if not frames:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        _safe_video_fps(fps),
        (w, h),
    )
    if not writer.isOpened():
        logger.warning("Could not open violation clip writer: %s", output_path)
        return False
    try:
        for frame in frames:
            if frame is None or frame.size == 0:
                continue
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
        return True
    finally:
        writer.release()


@dataclass
class ViolationClipJob:
    event_id: int
    track_id: int
    source_video: str
    fps: float
    frames: list[tuple[int, float, Any]]
    event: dict[str, Any]
    video_path: Path
    json_path: Path


class ViolationClipWriter:
    """Write violation artifacts on CPU without blocking the inference loop."""

    def __init__(self, logger, queue_size: int = 8) -> None:
        self.logger = logger
        self.jobs: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self.thread: threading.Thread | None = None
        self.started = False

    def start(self) -> "ViolationClipWriter":
        if not self.started:
            self.thread = threading.Thread(target=self._worker, name="violation-clip-writer", daemon=True)
            self.thread.start()
            self.started = True
            self.logger.info("Violation clip writer started")
        return self

    def enqueue(self, job: ViolationClipJob) -> bool:
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            self.logger.warning(
                "Violation clip queue full; dropping clip for TRUCK_ID=%s", job.track_id
            )
            return False
        self.logger.info("Enqueued violation clip for TRUCK_ID=%s", job.track_id)
        return True

    def stop(self) -> None:
        if not self.started:
            return
        self.jobs.join()
        self.jobs.put(None)
        if self.thread is not None:
            self.thread.join()
        self.started = False
        self.logger.info("Violation clip writer stopped")

    def _worker(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                if job is None:
                    return
                self._write_job(job)
            except Exception:
                event_id = getattr(job, "event_id", "unknown")
                self.logger.exception("Failed to save violation artifacts for event %s", event_id)
            finally:
                self.jobs.task_done()

    def _write_job(self, job: ViolationClipJob) -> None:
        frames = [item[2] for item in job.frames]
        temp_video_path = job.video_path.with_name(f".{job.video_path.stem}.original.tmp{job.video_path.suffix}")
        temp_json_path = job.json_path.with_name(f"{job.json_path.stem}.tmp{job.json_path.suffix}")
        ready_path = job.json_path.with_suffix(f"{job.json_path.suffix}.ready")
        for stale_path in (temp_video_path, temp_json_path, ready_path, job.video_path, job.json_path):
            try:
                stale_path.unlink(missing_ok=True)
            except OSError:
                pass
        if not _save_violation_clip(frames, temp_video_path, job.fps, self.logger):
            self.logger.warning("Failed to save violation clip for TRUCK_ID=%s", job.track_id)
            return
        processed = process_violation_video(
            temp_video_path, job.video_path, self.logger,
            target_bytes=config.VIDEO_COMPRESSION_TARGET_BYTES,
            hard_limit_bytes=config.VIDEO_UPLOAD_HARD_LIMIT_BYTES,
            payload_bytes=config.VIDEO_COMPRESSION_PAYLOAD_BYTES,
            enabled=config.VIDEO_COMPRESSION_ENABLED,
            encoder=config.VIDEO_COMPRESSION_ENCODER,
            max_width=config.VIDEO_COMPRESSION_MAX_WIDTH,
            max_height=config.VIDEO_COMPRESSION_MAX_HEIGHT,
            max_fps=config.VIDEO_COMPRESSION_MAX_FPS,
            timeout_seconds=config.VIDEO_COMPRESSION_TIMEOUT_SECONDS,
            max_retries=config.VIDEO_COMPRESSION_MAX_RETRIES,
        )
        if not processed.success or not job.video_path.exists():
            self.logger.error("Violation clip finalization failed for TRUCK_ID=%s error=%s", job.track_id, processed.error)
            return

        event = job.event
        cover_status = _event_cover_status(
            event.get("coverage"), event.get("shape"), event.get("irregular_type")
        )
        material = _event_material(event.get("segmentation"))
        size_display = str(event.get("size") or _event_size_display(cover_status, material))
        metadata = {
            "event_id": job.event_id,
            "truck_id": job.track_id,
            "track_id": job.track_id,
            "violation": event.get("violation") is True,
            "violation_display": _event_violation_display(event, size_display),
            "cover_status": cover_status,
            "material": material,
            "size": size_display,
            "source_video": job.source_video,
            "start_frame": event.get("start_frame"),
            "end_frame": event.get("end_frame"),
            "best_frame": event.get("best_frame"),
            "clip_start_frame": job.frames[0][0] if job.frames else None,
            "clip_end_frame": job.frames[-1][0] if job.frames else None,
            "clip_duration_seconds": len(frames) / job.fps if job.fps > 0 else 0.0,
            "clip_frame_count": len(frames),
            "fps": job.fps,
            "video_path": str(job.video_path),
            "json_path": str(job.json_path),
            "created_at": datetime.now().astimezone().isoformat(),
            "original_size_bytes": processed.original_size_bytes,
            "final_size_bytes": processed.final_size_bytes,
            "compressed": processed.compressed,
            "compression_attempts": processed.compression_attempts,
            "encoder": processed.encoder,
            "codec": processed.codec,
            "width": processed.width,
            "height": processed.height,
            "fps": processed.fps,
            "duration_seconds": processed.duration_seconds,
            "target_size_bytes": config.VIDEO_COMPRESSION_TARGET_BYTES,
            "hard_limit_bytes": config.VIDEO_UPLOAD_HARD_LIMIT_BYTES,
            "ready": True,
            "compression_error": processed.error or None,
            "coverage": event.get("coverage"),
            "phase3_shape": event.get("shape"),
            "phase4_irregular_type": event.get("irregular_type"),
            "segmentation": event.get("segmentation"),
            "result_summary": event.get("result_summary"),
            "final_reason": event.get("final_reason"),
            "artifacts": event.get("artifacts"),
        }
        job.json_path.parent.mkdir(parents=True, exist_ok=True)
        with temp_json_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)
        os.replace(temp_json_path, job.json_path)
        self.logger.info("Saved violation clip: %s", job.video_path)
        self.logger.info("Saved violation json: %s", job.json_path)
        ready_path.touch()
        self.logger.info(
            "Final violation video ready: path=%s size_bytes=%s compressed=%s",
            job.video_path, processed.final_size_bytes, str(processed.compressed).lower(),
        )


def _show_preview_frame(window_name: str, frame, logger) -> bool:
    try:
        cv2.imshow(window_name, frame)
        return True
    except cv2.error as exc:
        logger.warning("OpenCV preview display failed; disabling preview: %s", exc)
        return False


class LatestFrameCapture:
    """Continuously drain a live stream and expose only the newest frame."""

    def __init__(self, source: str, logger, camera_health_state: CameraHealthState | None = None) -> None:
        self.source = str(source)
        self.logger = logger
        self.cap = None
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.latest_frame = None
        self.latest_index = -1
        self.last_returned_index = -1
        self.source_fps = 25.0
        self.stopped = False
        self.thread = None
        self.opened_once = False
        self.last_drop_log = 0.0
        self.camera_health_state = camera_health_state
        self.open_attempted = False

    def _open(self) -> bool:
        if self.open_attempted and self.camera_health_state is not None:
            self.camera_health_state.record_reconnect()
        self.open_attempted = True
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return False
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps > 1.0:
            self.source_fps = fps
        self.cap = cap
        self.opened_once = True
        return True

    def start(self):
        if not self._open():
            self.logger.warning("Initial threaded RTSP open failed for %s; retrying in background.", self.source)
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return self

    def _reader(self) -> None:
        consecutive_failures = 0
        while not self.stopped:
            if self.cap is None or not self.cap.isOpened():
                if not self._open():
                    consecutive_failures += 1
                    time.sleep(min(5.0, 0.25 * consecutive_failures))
                    continue
                consecutive_failures = 0
                self.logger.info("Threaded RTSP capture opened.")

            ok, frame = self.cap.read()
            if not ok or frame is None:
                if self.camera_health_state is not None:
                    self.camera_health_state.record_frame_failure()
                consecutive_failures += 1
                if consecutive_failures == 1 or consecutive_failures % 20 == 0:
                    self.logger.warning(
                        "Threaded RTSP read failed (failure=%s); reopening stream.",
                        consecutive_failures,
                    )
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
                time.sleep(min(5.0, 0.25 * consecutive_failures))
                continue

            consecutive_failures = 0
            if self.camera_health_state is not None:
                self.camera_health_state.record_frame_success(frame)
            with self.cond:
                self.latest_index += 1
                self.latest_frame = frame
                self.cond.notify_all()

    def read(self, timeout: float = 5.0):
        deadline = time.monotonic() + float(timeout)
        with self.cond:
            while not self.stopped and self.latest_index <= self.last_returned_index:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None
                self.cond.wait(timeout=remaining)
            if self.latest_frame is None:
                return False, None
            skipped = max(0, self.latest_index - self.last_returned_index - 1)
            now = time.monotonic()
            if skipped > 0 and (now - self.last_drop_log) >= 5.0:
                self.logger.info("Threaded capture dropped %s stale frame(s); using newest frame.", skipped)
                self.last_drop_log = now
            self.last_returned_index = self.latest_index
            return True, self.latest_frame.copy()

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return self.source_fps
        if self.cap is not None:
            return float(self.cap.get(prop_id) or 0.0)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        if self.cap is not None:
            return bool(self.cap.set(prop_id, value))
        return False

    def isOpened(self) -> bool:
        return bool(self.opened_once)

    def release(self) -> None:
        self.stopped = True
        with self.cond:
            self.cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


@dataclass
class ModelBundle:
    detect: YOLO
    cls1: YOLO
    cls2: YOLO
    cls3: YOLO
    seg: YOLO

    detect_names: dict[int, str]
    cls1_names: dict[int, str]
    cls2_names: dict[int, str]
    cls3_names: dict[int, str]
    seg_names: dict[int, str]

    bed_ids: list[int]
    truck_ids: list[int]
    machinery_box_ids: list[int]
    covered_ids: list[int]
    uncovered_ids: list[int]
    irregular_ids: list[int]
    regular_ids: list[int]
    sand_ids: list[int]
    iron_ids: list[int]
    unknown_ids: list[int]


def _normalize_label(label: str) -> str:
    return " ".join(label.replace("_", " ").replace("-", " ").lower().split())


def _log_detection_rejected(
    logger,
    enabled: bool,
    cls_id: int,
    cls_name: str,
    confidence: float,
    reason: str,
) -> None:
    if not enabled:
        return
    if reason == "not_truck_class":
        return
    logger.info(
        "[DETECTION REJECTED] class_id=%s class_name=%s confidence=%.4f reason=%s",
        cls_id,
        cls_name,
        confidence,
        reason,
    )


def _format_irregular_label(label: str) -> str:
    text = str(label).strip()
    if text == "":
        return ""
    return text.replace(" ", "_").lower()


def _names_to_dict(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {}


def _matches_target(normalized_name: str, normalized_target: str) -> bool:
    if normalized_name == normalized_target:
        return True
    pattern = r"\b" + r"\s+".join(re.escape(part) for part in normalized_target.split()) + r"\b"
    return re.search(pattern, normalized_name) is not None


def _ensure_model_path(path_like: Path | str | None, default_path: Path | None, name: str) -> Path:
    path = None
    if path_like is not None:
        path = Path(path_like)
    elif default_path is not None:
        path = Path(default_path)

    if path is None:
        raise FileNotFoundError(f"{name} path is not configured.")
    if not path.is_absolute():
        path = (config.PROJECT_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")
    return path


def _resolve_ids_by_names(names: dict[int, str], target_names: list[str]) -> list[int]:
    targets = {_normalize_label(x) for x in target_names}
    resolved: list[int] = []
    for cls_id, cls_name in names.items():
        n = _normalize_label(cls_name)
        if n.startswith("not ") or n.startswith("non "):
            continue
        if any(_matches_target(n, t) for t in targets):
            resolved.append(cls_id)
    return sorted(set(resolved))


def _resolve_bed_and_truck_ids(
    names: dict[int, str],
    bed_class_ids: list[int] | None,
    truck_class_ids: list[int] | None,
) -> tuple[list[int], list[int]]:
    available_ids = set(names.keys())
    resolved_bed_ids: list[int] = []
    exact_truck_ids = sorted(
        int(cls_id) for cls_id, cls_name in names.items()
        if _normalize_label(cls_name) == "truck"
    )
    if len(exact_truck_ids) != 1:
        raise ValueError(
            "Detector must contain exactly one class named 'Truck'; "
            f"found ids={exact_truck_ids} names={names}"
        )
    if truck_class_ids:
        requested = sorted({int(i) for i in truck_class_ids if int(i) in available_ids})
        if requested != exact_truck_ids:
            raise ValueError(
                "Explicit truck class ids must select only the exact 'Truck' class; "
                f"requested={requested} exact_truck_ids={exact_truck_ids}"
            )
    resolved_truck_ids = exact_truck_ids

    if bed_class_ids:
        resolved_bed_ids = sorted([int(i) for i in bed_class_ids if int(i) in available_ids])
    if not resolved_bed_ids:
        resolved_bed_ids = _resolve_ids_by_names(names, config.BED_CLASS_NAMES)
    return resolved_bed_ids, resolved_truck_ids


def _resolve_machinery_box_ids(names: dict[int, str]) -> list[int]:
    ids: list[int] = []
    for cls_id, cls_name in names.items():
        if _normalize_label(cls_name) == "machinarybox":
            ids.append(int(cls_id))
    return sorted(set(ids))


def _bbox_center_xy(box_xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box_xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _point_in_box(px: float, py: float, box_xyxy: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = box_xyxy
    return (px >= x1) and (px <= x2) and (py >= y1) and (py <= y2)


def _dedupe_anchor_detections(detections: list[Detection], iou_threshold: float = 0.7) -> list[Detection]:
    if not detections:
        return []
    sorted_dets = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for det in sorted_dets:
        if any(iou_xyxy(det.xyxy, k.xyxy) >= iou_threshold for k in kept):
            continue
        kept.append(det)
    return kept


def _extract_anchor_detections(
    result,
    names: dict[int, str],
    truck_ids: list[int],
    bed_ids: list[int],
    machinery_box_ids: list[int],
    detect_conf: float,
    allow_box_pseudo_truck: bool,
    logger,
    debug_rejections: bool,
) -> list[Detection]:
    orig = result.orig_img
    h, w = orig.shape[:2]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    truck_dets: list[Detection] = []
    bed_dets: list[Detection] = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        box_xyxy = clamp_xyxy(x1, y1, x2, y2, w, h)
        cls_name = names.get(cls_id, f"class_{cls_id}")
        if conf < detect_conf:
            _log_detection_rejected(
                logger, debug_rejections, cls_id, cls_name, conf, "below_detect_conf"
            )
            continue

        if truck_ids and cls_id in truck_ids:
            truck_dets.append(
                Detection(
                    xyxy=box_xyxy,
                    conf=conf,
                    cls_id=cls_id,
                    cls_name=cls_name,
                    source="direct_truck",
                )
            )
        if bed_ids and cls_id in bed_ids:
            bed_dets.append(
                Detection(
                    xyxy=box_xyxy,
                    conf=conf,
                    cls_id=cls_id,
                    cls_name=cls_name,
                    source="bed_direct",
                )
            )
        if cls_id not in truck_ids and cls_id not in bed_ids and cls_id not in machinery_box_ids:
            normalized_name = _normalize_label(cls_name)
            reason = "not_truck_class" if normalized_name == "not truck" else "unknown_class"
            _log_detection_rejected(logger, debug_rejections, cls_id, cls_name, conf, reason)

    bed_dets = _dedupe_anchor_detections(bed_dets, iou_threshold=0.6)

    # If no truck class exists, derive pseudo-truck anchors from bed boxes.
    if not truck_dets and bed_dets:
        if not allow_box_pseudo_truck:
            for bed in bed_dets:
                _log_detection_rejected(
                    logger,
                    debug_rejections,
                    bed.cls_id,
                    bed.cls_name,
                    bed.conf,
                    "box_pseudo_disabled",
                )
            return []
        pseudo_trucks: list[Detection] = []
        for bed in bed_dets:
            pseudo = expand_box_xyxy(
                bed.xyxy,
                x_scale=config.EXPAND_BED_TO_TRUCK_X,
                y_scale=config.EXPAND_BED_TO_TRUCK_Y,
                frame_w=w,
                frame_h=h,
            )
            pseudo_trucks.append(
                Detection(
                    xyxy=pseudo,
                    conf=max(0.0, bed.conf * 0.85),
                    cls_id=bed.cls_id,
                    cls_name=f"{bed.cls_name}_pseudo_truck",
                    source="pseudo_from_bed",
                    bed_box_xyxy=bed.xyxy,
                    bed_conf=bed.conf,
                )
            )
        return _dedupe_anchor_detections(pseudo_trucks, iou_threshold=0.7)

    truck_dets = _dedupe_anchor_detections(truck_dets, iou_threshold=0.7)
    if not truck_dets:
        return []

    # Attach best bed child to each truck anchor.
    for truck in truck_dets:
        best_bed = None
        best_key = (-1.0, -1.0)
        for bed in bed_dets:
            iou = iou_xyxy(truck.xyxy, bed.xyxy)
            if iou <= 0.0:
                bx, by = _bbox_center_xy(bed.xyxy)
                if not _point_in_box(bx, by, truck.xyxy):
                    continue
            key = (iou, bed.conf)
            if key > best_key:
                best_key = key
                best_bed = bed
        if best_bed is not None:
            truck.bed_box_xyxy = best_bed.xyxy
            truck.bed_conf = best_bed.conf

    return truck_dets


def _extract_class_detections(
    result,
    names: dict[int, str],
    class_ids: list[int],
    detect_conf: float,
    logger,
    debug_rejections: bool,
) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0 or not class_ids:
        return []

    orig = result.orig_img
    h, w = orig.shape[:2]
    wanted = {int(cls_id) for cls_id in class_ids}
    detections: list[Detection] = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        if cls_id not in wanted:
            continue
        conf = float(boxes.conf[i].item())
        cls_name = names.get(cls_id, f"class_{cls_id}")
        if conf < detect_conf:
            _log_detection_rejected(
                logger, debug_rejections, cls_id, cls_name, conf, "below_detect_conf"
            )
            continue
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        detections.append(
            Detection(
                xyxy=clamp_xyxy(x1, y1, x2, y2, w, h),
                conf=conf,
                cls_id=cls_id,
                cls_name=cls_name,
                source="machinary_box_direct",
            )
        )
    return _dedupe_anchor_detections(detections, iou_threshold=0.7)


def _compute_centeredness(box_xyxy: tuple[int, int, int, int], frame_w: int, frame_h: int) -> float:
    x1, y1, x2, y2 = box_xyxy
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    nx = cx / max(1.0, float(frame_w))
    ny = cy / max(1.0, float(frame_h))
    dx = nx - 0.5
    dy = ny - 0.5
    dist = math.sqrt(dx * dx + dy * dy)
    max_dist = math.sqrt(0.5 * 0.5 + 0.5 * 0.5)
    centeredness = 1.0 - min(1.0, dist / max_dist)
    return centeredness


def _calc_candidate_score(centeredness: float, conf: float) -> float:
    # Prefer the detector's bed confidence instead of frame-center position.
    return float(conf)


def _draw_active_tracks_overlay(
    display_frame,
    tracker: IoUTracker,
    frame_w: int,
    frame_h: int,
    min_bed_persist_frames: int,
) -> None:
    truck_box_thickness = 4
    bed_box_thickness = 4
    for track_id in sorted(tracker.active_tracks.keys()):
        track = tracker.active_tracks[track_id]
        x1, y1, x2, y2 = clamp_xyxy(*track.truck_box_xyxy, frame_w, frame_h)
        if x2 <= x1 or y2 <= y1:
            continue

        # Truck anchor (blue-ish)
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 100, 0), truck_box_thickness)

        # Bed child (green) if available
        if track.bed_box_xyxy is not None:
            bx1, by1, bx2, by2 = clamp_xyxy(*track.bed_box_xyxy, frame_w, frame_h)
            if bx2 > bx1 and by2 > by1:
                cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), (0, 220, 0), bed_box_thickness)

        warming = track.bed_hits < min_bed_persist_frames
        tentative = not track.is_confirmed
        stale = track.missed_count > 0
        if tentative:
            color = (120, 120, 120)
        elif warming:
            color = (140, 140, 140)
        elif stale:
            color = (0, 80, 255)
        else:
            color = (0, 200, 0)

        if tentative:
            label = f"ID:{track_id} tentative {track.total_hits}"
        elif warming:
            label = f"ID:{track_id} warming {track.bed_hits}/{min_bed_persist_frames}"
        else:
            label = f"ID:{track_id} conf:{track.last_conf:.2f} bed_hits:{track.bed_hits}"
            if stale:
                label += f" miss:{track.missed_count}"
        cv2.putText(
            display_frame,
            label,
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )


def _draw_preview_status(display_frame, message: str) -> None:
    """Draw a small status bar so the preview feels alive during startup."""
    bar_height = 42
    cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], bar_height), (0, 0, 0), -1)
    cv2.putText(
        display_frame,
        message,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _candidate_to_overlay_image(candidate: CropCandidate, text: str, out_path: Path) -> str:
    crop = candidate.crop_bgr.copy()
    cv2.rectangle(crop, (0, 0), (crop.shape[1], 38), (0, 0, 0), -1)
    cv2.putText(crop, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    save_image_bgr(out_path, crop)
    return str(out_path)


def _infer_coverage(label: str, pred_idx: int, covered_ids: list[int], uncovered_ids: list[int]) -> bool | None:
    if covered_ids and pred_idx in covered_ids:
        return True
    if uncovered_ids and pred_idx in uncovered_ids:
        return False
    n = _normalize_label(label)
    if "uncovered" in n or "partial" in n:
        return False
    if "covered" in n:
        return True
    return None


def _infer_irregular(label: str, pred_idx: int, irregular_ids: list[int], regular_ids: list[int]) -> bool | None:
    if irregular_ids and pred_idx in irregular_ids:
        return True
    if regular_ids and pred_idx in regular_ids:
        return False
    n = _normalize_label(label)
    if "irregular" in n:
        return True
    if "regular" in n:
        return False
    return None


def _infer_irregular_type(
    label: str,
    pred_idx: int,
    sand_ids: list[int],
    iron_ids: list[int],
    unknown_ids: list[int],
) -> str | None:
    formatted = _format_irregular_label(label)
    if sand_ids and pred_idx in sand_ids:
        return formatted if formatted else "sand_like"
    if iron_ids and pred_idx in iron_ids:
        return formatted if formatted else "ironbars_like"
    if unknown_ids and pred_idx in unknown_ids:
        return formatted if formatted else "unknown"

    n = _normalize_label(label)
    if "sand" in n:
        return formatted if formatted else "sand_like"
    if "iron" in n or "bar" in n:
        return formatted if formatted else "ironbars_like"
    if "irregular" in n or "unknown" in n:
        return formatted if formatted else "unknown"
    if formatted:
        return formatted
    return None


def _classification_topk_percentages(result, names: dict[int, str], k: int = 2) -> list[dict[str, Any]]:
    probs = getattr(result, "probs", None)
    data = getattr(probs, "data", None)
    if data is None:
        return []

    values = data.detach().float().cpu().flatten()
    if values.numel() == 0:
        return []

    count = min(max(1, int(k)), int(values.numel()))
    top_values, top_indices = torch.topk(values, k=count)
    topk: list[dict[str, Any]] = []
    for value, idx in zip(top_values.tolist(), top_indices.tolist()):
        class_idx = int(idx)
        probability = float(value)
        topk.append(
            {
                "idx": class_idx,
                "label": names.get(class_idx, f"class_{class_idx}"),
                "probability": probability,
                "percentage": probability * 100.0,
            }
        )
    return topk


def _compose_covered_irregular_status(irregular_type: dict[str, Any] | None) -> str:
    if irregular_type is None:
        return "covered_irregular_unknown"
    irr = str(irregular_type.get("irregular_type", "unknown")).strip().lower()
    if irr == "":
        return "covered_irregular_unknown"
    if irr.startswith("covered_"):
        return irr
    return f"covered_irregular_{irr}"


def _parse_segmentation(result, names: dict[int, str]) -> dict[str, Any]:
    boxes = result.boxes
    masks = result.masks
    if boxes is None or len(boxes) == 0:
        return {
            "detections_count": 0,
            "labels": ["no_load_detected"],
            "confs": [],
            "areas_px": [],
            "dominant_label": "no_load_detected",
            "dominant_conf": 0.0,
        }

    detections_count = len(boxes)
    labels: list[str] = []
    confs: list[float] = []
    areas_px: list[int] = []

    mask_data = masks.data.cpu().numpy() if masks is not None and masks.data is not None else None
    for i in range(detections_count):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        label = names.get(cls_id, f"class_{cls_id}")
        area_px = 0
        if mask_data is not None and i < mask_data.shape[0]:
            area_px = int((mask_data[i] > 0.5).sum())
        else:
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            area_px = max(0, int(round((x2 - x1) * (y2 - y1))))
        labels.append(label)
        confs.append(conf)
        areas_px.append(area_px)

    best_idx = max(range(len(labels)), key=lambda idx: areas_px[idx]) if labels else 0
    dominant_label = labels[best_idx] if labels else "no_load_detected"
    dominant_conf = confs[best_idx] if labels else 0.0
    return {
        "detections_count": detections_count,
        "labels": labels if labels else ["no_load_detected"],
        "confs": confs,
        "areas_px": areas_px,
        "dominant_label": dominant_label,
        "dominant_conf": float(dominant_conf),
    }


def _pipeline_conf_score(
    coverage: dict[str, Any] | None,
    shape: dict[str, Any] | None,
    irregular_type: dict[str, Any] | None,
    segmentation: dict[str, Any] | None,
) -> float:
    if irregular_type is not None:
        return float(irregular_type.get("pred_conf", 0.0))
    if shape is not None:
        return float(shape.get("pred_conf", 0.0))
    if segmentation is not None:
        return float(segmentation.get("dominant_conf", 0.0))
    if coverage is not None:
        return float(coverage.get("pred_conf", 0.0))
    return 0.0


def _build_result_summary(
    coverage: dict[str, Any] | None,
    shape: dict[str, Any] | None,
    irregular_type: dict[str, Any] | None,
    segmentation: dict[str, Any] | None,
) -> str:
    if coverage is None:
        return "unknown"

    is_cov = bool(coverage.get("is_fully_covered", False))
    if is_cov:
        if shape is None:
            return "covered_unknown_shape"
        if not bool(shape.get("is_irregular", False)):
            return "covered_regular"
        return _compose_covered_irregular_status(irregular_type)

    seg_label = "unknown"
    if segmentation is not None:
        seg_label = str(segmentation.get("dominant_label", "unknown"))
    return f"uncovered_or_partial_{seg_label}"


def _event_cover_status(
    coverage: dict[str, Any] | None,
    shape: dict[str, Any] | None,
    irregular_type: dict[str, Any] | None,
) -> str:
    if coverage is None:
        return "unknown"
    if not bool(coverage.get("is_fully_covered", False)):
        return "uncovered_or_partial"
    if shape is None:
        return "covered_unknown_shape"
    if bool(shape.get("is_irregular", False)):
        return _compose_covered_irregular_status(irregular_type)
    return "covered_regular"


def _event_material(segmentation: dict[str, Any] | None) -> str:
    if segmentation is None:
        return "n/a"
    labels = segmentation.get("labels", [])
    if isinstance(labels, list) and labels:
        unique = []
        for x in labels:
            s = str(x)
            if s not in unique:
                unique.append(s)
        return "|".join(unique) if unique else "n/a"
    dom = segmentation.get("dominant_label")
    return str(dom) if dom else "n/a"


def _segmentation_has_empty_label(segmentation: dict[str, Any] | None) -> bool:
    if not isinstance(segmentation, dict):
        return False
    labels = segmentation.get("labels", [])
    if isinstance(labels, list) and any(str(label).strip().lower() == "empty" for label in labels):
        return True
    return str(segmentation.get("dominant_label", "")).strip().lower() == "empty"


def _event_size_display(cover_status: str, material: str) -> str:
    normalized_cover = str(cover_status).strip().lower()
    normalized_material = str(material).strip().lower()
    if normalized_material == "no_load_detected":
        return "0%"
    if normalized_cover == "covered_regular" or normalized_cover.startswith("covered_irregular"):
        return "100%"
    return "n/a"


def _format_event_console_line(
    ts: str,
    event_id: int,
    cover_status: str,
    material: str,
    size_display: str,
    violation_display: str,
    phase4_top2: list[dict[str, Any]] | None = None,
) -> str:
    display_cover_status = cover_status
    if phase4_top2:
        top2_items = phase4_top2[:2]
        first = top2_items[0]
        first_label = str(first.get("label", "unknown"))
        first_percentage = float(first.get("percentage", 0.0))
        if cover_status.lower().endswith(first_label.lower()):
            display_cover_status = f"{display_cover_status}={first_percentage:.2f}%"
        else:
            display_cover_status = f"{display_cover_status}_{first_label}={first_percentage:.2f}%"

        for item in top2_items[1:]:
            display_cover_status += (
                f", {item.get('label', 'unknown')}={float(item.get('percentage', 0.0)):.2f}%"
            )

    line = (
        f"{ts} | TRUCK_ID={event_id} | COVER_STATUS={display_cover_status} | "
        f"MATERIAL={material} | SIZE={size_display} | VIOLATION={violation_display}"
    )
    return line


def _event_violation_display(event: dict[str, Any], size_display: str | None = None) -> str:
    if bool(event.get("force_violation_false_display", False)):
        return "False"

    if size_display == "0%" or str(event.get("size", "")).strip() == "0%":
        return "False"

    if _segmentation_has_empty_label(event.get("segmentation")):
        return "False"

    violation = bool(event.get("violation", False))
    if not violation:
        return "under_investigation"

    coverage = event.get("coverage")
    shape = event.get("shape")
    irregular_type = event.get("irregular_type")
    from_phase4_cls = bool(
        isinstance(coverage, dict)
        and bool(coverage.get("is_fully_covered", False))
        and isinstance(shape, dict)
        and bool(shape.get("is_irregular", False))
        and (irregular_type is not None)
    )
    if from_phase4_cls:
        return "under_investigation"

    return "True"


def _run_heavy_phases_on_crop(
    candidate: CropCandidate,
    models: ModelBundle,
    seg_conf_threshold: float,
    heavy_device: str,
    size_device: str,
) -> dict[str, Any]:
    crop = candidate.crop_bgr

    # Phase 2: Coverage classification on CPU with no_grad()
    with torch.no_grad():
        cls1_result = models.cls1.predict(source=crop, device=heavy_device, verbose=False)[0]
    
    cls1_idx = int(cls1_result.probs.top1)
    cls1_conf = float(cls1_result.probs.top1conf.item())
    cls1_label = models.cls1_names.get(cls1_idx, f"class_{cls1_idx}")
    is_fully_covered = _infer_coverage(cls1_label, cls1_idx, models.covered_ids, models.uncovered_ids)
    if is_fully_covered is None:
        is_fully_covered = True

    coverage = {
        "pred_idx": cls1_idx,
        "pred_label": cls1_label,
        "pred_conf": cls1_conf,
        "is_fully_covered": bool(is_fully_covered),
    }

    shape = None
    irregular_type = None
    segmentation = None
    violation = False

    if is_fully_covered:
        # Clear GPU memory before classification
        if config.USE_GPU and config.GPU_MEMORY_CLEAR_AFTER_PHASE:
            torch.cuda.empty_cache()
        
        # Phase 3: Shape classification on CPU with no_grad()
        with torch.no_grad():
            cls2_result = models.cls2.predict(source=crop, device=heavy_device, verbose=False)[0]
        
        cls2_idx = int(cls2_result.probs.top1)
        cls2_conf = float(cls2_result.probs.top1conf.item())
        cls2_label = models.cls2_names.get(cls2_idx, f"class_{cls2_idx}")
        is_irregular = _infer_irregular(cls2_label, cls2_idx, models.irregular_ids, models.regular_ids)
        if is_irregular is None:
            is_irregular = False

        shape = {
            "pred_idx": cls2_idx,
            "pred_label": cls2_label,
            "pred_conf": cls2_conf,
            "is_irregular": bool(is_irregular),
        }

        if is_irregular:
            # Clear GPU cache before heavy classification
            if config.USE_GPU and config.GPU_MEMORY_CLEAR_AFTER_PHASE:
                torch.cuda.empty_cache()
            
            # Phase 4: Irregular type classification on CPU with no_grad()
            with torch.no_grad():
                cls3_result = models.cls3.predict(source=crop, device=heavy_device, verbose=False)[0]
            
            cls3_idx = int(cls3_result.probs.top1)
            cls3_conf = float(cls3_result.probs.top1conf.item())
            cls3_label = models.cls3_names.get(cls3_idx, f"class_{cls3_idx}")
            cls3_top2 = _classification_topk_percentages(cls3_result, models.cls3_names, k=2)
            irr_type = _infer_irregular_type(
                cls3_label,
                cls3_idx,
                models.sand_ids,
                models.iron_ids,
                models.unknown_ids,
            )
            if irr_type is None:
                irr_type = _format_irregular_label(cls3_label)
            if irr_type == "":
                irr_type = "unknown"
            irregular_type = {
                "pred_idx": cls3_idx,
                "pred_label": cls3_label,
                "pred_conf": cls3_conf,
                "irregular_type": irr_type,
                "phase4_top2": cls3_top2,
            }
            violation = True
        else:
            violation = False
    else:
        # Clear GPU cache before segmentation (memory-intensive operation)
        if config.USE_GPU and config.GPU_MEMORY_CLEAR_AFTER_PHASE:
            torch.cuda.empty_cache()
        
        try:
            # Phase 5: Segmentation on GPU with no_grad()
            with torch.no_grad():
                seg_result = models.seg.predict(source=crop, device=size_device, conf=seg_conf_threshold, verbose=False)[0]
        except RuntimeError as e:
            if "CUDA" in str(e) or "NVML" in str(e) or "memory" in str(e).lower():
                # GPU memory error - fall back to CPU
                if config.USE_GPU:
                    torch.cuda.empty_cache()
                    gc.collect()
                with torch.no_grad():
                    seg_result = models.seg.predict(source=crop, device="cpu", conf=seg_conf_threshold, verbose=False)[0]
            else:
                raise
        
        segmentation = _parse_segmentation(seg_result, models.seg_names)
        violation = not _segmentation_has_empty_label(segmentation)
        
        # Clear GPU cache after heavy operation
        if config.USE_GPU and config.GPU_MEMORY_CLEAR_AFTER_INFERENCE:
            torch.cuda.empty_cache()
            gc.collect()

    pipeline_conf = _pipeline_conf_score(coverage, shape, irregular_type, segmentation)
    return {
        "coverage": coverage,
        "shape": shape,
        "irregular_type": irregular_type,
        "segmentation": segmentation,
        "violation": violation,
        "pipeline_conf": pipeline_conf,
    }


def _load_models(
    detect_model_path: Path,
    cls1_model_path: Path,
    cls2_model_path: Path,
    cls3_model_path: Path,
    seg_model_path: Path,
    logger,
    detect_device: str,
    bed_class_ids: list[int] | None,
    truck_class_ids: list[int] | None,
) -> ModelBundle:
    logger.info("Loading stream models with optimized device assignment:")
    logger.info("  Detection: GPU-optimized | Classification: CPU | Segmentation: GPU-optimized")
    
    # Aggressive GPU memory management before loading models
    gc.collect()
    if config.USE_GPU:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    detect_uses_cuda = _is_cuda_runtime_device(detect_device)
    detect_torch_device = _torch_device_for_runtime(detect_device) if detect_uses_cuda else "cpu"

    logger.info("Loading detection model (%s)...", detect_torch_device)
    detect = YOLO(str(detect_model_path))
    detect.to(device=detect_torch_device)
    if hasattr(detect.model, 'fuse'):
        detect.model.fuse()
    
    gc.collect()
    
    logger.info("Loading classification models (CPU)...")
    cls1 = YOLO(str(cls1_model_path))
    cls1.to(device='cpu')
    if hasattr(cls1.model, 'fuse'):
        cls1.model.fuse()
    
    cls2 = YOLO(str(cls2_model_path))
    cls2.to(device='cpu')
    if hasattr(cls2.model, 'fuse'):
        cls2.model.fuse()
    
    cls3 = YOLO(str(cls3_model_path))
    cls3.to(device='cpu')
    if hasattr(cls3.model, 'fuse'):
        cls3.model.fuse()
    
    gc.collect()
    
    logger.info("Loading segmentation model (will move to GPU for inference)...")
    seg = YOLO(str(seg_model_path))
    seg.to(device='cpu')  # Load on CPU to avoid warmup memory issues
    if hasattr(seg.model, 'fuse'):
        seg.model.fuse()
    
    gc.collect()
    if config.USE_GPU:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    detect_names = _names_to_dict(detect.names)
    cls1_names = _names_to_dict(cls1.names)
    cls2_names = _names_to_dict(cls2.names)
    cls3_names = _names_to_dict(cls3.names)
    seg_names = _names_to_dict(seg.names)

    bed_ids, truck_ids = _resolve_bed_and_truck_ids(
        detect_names,
        bed_class_ids=bed_class_ids,
        truck_class_ids=truck_class_ids,
    )
    machinery_box_ids = _resolve_machinery_box_ids(detect_names)
    covered_ids = _resolve_ids_by_names(cls1_names, config.PHASE2_COVERED_CLASS_NAMES)
    uncovered_ids = _resolve_ids_by_names(cls1_names, config.PHASE2_UNCOVERED_CLASS_NAMES)
    irregular_ids = _resolve_ids_by_names(cls2_names, config.PHASE3_IRREGULAR_CLASS_NAMES)
    regular_ids = _resolve_ids_by_names(cls2_names, config.PHASE3_REGULAR_CLASS_NAMES)
    sand_ids = _resolve_ids_by_names(cls3_names, config.PHASE4_SANDLIKE_CLASS_NAMES)
    iron_ids = _resolve_ids_by_names(cls3_names, config.PHASE4_IRONBARS_CLASS_NAMES)
    unknown_ids = _resolve_ids_by_names(cls3_names, config.PHASE4_UNKNOWN_CLASS_NAMES)

    logger.info("Detection model classes: %s", detect_names)
    logger.info("Phase2 model classes: %s", cls1_names)
    logger.info("Phase3 model classes: %s", cls2_names)
    logger.info("Phase4 model classes: %s", cls3_names)
    logger.info("Phase5 model classes: %s", seg_names)
    logger.info(
        "Bed class ids: %s | Truck class ids: %s | MachinaryBox class ids: %s | explicit truck_class_ids=%s | explicit bed_class_ids=%s",
        bed_ids,
        truck_ids,
        machinery_box_ids,
        truck_class_ids,
        bed_class_ids,
    )

    return ModelBundle(
        detect=detect,
        cls1=cls1,
        cls2=cls2,
        cls3=cls3,
        seg=seg,
        detect_names=detect_names,
        cls1_names=cls1_names,
        cls2_names=cls2_names,
        cls3_names=cls3_names,
        seg_names=seg_names,
        bed_ids=bed_ids,
        truck_ids=truck_ids,
        machinery_box_ids=machinery_box_ids,
        covered_ids=covered_ids,
        uncovered_ids=uncovered_ids,
        irregular_ids=irregular_ids,
        regular_ids=regular_ids,
        sand_ids=sand_ids,
        iron_ids=iron_ids,
        unknown_ids=unknown_ids,
    )


def _should_early_infer(track: TrackState, min_best_area: int, stable_frames: int) -> bool:
    best = track.best_candidate
    if best is None:
        return False
    if best.area < min_best_area:
        return False
    near_max = track.last_area >= int(0.95 * max(1, track.max_area_seen))
    return bool(track.stable_count >= stable_frames or near_max)


def _next_pending_candidate(track: TrackState) -> CropCandidate | None:
    for candidate in track.top_candidates:
        already = False
        for run in track.inference_runs:
            if int(run.get("candidate_frame", -1)) == int(candidate.frame_idx):
                already = True
                break
        if not already:
            return candidate
    return None


def _majority_vote_run(runs: list[dict[str, Any]]) -> tuple[dict[str, Any], str, dict[str, int]]:
    if not runs:
        raise ValueError("runs must not be empty")

    labels: list[str] = []
    for run in runs:
        label = _build_result_summary(
            coverage=run.get("coverage"),
            shape=run.get("shape"),
            irregular_type=run.get("irregular_type"),
            segmentation=run.get("segmentation"),
        )
        run["result_summary"] = label
        labels.append(label)

    counts = Counter(labels)
    winners = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_count = winners[0][1]
    top_labels = [lbl for lbl, c in winners if c == top_count]

    # Tie-break: choose label with highest average pipeline_conf.
    if len(top_labels) > 1:
        avg_conf_by_label: dict[str, float] = {}
        for lbl in top_labels:
            vals = [float(r.get("pipeline_conf", 0.0)) for r in runs if r.get("result_summary") == lbl]
            avg_conf_by_label[lbl] = (sum(vals) / len(vals)) if vals else 0.0
        chosen_label = max(top_labels, key=lambda lbl: avg_conf_by_label.get(lbl, 0.0))
    else:
        chosen_label = top_labels[0]

    label_runs = [r for r in runs if r.get("result_summary") == chosen_label]
    chosen_run = max(label_runs, key=lambda r: float(r.get("pipeline_conf", 0.0)))
    return chosen_run, chosen_label, dict(counts)


def _event_box_xyxy(event: dict[str, Any]) -> tuple[int, int, int, int] | None:
    box = event.get("best_box_xyxy")
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    except Exception:
        return None


def _event_box_area(box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, (x2 - x1) * (y2 - y1))


def _event_center_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax = (a[0] + a[2]) / 2.0
    ay = (a[1] + a[3]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    by = (b[1] + b[3]) / 2.0
    return float(math.sqrt((ax - bx) ** 2 + (ay - by) ** 2))


def _find_dedup_target_event(
    candidate_event: dict[str, Any],
    recent_events: deque[dict[str, Any]],
    frame_shape: tuple[int, int] | None,
    window_frames: int,
    iou_threshold: float,
    center_dist_ratio: float,
) -> tuple[dict[str, Any], float, float] | None:
    candidate_box = _event_box_xyxy(candidate_event)
    if candidate_box is None:
        return None
    c_start = int(candidate_event.get("start_frame", -1))
    c_end = int(candidate_event.get("end_frame", -1))
    if c_end < 0:
        return None

    frame_h, frame_w = frame_shape if frame_shape is not None else (0, 0)
    frame_diag = max(1.0, float(math.sqrt((frame_w ** 2) + (frame_h ** 2))))
    max_center_dist = float(max(0.0, center_dist_ratio)) * frame_diag
    candidate_area = _event_box_area(candidate_box)

    for prev in reversed(recent_events):
        p_start = int(prev.get("start_frame", -1))
        p_end = int(prev.get("end_frame", -1))
        if p_end < 0:
            continue
        if (c_start - p_end) > window_frames:
            break
        if (p_start - c_end) > window_frames:
            continue

        prev_box = _event_box_xyxy(prev)
        if prev_box is None:
            continue

        iou = iou_xyxy(candidate_box, prev_box)
        dist = _event_center_distance(candidate_box, prev_box)
        prev_area = _event_box_area(prev_box)
        area_ratio = (
            float(min(candidate_area, prev_area)) / float(max(1, max(candidate_area, prev_area)))
        )
        if iou >= iou_threshold or (dist <= max_center_dist and area_ratio >= 0.60):
            return prev, float(iou), float(dist)
    return None


def _is_machinery_event(event: dict[str, Any]) -> bool:
    return str(event.get("event_source", "")) in {
        "direct_machinery_detection",
        "tracked_machinery_detection",
    }


def _find_machinery_override_event(
    candidate_event: dict[str, Any],
    recent_events: deque[dict[str, Any]],
    window_frames: int,
    overlap_threshold: float = 0.35,
) -> tuple[dict[str, Any], float] | None:
    candidate_box = _event_box_xyxy(candidate_event)
    if candidate_box is None:
        return None
    c_start = int(candidate_event.get("start_frame", -1))
    c_end = int(candidate_event.get("end_frame", -1))
    if c_end < 0:
        return None

    for prev in reversed(recent_events):
        if not _is_machinery_event(prev):
            continue
        p_start = int(prev.get("start_frame", -1))
        p_end = int(prev.get("end_frame", -1))
        if p_end < 0:
            continue
        if (c_start - p_end) > window_frames:
            break
        if (p_start - c_end) > window_frames:
            continue
        prev_box = _event_box_xyxy(prev)
        if prev_box is None:
            continue
        overlap = overlap_over_min_area_xyxy(candidate_box, prev_box)
        if overlap >= float(overlap_threshold):
            return prev, float(overlap)
    return None


def _machinery_overlaps_detection(
    machinery_detections: list[Detection],
    detection: Detection,
    overlap_threshold: float = 0.35,
) -> bool:
    candidate_boxes = [detection.xyxy]
    if detection.bed_box_xyxy is not None:
        candidate_boxes.append(detection.bed_box_xyxy)
    for machinery in machinery_detections:
        for box in candidate_boxes:
            if overlap_over_min_area_xyxy(box, machinery.xyxy) >= float(overlap_threshold):
                return True
    return False


def _track_overlaps_active_machinery(
    track: TrackState,
    machinery_tracker: IoUTracker,
    overlap_threshold: float = 0.35,
) -> tuple[int, float] | None:
    if track.best_candidate is not None:
        candidate_box = track.best_candidate.xyxy
    elif track.bed_box_xyxy is not None:
        candidate_box = track.bed_box_xyxy
    else:
        candidate_box = track.truck_box_xyxy

    best_track_id = None
    best_overlap = 0.0
    for machinery in machinery_tracker.active_tracks.values():
        machinery_box = machinery.bed_box_xyxy or machinery.truck_box_xyxy
        overlap = overlap_over_min_area_xyxy(candidate_box, machinery_box)
        if overlap > best_overlap:
            best_overlap = float(overlap)
            best_track_id = int(machinery.track_id)
    if best_track_id is not None and best_overlap >= float(overlap_threshold):
        return best_track_id, best_overlap
    return None


def _recent_machinery_duplicate(
    box_xyxy: tuple[int, int, int, int],
    recent_boxes: deque[dict[str, Any]],
    frame_idx: int,
    window_frames: int,
) -> bool:
    for item in reversed(recent_boxes):
        if int(frame_idx) - int(item.get("frame_idx", -1)) > int(window_frames):
            break
        prev_box = item.get("box_xyxy")
        if not isinstance(prev_box, (list, tuple)) or len(prev_box) != 4:
            continue
        prev = (int(prev_box[0]), int(prev_box[1]), int(prev_box[2]), int(prev_box[3]))
        if iou_xyxy(box_xyxy, prev) >= 0.35:
            return True
    return False


def _emit_event(event: dict[str, Any], events_jsonl_path: Path, logger) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cover_status = _event_cover_status(
        coverage=event.get("coverage"),
        shape=event.get("shape"),
        irregular_type=event.get("irregular_type"),
    )
    material = _event_material(event.get("segmentation"))
    size_display = _event_size_display(cover_status=cover_status, material=material)
    event["size"] = size_display
    if size_display == "0%":
        event["violation"] = False

    violation_display = _event_violation_display(event, size_display=size_display)
    event["timestamp"] = ts
    event["violation_display"] = violation_display

    with events_jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

    event_line = _format_event_console_line(
        ts=ts,
        event_id=int(event["event_id"]),
        cover_status=cover_status,
        material=material,
        size_display=size_display,
        violation_display=violation_display,
        phase4_top2=(
            event.get("irregular_type", {}).get("phase4_top2")
            if isinstance(event.get("irregular_type"), dict)
            else None
        ),
    )
    banner = "=" * max(100, len(event_line))
    print(f"\n\033[1m{banner}\n{event_line}\n{banner}\033[0m")
    logger.info(
        "Finalized event %s with %s heavy call(s), violation=%s vote=%s",
        event["event_id"],
        event.get("heavy_inference_calls", 0),
        event.get("violation", False),
        "on" if bool(event.get("vote", {}).get("enabled", False)) else "off",
    )


def _enrich_event_with_dahua(
    event: dict[str, Any],
    track_id: int,
    timing: dict[str, datetime] | None,
    recent_buffer: DahuaRecentEventBuffer,
    used_event_ids: set[str],
    matching_eligible: bool,
    use_plate_in_api: bool,
    pre_seconds: float,
    post_seconds: float,
    default_plate: str,
    allowed_vehicle_types: list[str],
    combined_path: Path,
    logger,
    debug: bool,
) -> None:
    finalized = datetime.now(timezone.utc)
    first_seen = (timing or {}).get("first_seen_time_utc", finalized)
    last_seen = (timing or {}).get("last_seen_time_utc", first_seen)
    representative = first_seen + ((last_seen - first_seen) / 2)
    if debug:
        logger.info(
            "DAHUA MATCH CHECK: truck_id=%s track_id=%s first_seen_time=%s last_seen_time=%s "
            "finalize_time=%s representative_time=%s",
            event.get("event_id"), track_id, first_seen.isoformat(), last_seen.isoformat(),
            finalized.isoformat(), representative.isoformat(),
        )
    if matching_eligible:
        recent_buffer.prune(finalized)
        match = find_best_dahua_window_match(
            first_seen,
            last_seen,
            finalized,
            recent_buffer.snapshot(),
            pre_seconds=pre_seconds,
            post_seconds=post_seconds,
            allowed_vehicle_types=allowed_vehicle_types,
            used_event_ids=used_event_ids,
        )
    else:
        match = {"matched": False, "reason": "input_not_eligible", "diagnostics": []}
    if debug:
        for candidate in match.get("diagnostics", []):
            logger.info(
                "DAHUA CANDIDATE: plate=%s vehicle_type=%s snapshot_time=%s "
                "delta_to_representative=%s inside_window=%s already_used=%s",
                candidate.get("plate_no"), candidate.get("vehicle_type"),
                candidate.get("snapshot_time"), candidate.get("delta_seconds"),
                candidate.get("inside_window"), candidate.get("already_used"),
            )
            reason = candidate.get("rejection_reason")
            if reason == "already_used":
                logger.info("DAHUA MATCH SKIPPED: already_used stable_id=%s", candidate.get("stable_id"))
            elif reason in {"vehicle_type_not_allowed", "missing_plate"}:
                logger.info(
                    "DAHUA MATCH REJECTED: reason=%s plate=%s vehicle_type=%s",
                    reason, candidate.get("plate_no"), candidate.get("vehicle_type"),
                )
    selected_plate = choose_api_vehicle_plate(
        default_plate, match, True, use_plate_in_api, matching_eligible
    )
    matched_event = match.pop("event", None)
    if match.get("matched"):
        stable_id = str(match["stable_id"])
        used_event_ids.add(stable_id)
        if matched_event is not None:
            recent_buffer.mark_used(matched_event)
        logger.info(
            "DAHUA MATCH ACCEPTED: plate=%s vehicle_type=%s delta=%s snapshot=%s",
            match.get("plate_no"), match.get("vehicle_type"), match.get("delta_seconds"),
            match.get("snapshot_path"),
        )
    else:
        logger.info("DAHUA MATCH NOT FOUND: using default plate reason=%s", match.get("reason"))
    event["api_vehicle_plate_number"] = selected_plate
    event["first_seen_time_utc"] = first_seen.isoformat()
    event["last_seen_time_utc"] = last_seen.isoformat()
    event["finalize_time_utc"] = finalized.isoformat()
    record = {
        "truck_id": event.get("event_id"),
        "track_id": track_id,
        "pipeline_first_seen_time": first_seen.isoformat(),
        "pipeline_last_seen_time": last_seen.isoformat(),
        "pipeline_finalize_time": finalized.isoformat(),
        "pipeline_representative_time": representative.isoformat(),
        "api_vehicle_plate_number": selected_plate,
        "default_plate_used": selected_plate == default_plate,
        "dahua_matched": bool(match.get("matched")),
        "dahua_match_reason": match.get("reason"),
        "dahua_plate_no": match.get("plate_no"),
        "dahua_vehicle_type": match.get("vehicle_type"),
        "dahua_snapshot_time": match.get("snapshot_time"),
        "dahua_snapshot_path": match.get("snapshot_path"),
        "dahua_match_delta_seconds": match.get("delta_seconds"),
    }
    append_combined_debug_record(combined_path, record)


def _finalize_track_event(
    track: TrackState,
    models: ModelBundle,
    event_infer_mode: str,
    top2: bool,
    seg_conf_threshold: float,
    heavy_device: str,
    size_device: str,
    events_images_dir: Path,
    final_reason: str,
    vote_enable: bool,
    vote_every_n_frames: int,
    logger,
) -> dict[str, Any]:
    reused_early_decision = bool(track.early_decision_done and track.inference_runs)
    if vote_enable:
        vote_candidates = list(track.vote_candidates)
        if not vote_candidates and track.best_candidate is not None:
            vote_candidates = [track.best_candidate]
        track.inference_runs = []
        for candidate in vote_candidates:
            run = _run_heavy_phases_on_crop(candidate, models, seg_conf_threshold, heavy_device, size_device)
            track.inference_runs.append(
                {
                    "candidate_frame": candidate.frame_idx,
                    "candidate_score": candidate.score,
                    "candidate": candidate,
                    **run,
                }
            )
    elif event_infer_mode == "finalize" and not reused_early_decision:
        if track.best_candidate is not None:
            run = _run_heavy_phases_on_crop(track.best_candidate, models, seg_conf_threshold, heavy_device, size_device)
            track.inference_runs.append(
                {
                    "candidate_frame": track.best_candidate.frame_idx,
                    "candidate_score": track.best_candidate.score,
                    "candidate": track.best_candidate,
                    **run,
                }
            )
        if top2:
            pending = _next_pending_candidate(track)
            if pending is not None:
                run = _run_heavy_phases_on_crop(pending, models, seg_conf_threshold, heavy_device, size_device)
                track.inference_runs.append(
                    {
                        "candidate_frame": pending.frame_idx,
                        "candidate_score": pending.score,
                        "candidate": pending,
                        **run,
                    }
                )
    else:
        if reused_early_decision:
            logger.info("Using early decision for TRACK_ID=%s at finalization", track.track_id)
        if not track.inference_runs and track.best_candidate is not None:
            run = _run_heavy_phases_on_crop(track.best_candidate, models, seg_conf_threshold, heavy_device, size_device)
            track.inference_runs.append(
                {
                    "candidate_frame": track.best_candidate.frame_idx,
                    "candidate_score": track.best_candidate.score,
                    "candidate": track.best_candidate,
                    **run,
                }
            )
        if top2 and len(track.inference_runs) < 2:
            pending = _next_pending_candidate(track)
            if pending is not None:
                run = _run_heavy_phases_on_crop(pending, models, seg_conf_threshold, heavy_device, size_device)
                track.inference_runs.append(
                    {
                        "candidate_frame": pending.frame_idx,
                        "candidate_score": pending.score,
                        "candidate": pending,
                        **run,
                    }
                )

    if not track.inference_runs:
        empty_event = {
            "event_id": track.track_id,
            "start_frame": track.start_frame,
            "end_frame": track.last_seen_frame,
            "duration_frames": max(1, track.last_seen_frame - track.start_frame + 1),
            "best_frame": None,
            "best_box_xyxy": None,
            "best_score": None,
            "coverage": None,
            "shape": None,
            "irregular_type": None,
            "segmentation": None,
            "violation": False,
            "final_reason": final_reason,
            "artifacts": {},
            "heavy_inference_calls": 0,
            "early_decision_used": reused_early_decision,
            "early_decision_frame": track.early_decision_frame,
        }
        return empty_event

    if vote_enable:
        best_run, result_summary, vote_counts = _majority_vote_run(track.inference_runs)
    else:
        best_run = max(track.inference_runs, key=lambda r: float(r.get("pipeline_conf", 0.0)))
        result_summary = _build_result_summary(
            coverage=best_run.get("coverage"),
            shape=best_run.get("shape"),
            irregular_type=best_run.get("irregular_type"),
            segmentation=best_run.get("segmentation"),
        )
        vote_counts = {}
    selected_candidate: CropCandidate = best_run["candidate"]

    raw_crop_path = events_images_dir / f"event_{track.track_id:05d}_bed_crop.jpg"
    save_image_bgr(raw_crop_path, selected_candidate.crop_bgr)
    overlay_text = f"event={track.track_id} {result_summary} violation={best_run.get('violation', False)}"
    overlay_path = events_images_dir / f"event_{track.track_id:05d}_overlay.jpg"
    _candidate_to_overlay_image(selected_candidate, overlay_text, overlay_path)

    event = {
        "event_id": track.track_id,
        "start_frame": track.start_frame,
        "end_frame": track.last_seen_frame,
        "duration_frames": max(1, track.last_seen_frame - track.start_frame + 1),
        "best_frame": selected_candidate.frame_idx,
        "best_box_xyxy": list(selected_candidate.xyxy),
        "best_score": float(selected_candidate.score),
        "coverage": best_run.get("coverage"),
        "shape": best_run.get("shape"),
        "irregular_type": best_run.get("irregular_type"),
        "segmentation": best_run.get("segmentation"),
        "violation": bool(best_run.get("violation", False)),
        "result_summary": result_summary,
        "final_reason": final_reason,
        "artifacts": {
            "best_image": track.best_image_path,
            "bed_crop": str(raw_crop_path),
            "overlay_image": str(overlay_path),
        },
        "heavy_inference_calls": len(track.inference_runs),
        "early_decision_used": reused_early_decision,
        "early_decision_frame": track.early_decision_frame,
        "vote": {
            "enabled": bool(vote_enable),
            "sample_every_frames": int(vote_every_n_frames),
            "samples_used": len(track.inference_runs),
            "counts": vote_counts,
            "winner": result_summary,
        },
    }
    return event


def _finalize_machinery_track_event(
    track: TrackState,
    events_images_dir: Path,
    final_reason: str,
) -> dict[str, Any]:
    selected_candidate = track.best_candidate
    if selected_candidate is None:
        event_box = track.bed_box_xyxy or track.truck_box_xyxy
        best_frame = track.last_seen_frame
        best_score = track.last_conf
        bed_crop_path = ""
        overlay_path = ""
    else:
        event_box = selected_candidate.xyxy
        best_frame = selected_candidate.frame_idx
        best_score = selected_candidate.score
        bed_crop_path_obj = events_images_dir / f"event_{track.track_id:05d}_bed_crop.jpg"
        save_image_bgr(bed_crop_path_obj, selected_candidate.crop_bgr)
        overlay_path_obj = events_images_dir / f"event_{track.track_id:05d}_overlay.jpg"
        _candidate_to_overlay_image(
            selected_candidate,
            "machinaryBox Unknown violation=False",
            overlay_path_obj,
        )
        bed_crop_path = str(bed_crop_path_obj)
        overlay_path = str(overlay_path_obj)

    return {
        "event_id": track.track_id,
        "source_class_name": "machinaryBox",
        "event_source": "tracked_machinery_detection",
        "cover_status": "uncovered_or_partial",
        "material": "Unknown",
        "size": "n/a",
        "start_frame": track.start_frame,
        "end_frame": track.last_seen_frame,
        "duration_frames": max(1, track.last_seen_frame - track.start_frame + 1),
        "best_frame": best_frame,
        "best_box_xyxy": list(event_box),
        "best_score": float(best_score),
        "coverage": {
            "pred_idx": None,
            "pred_label": "uncovered_or_partial",
            "pred_conf": 0.0,
            "is_fully_covered": False,
            "decision_source": "machinaryBox_override",
        },
        "shape": None,
        "irregular_type": None,
        "segmentation": {
            "detections_count": 1,
            "labels": ["Unknown"],
            "confs": [float(best_score)],
            "areas_px": [_event_box_area(event_box)],
            "dominant_label": "Unknown",
            "dominant_conf": float(best_score),
        },
        "violation": False,
        "force_violation_false_display": True,
        "result_summary": "machinaryBox_Unknown",
        "final_reason": final_reason,
        "artifacts": {
            "best_image": track.best_image_path,
            "bed_crop": bed_crop_path,
            "overlay_image": overlay_path,
        },
        "heavy_inference_calls": 0,
        "vote": {
            "enabled": False,
            "sample_every_frames": 0,
            "samples_used": 0,
            "counts": {},
            "winner": "machinaryBox_Unknown",
        },
    }


def run_stream_event(
    video_path: Path | str,
    detect_model_path: Path | str | None = None,
    cls1_model_path: Path | str | None = None,
    cls2_model_path: Path | str | None = None,
    cls3_model_path: Path | str | None = None,
    seg_model_path: Path | str | None = None,
    missed_M: int = config.STREAM_MISSED_M,
    iou_threshold: float = config.STREAM_IOU_THRESHOLD,
    merge_window_frames: int = config.STREAM_MERGE_WINDOW,
    merge_iou_threshold: float = config.STREAM_MERGE_IOU,
    merge_center_dist_ratio: float = config.STREAM_MERGE_CENTER_RATIO,
    edge_guard: bool = config.STREAM_EDGE_GUARD,
    edge_margin: int = config.STREAM_EDGE_MARGIN,
    event_infer_mode: str = config.STREAM_EVENT_INFER_MODE,
    top2: bool = config.STREAM_TOP2,
    every_n: int = config.STREAM_EVERY_N,
    crop_every_n_frames: int = config.STREAM_CROP_EVERY_N_FRAMES,
    max_detect_fps: float = config.STREAM_MAX_DETECT_FPS,
    input_resize_width: int = config.GPU_FRAME_WIDTH,
    input_resize_height: int = config.GPU_FRAME_HEIGHT,
    detect_roi_left_ratio: float = 0.0,
    detect_roi_right_ratio: float = 0.0,
    detect_device: str = "auto",
    heavy_device: str = "auto",
    size_device: str = "auto",
    threaded_capture: bool = False,
    size_show: bool = False,
    size_sampling_fps: float = 0.0,
    size_trigger_bottom_ratio: float = 0.0,
    save_size_artifacts: bool = False,
    save_violation_clips: bool = False,
    violation_clip_seconds: float = 12.0,
    violation_output_dir: Path | str | None = None,
    violation_clip_queue_size: int = 8,
    early_decision: bool = False,
    early_decision_min_bed_hits: int = 5,
    early_decision_check_every: int = 10,
    early_decision_min_crop_area: int = 10_000,
    realtime_finalize_on_missed: bool = False,
    api_enabled: bool = config.API_ENABLED,
    api_dry_run: bool = False,
    api_debug: bool = False,
    api_debug_show_token: bool = False,
    api_health_enabled: bool = config.API_HEALTH_ENABLED,
    api_health_interval_seconds: float = config.API_HEALTH_INTERVAL_SECONDS,
    api_health_debug: bool = config.API_HEALTH_DEBUG,
    api_camera_health_enabled: bool = config.API_CAMERA_HEALTH_ENABLED,
    api_camera_health_interval_seconds: float = config.API_CAMERA_HEALTH_INTERVAL_SECONDS,
    api_camera_health_debug: bool = config.API_CAMERA_HEALTH_DEBUG,
    api_camera_ip: str = config.API_CAMERA_IP,
    api_camera_code: str = config.API_CAMERA_CODE,
    api_camera_type: str = config.API_CAMERA_TYPE,
    api_upload_video: bool = config.API_UPLOAD_VIOLATION_VIDEO,
    api_video_upload_variant: str = "standard",
    api_device_id: str | None = None,
    api_device_secret: str | None = None,
    dahua_enabled: bool = config.DAHUA_ENABLED,
    dahua_use_plate_in_api: bool = config.DAHUA_USE_PLATE_IN_API,
    dahua_ip: str = config.DAHUA_IP,
    dahua_user: str = config.DAHUA_USER,
    dahua_channel: int = config.DAHUA_CHANNEL,
    dahua_events: str = config.DAHUA_SNAP_EVENTS,
    dahua_match_pre_seconds: float = config.DAHUA_MATCH_PRE_SECONDS,
    dahua_match_post_seconds: float = config.DAHUA_MATCH_POST_SECONDS,
    dahua_require_live_input: bool = config.DAHUA_REQUIRE_LIVE_INPUT,
    detect_conf_threshold: float | None = None,
    seg_conf_threshold: float | None = None,
    min_best_area: int = config.STREAM_MIN_BEST_AREA,
    stable_frames: int = config.STREAM_STABLE_FRAMES,
    bed_class_ids: list[int] | None = None,
    truck_class_ids: list[int] | None = None,
    allow_box_pseudo_truck: bool = False,
    emit_machinery_events: bool = False,
    show_preview: bool = False,
    preview_scale: float = 1.0,
    preview_fullscreen: bool = False,
    summary_only: bool = False,
    min_event_hits: int = config.STREAM_MIN_EVENT_HITS,
    min_bed_persist_frames: int = config.STREAM_MIN_BED_PERSIST_FRAMES,
    vote_enable: bool = config.STREAM_VOTE_ENABLE,
    vote_every_n_frames: int = config.STREAM_VOTE_EVERY_N_FRAMES,
    vote_max_samples: int = config.STREAM_VOTE_MAX_SAMPLES,
    track_confirm_hits: int = config.STREAM_TRACK_CONFIRM_HITS,
    track_smooth_alpha: float = config.STREAM_TRACK_SMOOTH_ALPHA,
    track_deadband_px: float = config.STREAM_TRACK_DEADBAND_PX,
    track_max_step_px: float = config.STREAM_TRACK_MAX_STEP_PX,
    active_match_center_dist_ratio: float = config.STREAM_ACTIVE_MATCH_CENTER_RATIO,
    duplicate_iou_threshold: float = config.STREAM_DUPLICATE_IOU_THRESHOLD,
    active_duplicate_iou_threshold: float = config.STREAM_ACTIVE_DUPLICATE_IOU_THRESHOLD,
    active_duplicate_bed_iou_threshold: float = config.STREAM_ACTIVE_DUPLICATE_BED_IOU_THRESHOLD,
    startup_duplicate_window_frames: int = config.STREAM_STARTUP_DUPLICATE_WINDOW_FRAMES,
    startup_duplicate_iou_threshold: float = config.STREAM_STARTUP_DUPLICATE_IOU_THRESHOLD,
    startup_duplicate_bed_iou_threshold: float = config.STREAM_STARTUP_DUPLICATE_BED_IOU_THRESHOLD,
    startup_duplicate_center_dist_ratio: float = config.STREAM_STARTUP_DUPLICATE_CENTER_RATIO,
    startup_duplicate_overlap_ratio: float = config.STREAM_STARTUP_DUPLICATE_OVERLAP_RATIO,
    exit_duplicate_iou_threshold: float = config.STREAM_EXIT_DUPLICATE_IOU_THRESHOLD,
    exit_duplicate_bed_iou_threshold: float = config.STREAM_EXIT_DUPLICATE_BED_IOU_THRESHOLD,
    new_track_ignore_lower_ratio: float = config.STREAM_NEW_TRACK_IGNORE_LOWER_RATIO,
    event_dedup_enable: bool = config.STREAM_EVENT_DEDUP_ENABLE,
    event_dedup_window_frames: int = config.STREAM_EVENT_DEDUP_WINDOW_FRAMES,
    event_dedup_iou_threshold: float = config.STREAM_EVENT_DEDUP_IOU_THRESHOLD,
    event_dedup_center_dist_ratio: float = config.STREAM_EVENT_DEDUP_CENTER_DIST_RATIO,
    debug_tracking: bool = False,
    max_frames: int | None = None,
) -> bool:
    ensure_dirs([config.OUTPUT_DIR, config.STREAM_EVENTS_IMAGES_DIR, config.PROJECT_ROOT / "logs"])
    logger = setup_logger("stream_event", config.PROJECT_ROOT / "logs" / "stream_event.log")
    if summary_only:
        for h in logger.handlers:
            if isinstance(h, logging.FileHandler):
                h.setLevel(logging.INFO)
            else:
                h.setLevel(logging.WARNING)

    if event_infer_mode not in {"finalize", "early"}:
        raise ValueError("event_infer_mode must be one of: finalize, early")
    if vote_enable and event_infer_mode != "finalize":
        logger.warning("vote_enable=1 works with finalize mode; forcing event_infer_mode=finalize.")
        event_infer_mode = "finalize"
    if top2:
        # Requirement: keep only one selected frame per truck (best centered frame).
        top2 = False
        logger.warning("top2 was requested but is disabled by centered-frame policy; forcing top2=0.")
    every_n = max(1, int(every_n))
    crop_every_n_frames = max(1, int(crop_every_n_frames))
    max_detect_fps = max(0.0, float(max_detect_fps))
    input_resize_width = max(32, int(input_resize_width))
    input_resize_height = max(32, int(input_resize_height))
    detect_roi_left_ratio = float(max(0.0, min(0.95, detect_roi_left_ratio)))
    detect_roi_right_ratio = float(max(0.0, min(0.95, detect_roi_right_ratio)))
    runtime_detect_device = _resolve_runtime_device(detect_device, config.PHASE1_DEVICE)
    runtime_heavy_device = _resolve_runtime_device(heavy_device, config.PHASE2_DEVICE)
    runtime_size_device = _resolve_runtime_device(size_device, config.PHASE5_DEVICE)
    detect_uses_cuda = _is_cuda_runtime_device(runtime_detect_device)
    detect_half = bool(detect_uses_cuda and getattr(config, "FORCE_FP16_MODE", True))
    detect_imgsz = _stride_aligned_imgsz(input_resize_height, input_resize_width)
    threaded_capture = bool(threaded_capture)
    size_show = bool(size_show)
    save_size_artifacts = bool(save_size_artifacts)
    save_violation_clips = bool(save_violation_clips)
    violation_clip_seconds = min(12.0, max(1.0, float(violation_clip_seconds)))
    violation_clip_queue_size = max(1, int(violation_clip_queue_size))
    early_decision = bool(early_decision)
    early_decision_min_bed_hits = max(1, int(early_decision_min_bed_hits))
    early_decision_check_every = max(1, int(early_decision_check_every))
    early_decision_min_crop_area = max(1, int(early_decision_min_crop_area))
    realtime_finalize_on_missed = bool(realtime_finalize_on_missed)
    api_enabled = bool(api_enabled)
    api_dry_run = bool(api_dry_run)
    api_debug = bool(api_debug)
    api_debug_show_token = bool(api_debug_show_token)
    api_upload_video = bool(api_upload_video)
    api_video_upload_variant = str(api_video_upload_variant)
    api_camera_health_enabled = bool(api_camera_health_enabled)
    api_camera_health_interval_seconds = max(0.1, float(api_camera_health_interval_seconds))
    api_camera_health_debug = bool(api_camera_health_debug)
    dahua_enabled = bool(dahua_enabled)
    dahua_use_plate_in_api = bool(dahua_use_plate_in_api)
    dahua_require_live_input = bool(dahua_require_live_input)
    dahua_match_pre_seconds = max(0.0, float(dahua_match_pre_seconds))
    dahua_match_post_seconds = max(0.0, float(dahua_match_post_seconds))
    if vote_enable and early_decision:
        logger.warning("early_decision=1 is incompatible with vote_enable=1; disabling early decision.")
        early_decision = False
    missed_M = max(1, int(missed_M))
    merge_window_frames = max(1, int(merge_window_frames))
    merge_iou_threshold = float(max(0.0, min(1.0, merge_iou_threshold)))
    merge_center_dist_ratio = float(max(0.0, merge_center_dist_ratio))
    edge_margin = max(0, int(edge_margin))
    edge_guard = bool(edge_guard)
    min_best_area = max(1, int(min_best_area))
    stable_frames = max(1, int(stable_frames))
    min_event_hits = max(1, int(min_event_hits))
    min_bed_persist_frames = max(1, int(min_bed_persist_frames))
    vote_enable = bool(vote_enable)
    vote_every_n_frames = max(1, int(vote_every_n_frames))
    vote_max_samples = max(1, int(vote_max_samples))
    track_confirm_hits = max(1, int(track_confirm_hits))
    track_smooth_alpha = float(max(0.01, min(1.0, track_smooth_alpha)))
    track_deadband_px = float(max(0.0, track_deadband_px))
    track_max_step_px = float(max(0.0, track_max_step_px))
    active_match_center_dist_ratio = float(max(0.0, active_match_center_dist_ratio))
    duplicate_iou_threshold = float(max(0.0, min(1.0, duplicate_iou_threshold)))
    active_duplicate_iou_threshold = float(max(0.0, min(1.0, active_duplicate_iou_threshold)))
    active_duplicate_bed_iou_threshold = float(max(0.0, min(1.0, active_duplicate_bed_iou_threshold)))
    startup_duplicate_window_frames = max(0, int(startup_duplicate_window_frames))
    startup_duplicate_iou_threshold = float(max(0.0, min(1.0, startup_duplicate_iou_threshold)))
    startup_duplicate_bed_iou_threshold = float(max(0.0, min(1.0, startup_duplicate_bed_iou_threshold)))
    startup_duplicate_center_dist_ratio = float(max(0.0, startup_duplicate_center_dist_ratio))
    startup_duplicate_overlap_ratio = float(max(0.0, min(1.0, startup_duplicate_overlap_ratio)))
    exit_duplicate_iou_threshold = float(max(0.0, min(1.0, exit_duplicate_iou_threshold)))
    exit_duplicate_bed_iou_threshold = float(max(0.0, min(1.0, exit_duplicate_bed_iou_threshold)))
    new_track_ignore_lower_ratio = float(max(0.0, min(0.95, new_track_ignore_lower_ratio)))
    event_dedup_enable = bool(event_dedup_enable)
    event_dedup_window_frames = max(1, int(event_dedup_window_frames))
    event_dedup_iou_threshold = float(max(0.0, min(1.0, event_dedup_iou_threshold)))
    event_dedup_center_dist_ratio = float(max(0.0, event_dedup_center_dist_ratio))

    detect_conf = config.DETECT_CONF_THRESHOLD if detect_conf_threshold is None else float(detect_conf_threshold)
    if not 0.0 < detect_conf <= 1.0:
        raise ValueError(f"detect_conf_threshold must be in the range (0, 1], got {detect_conf}")
    allow_box_pseudo_truck = bool(allow_box_pseudo_truck)
    emit_machinery_events = bool(emit_machinery_events)
    seg_conf = config.PHASE5_SEG_CONF_THRESHOLD if seg_conf_threshold is None else float(seg_conf_threshold)

    source_is_live = _is_live_source(video_path)
    normalized_source = _normalize_live_source(video_path) if source_is_live else str(video_path)
    same_dahua_rtsp = is_same_dahua_rtsp_source(normalized_source, dahua_ip)
    same_camera_rtsp = is_same_camera_rtsp_source(normalized_source, api_camera_ip)
    camera_health_state = (
        CameraHealthState(
            black_frame_mean_threshold=config.API_CAMERA_BLACK_FRAME_MEAN_THRESHOLD,
            frozen_diff_threshold=config.API_CAMERA_FROZEN_DIFF_THRESHOLD,
            frozen_seconds=config.API_CAMERA_FROZEN_SECONDS,
        )
        if same_camera_rtsp
        else None
    )
    if source_is_live:
        video = normalized_source
    else:
        video = Path(video_path)
        if not video.is_absolute():
            video = (config.PROJECT_ROOT / video).resolve()
        if not video.exists():
            logger.error("Video path does not exist: %s", video)
            return False

    use_threaded_capture = bool(threaded_capture and source_is_live)
    if use_threaded_capture:
        cap = LatestFrameCapture(str(video), logger, camera_health_state=camera_health_state).start()
    else:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG) if source_is_live else cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        logger.error("Unable to open video: %s", video)
        return False

    if use_threaded_capture:
        logger.info("threaded_capture=1 enabled; dropping stale RTSP frames and keeping only the newest frame.")
    elif threaded_capture:
        logger.info("threaded_capture=1 requested but only live streams use threaded capture.")
    if detect_roi_left_ratio or detect_roi_right_ratio:
        logger.info(
            "detect ROI ratios were provided (left=%.3f right=%.3f), but ROI cropping is disabled.",
            detect_roi_left_ratio,
            detect_roi_right_ratio,
        )
    if size_show or size_sampling_fps > 0.0 or size_trigger_bottom_ratio > 0.0 or save_size_artifacts:
        logger.info("Size-estimation compatibility flags accepted; root stream_event keeps size preview/ROI disabled.")

    preview_window_name = "stream_event"
    pending_frame = None
    if show_preview:
        try:
            cv2.namedWindow(preview_window_name, cv2.WINDOW_NORMAL)
            if preview_fullscreen:
                cv2.setWindowProperty(
                    preview_window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN,
                )

            preview_ok, pending_frame = cap.read()
            if preview_ok and pending_frame is not None:
                loading_frame = pending_frame.copy()
                _draw_preview_status(loading_frame, "Opening video... loading models")
                if preview_scale != 1.0:
                    loading_frame = cv2.resize(
                        loading_frame,
                        None,
                        fx=float(preview_scale),
                        fy=float(preview_scale),
                        interpolation=cv2.INTER_LINEAR,
                    )
                if not _show_preview_frame(preview_window_name, loading_frame, logger):
                    show_preview = False
                    pending_frame = None
                else:
                    cv2.waitKey(1)
                    logger.info("Preview window opened before model loading.")
            else:
                pending_frame = None
                logger.warning("Video opened but the first frame could not be read for preview warmup.")
        except cv2.error as exc:
            show_preview = False
            pending_frame = None
            logger.warning("OpenCV preview is unavailable; continuing with --show disabled: %s", exc)

    detect_path = _ensure_model_path(detect_model_path, config.DETECT_MODEL_PATH, "DETECT_MODEL_PATH")
    cls1_path = _ensure_model_path(cls1_model_path, config.CLS1_MODEL_PATH, "CLS1_MODEL_PATH")
    cls2_path = _ensure_model_path(cls2_model_path, config.CLS2_MODEL_PATH, "CLS2_MODEL_PATH")
    cls3_path = _ensure_model_path(cls3_model_path, config.CLS3_MODEL_PATH, "CLS3_MODEL_PATH")
    seg_path = _ensure_model_path(seg_model_path, config.SEG_MODEL_PATH, "SEG_MODEL_PATH")

    models = _load_models(
        detect_model_path=detect_path,
        cls1_model_path=cls1_path,
        cls2_model_path=cls2_path,
        cls3_model_path=cls3_path,
        seg_model_path=seg_path,
        logger=logger,
        detect_device=runtime_detect_device,
        bed_class_ids=bed_class_ids if bed_class_ids is not None else config.BED_CLASS_IDS,
        truck_class_ids=truck_class_ids if truck_class_ids is not None else config.TRUCK_CLASS_IDS,
    )
    logger.info("[DETECTOR CONFIG]")
    logger.info("model_path=%s", detect_path)
    logger.info("model_names=%s", models.detect_names)
    logger.info("detect_conf=%.4f", detect_conf)
    logger.info("truck_ids=%s", models.truck_ids)
    logger.info("bed_ids=%s", models.bed_ids)
    logger.info("machinery_box_ids=%s", models.machinery_box_ids)
    logger.info("allow_box_pseudo_truck=%s", int(allow_box_pseudo_truck))
    logger.info("emit_machinery_events=%s", int(emit_machinery_events))
    logger.info(
        "phase1_optimized_inference=1 device=%s half=%s imgsz=%s",
        runtime_detect_device,
        int(detect_half),
        detect_imgsz,
    )

    events_jsonl = config.STREAM_EVENTS_JSONL
    events_images_dir = config.STREAM_EVENTS_IMAGES_DIR
    ensure_dirs([events_jsonl.parent, events_images_dir])

    video_fps = _safe_video_fps(cap.get(cv2.CAP_PROP_FPS))
    phase1_min_interval_sec = (1.0 / max_detect_fps) if max_detect_fps > 0.0 and source_is_live else 0.0
    last_phase1_start_monotonic = 0.0
    if max_detect_fps > 0.0 and source_is_live:
        logger.info(
            "Applied max_detect_fps=%.2f as live time-based Phase 1 cap (min_interval=%.3fs)",
            max_detect_fps,
            phase1_min_interval_sec,
        )
    elif max_detect_fps > 0.0 and video_fps > 0.0:
        auto_every_n = max(1, int(math.ceil(video_fps / max_detect_fps)))
        if auto_every_n > every_n:
            logger.info(
                "Applied max_detect_fps=%.2f with video_fps=%.2f -> every_n=%s (was %s)",
                max_detect_fps,
                video_fps,
                auto_every_n,
                every_n,
            )
            every_n = auto_every_n

    tracker = IoUTracker(
        iou_threshold=iou_threshold,
        missed_M=missed_M,
        track_confirm_hits=track_confirm_hits,
        top2=top2,
        smooth_alpha=track_smooth_alpha,
        smooth_deadband_px=track_deadband_px,
        smooth_max_step_px=track_max_step_px,
        merge_window_frames=merge_window_frames,
        merge_iou_threshold=merge_iou_threshold,
        merge_center_dist_ratio=merge_center_dist_ratio,
        active_match_center_dist_ratio=active_match_center_dist_ratio,
        duplicate_iou_threshold=duplicate_iou_threshold,
        active_duplicate_iou_threshold=active_duplicate_iou_threshold,
        active_duplicate_bed_iou_threshold=active_duplicate_bed_iou_threshold,
        startup_duplicate_window_frames=startup_duplicate_window_frames,
        startup_duplicate_iou_threshold=startup_duplicate_iou_threshold,
        startup_duplicate_bed_iou_threshold=startup_duplicate_bed_iou_threshold,
        startup_duplicate_center_dist_ratio=startup_duplicate_center_dist_ratio,
        startup_duplicate_overlap_ratio=startup_duplicate_overlap_ratio,
        exit_duplicate_iou_threshold=exit_duplicate_iou_threshold,
        exit_duplicate_bed_iou_threshold=exit_duplicate_bed_iou_threshold,
        new_track_ignore_lower_ratio=new_track_ignore_lower_ratio,
        edge_guard=edge_guard,
        edge_margin=edge_margin,
        finalize_on_missed_anywhere=realtime_finalize_on_missed,
        debug_tracking=debug_tracking,
    )
    machinery_tracker = IoUTracker(
        iou_threshold=iou_threshold,
        missed_M=missed_M,
        track_confirm_hits=track_confirm_hits,
        top2=False,
        smooth_alpha=track_smooth_alpha,
        smooth_deadband_px=track_deadband_px,
        smooth_max_step_px=track_max_step_px,
        merge_window_frames=merge_window_frames,
        merge_iou_threshold=merge_iou_threshold,
        merge_center_dist_ratio=merge_center_dist_ratio,
        active_match_center_dist_ratio=active_match_center_dist_ratio,
        duplicate_iou_threshold=duplicate_iou_threshold,
        active_duplicate_iou_threshold=active_duplicate_iou_threshold,
        active_duplicate_bed_iou_threshold=active_duplicate_bed_iou_threshold,
        startup_duplicate_window_frames=startup_duplicate_window_frames,
        startup_duplicate_iou_threshold=startup_duplicate_iou_threshold,
        startup_duplicate_bed_iou_threshold=startup_duplicate_bed_iou_threshold,
        startup_duplicate_center_dist_ratio=startup_duplicate_center_dist_ratio,
        startup_duplicate_overlap_ratio=startup_duplicate_overlap_ratio,
        exit_duplicate_iou_threshold=exit_duplicate_iou_threshold,
        exit_duplicate_bed_iou_threshold=exit_duplicate_bed_iou_threshold,
        new_track_ignore_lower_ratio=new_track_ignore_lower_ratio,
        edge_guard=edge_guard,
        edge_margin=edge_margin,
        finalize_on_missed_anywhere=realtime_finalize_on_missed,
        debug_tracking=debug_tracking,
    )

    logger.info(
        "Starting stream_event on %s | every_n=%s | missed_M=%s | iou_threshold=%.3f | "
        "merge_window=%s merge_iou=%.3f merge_center_ratio=%.3f edge_guard=%s edge_margin=%s | "
        "infer_mode=%s | top2=%s | vote=%s vote_every=%s vote_max_samples=%s | "
        "confirm_hits=%s | dedup=%s dedup_window=%s dedup_iou=%.2f dedup_center_ratio=%.3f | "
        "smooth_alpha=%.2f deadband=%.1f max_step=%.1f active_center_ratio=%.3f "
        "dup_iou=%.2f max_detect_fps=%.2f ignore_new_lower=%.2f | crop_every=%s | "
        "resize=%sx%s devices detect=%s heavy=%s size=%s violation_clips=%s",
        video,
        every_n,
        missed_M,
        iou_threshold,
        merge_window_frames,
        merge_iou_threshold,
        merge_center_dist_ratio,
        int(edge_guard),
        edge_margin,
        event_infer_mode,
        int(top2),
        int(vote_enable),
        vote_every_n_frames,
        vote_max_samples,
        track_confirm_hits,
        int(event_dedup_enable),
        event_dedup_window_frames,
        event_dedup_iou_threshold,
        event_dedup_center_dist_ratio,
        track_smooth_alpha,
        track_deadband_px,
        track_max_step_px,
        active_match_center_dist_ratio,
        duplicate_iou_threshold,
        max_detect_fps,
        new_track_ignore_lower_ratio,
        crop_every_n_frames,
        input_resize_width,
        input_resize_height,
        runtime_detect_device,
        runtime_heavy_device,
        runtime_size_device,
        int(save_violation_clips),
    )

    frame_idx = -1
    events_finalized = 0
    events_deduped = 0
    heavy_inference_calls_total = 0
    phase_calls_by_event: list[int] = []
    recent_emitted_events: deque[dict[str, Any]] = deque(maxlen=512)
    emitted_track_ids: set[int] = set()
    violation_clip_track_ids: set[int] = set()
    api_queued_event_ids: set[int] = set()
    track_timing: dict[int, dict[str, datetime]] = {}
    used_dahua_event_ids: set[str] = set()
    dahua_recent_buffer = DahuaRecentEventBuffer(config.DAHUA_RECENT_BUFFER_SECONDS)
    dahua_listener = None
    dahua_matching_eligible = False
    recent_machinery_boxes: deque[dict[str, Any]] = deque(maxlen=128)
    detection_frames = 0
    phase1_perf_window_start = time.monotonic()
    phase1_perf_window_calls = 0
    phase1_perf_window_seconds = 0.0
    max_frame_seen = -1
    last_frame_shape: tuple[int, int] | None = None
    max_clip_frames = max(1, int(video_fps * violation_clip_seconds))
    rolling_clip_frames: deque = deque(maxlen=max_clip_frames)
    violation_clips_dir = Path(violation_output_dir) if violation_output_dir else (config.OUTPUT_DIR / "violation")
    violation_run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not violation_clips_dir.is_absolute():
        violation_clips_dir = (config.PROJECT_ROOT / violation_clips_dir).resolve()
    expected_violation_dir = (config.PROJECT_ROOT / "outputs" / "violation").resolve()
    if violation_clips_dir.resolve() != expected_violation_dir:
        raise ValueError(
            f"Violation output directory must resolve to {expected_violation_dir}; got {violation_clips_dir.resolve()}"
        )
    logger.info("Violation output directory: %s", violation_clips_dir.resolve())
    violation_clip_writer = None
    if save_violation_clips:
        violation_clips_dir.mkdir(parents=True, exist_ok=True)
        violation_clip_writer = ViolationClipWriter(logger, violation_clip_queue_size).start()
    dashboard_api_sender = None
    if api_enabled:
        resolved_device_id, resolved_device_secret, credentials_source = (
            _resolve_dashboard_api_credentials(api_device_id, api_device_secret)
        )
        logger.info("Dashboard API credentials source: %s", credentials_source)
        logger.info("Dashboard API device_id: %s", resolved_device_id or "<missing>")
        logger.info(
            "Dashboard API device_secret: %s", "<set>" if resolved_device_secret else "<missing>"
        )
        if not resolved_device_id or not resolved_device_secret:
            logger.error(
                "Dashboard API enabled but API_DEVICE_ID/API_DEVICE_SECRET are missing; API sender disabled"
            )
            api_enabled = False

    if api_enabled:
        api_settings = DashboardApiSettings(
            token_url=config.API_TOKEN_URL,
            event_url=config.API_EVENT_URL,
            device_id=resolved_device_id,
            device_secret=resolved_device_secret,
            camera_id=config.API_CAMERA_ID,
            camera_area_name=config.API_CAMERA_AREA_NAME,
            facility_name=config.API_FACILITY_NAME,
            facility_type_name=config.API_FACILITY_TYPE_NAME,
            event_type_name=config.API_EVENT_TYPE_NAME,
            violation_type_name=config.API_VIOLATION_TYPE_NAME,
            default_vehicle_plate_number=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
            latitude=config.API_LATITUDE,
            longitude=config.API_LONGITUDE,
            timeout_seconds=config.API_TIMEOUT_SECONDS,
            queue_size=config.API_QUEUE_SIZE,
            failed_dir=config.API_FAILED_DIR,
            dry_run_dir=config.API_DRY_RUN_DIR,
            event_timezone=config.API_EVENT_TIMEZONE,
            cover_status_fallback=config.API_COVER_STATUS_FALLBACK,
            waste_type_fallback=config.API_WASTE_TYPE_FALLBACK,
            upload_violation_video=api_upload_video,
            media_video_url_template=config.API_MEDIA_VIDEO_URL_TEMPLATE,
            media_storage_tier=config.API_MEDIA_STORAGE_TIER,
            media_wait_timeout_seconds=config.API_MEDIA_WAIT_TIMEOUT_SECONDS,
            media_poll_seconds=config.API_MEDIA_POLL_SECONDS,
            media_failed_dir=config.API_MEDIA_FAILED_DIR,
            media_dry_run_dir=config.API_MEDIA_DRY_RUN_DIR,
            media_fallback_duration_seconds=violation_clip_seconds,
            media_upload_variant=api_video_upload_variant,
            health_url=config.API_DEVICE_HEALTH_URL,
            health_body_variant=config.API_HEALTH_BODY_VARIANT,
            health_enabled=api_health_enabled,
            health_interval_seconds=api_health_interval_seconds,
            health_debug=api_health_debug,
            is_live_camera_input=same_camera_rtsp,
            camera_health_url=config.API_CAMERA_HEALTH_URL,
            camera_health_enabled=api_camera_health_enabled,
            camera_health_interval_seconds=api_camera_health_interval_seconds,
            camera_health_debug=api_camera_health_debug,
            camera_code=api_camera_code,
            camera_type=api_camera_type,
            camera_ip=api_camera_ip,
        )
        dashboard_api_sender = DashboardApiSender(
            api_settings,
            logger,
            dry_run=api_dry_run,
            debug=api_debug,
            debug_show_token=api_debug_show_token,
            health_config=config,
            camera_health_state=camera_health_state,
        ).start()
    if dahua_enabled:
        listener_allowed = same_dahua_rtsp or not dahua_require_live_input
        if not listener_allowed:
            logger.info("Dahua listener disabled: live RTSP input from same Dahua camera required")
        elif not config.DAHUA_PASS:
            logger.warning("Dahua listener disabled: DAHUA_PASS environment variable is not set")
        else:
            dahua_output_dir = Path(config.DAHUA_OUTPUT_DIR)
            if not dahua_output_dir.is_absolute():
                dahua_output_dir = config.PROJECT_ROOT / dahua_output_dir
            dahua_listener = DahuaSnapshotListener(
                ip=dahua_ip,
                port=config.DAHUA_PORT,
                user=dahua_user,
                password=config.DAHUA_PASS,
                channel=dahua_channel,
                events=dahua_events,
                output_dir=dahua_output_dir,
                recent_buffer=dahua_recent_buffer,
            ).start()
            dahua_matching_eligible = same_dahua_rtsp
            logger.info("Dahua listener started for camera=%s channel=%s", dahua_ip, dahua_channel)
    consecutive_read_failures = 0

    try:
        while True:
            if pending_frame is not None:
                frame = pending_frame
                ok = True
                pending_frame = None
            else:
                ok, frame = cap.read()
            if not ok:
                if camera_health_state is not None:
                    camera_health_state.record_frame_failure()
                if use_threaded_capture:
                    consecutive_read_failures += 1
                    logger.warning(
                        "No fresh threaded RTSP frame at frame=%s (failure=%s); waiting for capture thread.",
                        frame_idx,
                        consecutive_read_failures,
                    )
                    continue
                if source_is_live:
                    consecutive_read_failures += 1
                    retry_sleep = min(5.0, 0.25 * consecutive_read_failures)
                    logger.warning(
                        "Live stream read failed at frame=%s (failure=%s). Reopening RTSP stream in %.2fs.",
                        frame_idx,
                        consecutive_read_failures,
                        retry_sleep,
                    )
                    try:
                        cap.release()
                    except Exception:
                        pass
                    if camera_health_state is not None:
                        camera_health_state.record_reconnect()
                    time.sleep(retry_sleep)
                    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not cap.isOpened():
                        logger.warning("RTSP reopen failed for %s; will retry.", video)
                        continue
                    logger.info("RTSP stream reopened successfully.")
                    continue
                break
            consecutive_read_failures = 0
            frame_idx += 1
            frame_time_utc = datetime.now(timezone.utc)
            if camera_health_state is not None and not use_threaded_capture:
                camera_health_state.record_frame_success(frame, frame_time_utc)
            max_frame_seen = frame_idx
            if save_violation_clips:
                rolling_clip_frames.append((frame_idx, time.monotonic(), frame.copy()))
            if max_frames is not None and frame_idx >= int(max_frames):
                logger.info("Stopping early at frame=%s due to max_frames=%s", frame_idx, max_frames)
                break
            display_frame = frame.copy() if show_preview else None

            if frame_idx % every_n != 0:
                if show_preview and display_frame is not None:
                    frame_h, frame_w = display_frame.shape[:2]
                    _draw_active_tracks_overlay(
                        display_frame=display_frame,
                        tracker=tracker,
                        frame_w=frame_w,
                        frame_h=frame_h,
                        min_bed_persist_frames=min_bed_persist_frames,
                    )
                    cv2.putText(
                        display_frame,
                        f"frame={frame_idx} (skip detect) active={len(tracker.active_tracks)} events={events_finalized}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if preview_scale != 1.0:
                        display_frame = cv2.resize(
                            display_frame,
                            None,
                            fx=float(preview_scale),
                            fy=float(preview_scale),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    if not _show_preview_frame(preview_window_name, display_frame, logger):
                        show_preview = False
                        continue
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        logger.info("Preview interrupted by user (q).")
                        break
                continue

            now_for_phase1_cap = time.monotonic()
            if (
                phase1_min_interval_sec > 0.0
                and last_phase1_start_monotonic > 0.0
                and (now_for_phase1_cap - last_phase1_start_monotonic) < phase1_min_interval_sec
            ):
                if show_preview and display_frame is not None:
                    frame_h, frame_w = display_frame.shape[:2]
                    _draw_active_tracks_overlay(
                        display_frame=display_frame,
                        tracker=tracker,
                        frame_w=frame_w,
                        frame_h=frame_h,
                        min_bed_persist_frames=min_bed_persist_frames,
                    )
                    cv2.putText(
                        display_frame,
                        f"frame={frame_idx} (fps cap) active={len(tracker.active_tracks)} events={events_finalized}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if preview_scale != 1.0:
                        display_frame = cv2.resize(
                            display_frame,
                            None,
                            fx=float(preview_scale),
                            fy=float(preview_scale),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    if not _show_preview_frame(preview_window_name, display_frame, logger):
                        show_preview = False
                        continue
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        logger.info("Preview interrupted by user (q).")
                        break
                continue

            last_phase1_start_monotonic = now_for_phase1_cap
            detection_frames += 1
            
            # Resize frame for GPU memory efficiency (Orin 8GB optimization)
            frame_for_inference = frame
            original_h, original_w = None, None
            if config.ENABLE_FRAME_RESIZING:
                frame_for_inference, (original_h, original_w) = resize_frame_for_gpu(
                    frame,
                    target_width=input_resize_width,
                    target_height=input_resize_height,
                    use_cuda=config.USE_OPENCV_CUDA
                )
            else:
                original_h, original_w = frame.shape[:2]

            # Phase 1 detection: keep the model resident on its runtime device and avoid
            # per-frame CUDA cache clears, which are very expensive on Jetson.
            try:
                phase1_t0 = time.perf_counter()
                with torch.no_grad():
                    detect_result = models.detect.predict(
                        source=frame_for_inference,
                        device=runtime_detect_device,
                        conf=detect_conf,
                        verbose=False,
                        imgsz=detect_imgsz,
                        half=detect_half,
                    )[0]
                if detect_uses_cuda:
                    torch.cuda.synchronize()
                phase1_elapsed = time.perf_counter() - phase1_t0
                phase1_perf_window_calls += 1
                phase1_perf_window_seconds += phase1_elapsed
                now_monotonic = time.monotonic()
                if now_monotonic - phase1_perf_window_start >= 60.0:
                    window_wall = max(1e-6, now_monotonic - phase1_perf_window_start)
                    logger.info(
                        "PHASE1_PERF calls=%s window_sec=%.1f phase1_fps=%.2f avg_ms=%.1f",
                        phase1_perf_window_calls,
                        window_wall,
                        phase1_perf_window_calls / window_wall,
                        (phase1_perf_window_seconds / max(1, phase1_perf_window_calls)) * 1000.0,
                    )
                    phase1_perf_window_start = now_monotonic
                    phase1_perf_window_calls = 0
                    phase1_perf_window_seconds = 0.0

                if detection_frames % 300 == 0:
                    gc.collect()

            except RuntimeError as e:
                # GPU memory error - fall back to CPU detection
                if "CUDA" in str(e) or "NVML" in str(e) or "alloc" in str(e).lower():
                    logger.warning("GPU memory error during detection, falling back to CPU: %s", str(e))
                    if config.USE_GPU:
                        torch.cuda.empty_cache()
                        gc.collect()
                    
                    with torch.no_grad():
                        detect_result = models.detect.predict(
                            source=frame_for_inference,
                            device="cpu",
                            conf=detect_conf,
                            verbose=False,
                            imgsz=detect_imgsz,
                            half=False,
                        )[0]
                else:
                    raise
            
            frame_h, frame_w = frame.shape[:2]
            last_frame_shape = (frame_h, frame_w)
            detections = _extract_anchor_detections(
                result=detect_result,
                names=models.detect_names,
                truck_ids=models.truck_ids,
                bed_ids=models.bed_ids,
                machinery_box_ids=models.machinery_box_ids,
                detect_conf=detect_conf,
                allow_box_pseudo_truck=allow_box_pseudo_truck,
                logger=logger,
                debug_rejections=debug_tracking,
            )
            machinery_detections = _extract_class_detections(
                result=detect_result,
                names=models.detect_names,
                class_ids=models.machinery_box_ids,
                detect_conf=detect_conf,
                logger=logger,
                debug_rejections=debug_tracking,
            )
            
            # Scale detections back to original frame size if resizing was used
            infer_h, infer_w = frame_for_inference.shape[:2]
            if infer_h != frame_h or infer_w != frame_w:
                scaled_detections = []
                for det in detections:
                    scaled_box = scale_boxes_to_original(
                        [det.xyxy],
                        infer_h,
                        infer_w,
                        frame_h,
                        frame_w
                    )[0]
                    det.xyxy = scaled_box
                    if det.bed_box_xyxy is not None:
                        det.bed_box_xyxy = scale_boxes_to_original(
                            [det.bed_box_xyxy],
                            infer_h,
                            infer_w,
                            frame_h,
                            frame_w
                        )[0]
                    scaled_detections.append(det)
                detections = scaled_detections
                scaled_machinery_detections = []
                for det in machinery_detections:
                    det.xyxy = scale_boxes_to_original(
                        [det.xyxy],
                        infer_h,
                        infer_w,
                        frame_h,
                        frame_w,
                    )[0]
                    scaled_machinery_detections.append(det)
                machinery_detections = scaled_machinery_detections

            if not emit_machinery_events:
                for det in machinery_detections:
                    _log_detection_rejected(
                        logger,
                        debug_tracking,
                        det.cls_id,
                        det.cls_name,
                        det.conf,
                        "machinery_event_disabled",
                    )
                machinery_detections = []

            if emit_machinery_events:
                machinery_tracker.next_track_id = max(machinery_tracker.next_track_id, tracker.next_track_id)
                machinery_tracker_detections: list[Detection] = []
                for det in machinery_detections:
                    mx1, my1, mx2, my2 = clamp_xyxy(*det.xyxy, frame_w, frame_h)
                    if mx2 <= mx1 or my2 <= my1:
                        continue
                    mach_box = (mx1, my1, mx2, my2)
                    machinery_tracker_detections.append(
                        Detection(
                            xyxy=mach_box,
                            conf=float(det.conf),
                            cls_id=int(det.cls_id),
                            cls_name=str(det.cls_name),
                            source="machinary_box_tracked",
                            bed_box_xyxy=mach_box,
                            bed_conf=float(det.conf),
                        )
                    )
                machinery_active, machinery_finalized, machinery_logs = machinery_tracker.update(
                    detections=machinery_tracker_detections,
                    frame_idx=frame_idx,
                    frame_shape=(frame_h, frame_w),
                )
                tracker.next_track_id = max(tracker.next_track_id, machinery_tracker.next_track_id)
                for timed_track in machinery_active.values():
                    if timed_track.last_seen_frame != frame_idx:
                        continue
                    timing = track_timing.setdefault(
                        timed_track.track_id,
                        {"first_seen_time_utc": frame_time_utc, "last_seen_time_utc": frame_time_utc},
                    )
                    timing["last_seen_time_utc"] = frame_time_utc
                for msg in machinery_logs:
                    logger.info("MACHINERY_%s", msg)

                for track in list(machinery_active.values()):
                    if track.last_seen_frame != frame_idx:
                        continue
                    if not track.is_confirmed:
                        continue
                    if track.bed_box_xyxy is None:
                        continue
                    bx1, by1, bx2, by2 = clamp_xyxy(*track.bed_box_xyxy, frame_w, frame_h)
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    crop = frame[by1:by2, bx1:bx2]
                    if crop is None or crop.size == 0:
                        continue
                    if track.bed_hits < min_bed_persist_frames:
                        continue
                    area = max(0, (bx2 - bx1) * (by2 - by1))
                    if area < min_best_area:
                        track.stable_count = 0
                        continue
                    track.stable_count += 1
                    if frame_idx % crop_every_n_frames != 0:
                        continue
                    centeredness = _compute_centeredness((bx1, by1, bx2, by2), frame_w, frame_h)
                    score = _calc_candidate_score(centeredness=centeredness, conf=track.bed_conf)
                    candidate = CropCandidate(
                        frame_idx=frame_idx,
                        xyxy=(bx1, by1, bx2, by2),
                        area=area,
                        conf=track.bed_conf,
                        centeredness=centeredness,
                        score=score,
                        crop_bgr=crop.copy(),
                    )
                    best_updated = machinery_tracker.add_candidate(track.track_id, candidate)
                    if best_updated:
                        debug_frame = frame.copy()
                        cv2.rectangle(debug_frame, (bx1, by1), (bx2, by2), (0, 180, 255), 4)
                        cv2.putText(
                            debug_frame,
                            f"machinaryBox track={track.track_id} score={score:.3f}",
                            (bx1, max(15, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 180, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        best_image_path = events_images_dir / f"event_{track.track_id:05d}_best.jpg"
                        cv2.imwrite(str(best_image_path), debug_frame)
                        track.best_image_path = str(best_image_path)

                for track in machinery_finalized:
                    if track.track_id in emitted_track_ids or track.event_emitted:
                        logger.info("Skipping duplicate machinery event for TRACK_ID=%s", track.track_id)
                        continue
                    if not track.is_confirmed:
                        logger.info("Dropping unconfirmed machinery track %s", track.track_id)
                        continue
                    if track.total_hits < min_event_hits or track.bed_hits < min_bed_persist_frames:
                        logger.info(
                            "Dropping short/noisy machinery track %s (hits=%s, persist=%s)",
                            track.track_id,
                            track.total_hits,
                            track.bed_hits,
                        )
                        continue
                    best_area = int(track.best_candidate.area) if track.best_candidate is not None else 0
                    if track.best_candidate is None or best_area < min_best_area:
                        logger.info(
                            "Dropping low-quality machinery track %s (best_area=%s, min_best_area=%s)",
                            track.track_id,
                            best_area,
                            min_best_area,
                        )
                        continue
                    event = _finalize_machinery_track_event(
                        track=track,
                        events_images_dir=events_images_dir,
                        final_reason="missed_realtime" if realtime_finalize_on_missed else "missed_M_frames",
                    )
                    dedup_target = None
                    if event_dedup_enable:
                        dedup_target = _find_dedup_target_event(
                            candidate_event=event,
                            recent_events=recent_emitted_events,
                            frame_shape=last_frame_shape,
                            window_frames=event_dedup_window_frames,
                            iou_threshold=event_dedup_iou_threshold,
                            center_dist_ratio=event_dedup_center_dist_ratio,
                        )
                    if dedup_target is not None:
                        prev_event, d_iou, d_dist = dedup_target
                        events_deduped += 1
                        logger.info(
                            "EVENT_DEDUP dropped machinery event_id=%s as duplicate of event_id=%s (iou=%.3f, center_dist=%.1f)",
                            event.get("event_id"),
                            prev_event.get("event_id"),
                            d_iou,
                            d_dist,
                        )
                        continue
                    emitted_track_ids.add(track.track_id)
                    track.event_emitted = True
                    if dahua_enabled:
                        _enrich_event_with_dahua(
                            event=event,
                            track_id=track.track_id,
                            timing=track_timing.get(track.track_id),
                            recent_buffer=dahua_recent_buffer,
                            used_event_ids=used_dahua_event_ids,
                            matching_eligible=dahua_matching_eligible,
                            use_plate_in_api=dahua_use_plate_in_api,
                            pre_seconds=dahua_match_pre_seconds,
                            post_seconds=dahua_match_post_seconds,
                            default_plate=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
                            allowed_vehicle_types=config.DAHUA_ALLOWED_VEHICLE_TYPES,
                            combined_path=config.OUTPUT_DIR / "combined_events.jsonl",
                            logger=logger,
                            debug=config.DAHUA_DEBUG,
                        )
                    _emit_event(event, events_jsonl_path=events_jsonl, logger=logger)
                    if dashboard_api_sender is not None:
                        api_event_id = int(event["event_id"])
                        if api_event_id not in api_queued_event_ids and dashboard_api_sender.enqueue(event):
                            api_queued_event_ids.add(api_event_id)
                    recent_emitted_events.append(event)
                    if recent_emitted_events:
                        newest_end = int(event.get("end_frame", -1))
                        while recent_emitted_events:
                            oldest_end = int(recent_emitted_events[0].get("end_frame", -1))
                            if newest_end - oldest_end <= event_dedup_window_frames:
                                break
                            recent_emitted_events.popleft()
                    events_finalized += 1
                    phase_calls_by_event.append(0)
                    recent_machinery_boxes.append({"frame_idx": frame_idx, "box_xyxy": event.get("best_box_xyxy")})

                if machinery_tracker_detections:
                    detections = [
                        det for det in detections
                        if not _machinery_overlaps_detection(machinery_tracker_detections, det)
                    ]
            
            if not allow_box_pseudo_truck:
                safe_tracker_detections = []
                for det in detections:
                    if det.cls_id in models.truck_ids and det.source == "direct_truck":
                        safe_tracker_detections.append(det)
                        continue
                    logger.error(
                        "Rejected contaminated tracker input: class_id=%s class_name=%s "
                        "confidence=%.4f source=%s",
                        det.cls_id,
                        det.cls_name,
                        det.conf,
                        det.source,
                    )
                    _log_detection_rejected(
                        logger,
                        debug_tracking,
                        det.cls_id,
                        det.cls_name,
                        det.conf,
                        "unknown_class",
                    )
                detections = safe_tracker_detections

            active_before = set(tracker.active_tracks.keys())
            active_tracks, finalized_tracks, merge_logs = tracker.update(
                detections=detections,
                frame_idx=frame_idx,
                frame_shape=(frame_h, frame_w),
            )
            for timed_track in active_tracks.values():
                if timed_track.last_seen_frame != frame_idx:
                    continue
                timing = track_timing.setdefault(
                    timed_track.track_id,
                    {"first_seen_time_utc": frame_time_utc, "last_seen_time_utc": frame_time_utc},
                )
                timing["last_seen_time_utc"] = frame_time_utc
            for msg in merge_logs:
                logger.info(msg)

            for new_id in sorted(set(active_tracks.keys()) - active_before):
                logger.info("Assigned TRACK_ID=%s at frame=%s", new_id, frame_idx)

            for track in list(active_tracks.values()):
                if track.last_seen_frame != frame_idx:
                    continue
                if not track.is_confirmed:
                    continue
                if track.bed_box_xyxy is None:
                    continue

                bx1, by1, bx2, by2 = clamp_xyxy(*track.bed_box_xyxy, frame_w, frame_h)
                if bx2 <= bx1 or by2 <= by1:
                    continue
                crop = frame[by1:by2, bx1:bx2]
                if crop is None or crop.size == 0:
                    continue

                # Gate: do not consider bed for best-crop/event logic until it persists enough frames.
                if track.bed_hits < min_bed_persist_frames:
                    continue

                area = max(0, (bx2 - bx1) * (by2 - by1))
                if area < min_best_area:
                    track.stable_count = 0
                    continue
                track.stable_count += 1
                if frame_idx % crop_every_n_frames != 0:
                    continue
                centeredness = _compute_centeredness((bx1, by1, bx2, by2), frame_w, frame_h)
                score = _calc_candidate_score(centeredness=centeredness, conf=track.bed_conf)
                candidate = CropCandidate(
                    frame_idx=frame_idx,
                    xyxy=(bx1, by1, bx2, by2),
                    area=area,
                    conf=track.bed_conf,
                    centeredness=centeredness,
                    score=score,
                    crop_bgr=crop.copy(),
                )
                best_updated = tracker.add_candidate(track.track_id, candidate)
                if vote_enable:
                    tracker.add_vote_candidate(
                        track_id=track.track_id,
                        candidate=candidate,
                        sample_every_frames=vote_every_n_frames,
                        max_samples=vote_max_samples,
                    )

                if best_updated:
                    debug_frame = frame.copy()
                    tx1, ty1, tx2, ty2 = clamp_xyxy(*track.truck_box_xyxy, frame_w, frame_h)
                    cv2.rectangle(debug_frame, (tx1, ty1), (tx2, ty2), (255, 100, 0), 4)
                    cv2.rectangle(debug_frame, (bx1, by1), (bx2, by2), (0, 220, 0), 4)
                    cv2.putText(
                        debug_frame,
                        f"track={track.track_id} score={score:.3f}",
                        (bx1, max(15, by1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 220, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    best_image_path = events_images_dir / f"event_{track.track_id:05d}_best.jpg"
                    cv2.imwrite(str(best_image_path), debug_frame)
                    track.best_image_path = str(best_image_path)

            if early_decision or event_infer_mode == "early":
                for track in list(active_tracks.values()):
                    if track.early_decision_done:
                        continue
                    if frame_idx % early_decision_check_every != 0:
                        continue
                    if debug_tracking:
                        logger.info("Early decision check for TRACK_ID=%s", track.track_id)
                    if not track.is_confirmed:
                        if debug_tracking:
                            logger.info("Skipping early decision for TRACK_ID=%s reason=unconfirmed", track.track_id)
                        continue
                    required_bed_hits = early_decision_min_bed_hits if early_decision else min_bed_persist_frames
                    if track.bed_hits < required_bed_hits:
                        if debug_tracking:
                            logger.info("Skipping early decision for TRACK_ID=%s reason=bed_hits", track.track_id)
                        continue
                    required_crop_area = early_decision_min_crop_area if early_decision else min_best_area
                    if not _should_early_infer(track, min_best_area=required_crop_area, stable_frames=stable_frames):
                        if debug_tracking:
                            logger.info("Skipping early decision for TRACK_ID=%s reason=no_valid_crop", track.track_id)
                        continue
                    pending = _next_pending_candidate(track)
                    if pending is None:
                        if debug_tracking:
                            logger.info("Skipping early decision for TRACK_ID=%s reason=no_pending_crop", track.track_id)
                        continue
                    run = _run_heavy_phases_on_crop(
                        pending,
                        models,
                        seg_conf,
                        runtime_heavy_device,
                        runtime_size_device,
                    )
                    track.inference_runs.append(
                        {
                            "candidate_frame": pending.frame_idx,
                            "candidate_score": pending.score,
                            "candidate": pending,
                            **run,
                        }
                    )
                    track.early_decision_done = True
                    track.early_decision_frame = int(pending.frame_idx)
                    logger.info(
                        "Early decision stored for TRACK_ID=%s frame=%s, violation=%s",
                        track.track_id,
                        pending.frame_idx,
                        bool(run.get("violation", False)),
                    )

            for track in finalized_tracks:
                if track.track_id in emitted_track_ids or track.event_emitted:
                    logger.info("Skipping duplicate event for TRACK_ID=%s", track.track_id)
                    continue
                if not track.is_confirmed:
                    logger.info(
                        "Dropping unconfirmed track %s (state=%s, hits=%s/%s)",
                        track.track_id,
                        track.track_state,
                        track.total_hits,
                        track.bed_hits,
                    )
                    continue
                if track.total_hits < min_event_hits or track.bed_hits < min_bed_persist_frames:
                    logger.info(
                        "Dropping short/noisy track %s (truck_hits=%s, bed_hits=%s, min_event_hits=%s, min_bed_persist_frames=%s)",
                        track.track_id,
                        track.total_hits,
                        track.bed_hits,
                        min_event_hits,
                        min_bed_persist_frames,
                    )
                    continue
                best_area = int(track.best_candidate.area) if track.best_candidate is not None else 0
                if track.best_candidate is None or best_area < min_best_area:
                    logger.info(
                        "Dropping low-quality track %s (best_area=%s, min_best_area=%s)",
                        track.track_id,
                        best_area,
                        min_best_area,
                    )
                    continue
                active_machinery = _track_overlaps_active_machinery(track, machinery_tracker)
                if active_machinery is not None:
                    machinery_track_id, overlap = active_machinery
                    events_deduped += 1
                    logger.info(
                        "MACHINERY_OVERRIDE dropped normal TRACK_ID=%s because it overlaps active machinery TRACK_ID=%s (overlap=%.3f)",
                        track.track_id,
                        machinery_track_id,
                        overlap,
                    )
                    continue
                if realtime_finalize_on_missed:
                    logger.info("Finalizing TRACK_ID=%s on missed frames before video EOF", track.track_id)
                event = _finalize_track_event(
                    track=track,
                    models=models,
                    event_infer_mode=event_infer_mode,
                    top2=bool(top2),
                    seg_conf_threshold=seg_conf,
                    heavy_device=runtime_heavy_device,
                    size_device=runtime_size_device,
                    events_images_dir=events_images_dir,
                    final_reason="missed_realtime" if realtime_finalize_on_missed else "missed_M_frames",
                    vote_enable=vote_enable,
                    vote_every_n_frames=vote_every_n_frames,
                    logger=logger,
                )
                machinery_override = _find_machinery_override_event(
                    candidate_event=event,
                    recent_events=recent_emitted_events,
                    window_frames=event_dedup_window_frames,
                )
                if machinery_override is not None:
                    prev_event, overlap = machinery_override
                    events_deduped += 1
                    logger.info(
                        "MACHINERY_OVERRIDE dropped normal event_id=%s because it overlaps machinery event_id=%s (overlap=%.3f)",
                        event.get("event_id"),
                        prev_event.get("event_id"),
                        overlap,
                    )
                    continue
                dedup_target = None
                if event_dedup_enable:
                    dedup_target = _find_dedup_target_event(
                        candidate_event=event,
                        recent_events=recent_emitted_events,
                        frame_shape=last_frame_shape,
                        window_frames=event_dedup_window_frames,
                        iou_threshold=event_dedup_iou_threshold,
                        center_dist_ratio=event_dedup_center_dist_ratio,
                    )
                if dedup_target is not None:
                    prev_event, d_iou, d_dist = dedup_target
                    events_deduped += 1
                    logger.info(
                        "EVENT_DEDUP dropped event_id=%s as duplicate of event_id=%s (iou=%.3f, center_dist=%.1f)",
                        event.get("event_id"),
                        prev_event.get("event_id"),
                        d_iou,
                        d_dist,
                    )
                    continue
                emitted_track_ids.add(track.track_id)
                track.event_emitted = True
                if dahua_enabled:
                    _enrich_event_with_dahua(
                        event=event,
                        track_id=track.track_id,
                        timing=track_timing.get(track.track_id),
                        recent_buffer=dahua_recent_buffer,
                        used_event_ids=used_dahua_event_ids,
                        matching_eligible=dahua_matching_eligible,
                        use_plate_in_api=dahua_use_plate_in_api,
                        pre_seconds=dahua_match_pre_seconds,
                        post_seconds=dahua_match_post_seconds,
                        default_plate=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
                        allowed_vehicle_types=config.DAHUA_ALLOWED_VEHICLE_TYPES,
                        combined_path=config.OUTPUT_DIR / "combined_events.jsonl",
                        logger=logger,
                        debug=config.DAHUA_DEBUG,
                    )
                if save_violation_clips and event.get("violation") is True and violation_clip_writer is not None:
                    event_id = int(event["event_id"])
                    track_id = int(track.track_id)
                    stem = f"run_{violation_run_id}_event_{event_id:05d}_track_{track_id:05d}_violation"
                    clip_path = violation_clips_dir / f"{stem}.mp4"
                    json_path = violation_clips_dir / f"{stem}.json"
                    event.setdefault("artifacts", {})["violation_clip"] = str(clip_path)
                    event.setdefault("artifacts", {})["violation_json"] = str(json_path)
                _emit_event(event, events_jsonl_path=events_jsonl, logger=logger)
                if dashboard_api_sender is not None:
                    api_event_id = int(event["event_id"])
                    if api_event_id not in api_queued_event_ids and dashboard_api_sender.enqueue(event):
                        api_queued_event_ids.add(api_event_id)
                if save_violation_clips and event.get("violation") is True and violation_clip_writer is not None:
                    if track.track_id in violation_clip_track_ids or track.violation_clip_enqueued:
                        logger.info("Skipping duplicate violation clip for TRACK_ID=%s", track.track_id)
                    elif violation_clip_writer.enqueue(ViolationClipJob(
                            event_id=event_id, track_id=track_id, source_video=str(video), fps=video_fps,
                            frames=list(rolling_clip_frames), event=dict(event),
                            video_path=clip_path, json_path=json_path,
                        )):
                        violation_clip_track_ids.add(track.track_id)
                        track.violation_clip_enqueued = True
                recent_emitted_events.append(event)
                if recent_emitted_events:
                    newest_end = int(event.get("end_frame", -1))
                    while recent_emitted_events:
                        oldest_end = int(recent_emitted_events[0].get("end_frame", -1))
                        if newest_end - oldest_end <= event_dedup_window_frames:
                            break
                        recent_emitted_events.popleft()
                events_finalized += 1
                heavy_calls = int(event.get("heavy_inference_calls", 0))
                heavy_inference_calls_total += heavy_calls
                phase_calls_by_event.append(heavy_calls)

            if show_preview and display_frame is not None:
                _draw_active_tracks_overlay(
                    display_frame=display_frame,
                    tracker=tracker,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    min_bed_persist_frames=min_bed_persist_frames,
                )
                status = (
                    f"frame={frame_idx} active={len(tracker.active_tracks)} "
                    f"events={events_finalized} mode={event_infer_mode} every_n={every_n}"
                )
                cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 36), (0, 0, 0), -1)
                cv2.putText(
                    display_frame,
                    status,
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if preview_scale != 1.0:
                    display_frame = cv2.resize(
                        display_frame,
                        None,
                        fx=float(preview_scale),
                        fy=float(preview_scale),
                        interpolation=cv2.INTER_LINEAR,
                    )
                if not _show_preview_frame(preview_window_name, display_frame, logger):
                    show_preview = False
                    continue
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    logger.info("Preview interrupted by user (q).")
                    break

        if max_frame_seen >= 0:
            eof_machinery_override_boxes = [
                track.bed_box_xyxy or track.truck_box_xyxy
                for track in machinery_tracker.active_tracks.values()
            ]
            for track_id in sorted(list(machinery_tracker.active_tracks.keys())):
                track = machinery_tracker.active_tracks.get(track_id)
                if track is None:
                    continue
                if track.track_id in emitted_track_ids or track.event_emitted:
                    logger.info("Skipping duplicate machinery event for TRACK_ID=%s at EOF", track.track_id)
                    machinery_tracker.active_tracks.pop(track_id, None)
                    continue
                if not track.is_confirmed:
                    logger.info(
                        "Dropping unconfirmed machinery track %s at EOF (state=%s, hits=%s/%s)",
                        track.track_id,
                        track.track_state,
                        track.total_hits,
                        track.bed_hits,
                    )
                    machinery_tracker.active_tracks.pop(track_id, None)
                    continue
                if track.total_hits < min_event_hits or track.bed_hits < min_bed_persist_frames:
                    logger.info(
                        "Dropping short/noisy machinery track %s at EOF (hits=%s, persist=%s, min_event_hits=%s, min_persist=%s)",
                        track.track_id,
                        track.total_hits,
                        track.bed_hits,
                        min_event_hits,
                        min_bed_persist_frames,
                    )
                    machinery_tracker.active_tracks.pop(track_id, None)
                    continue
                best_area = int(track.best_candidate.area) if track.best_candidate is not None else 0
                if track.best_candidate is None or best_area < min_best_area:
                    logger.info(
                        "Dropping low-quality machinery track %s at EOF (best_area=%s, min_best_area=%s)",
                        track.track_id,
                        best_area,
                        min_best_area,
                    )
                    machinery_tracker.active_tracks.pop(track_id, None)
                    continue
                event = _finalize_machinery_track_event(
                    track=track,
                    events_images_dir=events_images_dir,
                    final_reason="end_of_video",
                )
                dedup_target = None
                if event_dedup_enable:
                    dedup_target = _find_dedup_target_event(
                        candidate_event=event,
                        recent_events=recent_emitted_events,
                        frame_shape=last_frame_shape,
                        window_frames=event_dedup_window_frames,
                        iou_threshold=event_dedup_iou_threshold,
                        center_dist_ratio=event_dedup_center_dist_ratio,
                    )
                if dedup_target is not None:
                    prev_event, d_iou, d_dist = dedup_target
                    events_deduped += 1
                    logger.info(
                        "EVENT_DEDUP dropped EOF machinery event_id=%s as duplicate of event_id=%s (iou=%.3f, center_dist=%.1f)",
                        event.get("event_id"),
                        prev_event.get("event_id"),
                        d_iou,
                        d_dist,
                    )
                    machinery_tracker.active_tracks.pop(track_id, None)
                    continue
                emitted_track_ids.add(track.track_id)
                track.event_emitted = True
                if dahua_enabled:
                    _enrich_event_with_dahua(
                        event=event,
                        track_id=track.track_id,
                        timing=track_timing.get(track.track_id),
                        recent_buffer=dahua_recent_buffer,
                        used_event_ids=used_dahua_event_ids,
                        matching_eligible=dahua_matching_eligible,
                        use_plate_in_api=dahua_use_plate_in_api,
                        pre_seconds=dahua_match_pre_seconds,
                        post_seconds=dahua_match_post_seconds,
                        default_plate=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
                        allowed_vehicle_types=config.DAHUA_ALLOWED_VEHICLE_TYPES,
                        combined_path=config.OUTPUT_DIR / "combined_events.jsonl",
                        logger=logger,
                        debug=config.DAHUA_DEBUG,
                    )
                _emit_event(event, events_jsonl_path=events_jsonl, logger=logger)
                if dashboard_api_sender is not None:
                    api_event_id = int(event["event_id"])
                    if api_event_id not in api_queued_event_ids and dashboard_api_sender.enqueue(event):
                        api_queued_event_ids.add(api_event_id)
                recent_emitted_events.append(event)
                if recent_emitted_events:
                    newest_end = int(event.get("end_frame", -1))
                    while recent_emitted_events:
                        oldest_end = int(recent_emitted_events[0].get("end_frame", -1))
                        if newest_end - oldest_end <= event_dedup_window_frames:
                            break
                        recent_emitted_events.popleft()
                events_finalized += 1
                phase_calls_by_event.append(0)
                recent_machinery_boxes.append({"frame_idx": max_frame_seen, "box_xyxy": event.get("best_box_xyxy")})
                machinery_tracker.active_tracks.pop(track_id, None)

            for track_id in sorted(list(tracker.active_tracks.keys())):
                track = tracker.active_tracks.get(track_id)
                if track is None:
                    continue
                if track.track_id in emitted_track_ids or track.event_emitted:
                    logger.info("Skipping duplicate event for TRACK_ID=%s at EOF", track.track_id)
                    tracker.active_tracks.pop(track_id, None)
                    continue
                if not track.is_confirmed:
                    logger.info(
                        "Dropping unconfirmed track %s at EOF (state=%s, hits=%s/%s)",
                        track.track_id,
                        track.track_state,
                        track.total_hits,
                        track.bed_hits,
                    )
                    tracker.active_tracks.pop(track_id, None)
                    continue
                if track.total_hits < min_event_hits or track.bed_hits < min_bed_persist_frames:
                    logger.info(
                        "Dropping short/noisy track %s at EOF (truck_hits=%s, bed_hits=%s, min_event_hits=%s, min_bed_persist_frames=%s)",
                        track.track_id,
                        track.total_hits,
                        track.bed_hits,
                        min_event_hits,
                        min_bed_persist_frames,
                    )
                    tracker.active_tracks.pop(track_id, None)
                    continue
                best_area = int(track.best_candidate.area) if track.best_candidate is not None else 0
                if track.best_candidate is None or best_area < min_best_area:
                    logger.info(
                        "Dropping low-quality track %s at EOF (best_area=%s, min_best_area=%s)",
                        track.track_id,
                        best_area,
                        min_best_area,
                    )
                    tracker.active_tracks.pop(track_id, None)
                    continue
                normal_box = (
                    track.best_candidate.xyxy
                    if track.best_candidate is not None
                    else (track.bed_box_xyxy or track.truck_box_xyxy)
                )
                machinery_overlap = 0.0
                for machinery_box in eof_machinery_override_boxes:
                    machinery_overlap = max(
                        machinery_overlap,
                        overlap_over_min_area_xyxy(normal_box, machinery_box),
                    )
                if machinery_overlap >= 0.35:
                    events_deduped += 1
                    logger.info(
                        "MACHINERY_OVERRIDE dropped EOF normal TRACK_ID=%s because it overlaps EOF machinery detection (overlap=%.3f)",
                        track.track_id,
                        machinery_overlap,
                    )
                    tracker.active_tracks.pop(track_id, None)
                    continue
                event = _finalize_track_event(
                    track=track,
                    models=models,
                    event_infer_mode=event_infer_mode,
                    top2=bool(top2),
                    seg_conf_threshold=seg_conf,
                    heavy_device=runtime_heavy_device,
                    size_device=runtime_size_device,
                    events_images_dir=events_images_dir,
                    final_reason="end_of_video",
                    vote_enable=vote_enable,
                    vote_every_n_frames=vote_every_n_frames,
                    logger=logger,
                )
                machinery_override = _find_machinery_override_event(
                    candidate_event=event,
                    recent_events=recent_emitted_events,
                    window_frames=event_dedup_window_frames,
                )
                if machinery_override is not None:
                    prev_event, overlap = machinery_override
                    events_deduped += 1
                    logger.info(
                        "MACHINERY_OVERRIDE dropped EOF normal event_id=%s because it overlaps machinery event_id=%s (overlap=%.3f)",
                        event.get("event_id"),
                        prev_event.get("event_id"),
                        overlap,
                    )
                    tracker.active_tracks.pop(track_id, None)
                    continue
                dedup_target = None
                if event_dedup_enable:
                    dedup_target = _find_dedup_target_event(
                        candidate_event=event,
                        recent_events=recent_emitted_events,
                        frame_shape=last_frame_shape,
                        window_frames=event_dedup_window_frames,
                        iou_threshold=event_dedup_iou_threshold,
                        center_dist_ratio=event_dedup_center_dist_ratio,
                    )
                if dedup_target is not None:
                    prev_event, d_iou, d_dist = dedup_target
                    events_deduped += 1
                    logger.info(
                        "EVENT_DEDUP dropped EOF event_id=%s as duplicate of event_id=%s (iou=%.3f, center_dist=%.1f)",
                        event.get("event_id"),
                        prev_event.get("event_id"),
                        d_iou,
                        d_dist,
                    )
                    tracker.active_tracks.pop(track_id, None)
                    continue
                emitted_track_ids.add(track.track_id)
                track.event_emitted = True
                if dahua_enabled:
                    _enrich_event_with_dahua(
                        event=event,
                        track_id=track.track_id,
                        timing=track_timing.get(track.track_id),
                        recent_buffer=dahua_recent_buffer,
                        used_event_ids=used_dahua_event_ids,
                        matching_eligible=dahua_matching_eligible,
                        use_plate_in_api=dahua_use_plate_in_api,
                        pre_seconds=dahua_match_pre_seconds,
                        post_seconds=dahua_match_post_seconds,
                        default_plate=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
                        allowed_vehicle_types=config.DAHUA_ALLOWED_VEHICLE_TYPES,
                        combined_path=config.OUTPUT_DIR / "combined_events.jsonl",
                        logger=logger,
                        debug=config.DAHUA_DEBUG,
                    )
                if save_violation_clips and event.get("violation") is True and violation_clip_writer is not None:
                    event_id = int(event["event_id"])
                    saved_track_id = int(track.track_id)
                    stem = f"run_{violation_run_id}_event_{event_id:05d}_track_{saved_track_id:05d}_violation"
                    clip_path = violation_clips_dir / f"{stem}.mp4"
                    json_path = violation_clips_dir / f"{stem}.json"
                    event.setdefault("artifacts", {})["violation_clip"] = str(clip_path)
                    event.setdefault("artifacts", {})["violation_json"] = str(json_path)
                _emit_event(event, events_jsonl_path=events_jsonl, logger=logger)
                if dashboard_api_sender is not None:
                    api_event_id = int(event["event_id"])
                    if api_event_id not in api_queued_event_ids and dashboard_api_sender.enqueue(event):
                        api_queued_event_ids.add(api_event_id)
                if save_violation_clips and event.get("violation") is True and violation_clip_writer is not None:
                    if track.track_id in violation_clip_track_ids or track.violation_clip_enqueued:
                        logger.info("Skipping duplicate violation clip for TRACK_ID=%s", track.track_id)
                    elif violation_clip_writer.enqueue(ViolationClipJob(
                            event_id=event_id, track_id=saved_track_id, source_video=str(video), fps=video_fps,
                            frames=list(rolling_clip_frames), event=dict(event),
                            video_path=clip_path, json_path=json_path,
                        )):
                        violation_clip_track_ids.add(track.track_id)
                        track.violation_clip_enqueued = True
                recent_emitted_events.append(event)
                if recent_emitted_events:
                    newest_end = int(event.get("end_frame", -1))
                    while recent_emitted_events:
                        oldest_end = int(recent_emitted_events[0].get("end_frame", -1))
                        if newest_end - oldest_end <= event_dedup_window_frames:
                            break
                        recent_emitted_events.popleft()
                events_finalized += 1
                heavy_calls = int(event.get("heavy_inference_calls", 0))
                heavy_inference_calls_total += heavy_calls
                phase_calls_by_event.append(heavy_calls)
                tracker.active_tracks.pop(track_id, None)

    finally:
        cap.release()
        if dahua_listener is not None:
            dahua_listener.stop()
        if show_preview:
            cv2.destroyAllWindows()
        if violation_clip_writer is not None:
            violation_clip_writer.stop()
        if dashboard_api_sender is not None:
            dashboard_api_sender.stop()

    avg_heavy = (sum(phase_calls_by_event) / len(phase_calls_by_event)) if phase_calls_by_event else 0.0
    logger.info(
        "stream_event complete | detection_frames=%s total_tracks_created=%s merges=%s events_finalized=%s deduped=%s "
        "heavy_calls_total=%s avg_heavy=%.3f",
        detection_frames,
        tracker.total_tracks_created + machinery_tracker.total_tracks_created,
        tracker.total_merges + machinery_tracker.total_merges,
        events_finalized,
        events_deduped,
        heavy_inference_calls_total,
        avg_heavy,
    )
    return True
