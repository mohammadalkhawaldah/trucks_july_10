from __future__ import annotations

import socket
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np


def is_same_camera_rtsp_source(video_path: Path | str, camera_ip: str) -> bool:
    try:
        parsed = urlparse(str(video_path).strip())
        return parsed.scheme.lower() in {"rtsp", "rtsps"} and parsed.hostname == str(camera_ip).strip()
    except (TypeError, ValueError):
        return False


def check_tcp_endpoint(host: str, port: int, timeout: float = 1.0) -> str:
    try:
        with socket.create_connection((str(host), int(port)), timeout=float(timeout)):
            return "Reachable"
    except OSError:
        return "Unreachable"


class CameraHealthState:
    def __init__(
        self,
        black_frame_mean_threshold: float = 10.0,
        frozen_diff_threshold: float = 2.0,
        frozen_seconds: float = 10.0,
    ) -> None:
        self.black_frame_mean_threshold = float(black_frame_mean_threshold)
        self.frozen_diff_threshold = float(frozen_diff_threshold)
        self.frozen_seconds = max(0.0, float(frozen_seconds))
        self._lock = threading.Lock()
        self._last_frame_time: datetime | None = None
        self._frame_times: deque[float] = deque(maxlen=120)
        self._resolution: str | None = None
        self._read_fail_streak = 0
        self._reconnect_count = 0
        self._frame_read = "Failed"
        self._black_frame = "No"
        self._frozen_frame = False
        self._signature: np.ndarray | None = None
        self._same_signature_since: float | None = None
        self._camera_network = "Unreachable"
        self._rtsp_port = "Unreachable"

    @staticmethod
    def _signature_for(frame) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)

    def record_frame_success(self, frame, timestamp_utc: datetime | None = None) -> None:
        if frame is None or getattr(frame, "size", 0) == 0:
            self.record_frame_failure()
            return
        timestamp = timestamp_utc or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        timestamp = timestamp.astimezone(timezone.utc)
        signature = self._signature_for(frame)
        brightness = float(signature.mean())
        h, w = frame.shape[:2]
        epoch = timestamp.timestamp()
        with self._lock:
            if self._signature is None:
                self._same_signature_since = epoch
                self._frozen_frame = False
            else:
                difference = float(np.mean(cv2.absdiff(signature, self._signature)))
                if difference <= self.frozen_diff_threshold:
                    if self._same_signature_since is None:
                        self._same_signature_since = epoch
                    self._frozen_frame = (epoch - self._same_signature_since) >= self.frozen_seconds
                else:
                    self._same_signature_since = epoch
                    self._frozen_frame = False
            self._signature = signature
            self._last_frame_time = timestamp
            self._frame_times.append(epoch)
            self._resolution = f"{w}x{h}"
            self._read_fail_streak = 0
            self._frame_read = "Success"
            self._black_frame = "Yes" if brightness < self.black_frame_mean_threshold else "No"

    def record_frame_failure(self) -> None:
        with self._lock:
            self._read_fail_streak += 1
            self._frame_read = "Failed"

    def record_reconnect(self) -> None:
        with self._lock:
            self._reconnect_count += 1

    def update_connectivity(self, camera_network: str, rtsp_port: str) -> None:
        with self._lock:
            self._camera_network = camera_network
            self._rtsp_port = rtsp_port

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            fps = 0.0
            if len(self._frame_times) >= 2:
                elapsed = self._frame_times[-1] - self._frame_times[0]
                if elapsed > 0:
                    fps = round((len(self._frame_times) - 1) / elapsed, 2)
            last_frame_time = None
            if self._last_frame_time is not None:
                last_frame_time = self._last_frame_time.strftime("%Y-%m-%dT%H:%M:%SZ")
            return {
                "live_access": "Available" if self._frame_read == "Success" else "Unavailable",
                "frame_read": self._frame_read,
                "last_frame_time": last_frame_time,
                "fps": fps,
                "resolution": self._resolution,
                "read_fail_streak": self._read_fail_streak,
                "reconnect_count": self._reconnect_count,
                "black_frame": self._black_frame,
                "frozen_frame": self._frozen_frame,
                "camera_network": self._camera_network,
                "rtsp_port": self._rtsp_port,
            }


def build_camera_health_payload(
    config,
    state: CameraHealthState,
    camera_ip: str | None = None,
    camera_code: str | None = None,
    camera_type: str | None = None,
) -> dict[str, Any]:
    resolved_ip = str(camera_ip or config.API_CAMERA_IP)
    camera_network = check_tcp_endpoint(resolved_ip, 80)
    rtsp_port = check_tcp_endpoint(resolved_ip, 554)
    state.update_connectivity(camera_network, rtsp_port)
    runtime = state.snapshot()
    if camera_network != "Reachable":
        camera_status = config.API_CAMERA_STATUS_OFFLINE
    elif rtsp_port != "Reachable":
        camera_status = config.API_CAMERA_STATUS_RTSP_DOWN
    elif runtime["frame_read"] != "Success":
        camera_status = config.API_CAMERA_STATUS_READ_FAILED
    elif runtime["black_frame"] == "Yes":
        camera_status = config.API_CAMERA_STATUS_BLACK_FRAME
    elif runtime["frozen_frame"]:
        camera_status = config.API_CAMERA_STATUS_FROZEN_FRAME
    else:
        camera_status = config.API_CAMERA_STATUS_HEALTHY
    return {
        "camera_id": config.API_CAMERA_ID,
        "camera_code": str(camera_code or config.API_CAMERA_CODE),
        "camera_type": str(camera_type or config.API_CAMERA_TYPE),
        "edge_device_id": config.API_DEVICE_ID,
        "camera_ip": resolved_ip,
        "camera_status": camera_status,
        "live_access": runtime["live_access"],
        "frame_read": runtime["frame_read"],
        "last_frame_time": runtime["last_frame_time"],
        "fps": runtime["fps"],
        "resolution": runtime["resolution"],
        "read_fail_streak": runtime["read_fail_streak"],
        "reconnect_count": runtime["reconnect_count"],
        "black_frame": runtime["black_frame"],
        "camera_network": camera_network,
        "rtsp_port": rtsp_port,
        "camera_area_name": config.API_CAMERA_AREA_NAME,
        "coordinates": {"latitude": config.API_LATITUDE, "longitude": config.API_LONGITUDE},
    }
