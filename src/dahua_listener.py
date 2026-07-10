from __future__ import annotations

import json
import re
import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.auth import HTTPDigestAuth

from src.dahua_matcher import DahuaRecentEventBuffer
from src.dahua_models import DahuaEvent, normalize_dahua_event


def _boundary_from_content_type(content_type: str) -> bytes:
    match = re.search(r"boundary=([^;]+)", content_type or "", flags=re.IGNORECASE)
    boundary = match.group(1).strip().strip('"') if match else "myboundary"
    return boundary.encode() if boundary.startswith("--") else ("--" + boundary).encode()


def _split_headers_body(part: bytes) -> tuple[str | None, bytes | None]:
    part = part.strip(b"\r\n")
    if not part:
        return None, None
    for separator in (b"\r\n\r\n", b"\n\n"):
        index = part.find(separator)
        if index >= 0:
            return part[:index].decode("utf-8", errors="ignore"), part[index + len(separator):]
    return "", part


def _is_jpeg(data: bytes) -> bool:
    return data.strip(b"\r\n").startswith(b"\xff\xd8")


class DahuaSnapshotListener:
    def __init__(
        self,
        ip: str,
        user: str,
        password: str,
        port: int = 80,
        channel: int = 1,
        events: str = "TrafficJunction",
        output_dir: Path | str = Path("outputs/dahua_original_snapshots"),
        heartbeat: int = 5,
        recent_buffer: DahuaRecentEventBuffer | None = None,
    ) -> None:
        self.ip = ip
        self.user = user
        self._password = password
        self.port = int(port)
        self.channel = int(channel)
        self.events = events
        self.output_dir = Path(output_dir)
        self.heartbeat = int(heartbeat)
        self.recent_buffer = recent_buffer
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._response: requests.Response | None = None
        self._response_lock = threading.Lock()
        self._event_counter = 0

    @property
    def endpoint(self) -> str:
        return (
            "/cgi-bin/snapManager.cgi?action=attachFileProc"
            f"&channel={self.channel}&heartbeat={self.heartbeat}"
            f"&Flags[0]=Event&Events=[{self.events}]"
        )

    @property
    def url(self) -> str:
        return f"http://{self.ip}:{self.port}{self.endpoint}"

    def start(self) -> "DahuaSnapshotListener":
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self.listen_forever, name="dahua-snapshot-listener", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        with self._response_lock:
            if self._response is not None:
                self._response.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=10.0)
        self._thread = None

    def _wait_reconnect(self, seconds: float) -> bool:
        return self._stop_event.wait(seconds)

    def listen_forever(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print("================================================")
        print("DAHUA ORIGINAL SNAPSHOT + RESULT LISTENER")
        print("Camera        :", self.ip)
        print("Events        :", self.events)
        print("Output        :", self.output_dir.resolve())
        print("Endpoint      :", self.endpoint)
        print("================================================", flush=True)
        auth = HTTPDigestAuth(self.user, self._password)
        while not self._stop_event.is_set():
            try:
                response = requests.get(
                    self.url,
                    auth=auth,
                    stream=True,
                    timeout=(8, max(10, self.heartbeat * 3)),
                    headers={"Accept": "*/*"},
                )
                with self._response_lock:
                    self._response = response
                with response:
                    print("HTTP Status:", response.status_code)
                    if response.status_code == 401:
                        print("401 Unauthorized: check credentials or camera API permissions.")
                        if self._wait_reconnect(5):
                            break
                        continue
                    if response.status_code != 200:
                        print("Dahua endpoint failed; retrying.")
                        if self._wait_reconnect(5):
                            break
                        continue
                    boundary = _boundary_from_content_type(response.headers.get("Content-Type", ""))
                    print("Connected. Waiting for Dahua original event snapshots...", flush=True)
                    self._consume_stream(response, boundary)
            except (requests.Timeout, requests.ConnectionError) as exc:
                if not self._stop_event.is_set():
                    print("Dahua timeout/connection error; reconnecting:", repr(exc), flush=True)
                    if self._wait_reconnect(3):
                        break
            except Exception as exc:
                if not self._stop_event.is_set():
                    print("Unexpected Dahua listener error; reconnecting:", repr(exc), flush=True)
                    if self._wait_reconnect(5):
                        break
            finally:
                with self._response_lock:
                    self._response = None

    def _consume_stream(self, response: requests.Response, boundary: bytes) -> None:
        buffer = b""
        pending_event: DahuaEvent | None = None
        for chunk in response.iter_content(chunk_size=4096):
            if self._stop_event.is_set():
                return
            if not chunk:
                continue
            buffer += chunk
            if boundary not in buffer:
                if len(buffer) > 8 * 1024 * 1024:
                    buffer = buffer[-2 * 1024 * 1024:]
                continue
            parts = buffer.split(boundary)
            buffer = parts[-1]
            for part in parts[:-1]:
                headers, body = _split_headers_body(part)
                if body is None:
                    continue
                headers_lower = (headers or "").lower()
                stripped = body.strip(b"\r\n")
                if "text/plain" in headers_lower or (not _is_jpeg(stripped) and b"=" in stripped[:500]):
                    text = body.decode("utf-8", errors="ignore").strip()
                    if text.lower() in {"", "heartbeat", "keepalive"}:
                        continue
                    pending_event = normalize_dahua_event(text)
                    if pending_event:
                        print("Metadata received: plate=%s type=%s time=%s" % (
                            pending_event.plate_no, pending_event.vehicle_type,
                            pending_event.snapshot_time.isoformat(),
                        ), flush=True)
                elif "image/jpeg" in headers_lower or _is_jpeg(stripped):
                    if not _is_jpeg(stripped):
                        continue
                    if pending_event is None:
                        pending_event = DahuaEvent(
                            event_id=None, snapshot_time=datetime.now(timezone.utc), plate_no=None,
                            vehicle_type=None, vehicle_color=None, capture_direction=None,
                            event_type=None, region=None, plate_size=None, snapshot_path=None,
                            json_path=None, raw_flat_event={}, raw_text_event="",
                        )
                    self._save_package(pending_event, stripped)
                    pending_event = None

    def _save_package(self, event: DahuaEvent, image_bytes: bytes) -> DahuaEvent:
        self._event_counter += 1
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        event_id = event.event_id or f"dahua-{stamp}-{self._event_counter}"
        image_path = self.output_dir / f"event_{stamp}_original_dahua_snapshot.jpg"
        json_path = self.output_dir / f"event_{stamp}_record.json"
        raw_text_path = self.output_dir / f"event_{stamp}_raw_metadata.txt"
        raw_flat_path = self.output_dir / f"event_{stamp}_raw_flat_event.json"
        image_path.write_bytes(image_bytes)
        raw_text_path.write_text(event.raw_text_event, encoding="utf-8")
        raw_flat_path.write_text(json.dumps(event.raw_flat_event, indent=2, ensure_ascii=False), encoding="utf-8")
        saved = replace(event, event_id=event_id, snapshot_path=image_path, json_path=json_path)
        record: dict[str, Any] = {
            "event_id": saved.event_id,
            "no": self._event_counter,
            "snapshot_time": saved.snapshot_time.isoformat(),
            "event_type": saved.event_type,
            "plate_no": saved.plate_no,
            "region": saved.region,
            "plate_size": saved.plate_size,
            "vehicle_color": saved.vehicle_color,
            "vehicle_type": saved.vehicle_type,
            "capture_direction": saved.capture_direction,
            "image_source": "original_dahua_event_snapshot",
            "download": {
                "snapshot_saved": True, "snapshot": str(image_path), "json": str(json_path),
                "raw_metadata": str(raw_text_path), "raw_flat_event": str(raw_flat_path),
            },
            "raw_flat_event": saved.raw_flat_event,
            "raw_text_event": saved.raw_text_event,
            "camera_ip": self.ip,
            "source": "dahua_snapManager_attachFileProc",
        }
        json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        if self.recent_buffer is not None:
            self.recent_buffer.add(saved)
        print("\nORIGINAL DAHUA RESULT SAVED")
        print("Snapshot Time     :", saved.snapshot_time.isoformat())
        print("Event Type        :", saved.event_type)
        print("Plate No.         :", saved.plate_no)
        print("Region            :", saved.region)
        print("Plate Size        :", saved.plate_size)
        print("Vehicle Color     :", saved.vehicle_color)
        print("Vehicle Type      :", saved.vehicle_type)
        print("Capture Direction :", saved.capture_direction)
        print("Snapshot path     :", image_path)
        print("JSON path         :", json_path, flush=True)
        return saved
