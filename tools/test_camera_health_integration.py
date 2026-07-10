#!/usr/bin/env python3
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.api_client import DashboardApiSender, DashboardApiSettings, build_dashboard_payload
from src.camera_health import (
    CameraHealthState,
    build_camera_health_payload,
    check_tcp_endpoint,
    is_same_camera_rtsp_source,
)
from src.device_health import build_device_health_payload, collect_service_state


def check(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(name)
    print(f"PASS: {name}")


def settings(live: bool = True) -> DashboardApiSettings:
    return DashboardApiSettings(
        token_url=config.API_TOKEN_URL, event_url=config.API_EVENT_URL,
        device_id=config.API_DEVICE_ID, device_secret=config.API_DEVICE_SECRET,
        camera_id=config.API_CAMERA_ID, camera_area_name=config.API_CAMERA_AREA_NAME,
        facility_name="", facility_type_name="", event_type_name="", violation_type_name="",
        default_vehicle_plate_number=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
        latitude=config.API_LATITUDE, longitude=config.API_LONGITUDE,
        timeout_seconds=1, queue_size=1, failed_dir=Path("unused"), dry_run_dir=Path("unused"),
        is_live_camera_input=live, camera_health_enabled=True,
        camera_health_url=config.API_CAMERA_HEALTH_URL, camera_health_debug=True,
        camera_code=config.API_CAMERA_CODE, camera_type=config.API_CAMERA_TYPE,
        camera_ip=config.API_CAMERA_IP,
    )


class FakeResponse:
    status_code = 200
    ok = True
    text = '{"success":true}'

    def json(self):
        return {"success": True}


class CaptureSession:
    def __init__(self):
        self.kwargs = None
        self.url = None

    def post(self, url, **kwargs):
        self.url, self.kwargs = url, kwargs
        return FakeResponse()


def main() -> int:
    state = CameraHealthState(black_frame_mean_threshold=10, frozen_diff_threshold=2, frozen_seconds=10)
    base = datetime(2026, 7, 6, 10, 0, tzinfo=timezone.utc)
    normal = np.full((448, 800, 3), 100, dtype=np.uint8)
    state.record_frame_success(normal, base)
    state.record_frame_success(normal, base + timedelta(seconds=1))

    with patch("src.camera_health.check_tcp_endpoint", return_value="Reachable"):
        payload = build_camera_health_payload(config, state)
    check("payload camera_id uses API_CAMERA_ID", payload["camera_id"] == config.API_CAMERA_ID)
    check("payload area uses API_CAMERA_AREA_NAME", payload["camera_area_name"] == config.API_CAMERA_AREA_NAME)
    check("edge_device_id uses API_DEVICE_ID", payload["edge_device_id"] == config.API_DEVICE_ID)
    check("coordinates reuse API 2 values", payload["coordinates"] == {"latitude": config.API_LATITUDE, "longitude": config.API_LONGITUDE})
    check("forbidden camera ID config absent", not hasattr(config, "API_CAMERA_HEALTH_CAMERA_ID"))
    check("forbidden area config absent", not hasattr(config, "API_CAMERA_HEALTH_AREA_NAME"))
    event_payload = build_dashboard_payload({"event_id": 1}, settings())
    check("API 2 uses shared registered camera_id", event_payload["camera_id"] == config.API_CAMERA_ID)
    check("API 2 uses shared registered camera area", event_payload["camera_area_name"] == config.API_CAMERA_AREA_NAME)

    check("recorded input rejected", not is_same_camera_rtsp_source("/tmp/vid52.mp4", config.API_CAMERA_IP))
    check("same RTSP IP accepted", is_same_camera_rtsp_source(f"rtsp://user:x@{config.API_CAMERA_IP}:554/live", config.API_CAMERA_IP))
    check("different RTSP IP rejected", not is_same_camera_rtsp_source("rtsp://192.168.1.109/live", config.API_CAMERA_IP))

    class SocketOK:
        def __enter__(self): return self
        def __exit__(self, *_): return False
    with patch("src.camera_health.socket.create_connection", return_value=SocketOK()):
        check("camera socket reachable", check_tcp_endpoint(config.API_CAMERA_IP, 80) == "Reachable")
        check("RTSP socket reachable", check_tcp_endpoint(config.API_CAMERA_IP, 554) == "Reachable")
    with patch("src.camera_health.socket.create_connection", side_effect=OSError("offline")):
        check("camera socket unreachable", check_tcp_endpoint(config.API_CAMERA_IP, 80) == "Unreachable")
        check("RTSP socket unreachable", check_tcp_endpoint(config.API_CAMERA_IP, 554) == "Unreachable")

    snap = state.snapshot()
    check("frame success recorded", snap["frame_read"] == "Success")
    check("resolution measured", snap["resolution"] == "800x448")
    check("FPS measured", snap["fps"] == 1.0)
    state.record_frame_failure()
    check("failure streak increments", state.snapshot()["read_fail_streak"] == 1)
    state.record_reconnect()
    check("reconnect count increments", state.snapshot()["reconnect_count"] == 1)

    black_state = CameraHealthState()
    black_state.record_frame_success(np.zeros((32, 32, 3), dtype=np.uint8), base)
    check("black frame detected", black_state.snapshot()["black_frame"] == "Yes")
    black_state.record_frame_success(normal, base + timedelta(seconds=1))
    check("normal frame is not black", black_state.snapshot()["black_frame"] == "No")
    frozen_state = CameraHealthState(frozen_seconds=10)
    frozen_state.record_frame_success(normal, base)
    frozen_state.record_frame_success(normal, base + timedelta(seconds=11))
    check("frozen frame detected", frozen_state.snapshot()["frozen_frame"] is True)

    with patch("src.device_health.collect_cpu_usage", return_value=1), \
         patch("src.device_health.collect_ram_usage", return_value=2), \
         patch("src.device_health.collect_gpu_usage", return_value=3), \
         patch("src.device_health.collect_temperatures", return_value=(4, 5, 5)), \
         patch("src.device_health.collect_disk_usage", return_value=6), \
         patch("src.device_health.check_internet_status", return_value=True), \
         patch("src.device_health.check_tcp_endpoint", return_value="Reachable"), \
         patch("src.device_health.collect_service_state", return_value=("service_up", "active")):
        recorded = build_device_health_payload(config, state, is_live_camera_input=False)
        state.update_connectivity("Reachable", "Reachable")
        live = build_device_health_payload(config, state, is_live_camera_input=True)
    check("API 4 recorded camera status false", recorded["local_camera_network_status"] is False)
    check("API 4 live reachable camera status true", live["local_camera_network_status"] is True)
    check(
        "API 4 static service values preserved by default",
        live["device_status"] == config.API_HEALTH_DEVICE_STATUS
        and live["service_status"] == config.API_HEALTH_SERVICE_STATUS,
    )
    check("dynamic service status defaults disabled", config.API_HEALTH_DYNAMIC_SERVICE_STATUS_ENABLED is False)

    class ProcessResult:
        def __init__(self, text, code): self.stdout, self.stderr, self.returncode = text, "", code
    with patch("src.device_health.subprocess.run", return_value=ProcessResult("active\n", 0)):
        check("systemd active mapped", collect_service_state("truck.service") == ("service_up", "active"))
    with patch("src.device_health.subprocess.run", return_value=ProcessResult("inactive\n", 3)):
        check("systemd inactive mapped", collect_service_state("truck.service") == ("service_down", "inactive"))
    check("empty service uses process runtime", collect_service_state("") == ("service_up", "active"))

    sender = DashboardApiSender(settings(), logging.getLogger("camera-health-test"), health_config=config, camera_health_state=state)
    sender.session = CaptureSession()
    sender.camera_health_session = CaptureSession()
    sender.token = "safe-test-token"
    sender.token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    response = sender.post_camera_health(payload)
    sent = sender.camera_health_session.kwargs
    check("camera health post succeeds", response is not None and response.ok)
    check("API 5 uses json payload", sent.get("json") is payload)
    check("API 5 does not use multipart", "files" not in sent and "data" not in sent)
    check("API 5 content type JSON", sent["headers"]["Content-Type"] == "application/json")
    check("API 5 uses existing cached token", sent["headers"]["Authorization"] == "Bearer safe-test-token")

    offline_sender = DashboardApiSender(settings(live=False), logging.getLogger("offline"), health_config=config, camera_health_state=None)
    offline_sender._camera_health_worker = lambda: None
    offline_sender.start()
    check("recorded input does not start camera worker", offline_sender.camera_health_thread is None)
    offline_sender.stop()
    live_sender = DashboardApiSender(settings(live=True), logging.getLogger("live"), health_config=config, camera_health_state=state)
    live_sender._camera_health_worker = lambda: None
    live_sender.start()
    check("same live RTSP enables camera worker", live_sender.camera_health_thread is not None)
    live_sender.stop()

    check("registered API_CAMERA_ID configured", config.API_CAMERA_ID == "256ac522-b105-440a-ba1f-a7de8441df9d")
    check("registered API_CAMERA_CODE configured", config.API_CAMERA_CODE == "cam_003")
    check("registered API_CAMERA_TYPE configured", config.API_CAMERA_TYPE == "standard")
    check("registered API_CAMERA_IP configured", config.API_CAMERA_IP == "192.168.1.108")
    check("registered API_CAMERA_AREA_NAME configured", config.API_CAMERA_AREA_NAME == "North Gate")
    check("registered coordinates configured", config.API_LATITUDE == 24.36 and config.API_LONGITUDE == 54.48)
    check("default plate unchanged", config.API_DEFAULT_VEHICLE_PLATE_NUMBER == "AUH-12345")
    print("All Camera Health integration checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
