#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.api_client import DashboardApiSender, DashboardApiSettings
from src.camera_health import CameraHealthState, build_camera_health_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or explicitly send one Camera Health API payload")
    parser.add_argument("--send", action="store_true", help="Actually call token API and Camera Health API")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    state = CameraHealthState(
        config.API_CAMERA_BLACK_FRAME_MEAN_THRESHOLD,
        config.API_CAMERA_FROZEN_DIFF_THRESHOLD,
        config.API_CAMERA_FROZEN_SECONDS,
    )
    state.record_frame_success(np.full((448, 800, 3), 100, dtype=np.uint8))
    payload = build_camera_health_payload(config, state)
    print(json.dumps(payload, indent=2))
    if not args.send:
        print("Dry local test only; API 5 was not called. Add --send to send explicitly.")
        return 0
    settings = DashboardApiSettings(
        token_url=config.API_TOKEN_URL, event_url=config.API_EVENT_URL,
        device_id=config.API_DEVICE_ID, device_secret=config.API_DEVICE_SECRET,
        camera_id=config.API_CAMERA_ID, camera_area_name=config.API_CAMERA_AREA_NAME,
        facility_name=config.API_FACILITY_NAME, facility_type_name=config.API_FACILITY_TYPE_NAME,
        event_type_name=config.API_EVENT_TYPE_NAME, violation_type_name=config.API_VIOLATION_TYPE_NAME,
        default_vehicle_plate_number=config.API_DEFAULT_VEHICLE_PLATE_NUMBER,
        latitude=config.API_LATITUDE, longitude=config.API_LONGITUDE,
        timeout_seconds=config.API_TIMEOUT_SECONDS, queue_size=1,
        failed_dir=config.API_FAILED_DIR, dry_run_dir=config.API_DRY_RUN_DIR,
        camera_health_url=config.API_CAMERA_HEALTH_URL, camera_health_debug=True,
        camera_code=config.API_CAMERA_CODE, camera_type=config.API_CAMERA_TYPE,
        camera_ip=config.API_CAMERA_IP,
    )
    sender = DashboardApiSender(settings, logging.getLogger("camera_health_api"), health_config=config, camera_health_state=state)
    response = sender.post_camera_health(payload)
    if response is None:
        return 1
    print(f"Camera health API response: status={response.status_code}")
    print(sender._safe_response_body(response))
    return 0 if response.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
