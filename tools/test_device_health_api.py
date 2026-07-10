#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.api_client import DashboardApiSender, DashboardApiSettings
from src.device_health import build_device_health_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Send one Dashboard Device Health API request.")
    parser.add_argument("--variant", choices=["json", "multipart"], default=config.API_HEALTH_BODY_VARIANT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logger = logging.getLogger("device_health_test")
    settings = DashboardApiSettings(
        token_url=config.API_TOKEN_URL,
        event_url=config.API_EVENT_URL,
        device_id=config.API_DEVICE_ID,
        device_secret=config.API_DEVICE_SECRET,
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
        health_url=config.API_DEVICE_HEALTH_URL,
        health_body_variant=args.variant,
        health_enabled=True,
        health_interval_seconds=config.API_HEALTH_INTERVAL_SECONDS,
        health_debug=config.API_HEALTH_DEBUG,
    )
    payload = build_device_health_payload(config)
    print("Device health payload:")
    print(json.dumps(payload, indent=2))
    sender = DashboardApiSender(settings, logger, health_config=config)
    response = sender.post_device_health(payload)
    if response is None:
        return 1
    print(f"Device health API response: status={response.status_code}")
    print(sender._safe_response_body(response))
    return 0 if response.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
