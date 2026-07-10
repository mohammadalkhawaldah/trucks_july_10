from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import requests


BASE_URL = "https://wd.ead.ae"

TOKEN_URL = f"{BASE_URL}/tokens/issue"
FIXED_EVENT_URL = f"{BASE_URL}/edge/fixedlocationevent"

DEVICE_ID = "09d9cdc6-7c29-4579-987a-8ba030b658b8"
DEVICE_SECRET = "test123"

FACILITY_NAME = "Abu Dhabi Transfer Station - Mussafah"
EVENT_TYPE = "ARRIVAL"
VEHICLE_PLATE_NUMBER = "AUH-12345"
FIXED_COORDINATES = {
    "latitude": 24.3720,
    "longitude": 54.5200,
}

FIXED_CAPTURED_AT = "2026-03-23T10:30:00Z"
FIXED_STORAGE_TIER = "HOT"


def get_token() -> str:
    payload = {
        "device_id": DEVICE_ID,
        "device_secret": DEVICE_SECRET,
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    response = requests.post(TOKEN_URL, json=payload, headers=headers, timeout=(10, 30))
    response.raise_for_status()

    data = response.json()
    token = data.get("token")
    if not token:
        raise ValueError(f"Token not found in response: {data}")

    return token


def parse_fill_percentage(fill_percentage: float | None) -> tuple[str, int]:
    if fill_percentage is None:
        return "N/A", 0

    fill_str = f"{fill_percentage:.2f}%"
    fill_int = int(float(fill_percentage))
    return fill_str, fill_int


def build_fixed_location_payload(
    *,
    event_timestamp_str: str,
    cover_status: str,
    material: str,
    confidence: float,
    fill_percentage: float | None,
    is_violation: bool,
) -> dict[str, Any]:
    load_estimate_str, fill_percentage_int = parse_fill_percentage(fill_percentage)

    return {
        "facility_name": FACILITY_NAME,
        "event_type": EVENT_TYPE,
        "date_time": event_timestamp_str,
        "vehicle_plate_number": VEHICLE_PLATE_NUMBER,
        "cover_status": cover_status,
        "load_estimate": load_estimate_str,
        "is_violation": bool(is_violation),
        "violation_video": "",
        "waste_composition": [
            {
                "type": material,
                "confidence": round(float(confidence), 2),
                "percentage": fill_percentage_int,
            }
        ],
        "coordinates": FIXED_COORDINATES,
    }


def send_fixed_location_event(
    *,
    token: str,
    event_timestamp_str: str,
    cover_status: str,
    material: str,
    confidence: float,
    fill_percentage: float | None,
    is_violation: bool,
) -> str:
    payload = build_fixed_location_payload(
        event_timestamp_str=event_timestamp_str,
        cover_status=cover_status,
        material=material,
        confidence=confidence,
        fill_percentage=fill_percentage,
        is_violation=is_violation,
    )

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    response = requests.post(FIXED_EVENT_URL, json=payload, headers=headers, timeout=(10, 45))
    response.raise_for_status()

    data = response.json()
    event_id = data.get("event_id")
    if not event_id:
        raise ValueError(f"event_id not found in response: {data}")

    return event_id


def get_video_duration_seconds(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()

    if fps <= 0:
        return 0

    return int(round(frame_count / fps))


def upload_event_video(
    *,
    token: str,
    event_id: str,
    video_path: str,
    captured_at: str = FIXED_CAPTURED_AT,
    storage_tier: str = FIXED_STORAGE_TIER,
) -> dict[str, Any]:
    video_file = Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    upload_url = f"{BASE_URL}/edge/events/{event_id}/media/video"
    duration_seconds = get_video_duration_seconds(str(video_file))

    headers = {
        "Authorization": f"Bearer {token}",
    }

    data = {
        "capturedAt": captured_at,
        "durationSeconds": str(duration_seconds),
        "storageTier": storage_tier,
    }

    with open(video_file, "rb") as f:
        files = {
            "file": (video_file.name, f, "video/mp4"),
        }
        response = requests.post(
            upload_url,
            headers=headers,
            data=data,
            files=files,
            timeout=(10, 90),
        )

    # normal success
    if response.ok:
        try:
            return {
                "accepted": True,
                "response": response.json(),
                "duration_seconds": duration_seconds,
            }
        except Exception:
            return {
                "accepted": True,
                "response": {"text": response.text},
                "duration_seconds": duration_seconds,
            }

    # your backend-specific temporary case
    try:
        err = response.json()
    except Exception:
        err = {"text": response.text}

    error_text = str(err.get("error", ""))
    if "Azure File Shares" in error_text and "connectionString" in error_text:
        return {
            "accepted": True,
            "response": err,
            "duration_seconds": duration_seconds,
        }

    response.raise_for_status()
    return {
        "accepted": False,
        "response": err,
        "duration_seconds": duration_seconds,
    }
