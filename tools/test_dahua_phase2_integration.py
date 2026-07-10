#!/usr/bin/env python3
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.api_client import DashboardApiSettings, build_dashboard_payload
from src.dahua_matcher import (
    choose_api_vehicle_plate,
    dahua_stable_event_id,
    find_best_dahua_window_match,
    is_same_dahua_rtsp_source,
)
from src.dahua_models import DahuaEvent, load_saved_dahua_events


DEFAULT = "AUH-12345"
ALLOWED = ["LargeTruck", "MidTruck", "MicroTruck"]


def make_event(event_id: str, when: datetime, vehicle_type: str, plate: str | None) -> DahuaEvent:
    return DahuaEvent(
        event_id=event_id, snapshot_time=when, plate_no=plate, vehicle_type=vehicle_type,
        vehicle_color="White", capture_direction="Obverse", event_type="TrafficJunction",
        region="JOR", plate_size="128x48", snapshot_path=Path(f"{event_id}.jpg"),
        json_path=None, raw_flat_event={}, raw_text_event="",
    )


def match(base: datetime, events: list[DahuaEvent], used: set[str] | None = None) -> dict:
    return find_best_dahua_window_match(
        base, base, base, events, 5, 10, ALLOWED, used_event_ids=used
    )


def check(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(name)
    print(f"PASS: {name}")


def api_settings() -> DashboardApiSettings:
    return DashboardApiSettings(
        token_url="", event_url="", device_id="", device_secret="", camera_id="",
        camera_area_name="", facility_name="", facility_type_name="", event_type_name="",
        violation_type_name="", default_vehicle_plate_number=DEFAULT, latitude=0, longitude=0,
        timeout_seconds=1, queue_size=1, failed_dir=Path("unused"), dry_run_dir=Path("unused"),
    )


def main() -> int:
    base = datetime(2026, 7, 5, 18, 54, 51, tzinfo=timezone.utc)

    for vehicle_type in ALLOWED:
        check(f"accept exact {vehicle_type}", match(base, [make_event(vehicle_type, base, vehicle_type, "5065496")])["matched"])
    for vehicle_type in ["PassengerCar", "NormalCar", "Truck", "HeavyTruck", "Pickup", "Oversize", "Unknown", "", None]:
        result = match(base, [make_event(str(vehicle_type), base, vehicle_type, "5065496")])
        check(f"reject vehicle type {vehicle_type!r}", not result["matched"])

    real_plate_match = match(base, [make_event("real", base, "LargeTruck", "5065496")])
    check("live matched real plate", choose_api_vehicle_plate(DEFAULT, real_plate_match, True, True, True) == "5065496")
    unknown_match = match(base, [make_event("unknown", base, "LargeTruck", "Unknown")])
    check("live matched Unknown plate", unknown_match["matched"] and choose_api_vehicle_plate(DEFAULT, unknown_match, True, True, True) == "Unknown")
    check("recorded video keeps default", choose_api_vehicle_plate(DEFAULT, real_plate_match, True, True, False) == DEFAULT)

    for plate in [None, "", " ", "NULL", "null", "N/A", "n/a", "-", "--"]:
        result = match(base, [make_event(f"missing-{plate}", base, "LargeTruck", plate)])
        check(f"missing plate {plate!r} keeps default", not result["matched"] and choose_api_vehicle_plate(DEFAULT, result, True, True, True) == DEFAULT)

    check("window boundary -5 accepted", match(base, [make_event("minus5", base - timedelta(seconds=5), "LargeTruck", "1")])["matched"])
    check("window boundary +10 accepted", match(base, [make_event("plus10", base + timedelta(seconds=10), "LargeTruck", "2")])["matched"])
    near = make_event("near", base + timedelta(seconds=1), "LargeTruck", "111")
    far = make_event("far", base + timedelta(seconds=4), "MidTruck", "222")
    check("closest candidate selected", match(base, [far, near])["event"].event_id == "near")

    first = match(base, [near])
    used = {first["stable_id"]}
    check("same Dahua event not reused", not match(base, [near], used)["matched"])
    check("two trucks one event only first matched", first["matched"] and not match(base, [near], used)["matched"])
    second_event = make_event("second", base + timedelta(seconds=3), "MicroTruck", "333")
    second = match(base + timedelta(seconds=3), [near, second_event], used)
    check("two trucks two events get unused closest", second["matched"] and second["event"].event_id == "second")

    check("same Dahua RTSP accepted", is_same_dahua_rtsp_source("rtsp://admin:x@192.168.1.108/live", "192.168.1.108"))
    check("different RTSP IP rejected", not is_same_dahua_rtsp_source("rtsp://192.168.1.109/live", "192.168.1.108"))
    check("MP4 input rejected", not is_same_dahua_rtsp_source("/tmp/video.mp4", "192.168.1.108"))
    check("use-plate disabled keeps default", choose_api_vehicle_plate(DEFAULT, real_plate_match, True, False, True) == DEFAULT)

    settings = api_settings()
    default_payload = build_dashboard_payload({"event_id": 1}, settings)
    override_payload = build_dashboard_payload({"event_id": 2, "api_vehicle_plate_number": "5065496"}, settings)
    unknown_payload = build_dashboard_payload({"event_id": 3, "api_vehicle_plate_number": "Unknown"}, settings)
    check("API payload defaults to AUH-12345", default_payload["vehicle_plate_number"] == DEFAULT)
    check("API payload uses per-event plate", override_payload["vehicle_plate_number"] == "5065496")
    check("API payload preserves matched Unknown", unknown_payload["vehicle_plate_number"] == "Unknown")

    saved = load_saved_dahua_events(PROJECT_ROOT / "outputs/dahua_original_snapshots")
    real = next((event for event in saved if event.plate_no == "5065496" and event.vehicle_type == "LargeTruck"), None)
    check("real saved 5065496/LargeTruck parsed", real is not None)
    if real is not None:
        real_result = match(real.snapshot_time, [real])
        check("real saved event matched", real_result["matched"] and real_result["plate_no"] == "5065496")

    fingerprint_event = make_event("temporary", base, "LargeTruck", "1")
    fingerprint_event = DahuaEvent(**{**fingerprint_event.__dict__, "event_id": None, "snapshot_path": None, "json_path": None})
    check("stable fallback fingerprint generated", dahua_stable_event_id(fingerprint_event).startswith("fingerprint:"))
    check("configured default unchanged", config.API_DEFAULT_VEHICLE_PLATE_NUMBER == DEFAULT)
    print("All Dahua Phase 2 integration checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
