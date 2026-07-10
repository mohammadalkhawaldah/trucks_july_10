from __future__ import annotations

import json
import hashlib
import threading
from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from src.dahua_models import DahuaEvent


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _normalized_type(event: DahuaEvent) -> str:
    return "".join(ch for ch in str(event.vehicle_type or "").lower() if ch.isalnum())


def is_truck_like_dahua_event(event: DahuaEvent) -> bool:
    value = _normalized_type(event)
    return value in {"truck", "midtruck", "microtruck", "heavytruck", "pickup", "trucklike"}


def _is_passenger(event: DahuaEvent) -> bool:
    return _normalized_type(event) in {"passengercar", "normalcar"}


class DahuaRecentEventBuffer:
    def __init__(self, retention_seconds: float = 120.0) -> None:
        self.retention_seconds = max(1.0, float(retention_seconds))
        self._events: deque[DahuaEvent] = deque()
        self._lock = threading.Lock()

    def add(self, event: DahuaEvent) -> None:
        with self._lock:
            self._events.append(event)

    def snapshot(self) -> list[DahuaEvent]:
        with self._lock:
            return list(self._events)

    def prune(self, now_utc: datetime) -> None:
        cutoff = _utc(now_utc) - timedelta(seconds=self.retention_seconds)
        with self._lock:
            self._events = deque(event for event in self._events if _utc(event.snapshot_time) >= cutoff)

    def mark_used(self, event: DahuaEvent) -> None:
        with self._lock:
            for index, current in enumerate(self._events):
                same_id = event.event_id is not None and current.event_id == event.event_id
                if current is event or same_id:
                    self._events[index] = replace(current, used=True)


def find_best_dahua_match(
    pipeline_event_time_utc: datetime,
    recent_dahua_events: list[DahuaEvent],
    pre_seconds: float = 5.0,
    post_seconds: float = 10.0,
    allow_passenger_car_fallback: bool = False,
    used_event_ids: set[str] | None = None,
) -> dict:
    pipeline_time = _utc(pipeline_event_time_utc)
    used_ids = used_event_ids or set()
    candidates: list[tuple[int, float, float, DahuaEvent]] = []
    for event in recent_dahua_events:
        if event.used or (event.event_id is not None and event.event_id in used_ids):
            continue
        delta = (_utc(event.snapshot_time) - pipeline_time).total_seconds()
        if delta < -abs(float(pre_seconds)) or delta > abs(float(post_seconds)):
            continue
        if _is_passenger(event):
            if not allow_passenger_car_fallback:
                continue
            rank = 2
        else:
            rank = 0 if is_truck_like_dahua_event(event) else 1
        candidates.append((rank, abs(delta), delta, event))
    if not candidates:
        return {"matched": False, "reason": "no_event_in_window"}
    _, _, delta, event = min(candidates, key=lambda item: (item[0], item[1]))
    return {
        "matched": True,
        "event_id": event.event_id,
        "plate_no": event.plate_no,
        "vehicle_type": event.vehicle_type,
        "snapshot_time": _utc(event.snapshot_time).isoformat(),
        "snapshot_path": str(event.snapshot_path) if event.snapshot_path else None,
        "delta_seconds": delta,
    }


def append_combined_debug_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":")) + "\n")


def is_same_dahua_rtsp_source(video_path: Path | str, dahua_ip: str) -> bool:
    try:
        parsed = urlparse(str(video_path).strip())
        return parsed.scheme.lower() in {"rtsp", "rtsps"} and parsed.hostname == str(dahua_ip).strip()
    except (TypeError, ValueError):
        return False


def is_valid_live_dahua_plate(value) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    return bool(text) and text.lower() not in {"null", "n/a", "-", "--"}


def dahua_stable_event_id(event: DahuaEvent) -> str:
    if event.event_id:
        return f"event_id:{event.event_id}"
    if event.snapshot_path:
        return f"snapshot:{event.snapshot_path}"
    if event.json_path:
        return f"json:{event.json_path}"
    raw = "|".join((
        _utc(event.snapshot_time).isoformat(),
        str(event.plate_no or ""),
        str(event.vehicle_type or ""),
    ))
    return "fingerprint:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def find_best_dahua_window_match(
    first_seen_time_utc: datetime,
    last_seen_time_utc: datetime,
    finalize_time_utc: datetime,
    recent_dahua_events: list[DahuaEvent],
    pre_seconds: float = 5.0,
    post_seconds: float = 10.0,
    allowed_vehicle_types: list[str] | tuple[str, ...] | set[str] = ("LargeTruck", "MidTruck", "MicroTruck"),
    used_event_ids: set[str] | None = None,
) -> dict:
    first_seen = _utc(first_seen_time_utc)
    last_seen = _utc(last_seen_time_utc)
    finalized = _utc(finalize_time_utc)
    representative = first_seen + ((last_seen - first_seen) / 2)
    window_start = first_seen - timedelta(seconds=abs(float(pre_seconds)))
    window_end = finalized + timedelta(seconds=abs(float(post_seconds)))
    allowed = set(allowed_vehicle_types)
    used = used_event_ids or set()
    diagnostics: list[dict] = []
    candidates: list[tuple[float, float, DahuaEvent, str]] = []
    for event in recent_dahua_events:
        stable_id = dahua_stable_event_id(event)
        snapshot_time = _utc(event.snapshot_time)
        delta = (snapshot_time - representative).total_seconds()
        inside = window_start <= snapshot_time <= window_end
        already_used = event.used or stable_id in used
        diagnostic = {
            "plate_no": event.plate_no,
            "vehicle_type": event.vehicle_type,
            "snapshot_time": snapshot_time.isoformat(),
            "delta_seconds": delta,
            "inside_window": inside,
            "already_used": already_used,
            "stable_id": stable_id,
            "rejection_reason": None,
        }
        if already_used:
            diagnostic["rejection_reason"] = "already_used"
        elif not inside:
            diagnostic["rejection_reason"] = "outside_window"
        elif event.vehicle_type not in allowed:
            diagnostic["rejection_reason"] = "vehicle_type_not_allowed"
        elif not is_valid_live_dahua_plate(event.plate_no):
            diagnostic["rejection_reason"] = "missing_plate"
        else:
            candidates.append((abs(delta), delta, event, stable_id))
        diagnostics.append(diagnostic)
    if not candidates:
        reasons = [item["rejection_reason"] for item in diagnostics if item["rejection_reason"]]
        reason = reasons[0] if len(diagnostics) == 1 and reasons else "no_valid_dahua_event"
        return {
            "matched": False,
            "reason": reason,
            "representative_time": representative.isoformat(),
            "diagnostics": diagnostics,
        }
    _, delta, event, stable_id = min(candidates, key=lambda item: item[0])
    return {
        "matched": True,
        "reason": "matched",
        "stable_id": stable_id,
        "event": event,
        "plate_no": event.plate_no,
        "vehicle_type": event.vehicle_type,
        "vehicle_color": event.vehicle_color,
        "snapshot_time": _utc(event.snapshot_time).isoformat(),
        "snapshot_path": str(event.snapshot_path) if event.snapshot_path else None,
        "delta_seconds": delta,
        "representative_time": representative.isoformat(),
        "diagnostics": diagnostics,
    }


def choose_api_vehicle_plate(
    default_plate: str,
    match: dict,
    dahua_enabled: bool,
    use_plate_in_api: bool,
    input_eligible: bool,
) -> str:
    if not (dahua_enabled and use_plate_in_api and input_eligible and match.get("matched")):
        return default_plate
    plate = match.get("plate_no")
    return str(plate).strip() if is_valid_live_dahua_plate(plate) else default_plate
