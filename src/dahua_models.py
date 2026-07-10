from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DahuaEvent:
    event_id: str | None
    snapshot_time: datetime
    plate_no: str | None
    vehicle_type: str | None
    vehicle_color: str | None
    capture_direction: str | None
    event_type: str | None
    region: str | None
    plate_size: str | None
    snapshot_path: Path | None
    json_path: Path | None
    raw_flat_event: dict
    raw_text_event: str
    used: bool = False


def clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in {"", "null", "none", "n/a"} else text


def parse_time(value: Any) -> datetime:
    text = clean(value)
    if text is None:
        return datetime.now(timezone.utc)
    try:
        numeric = float(text)
        if numeric >= 1_000_000_000_000:
            numeric /= 1000.0
        if numeric > 1_000_000_000:
            return datetime.fromtimestamp(numeric, tz=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        pass
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        parsed = None
        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y/%m/%d %H:%M:%S.%f",
        ):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            raise ValueError(f"Unsupported Dahua timestamp: {text!r}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def extract_json_after_data(raw_text: str) -> dict | None:
    marker = raw_text.find("data=")
    if marker < 0:
        return None
    text = raw_text[marker + 5:]
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text[start:], start=start):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
        elif char == '"':
            in_string = not in_string
        elif not in_string:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:index + 1])
                        return value if isinstance(value, dict) else None
                    except json.JSONDecodeError:
                        return None
    return None


def flatten_json(obj: Any, prefix: str = "") -> dict[str, Any]:
    output: dict[str, Any] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            output.update(flatten_json(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            output.update(flatten_json(value, f"{prefix}[{index}]"))
    elif prefix:
        output[prefix] = clean(obj)
    return output


def parse_metadata_text(text: str) -> tuple[dict[str, Any], dict | None]:
    flat: dict[str, Any] = {}
    before_data = text.split("data=", 1)[0]
    for part in before_data.replace("\r", ";").replace("\n", ";").split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            flat.setdefault(key.strip(), clean(value))
    raw_json = extract_json_after_data(text)
    if raw_json:
        flat.update(flatten_json(raw_json))
    for line in text.replace("\r", "\n").split("\n"):
        line = line.strip()
        if "=" in line and line.lower() not in {"heartbeat", "keepalive"}:
            key, value = line.split("=", 1)
            flat.setdefault(key.strip(), clean(value))
    return flat, raw_json


def _key_matches(key: str, suffix: str) -> bool:
    return key == suffix or key.endswith("." + suffix) or key.endswith("]" + "." + suffix)


def find_by_suffix(flat: dict, suffixes: list[str]) -> Any:
    for suffix in suffixes:
        for key, value in flat.items():
            if value is not None and _key_matches(str(key), suffix):
                return value
    return None


def find_best_non_unknown(flat: dict, suffixes: list[str]) -> Any:
    unknown = None
    for suffix in suffixes:
        for key, value in flat.items():
            if value is None or not (_key_matches(str(key), suffix) or str(key).endswith(suffix)):
                continue
            if str(value).strip().lower() not in {"", "unknown", "unknow", "null", "none", "n/a"}:
                return value
            unknown = value if unknown is None else unknown
    return unknown


def build_plate_size(flat: dict) -> str | None:
    explicit = find_by_suffix(flat, [
        "PlateSize", "PlateSizeRatio", "PlateSizeInfo", "PlateBoundingBox",
        "BoundingBox", "PlateRect", "PlatePosition",
    ])
    if explicit is not None:
        return str(explicit)
    left = find_by_suffix(flat, ["PlateRect.Left", "PlateRect.left", "PlateRect[0]", "PlatePosition.Left"])
    top = find_by_suffix(flat, ["PlateRect.Top", "PlateRect.top", "PlateRect[1]", "PlatePosition.Top"])
    right = find_by_suffix(flat, ["PlateRect.Right", "PlateRect.right", "PlateRect[2]", "PlatePosition.Right"])
    bottom = find_by_suffix(flat, ["PlateRect.Bottom", "PlateRect.bottom", "PlateRect[3]", "PlatePosition.Bottom"])
    try:
        if None not in (left, top, right, bottom):
            width, height = abs(int(float(right)) - int(float(left))), abs(int(float(bottom)) - int(float(top)))
            if width and height:
                return f"{width}x{height}"
    except (TypeError, ValueError):
        pass
    width = find_by_suffix(flat, ["PlateWidth", "PlateSize.Width", "PlateRect.Width"])
    height = find_by_suffix(flat, ["PlateHeight", "PlateSize.Height", "PlateRect.Height"])
    return f"{width}x{height}" if width is not None and height is not None else None


def normalize_dahua_event(
    text_event: str,
    snapshot_path: Path | None = None,
    json_path: Path | None = None,
    event_id: str | None = None,
) -> DahuaEvent | None:
    flat, _ = parse_metadata_text(text_event)
    if not flat:
        return None
    vehicle_color = find_by_suffix(flat, ["VehicleColor", "VehicleColour", "CarColor"])
    vehicle_type = find_best_non_unknown(flat, [
        "TrafficCar.Category", "Vehicle.Category", "Category", "TrafficCar.VehicleType",
        "VehicleType", "VehicleTypeByFunc", "VehicleTypeInTollStation", "TrafficCar.CarType",
        "CarType", "Vehicle.ObjectType", "VehicleCategory", "VehicleSubType", "VehicleSize",
    ])
    raw_time = find_by_suffix(flat, ["RealUTC", "UTC", "SnapTime", "DetectTime", "Time", "DateTime", "PTS", "EventTime"])
    object_id = find_by_suffix(flat, ["ObjectID", "ObjectId", "EventID", "EventId"])
    return DahuaEvent(
        event_id=clean(event_id or object_id),
        snapshot_time=parse_time(raw_time),
        plate_no=clean(find_by_suffix(flat, ["PlateNumber", "PlateNo", "PlateText", "OriginalPlateNumber", "LicensePlate", "License"])),
        vehicle_type=clean(vehicle_type),
        vehicle_color=clean(vehicle_color),
        capture_direction=clean(find_by_suffix(flat, ["JunctionDirection", "CaptureDirection", "VehicleDirection", "Direction"])),
        event_type=clean(find_by_suffix(flat, ["EventBaseInfo.Code", "Code", "EventType", "Name", "Type"])),
        region=clean(find_by_suffix(flat, ["Country", "Region", "Province", "Nationality", "PlateCountry", "CountryCode"])),
        plate_size=build_plate_size(flat),
        snapshot_path=Path(snapshot_path) if snapshot_path else None,
        json_path=Path(json_path) if json_path else None,
        raw_flat_event=dict(flat),
        raw_text_event=text_event,
    )


def _event_from_saved_record(record: dict, json_path: Path) -> DahuaEvent:
    download = record.get("download") if isinstance(record.get("download"), dict) else {}
    raw_flat = record.get("raw_flat_event") if isinstance(record.get("raw_flat_event"), dict) else {}
    raw_text = str(record.get("raw_text_event") or "")
    event_id = clean(record.get("event_id") or record.get("no")) or json_path.stem
    return DahuaEvent(
        event_id=event_id,
        snapshot_time=parse_time(record.get("snapshot_time")),
        plate_no=clean(record.get("plate_no")),
        vehicle_type=clean(record.get("vehicle_type")),
        vehicle_color=clean(record.get("vehicle_color")),
        capture_direction=clean(record.get("capture_direction")),
        event_type=clean(record.get("event_type")),
        region=clean(record.get("region")),
        plate_size=clean(record.get("plate_size")),
        snapshot_path=Path(download["snapshot"]) if download.get("snapshot") else None,
        json_path=json_path,
        raw_flat_event=raw_flat,
        raw_text_event=raw_text,
        used=bool(record.get("used", False)),
    )


def load_saved_dahua_events(directory: Path) -> list[DahuaEvent]:
    events: list[DahuaEvent] = []
    if not directory.exists():
        return events
    for path in sorted(directory.glob("*_record.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(record, dict):
                events.append(_event_from_saved_record(record, path))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return events
