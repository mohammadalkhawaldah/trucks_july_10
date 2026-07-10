#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dahua_matcher import DahuaRecentEventBuffer, find_best_dahua_match
from src.dahua_models import DahuaEvent, load_saved_dahua_events


def event(event_id: str, when: datetime, vehicle_type: str, plate: str | None = "60-68473") -> DahuaEvent:
    return DahuaEvent(
        event_id=event_id, snapshot_time=when, plate_no=plate, vehicle_type=vehicle_type,
        vehicle_color="White", capture_direction="Obverse", event_type="TrafficJunction",
        region="JOR", plate_size="128x48", snapshot_path=Path(f"{event_id}.jpg"),
        json_path=None, raw_flat_event={}, raw_text_event="",
    )


def check(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(name)
    print(f"PASS: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay and unit-check Dahua timestamp matching")
    parser.add_argument("--dahua-dir", type=Path, default=Path("outputs/dahua_original_snapshots"))
    parser.add_argument("--pre", type=float, default=5.0)
    parser.add_argument("--post", type=float, default=10.0)
    args = parser.parse_args()
    saved = load_saved_dahua_events(args.dahua_dir)
    print(f"Loaded saved Dahua events: {len(saved)} from {args.dahua_dir}")
    base = saved[0].snapshot_time if saved else datetime.now(timezone.utc).replace(microsecond=0)

    mid = event("mid", base + timedelta(seconds=2), "MidTruck")
    match = find_best_dahua_match(base, [mid], args.pre, args.post)
    check("match inside window", match["matched"] and match["event_id"] == "mid")

    outside = event("outside", base + timedelta(seconds=args.post + 1), "Truck")
    check("no match outside window", not find_best_dahua_match(base, [outside], args.pre, args.post)["matched"])

    passenger = event("car", base, "PassengerCar")
    check("reject PassengerCar", not find_best_dahua_match(base, [passenger], args.pre, args.post)["matched"])
    check("accept MidTruck", find_best_dahua_match(base, [mid], args.pre, args.post)["matched"])

    near = event("near", base + timedelta(seconds=1), "Truck")
    far = event("far", base + timedelta(seconds=4), "HeavyTruck")
    check("pick closest event", find_best_dahua_match(base, [far, near], args.pre, args.post)["event_id"] == "near")

    check("do not reuse event", not find_best_dahua_match(base, [mid], args.pre, args.post, used_event_ids={"mid"})["matched"])
    buffer = DahuaRecentEventBuffer()
    buffer.add(mid)
    buffer.mark_used(mid)
    check("buffer marks event used", buffer.snapshot()[0].used)

    missing_plate = event("missing", base, "MicroTruck", None)
    missing_result = find_best_dahua_match(base, [missing_plate], args.pre, args.post)
    check("handle missing plate", missing_result["matched"] and missing_result["plate_no"] is None)

    with tempfile.TemporaryDirectory() as temporary:
        corrupt = Path(temporary) / "event_corrupt_record.json"
        corrupt.write_text("{not valid json", encoding="utf-8")
        check("handle corrupted JSON gracefully", load_saved_dahua_events(Path(temporary)) == [])

    if saved:
        replay = find_best_dahua_match(base, saved, args.pre, args.post, allow_passenger_car_fallback=False)
        print("Saved-event replay result:", json.dumps(replay, ensure_ascii=False))
    print("All Dahua replay matcher checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
