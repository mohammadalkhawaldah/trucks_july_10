#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dahua_listener import DahuaSnapshotListener


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Dahua original event snapshot listener")
    parser.add_argument("--ip", default=os.getenv("DAHUA_IP", "192.168.1.108"))
    parser.add_argument("--port", type=int, default=int(os.getenv("DAHUA_PORT", "80")))
    parser.add_argument("--user", default=os.getenv("DAHUA_USER", "admin"))
    parser.add_argument("--password", default=os.getenv("DAHUA_PASS"))
    parser.add_argument("--channel", type=int, default=int(os.getenv("DAHUA_CHANNEL", "1")))
    parser.add_argument("--events", default=os.getenv("DAHUA_SNAP_EVENTS", "TrafficJunction"))
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("DAHUA_OUTPUT", "outputs/dahua_original_snapshots")))
    args = parser.parse_args()
    if not args.password:
        parser.error("Dahua password is required via DAHUA_PASS or --password")
    listener = DahuaSnapshotListener(
        ip=args.ip, port=args.port, user=args.user, password=args.password,
        channel=args.channel, events=args.events, output_dir=args.output_dir,
    )
    try:
        listener.listen_forever()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        listener.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
