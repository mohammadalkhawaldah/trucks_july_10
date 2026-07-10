from __future__ import annotations

import glob
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from src.camera_health import check_tcp_endpoint

try:
    import psutil
except ImportError:  # Optional: procfs fallbacks are provided below.
    psutil = None


def _round_optional(value: Any) -> float | None:
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None


def _proc_cpu_sample() -> tuple[int, int]:
    values = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
    ticks = [int(value) for value in values]
    idle = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)
    return sum(ticks), idle


def collect_cpu_usage() -> float | None:
    try:
        if psutil is not None:
            return _round_optional(psutil.cpu_percent(interval=0.2))
        total1, idle1 = _proc_cpu_sample()
        time.sleep(0.2)
        total2, idle2 = _proc_cpu_sample()
        total_delta = total2 - total1
        if total_delta <= 0:
            return None
        return _round_optional(100.0 * (1.0 - ((idle2 - idle1) / total_delta)))
    except Exception:
        return None


def collect_ram_usage() -> float | None:
    try:
        if psutil is not None:
            return _round_optional(psutil.virtual_memory().percent)
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, raw = line.split(":", 1)
            info[key] = int(raw.strip().split()[0])
        total = info.get("MemTotal", 0)
        available = info.get("MemAvailable", 0)
        if total <= 0:
            return None
        return _round_optional(100.0 * (total - available) / total)
    except Exception:
        return None


def collect_disk_usage(path: str) -> float | None:
    try:
        usage = shutil.disk_usage(path)
        return _round_optional(100.0 * usage.used / usage.total) if usage.total else None
    except Exception:
        return None


def collect_gpu_usage() -> float | None:
    try:
        result = subprocess.run(
            ["timeout", "2s", "tegrastats", "--interval", "1000"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        output = f"{result.stdout}\n{result.stderr}"
        match = re.search(r"GR3D_FREQ\s+(\d+(?:\.\d+)?)%", output)
        return _round_optional(match.group(1)) if match else None
    except Exception:
        return None


def collect_temperatures() -> tuple[float | None, float | None, float | None]:
    cpu_values: list[float] = []
    gpu_values: list[float] = []
    all_values: list[float] = []
    for type_file_name in glob.glob("/sys/class/thermal/thermal_zone*/type"):
        try:
            type_file = Path(type_file_name)
            zone_type = type_file.read_text(encoding="utf-8").strip().lower()
            raw = float((type_file.parent / "temp").read_text(encoding="utf-8").strip())
            value = raw / 1000.0 if abs(raw) > 1000 else raw
            value = round(value, 2)
            all_values.append(value)
            if "cpu" in zone_type:
                cpu_values.append(value)
            if "gpu" in zone_type:
                gpu_values.append(value)
        except Exception:
            continue
    return (
        max(cpu_values) if cpu_values else None,
        max(gpu_values) if gpu_values else None,
        max(all_values) if all_values else None,
    )


def check_internet_status() -> bool:
    try:
        with socket.create_connection(("wd.ead.ae", 443), timeout=3.0):
            return True
    except OSError:
        return False


def collect_service_state(service_name: str) -> tuple[str, str]:
    name = str(service_name or "").strip()
    if not name:
        return "service_up", "active"
    try:
        result = subprocess.run(
            ["systemctl", "is-active", name],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        status = (result.stdout or result.stderr or "unknown").strip().splitlines()[0][:100]
        return ("service_up", "active") if status == "active" else ("service_down", status)
    except Exception:
        return "service_down", "unknown"


def build_device_health_payload(
    config,
    camera_health_state=None,
    is_live_camera_input: bool = False,
    camera_ip: str | None = None,
) -> dict[str, Any]:
    if config.API_HEALTH_DYNAMIC_SERVICE_STATUS_ENABLED:
        device_status, service_status = collect_service_state(config.API_HEALTH_SERVICE_NAME)
    else:
        device_status = str(config.API_HEALTH_DEVICE_STATUS)
        service_status = str(config.API_HEALTH_SERVICE_STATUS)
    if is_live_camera_input and camera_health_state is not None:
        resolved_ip = str(camera_ip or config.API_CAMERA_IP)
        camera_health_state.update_connectivity(
            check_tcp_endpoint(resolved_ip, 80),
            check_tcp_endpoint(resolved_ip, 554),
        )
        camera = camera_health_state.snapshot()
        local_camera_network_status = (
            camera.get("camera_network") == "Reachable" and camera.get("rtsp_port") == "Reachable"
        )
    elif is_live_camera_input:
        local_camera_network_status = bool(config.API_HEALTH_LOCAL_CAMERA_NETWORK_STATUS)
    else:
        local_camera_network_status = False
    cpu_temp, gpu_temp, max_temp = collect_temperatures()
    return {
        "device_id": config.API_DEVICE_ID,
        "device_status": device_status,
        "cpu_usage_percent": collect_cpu_usage(),
        "ram_usage_percent": collect_ram_usage(),
        "gpu_usage_percentage": collect_gpu_usage(),
        "temperature_cpu_c": cpu_temp,
        "temperature_gpu_c": gpu_temp,
        "temperature_max_c": max_temp,
        "disk_usage_percent": collect_disk_usage(config.API_HEALTH_DISK_PATH),
        "service_status": service_status,
        "internet_status": check_internet_status(),
        "local_camera_network_status": local_camera_network_status,
    }
