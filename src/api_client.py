from __future__ import annotations

import json
import math
import queue
import re
import shlex
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
import cv2

from src import config
from src.device_health import build_device_health_payload
from src.camera_health import build_camera_health_payload


class VideoTooLargeError(ValueError):
    def __init__(self, size_bytes: int, hard_limit_bytes: int) -> None:
        self.size_bytes = int(size_bytes)
        self.hard_limit_bytes = int(hard_limit_bytes)
        super().__init__(f"video_size_guard: {self.size_bytes} >= {self.hard_limit_bytes}")


@dataclass(frozen=True)
class DashboardApiSettings:
    token_url: str
    event_url: str
    device_id: str
    device_secret: str
    camera_id: str
    camera_area_name: str
    facility_name: str
    facility_type_name: str
    event_type_name: str
    violation_type_name: str
    default_vehicle_plate_number: str
    latitude: float
    longitude: float
    timeout_seconds: float
    queue_size: int
    failed_dir: Path
    dry_run_dir: Path
    event_timezone: str = "Asia/Amman"
    cover_status_fallback: str = "Irregular"
    waste_type_fallback: str = "Unknown"
    upload_violation_video: bool = True
    media_video_url_template: str = "https://wd.ead.ae/edge/events/{event_id}/media/video?file"
    media_storage_tier: str = "HOT"
    media_wait_timeout_seconds: float = 120.0
    media_poll_seconds: float = 0.5
    media_failed_dir: Path = Path("outputs/api_media_failed")
    media_dry_run_dir: Path = Path("outputs/api_media_dry_run")
    media_fallback_duration_seconds: float = 12.0
    media_upload_variant: str = "standard"
    health_url: str = "https://wd.ead.ae/edge/devices/health"
    health_body_variant: str = "json"
    health_enabled: bool = False
    health_interval_seconds: float = 60.0
    health_debug: bool = False
    is_live_camera_input: bool = False
    camera_health_url: str = "https://wd.ead.ae/edge/cameras/health"
    camera_health_enabled: bool = False
    camera_health_interval_seconds: float = 60.0
    camera_health_debug: bool = False
    camera_code: str = "cam_001"
    camera_type: str = "standard"
    camera_ip: str = "192.168.1.108"


@dataclass
class DashboardApiJob:
    event_id: int
    track_id: int
    payload: dict[str, Any]
    video_path: Path | None = None
    video_json_path: Path | None = None


def normalize_cover_status_for_api(raw_cover_status: Any, fallback: str = "Irregular") -> str:
    value = str(raw_cover_status or "").strip().lower().replace("_", " ")
    if "uncovered" in value or "partial" in value:
        return "Uncovered or partial"
    if "irregular" in value:
        return "Irregular"
    if "regular" in value:
        return "Regular"
    return fallback if fallback in {"Uncovered or partial", "Irregular", "Regular"} else "Irregular"


def normalize_violation_status_for_api(event: dict[str, Any]) -> str:
    display = str(event.get("violation_display", "")).strip().lower().replace(" ", "_")
    if display == "under_investigation" or "investigation" in display:
        return "Under investigation"
    if event.get("violation") is True:
        return "Confirmed violation"
    return "Under investigation"


def normalize_waste_type_for_api(raw_label: Any, fallback: str = "Unknown") -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(raw_label or "").lower()).strip()
    mapping = {
        "barrales": "Barrales",
        "concreate block": "Concreate Block",
        "concrete block": "Concreate Block",
        "empty": "Empty",
        "sand": "Sand",
        "tires": "Tires",
        "tire": "Tires",
        "unknown": "Unknown",
        "wood": "Wood",
        "no load detected": "No load detected",
        "sand like": "Sand_like",
        "demolition concrete like": "Demolition_Concrete_like",
        "scrap metal": "Scrap_Metal_like",
        "scrap metal like": "Scrap_Metal_like",
    }
    return mapping.get(normalized, fallback)


def _confidence_fraction(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(confidence):
        return 0.0
    if confidence > 1.0:
        confidence /= 100.0
    return max(0.0, min(1.0, confidence))


def format_optional_float(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError, OverflowError):
        return ""


def _parse_api_datetime(value: Any) -> datetime:
    text = str(value).strip().replace("Z", "+00:00")
    # .NET-style timestamps may contain seven fractional digits; Python 3.10
    # accepts microseconds (six), so trim only the excess precision.
    text = re.sub(r"(\.\d{6})\d+(?=[+-]\d{2}:\d{2}$)", r"\1", text)
    return datetime.fromisoformat(text)


def _parse_load_estimate(value: Any) -> float:
    text = str(value or "").strip().lower()
    if text in {"", "n/a", "na", "none", "null", "unknown"}:
        return 0.0
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return 0.0
    return max(0.0, float(match.group(0)))


def _event_datetime_utc(event: dict[str, Any], timezone_name: str) -> str:
    raw = event.get("timestamp") or event.get("date_time") or event.get("created_at")
    parsed: datetime | None = None
    if isinstance(raw, datetime):
        parsed = raw
    elif raw:
        text = str(raw).strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
    if parsed is None:
        parsed = datetime.now(ZoneInfo(timezone_name))
    elif parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pipeline_cover_status(event: dict[str, Any]) -> str:
    coverage = event.get("coverage")
    shape = event.get("shape")
    if not isinstance(coverage, dict):
        return str(event.get("cover_status") or event.get("result_summary") or "")
    if not bool(coverage.get("is_fully_covered", False)):
        return "uncovered_or_partial"
    if isinstance(shape, dict) and bool(shape.get("is_irregular", False)):
        return "covered_irregular"
    if isinstance(shape, dict):
        return "covered_regular"
    return str(event.get("result_summary") or "")


def _waste_composition(event: dict[str, Any], fallback: str) -> list[dict[str, Any]]:
    segmentation = event.get("segmentation")
    if isinstance(segmentation, dict):
        labels = segmentation.get("labels") or []
        confs = segmentation.get("confs") or []
        candidates = []
        for idx, label in enumerate(labels):
            conf = confs[idx] if idx < len(confs) else segmentation.get("dominant_conf", 0.0)
            candidates.append((str(label), _confidence_fraction(conf)))
        if not candidates and segmentation.get("dominant_label"):
            candidates.append((str(segmentation["dominant_label"]), _confidence_fraction(segmentation.get("dominant_conf"))))
        if candidates:
            label, confidence = max(candidates, key=lambda item: item[1])
            normalized = normalize_waste_type_for_api(label, fallback)
            if normalized == "No load detected" and confidence == 0.0:
                confidence = 1.0
            return [{"waste_type_name": normalized, "confidence": confidence}]

    irregular = event.get("irregular_type")
    if isinstance(irregular, dict):
        top2 = irregular.get("phase4_top2")
        if isinstance(top2, list) and top2:
            best = max(
                top2,
                key=lambda item: _confidence_fraction(item.get("probability", item.get("percentage", 0.0))),
            )
            confidence = _confidence_fraction(best.get("probability", best.get("percentage", 0.0)))
            return [{
                "waste_type_name": normalize_waste_type_for_api(best.get("label"), fallback),
                "confidence": confidence,
            }]
        label = irregular.get("pred_label") or irregular.get("irregular_type")
        if label:
            return [{
                "waste_type_name": normalize_waste_type_for_api(label, fallback),
                "confidence": _confidence_fraction(irregular.get("pred_conf", 0.0)),
            }]

    return [{"waste_type_name": normalize_waste_type_for_api(fallback, "Unknown"), "confidence": 0.0}]


def build_dashboard_payload(event: dict[str, Any], settings: DashboardApiSettings) -> dict[str, Any]:
    cover_raw = _pipeline_cover_status(event)
    cover_status = normalize_cover_status_for_api(cover_raw, settings.cover_status_fallback)
    violation_status = normalize_violation_status_for_api(event)
    waste_composition = _waste_composition(event, settings.waste_type_fallback)
    if cover_status in {"Irregular", "Regular"}:
        for item in waste_composition:
            item["confidence"] = 0.0
    artifacts = event.get("artifacts") if isinstance(event.get("artifacts"), dict) else {}
    report_parts = [
        f"TRUCK_ID={event.get('event_id')}",
        f"COVER_STATUS={event.get('result_summary') or cover_raw}",
        f"SIZE={event.get('size', 'n/a')}",
        f"VIOLATION={event.get('violation_display', violation_status)}",
    ]
    irregular = event.get("irregular_type")
    if isinstance(irregular, dict) and isinstance(irregular.get("phase4_top2"), list):
        phase4_text = ", ".join(
            f"{item.get('label', 'unknown')}={_confidence_fraction(item.get('probability', item.get('percentage', 0.0))) * 100.0:.2f}%"
            for item in irregular["phase4_top2"][:2]
        )
        if phase4_text:
            report_parts.append(f"PHASE4={phase4_text}")
    segmentation = event.get("segmentation")
    if isinstance(segmentation, dict) and segmentation.get("labels"):
        report_parts.append(f"PHASE5={'|'.join(str(x) for x in segmentation['labels'])}")
    if artifacts.get("violation_clip"):
        report_parts.append(f"VIOLATION_CLIP={artifacts['violation_clip']}")
    report = (
        "Unknown Load"
        if event.get("event_source") == "direct_machinery_detection"
        else " | ".join(report_parts)
    )

    selected_plate = event.get("api_vehicle_plate_number") or settings.default_vehicle_plate_number
    return {
        "camera_id": settings.camera_id,
        "camera_area_name": settings.camera_area_name,
        "facility_name": settings.facility_name,
        "facility_type_name": settings.facility_type_name,
        "event_type_name": settings.event_type_name,
        "date_time": _event_datetime_utc(event, settings.event_timezone),
        "vehicle_plate_number": selected_plate,
        "load_estimate": _parse_load_estimate(event.get("size")),
        "violation_type_name": settings.violation_type_name,
        "violation_status_name": violation_status,
        "cover_status_name": cover_status,
        "waste_composition": waste_composition,
        "coordinates": {"latitude": settings.latitude, "longitude": settings.longitude},
        "report": report,
    }


class DashboardApiSender:
    def __init__(
        self,
        settings: DashboardApiSettings,
        logger,
        dry_run: bool = False,
        debug: bool = False,
        debug_show_token: bool = False,
        health_config=None,
        camera_health_state=None,
    ) -> None:
        self.settings = settings
        self.logger = logger
        self.dry_run = bool(dry_run)
        self.debug = bool(debug)
        self.debug_show_token = bool(debug_show_token)
        self.health_config = health_config
        self.camera_health_state = camera_health_state
        self.jobs: queue.Queue = queue.Queue(maxsize=max(1, int(settings.queue_size)))
        self.thread: threading.Thread | None = None
        self.health_thread: threading.Thread | None = None
        self.camera_health_thread: threading.Thread | None = None
        self.health_stop_event = threading.Event()
        self.session: requests.Session | None = None
        self.health_session: requests.Session | None = None
        self.camera_health_session: requests.Session | None = None
        self.token_lock = threading.Lock()
        self.token: str | None = None
        self.token_expires_at: datetime | None = None
        self.started = False
        self.last_media_prepared_metadata: dict[str, Any] = {}

    def start(self) -> "DashboardApiSender":
        if not self.started:
            self.thread = threading.Thread(target=self._worker, name="dashboard-api-sender", daemon=True)
            self.thread.start()
            self.started = True
            self.logger.info("Dashboard API sender started%s", " (dry-run)" if self.dry_run else "")
            if self.dry_run:
                self.logger.info("Dry-run mode: token API and fixed location event API will NOT be called.")
            elif self.debug_show_token:
                self.logger.warning("api-debug-show-token is enabled; token will be printed.")
            if self.settings.health_enabled and not self.dry_run and self.health_config is not None:
                self.health_stop_event.clear()
                self.health_thread = threading.Thread(
                    target=self._health_worker,
                    name="dashboard-device-health",
                    daemon=True,
                )
                self.health_thread.start()
                self.logger.info(
                    "DASHBOARD DEVICE HEALTH WORKER STARTED interval=%gs",
                    self.settings.health_interval_seconds,
                )
            if (
                self.settings.camera_health_enabled
                and self.settings.is_live_camera_input
                and not self.dry_run
                and self.health_config is not None
                and self.camera_health_state is not None
            ):
                self.health_stop_event.clear()
                self.camera_health_thread = threading.Thread(
                    target=self._camera_health_worker,
                    name="dashboard-camera-health",
                    daemon=True,
                )
                self.camera_health_thread.start()
                self.logger.info(
                    "DASHBOARD CAMERA HEALTH WORKER STARTED interval=%gs",
                    self.settings.camera_health_interval_seconds,
                )
        return self

    def enqueue(self, event: dict[str, Any]) -> bool:
        event_id = int(event.get("event_id", 0))
        track_id = int(event.get("track_id", event_id))
        artifacts = event.get("artifacts") if isinstance(event.get("artifacts"), dict) else {}
        video_path = Path(artifacts["violation_clip"]) if artifacts.get("violation_clip") else None
        video_json_path = Path(artifacts["violation_json"]) if artifacts.get("violation_json") else None
        job = DashboardApiJob(
            event_id,
            track_id,
            build_dashboard_payload(event, self.settings),
            video_path=video_path,
            video_json_path=video_json_path,
        )
        if self.debug and event.get("event_source") == "direct_machinery_detection":
            self.logger.info(
                "[MACHINERY API REPORT] truck_id=%s "
                "event_source=direct_machinery_detection report=%s",
                track_id,
                job.payload["report"],
            )
        if self.debug and job.payload.get("cover_status_name") in {"Irregular", "Regular"}:
            self.logger.info(
                "Dashboard API adjusted waste confidence to 0 because cover_status_name=%s",
                job.payload["cover_status_name"],
            )
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            self.logger.warning("Dashboard API queue full; dropping event for TRUCK_ID=%s", track_id)
            return False
        self.logger.info("Dashboard API event queued for TRUCK_ID=%s", track_id)
        return True

    def stop(self) -> None:
        if not self.started:
            return
        self.health_stop_event.set()
        self.jobs.join()
        self.jobs.put(None)
        if self.thread is not None:
            self.thread.join()
        if self.health_thread is not None:
            self.health_thread.join()
            self.health_thread = None
        if self.camera_health_thread is not None:
            self.camera_health_thread.join()
            self.camera_health_thread = None
        self.started = False
        self.logger.info("Dashboard API sender stopped")

    def _worker(self) -> None:
        self.session = requests.Session()
        while True:
            job = self.jobs.get()
            try:
                if job is None:
                    return
                if self.dry_run:
                    self._save_dry_run(job)
                else:
                    self._send_job(job)
            except Exception as exc:
                if job is not None:
                    response = getattr(exc, "response", None)
                    status_code = getattr(response, "status_code", None)
                    self._save_failed(job, self._safe_error(exc), status_code)
            finally:
                self.jobs.task_done()

    def _token_valid(self) -> bool:
        if not self.token or self.token_expires_at is None:
            return False
        return datetime.now(timezone.utc) < (self.token_expires_at - timedelta(seconds=60))

    def _ensure_token(self) -> bool:
        with self.token_lock:
            if not self._token_valid():
                self._refresh_token()
            return self._token_valid()

    def _health_worker(self) -> None:
        self.health_session = requests.Session()
        while self.session is None and not self.health_stop_event.wait(0.05):
            pass
        while not self.health_stop_event.is_set():
            try:
                payload = build_device_health_payload(
                    self.health_config,
                    camera_health_state=self.camera_health_state,
                    is_live_camera_input=self.settings.is_live_camera_input,
                    camera_ip=self.settings.camera_ip,
                )
                self.post_device_health(payload)
            except Exception as exc:
                self.logger.warning("Device health API failed: %s", self._safe_error(exc))
            if self.health_stop_event.wait(max(0.1, self.settings.health_interval_seconds)):
                break

    def post_device_health(self, payload: dict[str, Any]) -> requests.Response | None:
        if self.session is None:
            self.session = requests.Session()
        if self.health_session is None:
            self.health_session = requests.Session()
        try:
            if not self._ensure_token():
                self.logger.warning(
                    "Device health API skipped because dashboard token is not available"
                )
                return None
        except Exception as exc:
            self.logger.warning(
                "Device health API skipped because dashboard token is not available: %s",
                self._safe_error(exc),
            )
            return None

        if self.settings.health_debug:
            self.logger.info("DASHBOARD DEVICE HEALTH API STARTED")
            for key, value in payload.items():
                self.logger.info("%s=%s", key, value)

        files = {
            "device_id": (None, str(payload["device_id"])),
            "device_status": (None, str(payload["device_status"])),
            "cpu_usage_percent": (None, format_optional_float(payload.get("cpu_usage_percent"))),
            "ram_usage_percent": (None, format_optional_float(payload.get("ram_usage_percent"))),
            "gpu_usage_percentage": (None, format_optional_float(payload.get("gpu_usage_percentage"))),
            "temperature_cpu_c": (None, format_optional_float(payload.get("temperature_cpu_c"))),
            "temperature_gpu_c": (None, format_optional_float(payload.get("temperature_gpu_c"))),
            "temperature_max_c": (None, format_optional_float(payload.get("temperature_max_c"))),
            "disk_usage_percent": (None, format_optional_float(payload.get("disk_usage_percent"))),
            "service_status": (None, str(payload["service_status"])),
            "internet_status": (None, "true" if payload.get("internet_status") else "false"),
            "local_camera_network_status": (
                None,
                "true" if payload.get("local_camera_network_status") else "false",
            ),
        }

        def send() -> requests.Response:
            assert self.token is not None and self.health_session is not None
            if self.settings.health_body_variant == "json":
                return self.health_session.post(
                    self.settings.health_url,
                    headers={
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.settings.timeout_seconds,
                )
            return self.health_session.post(
                self.settings.health_url,
                headers={"Authorization": f"Bearer {self.token}"},
                files=files,
                timeout=self.settings.timeout_seconds,
            )

        try:
            response = send()
            if response.status_code in {401, 403}:
                with self.token_lock:
                    self.token = None
                    self.token_expires_at = None
                    self._refresh_token()
                response = send()
            self.logger.info(
                "Device health API response: status=%s body=%s",
                response.status_code,
                self._safe_response_body(response),
            )
            return response
        except Exception as exc:
            self.logger.warning("Device health API failed: %s", self._safe_error(exc))
            return None

    def _camera_health_worker(self) -> None:
        self.camera_health_session = requests.Session()
        while self.session is None and not self.health_stop_event.wait(0.05):
            pass
        while not self.health_stop_event.is_set():
            try:
                payload = build_camera_health_payload(
                    self.health_config,
                    self.camera_health_state,
                    camera_ip=self.settings.camera_ip,
                    camera_code=self.settings.camera_code,
                    camera_type=self.settings.camera_type,
                )
                self.post_camera_health(payload)
            except Exception as exc:
                self.logger.warning("Camera health API failed: %s", self._safe_error(exc))
            if self.health_stop_event.wait(max(0.1, self.settings.camera_health_interval_seconds)):
                break

    def post_camera_health(self, payload: dict[str, Any]) -> requests.Response | None:
        if self.session is None:
            self.session = requests.Session()
        if self.camera_health_session is None:
            self.camera_health_session = requests.Session()
        try:
            if not self._ensure_token():
                self.logger.warning("Camera health API skipped because dashboard token is not available")
                return None
        except Exception as exc:
            self.logger.warning(
                "Camera health API skipped because dashboard token is not available: %s",
                self._safe_error(exc),
            )
            return None
        if self.settings.camera_health_debug:
            self.logger.info("DASHBOARD CAMERA HEALTH API STARTED")
            self.logger.info("Camera health payload: %s", json.dumps(payload, ensure_ascii=False))

        def send() -> requests.Response:
            assert self.token is not None and self.camera_health_session is not None
            return self.camera_health_session.post(
                self.settings.camera_health_url,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.settings.timeout_seconds,
            )

        try:
            response = send()
            if response.status_code in {401, 403}:
                with self.token_lock:
                    self.token = None
                    self.token_expires_at = None
                    self._refresh_token()
                response = send()
            self.logger.info(
                "Camera health API response: status=%s body=%s",
                response.status_code,
                self._safe_response_body(response),
            )
            return response
        except Exception as exc:
            self.logger.warning("Camera health API failed: %s", self._safe_error(exc))
            return None

    def _refresh_token(self) -> None:
        if not self.settings.device_id or not self.settings.device_secret:
            raise RuntimeError("Dashboard API device credentials are not configured")
        assert self.session is not None
        self.logger.info("Token API request started")
        if self.debug:
            self.logger.info("Token API URL: %s", self.settings.token_url)
            self.logger.info("Token API method: POST")
            self.logger.info("Token API body keys: device_id, device_secret")
        request = requests.Request(
            method="POST",
            url=self.settings.token_url,
            json={"device_id": self.settings.device_id, "device_secret": self.settings.device_secret},
            headers={"Content-Type": "application/json"},
        )
        prepared = self.session.prepare_request(request)
        # requests strips an empty trailing query marker during preparation.
        # Restore the configured URL so urllib3 sends the exact `/tokens/issue?` target.
        prepared.url = self.settings.token_url
        response = self.session.send(prepared, timeout=self.settings.timeout_seconds)
        if not response.ok:
            self.logger.info("Token API response status=%s", response.status_code)
            response.raise_for_status()
        data = response.json()
        token = data.get("token")
        expires_at = data.get("expires_at")
        if not token or not expires_at:
            raise RuntimeError("Dashboard API token response is missing required fields")
        parsed_expiry = _parse_api_datetime(expires_at)
        if parsed_expiry.tzinfo is None:
            parsed_expiry = parsed_expiry.replace(tzinfo=timezone.utc)
        self.token = str(token)
        self.token_expires_at = parsed_expiry.astimezone(timezone.utc)
        displayed_token = self.token if self.debug_show_token else self._mask_token(self.token)
        self.logger.info(
            "Token API response: status=%s, expires_at=%s, token=%s",
            response.status_code,
            expires_at,
            displayed_token,
        )
        self.logger.info("Dashboard API token refreshed")
        if self.debug:
            self._print_token_summary(response.status_code, str(expires_at), displayed_token)

    def _send_job(self, job: DashboardApiJob) -> None:
        if not self._token_valid():
            try:
                self._refresh_token()
            except Exception as exc:
                response = getattr(exc, "response", None)
                self._save_failed(
                    job,
                    self._safe_error(exc),
                    getattr(response, "status_code", None),
                    stage="token_api",
                )
                return
        try:
            response = self._post_event(job)
        except Exception as exc:
            failed_response = getattr(exc, "response", None)
            self._save_failed(
                job,
                self._safe_error(exc),
                getattr(failed_response, "status_code", None),
                stage="event_api",
            )
            return
        if response.status_code in {401, 403}:
            self.token = None
            self.token_expires_at = None
            try:
                self._refresh_token()
                response = self._post_event(job)
            except Exception as exc:
                failed_response = getattr(exc, "response", None)
                self._save_failed(
                    job,
                    self._safe_error(exc),
                    getattr(failed_response, "status_code", None),
                    stage="token_api" if self.token is None else "event_api",
                )
                return
        if not response.ok:
            self._save_failed(
                job, self._safe_response_body(response), response.status_code, stage="event_api"
            )
            return
        try:
            external_event_id = response.json().get("event_id")
        except Exception:
            external_event_id = None
        self.logger.info("Dashboard API event sent: external_event_id=%s", external_event_id or "unknown")
        if self.debug:
            self._print_event_success_summary(job, response.status_code, external_event_id)
        if external_event_id and self.settings.upload_violation_video and job.video_path is not None:
            self._upload_violation_video(job, str(external_event_id))

    def _post_event(self, job: DashboardApiJob) -> requests.Response:
        assert self.session is not None and self.token is not None
        if self.debug:
            self.logger.info(
                "Dashboard API outgoing payload for TRUCK_ID=%s: %s",
                job.track_id,
                json.dumps(job.payload, ensure_ascii=False, separators=(",", ":")),
            )
        self.logger.info("Fixed location event API request started for TRUCK_ID=%s", job.track_id)
        response = self.session.post(
            self.settings.event_url,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            json=job.payload,
            timeout=self.settings.timeout_seconds,
        )
        self.logger.info(
            "Fixed location event API response for TRUCK_ID=%s: status=%s, body=%s",
            job.track_id,
            response.status_code,
            self._safe_response_body(response),
        )
        return response

    def _save_dry_run(self, job: DashboardApiJob) -> None:
        self.settings.dry_run_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.dry_run_dir / self._filename("api_dry_run", job)
        path.write_text(json.dumps(job.payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.info(
            "Dashboard API dry-run outgoing payload for TRUCK_ID=%s: %s",
            job.track_id,
            json.dumps(job.payload, ensure_ascii=False, separators=(",", ":")),
        )
        self.logger.info("Dashboard API dry-run payload saved for TRUCK_ID=%s: %s", job.track_id, path)
        self._print_dry_run_summary(job.track_id, path)
        if self.settings.upload_violation_video and job.video_path is not None:
            self._save_media_dry_run(job)

    def _save_media_dry_run(self, job: DashboardApiJob) -> None:
        self.settings.media_dry_run_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.media_dry_run_dir / self._filename("api_media_dry_run", job)
        record = {
            "event_id": "dry_run_no_event_id",
            "video_path": str(job.video_path),
            "capturedAt": job.payload.get("date_time"),
            "durationSeconds": self._video_duration_seconds(job),
            "storageTier": self.settings.media_storage_tier,
            "upload_url_template": self.settings.media_video_url_template,
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.info("Dashboard API media dry-run saved for TRUCK_ID=%s: %s", job.track_id, path)

    def _wait_for_video_ready(self, job: DashboardApiJob) -> bool:
        assert job.video_path is not None
        video_path = job.video_path
        json_path = job.video_json_path
        ready_path = json_path.with_suffix(f"{json_path.suffix}.ready") if json_path else None
        old_file_detected = video_path.exists() or bool(json_path and json_path.exists())
        self.logger.info("Dashboard API video upload waiting for current violation clip...")
        self.logger.info("video_path=%s", video_path)
        self.logger.info("old_file_detected=%s", old_file_detected)
        self.logger.info("mp4_exists=%s", video_path.exists())
        self.logger.info("json_exists=%s", bool(json_path and json_path.exists()))
        deadline = time.monotonic() + max(0.0, float(self.settings.media_wait_timeout_seconds))
        last_size = -1
        stable_polls = 0
        while time.monotonic() <= deadline:
            try:
                size = video_path.stat().st_size
            except OSError:
                size = 0
            sidecar_matches = False
            if json_path is not None and json_path.exists() and ready_path is not None and ready_path.exists():
                try:
                    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
                    sidecar_video = Path(str(sidecar.get("video_path", "")))
                    sidecar_matches = (
                        int(sidecar.get("event_id", -1)) == job.event_id
                        and int(sidecar.get("track_id", -1)) == job.track_id
                        and sidecar_video.resolve() == video_path.resolve()
                    )
                except Exception:
                    sidecar_matches = False
            if size > 0 and size == last_size and sidecar_matches:
                stable_polls += 1
                if stable_polls >= 2:
                    return True
            else:
                stable_polls = 0
            last_size = size
            time.sleep(max(0.05, float(self.settings.media_poll_seconds)))
        return False

    def _video_duration_seconds(self, job: DashboardApiJob) -> float:
        if job.video_json_path is not None and job.video_json_path.exists():
            try:
                sidecar = json.loads(job.video_json_path.read_text(encoding="utf-8"))
                duration = float(sidecar.get("clip_duration_seconds"))
                if math.isfinite(duration) and duration > 0:
                    return duration
            except Exception:
                pass
        if job.video_path is not None and job.video_path.exists():
            cap = cv2.VideoCapture(str(job.video_path))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                if math.isfinite(fps) and math.isfinite(frames) and fps > 0 and frames > 0:
                    return frames / fps
            finally:
                cap.release()
        return float(self.settings.media_fallback_duration_seconds)

    def _upload_violation_video(self, job: DashboardApiJob, external_event_id: str) -> None:
        assert job.video_path is not None
        if not self._wait_for_video_ready(job):
            self._save_media_failed(
                job,
                external_event_id,
                None,
                "video was not ready within timeout",
                stage="wait_for_current_video",
                extra={
                    "video_exists": job.video_path.exists(),
                    "json_exists": bool(job.video_json_path and job.video_json_path.exists()),
                    "timeout_seconds": self.settings.media_wait_timeout_seconds,
                },
            )
            return
        final_size = job.video_path.stat().st_size
        if final_size >= config.VIDEO_UPLOAD_HARD_LIMIT_BYTES:
            self.logger.error(
                "API video upload skipped: reason=video_too_large size_bytes=%s hard_limit_bytes=%s",
                final_size, config.VIDEO_UPLOAD_HARD_LIMIT_BYTES,
            )
            self._save_media_failed(
                job, external_event_id, None, "video_too_large", stage="video_size_guard",
                extra={"size_bytes": final_size, "hard_limit_bytes": config.VIDEO_UPLOAD_HARD_LIMIT_BYTES},
            )
            return
        self.logger.info("Uploading exact local violation file: path=%s size_bytes=%s", job.video_path, final_size)
        self.logger.info("API video upload size check passed: size_bytes=%s hard_limit_bytes=%s",
                         final_size, config.VIDEO_UPLOAD_HARD_LIMIT_BYTES)
        captured_at = str(job.payload.get("date_time") or "")
        duration = self._video_duration_seconds(job)
        self.logger.info("Dashboard API video file ready for upload")
        self.logger.info("video_path=%s", job.video_path)
        self.logger.info("size_bytes=%s", job.video_path.stat().st_size)
        self.logger.info("durationSeconds=%s", duration)
        url = self.settings.media_video_url_template.format(event_id=external_event_id)
        if self.debug:
            self.logger.info("Dashboard API video upload URL: %s", url)
            self.logger.info("Dashboard API video upload fields: file, capturedAt, durationSeconds, storageTier")
        self._print_media_started(job, external_event_id, captured_at, duration)

        transient_delays = [1.0, 2.0, 4.0]
        transient_retries = 0
        auth_refreshed = False
        while True:
            try:
                response = self._post_video(job, url, captured_at, duration)
            except VideoTooLargeError as exc:
                self._save_media_failed(
                    job, external_event_id, None, "video_too_large", stage="video_size_guard",
                    extra={"size_bytes": exc.size_bytes, "hard_limit_bytes": exc.hard_limit_bytes},
                )
                return
            except (requests.Timeout, requests.ConnectionError) as exc:
                if transient_retries < len(transient_delays):
                    delay = transient_delays[transient_retries]
                    transient_retries += 1
                    self.logger.warning("Dashboard API video upload temporary error; retrying in %.0fs", delay)
                    time.sleep(delay)
                    continue
                self._save_media_failed(job, external_event_id, None, self._safe_error(exc))
                return
            except Exception as exc:
                failed_response = getattr(exc, "response", None)
                self._save_media_failed(
                    job,
                    external_event_id,
                    getattr(failed_response, "status_code", None),
                    self._safe_error(exc),
                )
                return

            if response.status_code in {401, 403} and not auth_refreshed:
                auth_refreshed = True
                self.token = None
                self.token_expires_at = None
                try:
                    self._refresh_token()
                except Exception as exc:
                    failed_response = getattr(exc, "response", None)
                    self._save_media_failed(
                        job, external_event_id, getattr(failed_response, "status_code", None), self._safe_error(exc)
                    )
                    return
                continue
            if response.status_code in {502, 503, 504} and transient_retries < len(transient_delays):
                delay = transient_delays[transient_retries]
                transient_retries += 1
                self.logger.warning(
                    "Dashboard API video upload returned %s; retrying in %.0fs", response.status_code, delay
                )
                time.sleep(delay)
                continue
            if response.ok:
                self.logger.info(
                    "Dashboard API video uploaded for TRUCK_ID=%s event_id=%s status=%s body=%s",
                    job.track_id, external_event_id, response.status_code, self._safe_response_body(response),
                )
                self._print_media_success(job, external_event_id, response.status_code)
                return
            self._save_media_failed(
                job, external_event_id, response.status_code, self._safe_response_body(response)
            )
            return

    def _post_video(
        self, job: DashboardApiJob, url: str, captured_at: str, duration: float
    ) -> requests.Response:
        assert self.session is not None and self.token is not None and job.video_path is not None
        # Enforce again immediately before opening the multipart file to close the race between
        # readiness validation and transmission.
        final_size = job.video_path.stat().st_size
        if final_size >= config.VIDEO_UPLOAD_HARD_LIMIT_BYTES:
            raise VideoTooLargeError(final_size, config.VIDEO_UPLOAD_HARD_LIMIT_BYTES)
        variant = self.settings.media_upload_variant
        upload_url = url
        if variant == "query-file-empty" and upload_url.endswith("?file"):
            upload_url = f"{upload_url}="
        duration_value = str(int(round(duration)))
        headers = {"Authorization": f"Bearer {self.token}"}
        if variant != "no-accept":
            headers["Accept"] = "application/json"
        with job.video_path.open("rb") as handle:
            if variant == "all-files":
                files = {
                    "file": (job.video_path.name, handle, "video/mp4"),
                    "capturedAt": (None, captured_at),
                    "durationSeconds": (None, duration_value),
                    "storageTier": (None, self.settings.media_storage_tier),
                }
                data = None
            else:
                files = {"file": (job.video_path.name, handle, "video/mp4")}
                data = {
                    "capturedAt": captured_at,
                    "durationSeconds": duration_value,
                    "storageTier": self.settings.media_storage_tier,
                }
            request = requests.Request(
                method="POST", url=upload_url, headers=headers, files=files, data=data
            )
            prepared = self.session.prepare_request(request)
            if variant == "no-accept":
                prepared.headers.pop("Accept", None)
            content_type = str(prepared.headers.get("Content-Type", ""))
            content_length = str(prepared.headers.get("Content-Length", ""))
            self.last_media_prepared_metadata = {
                "method": prepared.method,
                "url": prepared.url,
                "content_type": content_type,
                "content_length": content_length,
                "field_names": ["file", "capturedAt", "durationSeconds", "storageTier"],
                "file_name": job.video_path.name,
                "mime_type": "video/mp4",
                "size_bytes": job.video_path.stat().st_size,
                "variant": variant,
                "durationSeconds_sent": duration_value,
                "accept_header": headers.get("Accept"),
            }
            if self.debug:
                self.logger.info("Dashboard API video upload prepared method: %s", prepared.method)
                self.logger.info("Dashboard API video upload prepared URL: %s", prepared.url)
                self.logger.info("Dashboard API video upload prepared Content-Type: %s", content_type)
                self.logger.info("Dashboard API video upload prepared Content-Length: %s", content_length)
                self.logger.info(
                    "Dashboard API video upload field names: file,capturedAt,durationSeconds,storageTier"
                )
                self.logger.info("Dashboard API video upload file name: %s", job.video_path.name)
                self.logger.info("Dashboard API video upload mime: video/mp4")
                self.logger.info("Dashboard API video upload size bytes: %s", job.video_path.stat().st_size)
                self.logger.info("Dashboard API video upload variant: %s", variant)
            return self.session.send(prepared, timeout=self.settings.timeout_seconds)

    def _save_media_failed(
        self,
        job: DashboardApiJob,
        external_event_id: str,
        status_code: int | None,
        error: str,
        stage: str = "video_upload",
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.settings.media_failed_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.media_failed_dir / self._filename("api_media_failed", job)
        record = {
            "stage": stage,
            "event_id": external_event_id,
            "truck_id": job.track_id,
            "track_id": job.track_id,
            "video_path": str(job.video_path) if job.video_path else None,
            "video_json_path": str(job.video_json_path) if job.video_json_path else None,
            "ready_marker_path": (
                str(job.video_json_path.with_suffix(f"{job.video_json_path.suffix}.ready"))
                if job.video_json_path
                else None
            ),
            "upload_url": self.settings.media_video_url_template.format(event_id=external_event_id),
            "multipart_fields": ["file", "capturedAt", "durationSeconds", "storageTier"],
            "file_name": job.video_path.name if job.video_path else None,
            "file_content_type": "video/mp4",
            "file_size_bytes": (
                job.video_path.stat().st_size if job.video_path and job.video_path.exists() else 0
            ),
            "capturedAt": job.payload.get("date_time"),
            "durationSeconds": self._video_duration_seconds(job),
            "storageTier": self.settings.media_storage_tier,
            "status_code": status_code,
            "error": error,
            "response_body": error,
            "video_exists": bool(job.video_path and job.video_path.exists()),
            "media_upload_variant": self.settings.media_upload_variant,
            "prepared_request": dict(self.last_media_prepared_metadata),
            "curl_reproduction": self._media_curl_reproduction(job, external_event_id),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            record.update(extra)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.warning(
            "Dashboard API video upload failed for TRUCK_ID=%s event_id=%s status=%s error=%s record=%s",
            job.track_id, external_event_id, status_code, error, path,
        )
        self._print_media_failure(job, external_event_id, stage, status_code, error, path)

    def _media_curl_reproduction(self, job: DashboardApiJob, external_event_id: str) -> str:
        url = self.settings.media_video_url_template.format(event_id=external_event_id)
        if self.settings.media_upload_variant == "query-file-empty" and url.endswith("?file"):
            url = f"{url}="
        duration = str(int(round(self._video_duration_seconds(job))))
        video = shlex.quote(str(job.video_path or ""))
        accept = "" if self.settings.media_upload_variant == "no-accept" else ' \\\n  -H "Accept: application/json"'
        return (
            f'curl -i -X POST "{url}" \\\n'
            '  -H "Authorization: Bearer <TOKEN>"'
            f'{accept} \\\n'
            f'  -F "file=@{video};type=video/mp4" \\\n'
            f'  -F "capturedAt={job.payload.get("date_time", "")}" \\\n'
            f'  -F "durationSeconds={duration}" \\\n'
            f'  -F "storageTier={self.settings.media_storage_tier}"'
        )

    def _save_failed(
        self,
        job: DashboardApiJob,
        error: str,
        status_code: int | None,
        stage: str = "api_worker",
    ) -> None:
        try:
            self.settings.failed_dir.mkdir(parents=True, exist_ok=True)
            path = self.settings.failed_dir / self._filename("api_failed", job)
            record = {
                "payload": job.payload,
                "error": error,
                "status_code": status_code,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            self.logger.warning(
                "Dashboard API failed for TRUCK_ID=%s: status=%s, body=%s, saved payload to %s",
                job.track_id,
                status_code if status_code is not None else "n/a",
                error,
                path,
            )
            self._print_failure_summary(job.track_id, stage, status_code, error, path)
        except Exception:
            self.logger.exception("Dashboard API failure payload could not be saved for TRUCK_ID=%s", job.track_id)

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        text = str(exc)
        return text[:1000] if text else type(exc).__name__

    @staticmethod
    def _mask_token(token: str) -> str:
        value = str(token or "")
        if len(value) <= 8:
            return "***"
        return f"{value[:4]}...{value[-4:]}"

    @staticmethod
    def _safe_response_body(response: requests.Response) -> str:
        try:
            return json.dumps(response.json(), ensure_ascii=False, separators=(",", ":"))[:1000]
        except Exception:
            return json.dumps(str(getattr(response, "text", ""))[:1000], ensure_ascii=False)

    @staticmethod
    def _print_token_summary(status_code: int, expires_at: str, displayed_token: str) -> None:
        print(
            "\n================ DASHBOARD API TOKEN ================\n"
            f"STATUS: {status_code}\n"
            f"EXPIRES_AT: {expires_at}\n"
            f"TOKEN: {displayed_token}\n"
            "=====================================================",
            flush=True,
        )

    @staticmethod
    def _print_event_success_summary(
        job: DashboardApiJob, status_code: int, external_event_id: Any
    ) -> None:
        payload = job.payload
        print(
            "\n================ DASHBOARD API EVENT SENT ================\n"
            f"TRUCK_ID: {job.track_id}\n"
            f"STATUS: {status_code}\n"
            f"EVENT_ID: {external_event_id or 'unknown'}\n"
            f"PLATE: {payload.get('vehicle_plate_number', '')}\n"
            f"COVER_STATUS: {payload.get('cover_status_name', '')}\n"
            f"VIOLATION_STATUS: {payload.get('violation_status_name', '')}\n"
            "==========================================================",
            flush=True,
        )

    @staticmethod
    def _print_failure_summary(
        track_id: int,
        stage: str,
        status_code: int | None,
        error: str,
        failed_path: Path,
    ) -> None:
        print(
            "\n================ DASHBOARD API FAILED ================\n"
            f"TRUCK_ID: {track_id}\n"
            f"STAGE: {stage}\n"
            f"STATUS: {status_code if status_code is not None else 'n/a'}\n"
            f"ERROR: {error}\n"
            f"FAILED_PAYLOAD: {failed_path}\n"
            "======================================================",
            flush=True,
        )

    @staticmethod
    def _print_dry_run_summary(track_id: int, payload_path: Path) -> None:
        print(
            "\n================ DASHBOARD API DRY RUN ================\n"
            f"TRUCK_ID: {track_id}\n"
            "NO TOKEN API CALLED\n"
            "NO EVENT API CALLED\n"
            f"PAYLOAD_SAVED: {payload_path}\n"
            "=======================================================",
            flush=True,
        )

    def _print_media_started(
        self, job: DashboardApiJob, external_event_id: str, captured_at: str, duration: float
    ) -> None:
        print(
            "\n================ DASHBOARD API VIDEO UPLOAD STARTED ================\n"
            f"TRUCK_ID: {job.track_id}\nEVENT_ID: {external_event_id}\nVIDEO: {job.video_path}\n"
            f"CAPTURED_AT: {captured_at}\nDURATION_SECONDS: {duration:g}\n"
            f"STORAGE_TIER: {self.settings.media_storage_tier}\n"
            "====================================================================",
            flush=True,
        )

    @staticmethod
    def _print_media_success(job: DashboardApiJob, external_event_id: str, status_code: int) -> None:
        print(
            "\n================ DASHBOARD API VIDEO UPLOADED ================\n"
            f"TRUCK_ID: {job.track_id}\nEVENT_ID: {external_event_id}\nSTATUS: {status_code}\n"
            f"VIDEO: {job.video_path.name if job.video_path else ''}\n"
            "==============================================================",
            flush=True,
        )

    @staticmethod
    def _print_media_failure(
        job: DashboardApiJob,
        external_event_id: str,
        stage: str,
        status_code: int | None,
        error: str,
        path: Path,
    ) -> None:
        print(
            "\n================ DASHBOARD API VIDEO UPLOAD FAILED ================\n"
            f"TRUCK_ID: {job.track_id}\nEVENT_ID: {external_event_id}\n"
            f"STAGE: {stage}\nSTATUS: {status_code if status_code is not None else 'n/a'}\nERROR: {error}\n"
            f"FAILED_RECORD: {path}\n"
            "==================================================================",
            flush=True,
        )

    @staticmethod
    def _filename(prefix: str, job: DashboardApiJob) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        return f"{prefix}_event_{job.event_id:05d}_track_{job.track_id:05d}_{stamp}.json"
