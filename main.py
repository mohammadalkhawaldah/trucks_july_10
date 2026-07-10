from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from src import config
from src.phase1_detect import run_phase1
from src.phase2_classify import run_phase2
from src.phase3_classify import run_phase3
from src.phase4_classify import run_phase4
from src.phase5_segment import run_phase5
from src.stream_pipeline import run_stream_event


AUTHORITATIVE_PROJECT_ROOT = Path("/home/waste/waste_project/truk_pipline-main_new").resolve()


def verify_startup_paths() -> None:
    import src

    main_path = Path(__file__).resolve()
    cwd_path = Path(os.getcwd()).resolve()
    src_path = Path(src.__file__).resolve()
    config_path = Path(config.__file__).resolve()
    project_root = Path(config.PROJECT_ROOT).resolve()
    output_dir = Path(config.OUTPUT_DIR).resolve()
    violation_dir = (output_dir / "violation").resolve()
    print("[STARTUP PATHS]")
    print(f"main.py={main_path}")
    print(f"cwd={cwd_path}")
    print(f"src.__file__={src_path}")
    print(f"config.__file__={config_path}")
    print(f"PROJECT_ROOT={project_root}")
    print(f"OUTPUT_DIR={output_dir}")
    print(f"VIOLATION_OUTPUT_DIR={violation_dir}")
    expected_violation = AUTHORITATIVE_PROJECT_ROOT / "outputs" / "violation"
    checked = (main_path, src_path, config_path, project_root, output_dir, violation_dir)
    if any(AUTHORITATIVE_PROJECT_ROOT != path and AUTHORITATIVE_PROJECT_ROOT not in path.parents for path in checked):
        raise RuntimeError(
            "FATAL: pipeline imports/output resolve outside authoritative project: "
            f"{AUTHORITATIVE_PROJECT_ROOT}"
        )
    if violation_dir != expected_violation:
        raise RuntimeError(f"FATAL: invalid violation output directory: {violation_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Truck pipeline (Phase 1/2/3/4/5)")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["phase", "stream_event"],
        default="stream_event",
        help="Execution mode: phase-by-phase image mode or event-based stream mode.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        choices=["phase1", "phase2", "phase3", "phase4", "phase5"],
        default="phase1",
        help="Pipeline phase to run.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(config.INPUT_IMAGES_DIR),
        help="Folder of input images for Phase 1.",
    )
    parser.add_argument(
        "--detect-model",
        type=str,
        default=str(config.DETECT_MODEL_PATH) if config.DETECT_MODEL_PATH else "",
        help="Path to detection .engine/.pt model. If omitted, auto-discovery/interactive selection is used.",
    )
    parser.add_argument(
        "--top1-only",
        action="store_true",
        default=config.TOP1_ONLY,
        help="Keep only highest-confidence bed crop per image.",
    )
    parser.add_argument(
        "--all-crops",
        action="store_true",
        help="Override top1-only and save all bed crops per image.",
    )
    parser.add_argument(
        "--bed-class-id",
        action="append",
        type=int,
        default=None,
        help="Explicit bed class id(s). Can be passed multiple times.",
    )
    parser.add_argument(
        "--truck-class-id",
        action="append",
        type=int,
        default=None,
        help="Explicit truck class id(s). Can be passed multiple times.",
    )
    parser.add_argument(
        "--bed-class-name",
        action="append",
        type=str,
        default=None,
        help="Bed class name(s) to match from model.names. Can be passed multiple times.",
    )
    parser.add_argument(
        "--detect-conf",
        type=float,
        default=config.DETECT_CONF_THRESHOLD,
        help="Detection confidence threshold in the range (0, 1].",
    )
    parser.add_argument(
        "--allow-box-pseudo-truck",
        type=int,
        choices=[0, 1],
        default=0,
        help="Allow BOX detections to become pseudo-truck tracker anchors when no Truck is detected.",
    )
    parser.add_argument(
        "--emit-machinery-events",
        type=int,
        choices=[0, 1],
        default=0,
        help="Emit standalone machinery events for machinaryBox detections.",
    )
    parser.add_argument(
        "--phase1-crops-dir",
        type=str,
        default=str(config.PHASE1_CROPS_DIR),
        help="Folder of Phase 1 bed crops for Phase 2.",
    )
    parser.add_argument(
        "--cls1-model",
        type=str,
        default=str(config.CLS1_MODEL_PATH) if config.CLS1_MODEL_PATH else "",
        help="Path to Phase 2 classification#1 .engine/.pt model.",
    )
    parser.add_argument(
        "--phase2-summary-csv",
        type=str,
        default=str(config.PHASE2_SUMMARY_CSV),
        help="Phase 2 summary CSV used as input gate for Phase 3.",
    )
    parser.add_argument(
        "--cls2-model",
        type=str,
        default=str(config.CLS2_MODEL_PATH) if config.CLS2_MODEL_PATH else "",
        help="Path to Phase 3 classification#2 .engine/.pt model.",
    )
    parser.add_argument(
        "--phase3-summary-csv",
        type=str,
        default=str(config.PHASE3_SUMMARY_CSV),
        help="Phase 3 summary CSV used as input gate for Phase 4.",
    )
    parser.add_argument(
        "--cls3-model",
        type=str,
        default=str(config.CLS3_MODEL_PATH) if config.CLS3_MODEL_PATH else "",
        help="Path to Phase 4 classification#3 .engine/.pt model.",
    )
    parser.add_argument(
        "--seg-model",
        type=str,
        default=str(config.SEG_MODEL_PATH) if config.SEG_MODEL_PATH else "",
        help="Path to Phase 5 segmentation .engine/.pt model.",
    )
    parser.add_argument(
        "--phase5-input-csv",
        type=str,
        default=str(config.PHASE2_SUMMARY_CSV),
        help="Phase 2 summary CSV used as input gate for Phase 5.",
    )
    parser.add_argument(
        "--video-path",
        type=str,
        default="",
        help="Input video path for --mode stream_event.",
    )
    parser.add_argument(
        "--covered-class-name",
        action="append",
        type=str,
        default=None,
        help="Override covered class name mapping for Phase 2. Can be passed multiple times.",
    )
    parser.add_argument(
        "--uncovered-class-name",
        action="append",
        type=str,
        default=None,
        help="Override uncovered/partial class name mapping for Phase 2. Can be passed multiple times.",
    )
    parser.add_argument(
        "--irregular-class-name",
        action="append",
        type=str,
        default=None,
        help="Override irregular class name mapping for Phase 3. Can be passed multiple times.",
    )
    parser.add_argument(
        "--regular-class-name",
        action="append",
        type=str,
        default=None,
        help="Override regular class name mapping for Phase 3. Can be passed multiple times.",
    )
    parser.add_argument(
        "--sandlike-class-name",
        action="append",
        type=str,
        default=None,
        help="Override sand-like class name mapping for Phase 4. Can be passed multiple times.",
    )
    parser.add_argument(
        "--ironbars-class-name",
        action="append",
        type=str,
        default=None,
        help="Override ironbars-like class name mapping for Phase 4. Can be passed multiple times.",
    )
    parser.add_argument(
        "--unknown-class-name",
        action="append",
        type=str,
        default=None,
        help="Override unknown class name mapping for Phase 4. Can be passed multiple times.",
    )
    parser.add_argument(
        "--seg-conf",
        type=float,
        default=None,
        help="Phase 5 segmentation confidence threshold override.",
    )
    parser.add_argument(
        "--missed_M",
        type=int,
        default=config.STREAM_MISSED_M,
        help="Finalize event if a track is not matched for M frames.",
    )
    parser.add_argument(
        "--iou_threshold",
        type=float,
        default=config.STREAM_IOU_THRESHOLD,
        help="IoU threshold for matching detections to existing tracks.",
    )
    parser.add_argument(
        "--merge_window",
        type=int,
        default=config.STREAM_MERGE_WINDOW,
        help="Merge window in frames for reusing IDs after short dropouts.",
    )
    parser.add_argument(
        "--merge_iou",
        type=float,
        default=config.STREAM_MERGE_IOU,
        help="Merge IoU threshold for old->new ID reuse.",
    )
    parser.add_argument(
        "--merge_center_ratio",
        type=float,
        default=config.STREAM_MERGE_CENTER_RATIO,
        help="Merge center distance threshold ratio (of frame diagonal).",
    )
    parser.add_argument(
        "--edge_guard",
        type=int,
        choices=[0, 1],
        default=1 if config.STREAM_EDGE_GUARD else 0,
        help="Finalize only near image edge (1) or always (0).",
    )
    parser.add_argument(
        "--edge_margin",
        type=int,
        default=config.STREAM_EDGE_MARGIN,
        help="Edge margin in pixels for edge_guard finalization.",
    )
    parser.add_argument(
        "--event_infer_mode",
        type=str,
        choices=["finalize", "early"],
        default=config.STREAM_EVENT_INFER_MODE,
        help="When to run heavy phases in stream_event mode.",
    )
    parser.add_argument(
        "--top2",
        type=int,
        choices=[0, 1],
        default=1 if config.STREAM_TOP2 else 0,
        help="In stream_event mode: infer on top-2 best moments per track (1) or top-1 only (0).",
    )
    parser.add_argument(
        "--every_n",
        type=int,
        default=config.STREAM_EVERY_N,
        help="Run detection every Nth frame in stream_event mode.",
    )
    parser.add_argument(
        "--crop-every",
        type=int,
        default=config.STREAM_CROP_EVERY_N_FRAMES,
        help="Sample bed crops for heavy phases every N detection frames (reduces GPU/CPU load).",
    )
    parser.add_argument(
        "--max-detect-fps",
        type=float,
        default=config.STREAM_MAX_DETECT_FPS,
        help="Optional cap for detector run rate. 0 disables cap.",
    )
    parser.add_argument(
        "--input-resize-width",
        type=int,
        default=config.GPU_FRAME_WIDTH,
        help="Width used for resized detector input in stream_event mode.",
    )
    parser.add_argument(
        "--input-resize-height",
        type=int,
        default=config.GPU_FRAME_HEIGHT,
        help="Height used for resized detector input in stream_event mode.",
    )
    parser.add_argument(
        "--detect-roi-left-ratio",
        type=float,
        default=0.0,
        help="Accepted for compatibility. ROI cropping is currently disabled.",
    )
    parser.add_argument(
        "--detect-roi-right-ratio",
        type=float,
        default=0.0,
        help="Accepted for compatibility. ROI cropping is currently disabled.",
    )
    parser.add_argument(
        "--detect-device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for stream detection inference.",
    )
    parser.add_argument(
        "--heavy-device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for stream classification phases.",
    )
    parser.add_argument(
        "--size-device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for stream segmentation/size-style heavy inference.",
    )
    parser.add_argument(
        "--threaded-capture",
        type=int,
        choices=[0, 1],
        default=0,
        help="Accepted for compatibility. RTSP capture keeps OpenCV buffering low.",
    )
    parser.add_argument(
        "--size-show",
        type=int,
        choices=[0, 1],
        default=0,
        help="Accepted for compatibility. Size preview display is disabled.",
    )
    parser.add_argument(
        "--size-sampling-fps",
        type=float,
        default=0.0,
        help="Accepted for compatibility with size-estimation runs.",
    )
    parser.add_argument(
        "--size-trigger-bottom-ratio",
        type=float,
        default=0.0,
        help="Accepted for compatibility with size-estimation runs.",
    )
    parser.add_argument(
        "--save-size-artifacts",
        type=int,
        choices=[0, 1],
        default=0,
        help="Accepted for compatibility. Stream event artifacts are saved separately.",
    )
    parser.add_argument(
        "--save-violation-clips",
        type=int,
        choices=[0, 1],
        default=0,
        help="Save a rolling MP4 clip when a finalized stream event is a violation.",
    )
    parser.add_argument(
        "--clip-buffer-mode", choices=["raw"], default="raw",
        help="Violation buffer mode. This authoritative build uses raw buffering for all inputs.",
    )
    parser.add_argument(
        "--violation-clip-seconds",
        type=float,
        default=12.0,
        help="Seconds of recent frames to keep in each violation clip.",
    )
    parser.add_argument(
        "--violation-output-dir",
        type=str,
        default=str(config.OUTPUT_DIR / "violation"),
        help="Output folder for asynchronous violation MP4 and JSON files.",
    )
    parser.add_argument(
        "--violation-clip-queue-size",
        type=int,
        default=8,
        help="Maximum pending asynchronous violation clip jobs.",
    )
    parser.add_argument(
        "--early-decision", type=int, choices=[0, 1], default=0,
        help="Run and store one heavy decision before track finalization.",
    )
    parser.add_argument(
        "--early-decision-min-bed-hits", type=int, default=5,
        help="Minimum bed hits required before an early decision.",
    )
    parser.add_argument(
        "--early-decision-check-every", type=int, default=10,
        help="Check early-decision eligibility every N frames.",
    )
    parser.add_argument(
        "--early-decision-min-crop-area", type=int, default=10000,
        help="Minimum best bed crop area for an early decision.",
    )
    parser.add_argument(
        "--realtime-finalize-on-missed", type=int, choices=[0, 1], default=0,
        help="Finalize eligible tracks after missed_M even when edge_guard is active.",
    )
    parser.add_argument(
        "--api-enabled", type=int, choices=[0, 1], default=1 if config.API_ENABLED else 0,
        help="Queue each final event for the dashboard API.",
    )
    parser.add_argument(
        "--api-dry-run", type=int, choices=[0, 1], default=0,
        help="Save dashboard payloads locally without making network requests.",
    )
    parser.add_argument(
        "--api-debug", type=int, choices=[0, 1], default=0,
        help="Log real API outgoing payloads; credentials and tokens remain hidden.",
    )
    parser.add_argument(
        "--api-debug-show-token", type=int, choices=[0, 1], default=0,
        help="Print the full API token for local testing only; never prints the device secret.",
    )
    parser.add_argument(
        "--api-health-enabled", type=int, choices=[0, 1],
        default=1 if config.API_HEALTH_ENABLED else 0,
        help="Send periodic Jetson device health reports to the dashboard.",
    )
    parser.add_argument(
        "--api-health-interval-seconds", type=float,
        default=config.API_HEALTH_INTERVAL_SECONDS,
        help="Seconds between dashboard device health reports.",
    )
    parser.add_argument(
        "--api-health-debug", type=int, choices=[0, 1],
        default=1 if config.API_HEALTH_DEBUG else 0,
        help="Log safe device-health payload fields and API responses.",
    )
    parser.add_argument(
        "--api-camera-health-enabled", type=int, choices=[0, 1],
        default=1 if config.API_CAMERA_HEALTH_ENABLED else 0,
        help="Send camera health only for live RTSP from the configured camera IP.",
    )
    parser.add_argument(
        "--api-camera-health-interval-seconds", type=float,
        default=config.API_CAMERA_HEALTH_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--api-camera-health-debug", type=int, choices=[0, 1],
        default=1 if config.API_CAMERA_HEALTH_DEBUG else 0,
    )
    parser.add_argument("--api-camera-ip", default=config.API_CAMERA_IP)
    parser.add_argument("--api-camera-code", default=config.API_CAMERA_CODE)
    parser.add_argument("--api-camera-type", default=config.API_CAMERA_TYPE)
    parser.add_argument(
        "--api-upload-video",
        type=int,
        choices=[0, 1],
        default=1 if config.API_UPLOAD_VIOLATION_VIDEO else 0,
        help="Upload the finalized violation MP4 after the dashboard event is created.",
    )
    parser.add_argument(
        "--api-video-upload-variant",
        choices=["standard", "all-files", "query-file-empty", "no-accept"],
        default="standard",
        help="Multipart formatting variant for dashboard video upload diagnostics.",
    )
    parser.add_argument(
        "--api-device-id", type=str, default=None,
        help="Dashboard device ID override; defaults to src/config.py.",
    )
    parser.add_argument(
        "--api-device-secret", type=str, default=None,
        help="Dashboard device secret override; defaults to src/config.py.",
    )
    parser.add_argument(
        "--dahua-enabled", type=int, choices=[0, 1], default=1 if config.DAHUA_ENABLED else 0,
        help="Enable standalone Dahua metadata matching for eligible live RTSP input.",
    )
    parser.add_argument(
        "--dahua-use-plate-in-api", type=int, choices=[0, 1],
        default=1 if config.DAHUA_USE_PLATE_IN_API else 0,
        help="Use a safely matched Dahua plate in the per-event API 2 payload.",
    )
    parser.add_argument("--dahua-ip", default=config.DAHUA_IP)
    parser.add_argument("--dahua-user", default=config.DAHUA_USER)
    parser.add_argument("--dahua-channel", type=int, default=config.DAHUA_CHANNEL)
    parser.add_argument("--dahua-events", default=config.DAHUA_SNAP_EVENTS)
    parser.add_argument("--dahua-match-pre-seconds", type=float, default=config.DAHUA_MATCH_PRE_SECONDS)
    parser.add_argument("--dahua-match-post-seconds", type=float, default=config.DAHUA_MATCH_POST_SECONDS)
    parser.add_argument(
        "--dahua-require-live-input", type=int, choices=[0, 1],
        default=1 if config.DAHUA_REQUIRE_LIVE_INPUT else 0,
    )
    parser.add_argument(
        "--track-confirm-hits",
        type=int,
        default=config.STREAM_TRACK_CONFIRM_HITS,
        help="Minimum matched detections before a track is considered confirmed.",
    )
    parser.add_argument(
        "--track-smooth-alpha",
        type=float,
        default=config.STREAM_TRACK_SMOOTH_ALPHA,
        help="EMA alpha for track box smoothing (lower = more stable).",
    )
    parser.add_argument(
        "--track-deadband-px",
        type=float,
        default=config.STREAM_TRACK_DEADBAND_PX,
        help="Pixel deadband for smoothed track boxes.",
    )
    parser.add_argument(
        "--track-max-step-px",
        type=float,
        default=config.STREAM_TRACK_MAX_STEP_PX,
        help="Max per-update movement of a smoothed track box edge in pixels (0 disables).",
    )
    parser.add_argument(
        "--show",
        type=int,
        choices=[0, 1],
        default=0,
        help="Show live preview window during stream_event detection/tracking.",
    )
    parser.add_argument(
        "--preview-scale",
        type=float,
        default=1.0,
        help="Preview window resize scale for --show 1 (e.g., 0.7).",
    )
    parser.add_argument(
        "--preview-fullscreen",
        type=int,
        choices=[0, 1],
        default=0,
        help="Show preview window in fullscreen mode during stream_event.",
    )
    parser.add_argument(
        "--summary-only",
        type=int,
        choices=[0, 1],
        default=0,
        help="In stream_event mode: print only event summary lines and final stats to console.",
    )
    parser.add_argument(
        "--debug-tracking",
        type=int,
        choices=[0, 1],
        default=0,
        help="Emit detailed per-frame tracking diagnostics to the log for stream_event runs.",
    )
    parser.add_argument(
        "--min-event-hits",
        type=int,
        default=config.STREAM_MIN_EVENT_HITS,
        help="Minimum matched detections required before a track is finalized into an event.",
    )
    parser.add_argument(
        "--min-bed-persist-frames",
        type=int,
        default=config.STREAM_MIN_BED_PERSIST_FRAMES,
        help="Bed must persist for at least this many matched frames before being considered.",
    )
    parser.add_argument(
        "--vote-enable",
        type=int,
        choices=[0, 1],
        default=1 if config.STREAM_VOTE_ENABLE else 0,
        help="Enable event-level majority voting using sampled bed crops across the track.",
    )
    parser.add_argument(
        "--vote-every",
        type=int,
        default=config.STREAM_VOTE_EVERY_N_FRAMES,
        help="Sample one bed crop every N processed frames for voting.",
    )
    parser.add_argument(
        "--vote-max-samples",
        type=int,
        default=config.STREAM_VOTE_MAX_SAMPLES,
        help="Maximum number of sampled crops kept per track for voting.",
    )
    parser.add_argument(
        "--event-dedup",
        type=int,
        choices=[0, 1],
        default=1 if config.STREAM_EVENT_DEDUP_ENABLE else 0,
        help="Enable event-level deduplication for near-duplicate finalized tracks.",
    )
    parser.add_argument(
        "--event-dedup-window",
        type=int,
        default=config.STREAM_EVENT_DEDUP_WINDOW_FRAMES,
        help="Look-back window in frames for event deduplication.",
    )
    parser.add_argument(
        "--event-dedup-iou",
        type=float,
        default=config.STREAM_EVENT_DEDUP_IOU_THRESHOLD,
        help="IoU threshold for considering two finalized events duplicates.",
    )
    parser.add_argument(
        "--event-dedup-center-ratio",
        type=float,
        default=config.STREAM_EVENT_DEDUP_CENTER_DIST_RATIO,
        help="Center-distance threshold ratio (of frame diagonal) for event deduplication.",
    )
    parser.add_argument(
        "--new-track-ignore-lower-ratio",
        type=float,
        default=config.STREAM_NEW_TRACK_IGNORE_LOWER_RATIO,
        help=(
            "Ignore creation of NEW tracks when bed center (or truck center if no bed) "
            "is in the lower X ratio of image height. Example: 0.30 ignores bottom 30%%."
        ),
    )
    parser.add_argument(
        "--non-interactive-model-select",
        action="store_true",
        help="Disable interactive prompt if multiple models are found; highest-scored candidate is used.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Number of images/crops for acceptance tests (uses all if fewer are available).",
    )
    args = parser.parse_args()
    if not 0.0 < float(args.detect_conf) <= 1.0:
        parser.error("--detect-conf must be greater than 0 and less than or equal to 1")
    return args


def main() -> int:
    verify_startup_paths()
    args = parse_args()
    ok = False

    if args.mode == "stream_event":
        if not args.video_path:
            print("Error: --video-path is required when --mode stream_event")
            return 1
        detect_model = Path(args.detect_model) if args.detect_model else None
        cls1_model = Path(args.cls1_model) if args.cls1_model else None
        cls2_model = Path(args.cls2_model) if args.cls2_model else None
        cls3_model = Path(args.cls3_model) if args.cls3_model else None
        seg_model = Path(args.seg_model) if args.seg_model else None
        ok = run_stream_event(
            video_path=Path(args.video_path),
            detect_model_path=detect_model,
            cls1_model_path=cls1_model,
            cls2_model_path=cls2_model,
            cls3_model_path=cls3_model,
            seg_model_path=seg_model,
            missed_M=args.missed_M,
            iou_threshold=args.iou_threshold,
            merge_window_frames=args.merge_window,
            merge_iou_threshold=args.merge_iou,
            merge_center_dist_ratio=args.merge_center_ratio,
            edge_guard=bool(args.edge_guard),
            edge_margin=args.edge_margin,
            event_infer_mode=args.event_infer_mode,
            top2=bool(args.top2),
            every_n=args.every_n,
            crop_every_n_frames=args.crop_every,
            max_detect_fps=args.max_detect_fps,
            input_resize_width=args.input_resize_width,
            input_resize_height=args.input_resize_height,
            detect_roi_left_ratio=args.detect_roi_left_ratio,
            detect_roi_right_ratio=args.detect_roi_right_ratio,
            detect_device=args.detect_device,
            heavy_device=args.heavy_device,
            size_device=args.size_device,
            threaded_capture=bool(args.threaded_capture),
            size_show=bool(args.size_show),
            size_sampling_fps=args.size_sampling_fps,
            size_trigger_bottom_ratio=args.size_trigger_bottom_ratio,
            save_size_artifacts=bool(args.save_size_artifacts),
            save_violation_clips=bool(args.save_violation_clips),
            violation_clip_seconds=args.violation_clip_seconds,
            violation_output_dir=Path(args.violation_output_dir),
            violation_clip_queue_size=args.violation_clip_queue_size,
            early_decision=bool(args.early_decision),
            early_decision_min_bed_hits=args.early_decision_min_bed_hits,
            early_decision_check_every=args.early_decision_check_every,
            early_decision_min_crop_area=args.early_decision_min_crop_area,
            realtime_finalize_on_missed=bool(args.realtime_finalize_on_missed),
            api_enabled=bool(args.api_enabled),
            api_dry_run=bool(args.api_dry_run),
            api_debug=bool(args.api_debug),
            api_debug_show_token=bool(args.api_debug_show_token),
            api_health_enabled=bool(args.api_health_enabled),
            api_health_interval_seconds=args.api_health_interval_seconds,
            api_health_debug=bool(args.api_health_debug),
            api_camera_health_enabled=bool(args.api_camera_health_enabled),
            api_camera_health_interval_seconds=args.api_camera_health_interval_seconds,
            api_camera_health_debug=bool(args.api_camera_health_debug),
            api_camera_ip=args.api_camera_ip,
            api_camera_code=args.api_camera_code,
            api_camera_type=args.api_camera_type,
            api_upload_video=bool(args.api_upload_video),
            api_video_upload_variant=args.api_video_upload_variant,
            api_device_id=args.api_device_id,
            api_device_secret=args.api_device_secret,
            dahua_enabled=bool(args.dahua_enabled),
            dahua_use_plate_in_api=bool(args.dahua_use_plate_in_api),
            dahua_ip=args.dahua_ip,
            dahua_user=args.dahua_user,
            dahua_channel=args.dahua_channel,
            dahua_events=args.dahua_events,
            dahua_match_pre_seconds=args.dahua_match_pre_seconds,
            dahua_match_post_seconds=args.dahua_match_post_seconds,
            dahua_require_live_input=bool(args.dahua_require_live_input),
            detect_conf_threshold=args.detect_conf,
            seg_conf_threshold=args.seg_conf,
            bed_class_ids=args.bed_class_id,
            truck_class_ids=args.truck_class_id,
            allow_box_pseudo_truck=bool(args.allow_box_pseudo_truck),
            emit_machinery_events=bool(args.emit_machinery_events),
            show_preview=bool(args.show),
            preview_scale=args.preview_scale,
            preview_fullscreen=bool(args.preview_fullscreen),
            summary_only=bool(args.summary_only),
            debug_tracking=bool(args.debug_tracking),
            min_event_hits=args.min_event_hits,
            min_bed_persist_frames=args.min_bed_persist_frames,
            vote_enable=bool(args.vote_enable),
            vote_every_n_frames=args.vote_every,
            vote_max_samples=args.vote_max_samples,
            track_confirm_hits=args.track_confirm_hits,
            track_smooth_alpha=args.track_smooth_alpha,
            track_deadband_px=args.track_deadband_px,
            track_max_step_px=args.track_max_step_px,
            event_dedup_enable=bool(args.event_dedup),
            event_dedup_window_frames=args.event_dedup_window,
            event_dedup_iou_threshold=args.event_dedup_iou,
            event_dedup_center_dist_ratio=args.event_dedup_center_ratio,
            new_track_ignore_lower_ratio=args.new_track_ignore_lower_ratio,
        )
    else:
        if args.phase == "phase1":
            detect_model = Path(args.detect_model) if args.detect_model else None
            top1_only = False if args.all_crops else bool(args.top1_only)
            ok = run_phase1(
                input_images_dir=Path(args.input_dir),
                detect_model_path=detect_model,
                top1_only=top1_only,
                bed_class_ids=args.bed_class_id,
                bed_class_names=args.bed_class_name,
                detect_conf_threshold=args.detect_conf,
                interactive_model_select=not args.non_interactive_model_select,
                sample_size=args.sample_size,
            )
        elif args.phase == "phase2":
            cls1_model = Path(args.cls1_model) if args.cls1_model else None
            ok = run_phase2(
                phase1_crops_dir=Path(args.phase1_crops_dir),
                cls1_model_path=cls1_model,
                interactive_model_select=not args.non_interactive_model_select,
                sample_size=args.sample_size,
                covered_class_names=args.covered_class_name,
                uncovered_class_names=args.uncovered_class_name,
            )
        elif args.phase == "phase3":
            cls2_model = Path(args.cls2_model) if args.cls2_model else None
            ok = run_phase3(
                phase2_summary_csv=Path(args.phase2_summary_csv),
                cls2_model_path=cls2_model,
                interactive_model_select=not args.non_interactive_model_select,
                sample_size=args.sample_size,
                irregular_class_names=args.irregular_class_name,
                regular_class_names=args.regular_class_name,
            )
        elif args.phase == "phase4":
            cls3_model = Path(args.cls3_model) if args.cls3_model else None
            ok = run_phase4(
                phase3_summary_csv=Path(args.phase3_summary_csv),
                cls3_model_path=cls3_model,
                interactive_model_select=not args.non_interactive_model_select,
                sample_size=args.sample_size,
                sandlike_class_names=args.sandlike_class_name,
                ironbars_class_names=args.ironbars_class_name,
                unknown_class_names=args.unknown_class_name,
            )
        elif args.phase == "phase5":
            seg_model = Path(args.seg_model) if args.seg_model else None
            ok = run_phase5(
                phase2_summary_csv=Path(args.phase5_input_csv),
                seg_model_path=seg_model,
                interactive_model_select=not args.non_interactive_model_select,
                sample_size=args.sample_size,
                seg_conf_threshold=args.seg_conf,
            )

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
