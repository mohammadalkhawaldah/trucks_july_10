from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VideoProcessingResult:
    success: bool
    final_path: Path
    original_path: Path
    original_size_bytes: int = 0
    final_size_bytes: int = 0
    duration_seconds: float = 0.0
    compressed: bool = False
    retry_used: bool = False
    compression_attempts: int = 0
    error: str = ""
    codec: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    encoder: str = ""

    def metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data["final_path"] = str(self.final_path)
        data["original_path"] = str(self.original_path)
        return data


def inspect_video(path: Path, timeout_seconds: float = 15.0) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,bit_rate,duration",
        "-show_entries", "format=duration,size,bit_rate", "-of", "json", str(path),
    ]
    completed = subprocess.run(command, check=True, timeout=timeout_seconds, capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise ValueError("ffprobe found no video stream")
    stream = streams[0]
    fmt = payload.get("format") or {}
    duration = float(stream.get("duration") or fmt.get("duration") or 0.0)
    fraction = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
    numerator, denominator = fraction.split("/", 1)
    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
    size = path.stat().st_size
    if duration <= 0 or size <= 0:
        raise ValueError("video has non-positive duration or size")
    return {
        "codec": str(stream.get("codec_name") or ""), "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0), "fps": fps, "duration_seconds": duration,
        "size_bytes": size, "bit_rate": int(stream.get("bit_rate") or fmt.get("bit_rate") or 0),
    }


def _even_scale_filter(max_width: int, max_height: int, max_fps: float) -> str:
    return (
        f"scale='min({max_width},iw)':'min({max_height},ih)':force_original_aspect_ratio=decrease,"
        f"scale=trunc(iw/2)*2:trunc(ih/2)*2,fps={max_fps:g}"
    )


def _encode(source: Path, destination: Path, *, duration: float, payload_bytes: int,
            encoder: str, max_width: int, max_height: int, max_fps: float,
            timeout_seconds: float, aggressive: bool) -> tuple[int, str]:
    safety = 0.82 if aggressive else 0.90
    bitrate = int(payload_bytes * 8 * safety / max(duration, 0.25))
    bitrate = max(250_000, min(bitrate, 3_000_000 if aggressive else 4_000_000))
    destination.unlink(missing_ok=True)
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-map", "0:v:0", "-an", "-vf", _even_scale_filter(max_width, max_height, max_fps),
        "-c:v", encoder, "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-b:v", str(bitrate), "-maxrate", str(bitrate), "-bufsize", str(bitrate * 2),
        "-movflags", "+faststart", str(destination),
    ]
    try:
        subprocess.run(command, check=True, timeout=timeout_seconds, capture_output=True, text=True)
        return bitrate, ""
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        stderr = getattr(exc, "stderr", "") or str(exc)
        destination.unlink(missing_ok=True)
        return bitrate, stderr[-2000:]


def process_violation_video(
    original_path: Path, final_path: Path, logger, *, target_bytes: int = 3_500_000,
    hard_limit_bytes: int = 4_000_000, payload_bytes: int = 3_350_000,
    enabled: bool = True, encoder: str = "libx264", max_width: int = 640,
    max_height: int = 360, max_fps: float = 15.0, timeout_seconds: float = 60.0,
    max_retries: int = 1,
) -> VideoProcessingResult:
    original_path, final_path = Path(original_path).resolve(), Path(final_path).resolve()
    result = VideoProcessingResult(False, final_path, original_path, encoder=encoder)
    try:
        original = inspect_video(original_path)
        result.original_size_bytes = original["size_bytes"]
        result.duration_seconds = original["duration_seconds"]
        result.codec, result.width, result.height, result.fps = (
            original["codec"], original["width"], original["height"], original["fps"]
        )
        logger.info("Violation original clip saved: path=%s size_bytes=%s duration_seconds=%.3f",
                    original_path, result.original_size_bytes, result.duration_seconds)
        logger.info("Violation video inspection: codec=%s resolution=%sx%s fps=%.3f",
                    result.codec, result.width, result.height, result.fps)
        if not enabled or result.original_size_bytes < target_bytes:
            os.replace(original_path, final_path)
            result.original_path = final_path
            final = inspect_video(final_path)
            result.success, result.final_size_bytes = True, final["size_bytes"]
            logger.info("Violation compression skipped: reason=%s size_bytes=%s target_bytes=%s",
                        "disabled" if not enabled else "below_target", result.final_size_bytes, target_bytes)
            return result

        attempts = 1 + min(1, max(0, int(max_retries)))
        compressed_temp = final_path.with_name(f".{final_path.stem}.compressed.tmp{final_path.suffix}")
        for attempt in range(attempts):
            aggressive = attempt > 0
            bitrate, error = _encode(
                original_path, compressed_temp, duration=result.duration_seconds,
                payload_bytes=payload_bytes, encoder=encoder,
                max_width=512 if aggressive else max_width,
                max_height=288 if aggressive else max_height,
                max_fps=min(12.0, max_fps) if aggressive else max_fps,
                timeout_seconds=timeout_seconds, aggressive=aggressive,
            )
            result.compression_attempts += 1
            result.retry_used = aggressive
            logger.info("Violation compression started: original_bytes=%s target_bytes=%s target_bitrate_bps=%s attempt=%s",
                        result.original_size_bytes, target_bytes, bitrate, attempt + 1)
            if error:
                result.error = error
                continue
            compressed = inspect_video(compressed_temp)
            if compressed["size_bytes"] < target_bytes or (aggressive and compressed["size_bytes"] < hard_limit_bytes):
                evidence_path = final_path.with_name(f"{final_path.stem}_original{final_path.suffix}")
                os.replace(original_path, evidence_path)
                result.original_path = evidence_path
                os.replace(compressed_temp, final_path)
                final = inspect_video(final_path)
                result.success, result.compressed, result.final_size_bytes = True, True, final["size_bytes"]
                result.error = ""
                result.codec, result.width, result.height, result.fps = (
                    final["codec"], final["width"], final["height"], final["fps"]
                )
                logger.info("Violation compression succeeded: final_path=%s final_bytes=%s codec=%s resolution=%sx%s fps=%.3f",
                            final_path, result.final_size_bytes, result.codec, result.width, result.height, result.fps)
                return result
            result.error = f"compressed output remains too large: {compressed['size_bytes']} bytes"
            compressed_temp.unlink(missing_ok=True)

        # Compression failed: publish the untouched original as local evidence, but readiness metadata
        # will allow the independent API hard-size guard to reject it.
        os.replace(original_path, final_path)
        result.original_path = final_path
        final = inspect_video(final_path)
        result.success, result.final_size_bytes = True, final["size_bytes"]
        logger.error("Violation compression failed; original evidence preserved: path=%s error=%s",
                     final_path, result.error)
        return result
    except Exception as exc:
        result.error = str(exc)
        logger.exception("Violation video processing failed: %s", original_path)
        return result
