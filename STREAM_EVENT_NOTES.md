# Stream Event Pipeline Notes

This file summarizes the main live RTSP pipeline problems found during tuning and the solutions implemented.

## Current Context

The live command uses:

```bash
python main.py --mode stream_event
```

Important files:

```text
main.py
src/stream_pipeline.py
src/size_event_pipeline.py
src/config.py
```

The active IDE tab may be `truck_size_2/auto_select_truck_frames.py`, but the live RTSP stream command enters through `main.py` and mainly runs `src/stream_pipeline.py`.

## Main Problems

### 1. Long Event Delay

Events were printing more than 40 seconds late.

Root causes:

- CPU-only detection was too slow for real-time RTSP.
- The stream could process stale queued RTSP frames.
- Event emission could wait for a separate size-estimation event for up to `PENDING_SIZE_MAX_WAIT_FRAMES = 180`.
- A large missing-track tail delayed finalization after a truck left the scene.

### 2. CUDA Allocation Failure

The GPU detector previously hit CUDA allocation errors such as:

```text
CUBLAS_STATUS_ALLOC_FAILED
```

This was likely made worse by tight system memory and swap pressure on the Jetson/Orin device.

### 3. Size Estimation Missing Or Late

Some events had no matched size result:

```json
"fill_estimation": {
  "status": "unavailable",
  "fill_percentage": null,
  "raw_output": "No matched size event"
}
```

The independent size tracker could miss the same truck, especially when sampling sparsely or when the main event was short.

### 4. Memory Pressure

The pipeline process itself was reasonable, but the full desktop environment, Firefox, VS Code, and other tools pushed the system into heavy swap usage.

Observed example:

```text
RAM used: about 5.6 GiB / 7.4 GiB
Swap used: about 2.8 GiB / 3.7 GiB
Pipeline RSS: about 1.43 GiB
```

High swap usage can add latency.

## Implemented Solutions

### Latest-Frame RTSP Capture

The live command now uses:

```bash
--threaded-capture 1
```

This drains RTSP frames continuously and keeps only the newest frame for processing, reducing stale-frame delay.

### GPU Detector With CPU Heavy/Size Tasks

Recommended production split:

```bash
--detect-device cuda
--heavy-device cpu
--size-device cpu
```

This uses GPU acceleration for the frequent detector while avoiding putting all models on GPU at the same time.

### Smaller Event Tail

The live command now uses:

```bash
--missed_M 6
```

This reduces the delay after a truck leaves the scene.

### Preview Disabled

The production command uses:

```bash
--show 0
--size-show 0
```

This avoids GUI preview overhead and OpenCV window issues.

### Main-Event Fill Fallback

`src/stream_pipeline.py` now keeps the main selected truck crop privately while building an event. If the independent size tracker does not produce a matched fill result, the pipeline estimates fill directly from the main event crop and emits the event instead of waiting for the old timeout.

The fallback method is recorded as:

```text
main_event_fallback
```

Private crop objects are stripped before writing final JSON output.

### Detector Inference Size Optimization

The detector now uses a stride-rounded image size based on the actual resized frame. This avoids unnecessarily heavy square inference when the input is `640x360`.

### CUDA Runtime Fallback

Detection catches CUDA allocation/runtime errors such as CUBLAS allocation failures and can fall back to CPU instead of crashing the whole process.

### Violation Clip Saving

The pipeline supports saving short MP4 clips for finalized violations:

```bash
--save-violation-clips 1
--violation-clip-seconds 12
```

Generated clips are output artifacts and are not committed to Git.

## Current Recommended Command

See `RUN_STREAM_EVENT.md` for the full start command.

The key production choices are:

```text
detect-device: cuda
heavy-device: cpu
size-device: cpu
threaded-capture: 1
show: 0
missed_M: 6
size-sampling-fps: 0.1
```

## Current Health Summary

At the time of the latest health check:

```text
Pipeline PID: 16327
Runtime: about 1 hour 7 minutes
Pipeline CPU: about 72%
Pipeline RSS: about 1.43 GB
GPU/GR3D utilization sample: about 6% to 59%
CPU temperature: about 66.0-67.2 C
GPU temperature: about 65.9-66.3 C
```

No recent OOM kill, CUBLAS failure, or CUDA allocation failure was found in kernel logs during that check.

Main remaining risk:

```text
High swap usage and overall memory pressure from desktop applications.
```

## Next Recommendations

1. Close unnecessary Firefox, VS Code, media player, and desktop windows before production tests.
2. Keep the detector on GPU and heavy/size tasks on CPU.
3. Keep preview disabled for production.
4. Start `tegrastats` logging before long tests.
5. Revisit size-estimation quality after the delay problem is stable.
