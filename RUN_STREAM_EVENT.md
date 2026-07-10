# Live Stream Event Runbook

This is the current Jetson/Orin RTSP command used for the live truck pipeline.

## Project Folder

Use this folder on the truck machine:

```bash
cd /mnt/ssd/waste_project/truk_pipline-main
```

If your checkout is under the home folder instead, use:

```bash
cd ~/waste_project/truk_pipline-main
```

## Virtual Environment

Activate the existing environment:

```bash
source ~/waste_project/waste_env/bin/activate
```

The shell prompt should show:

```text
(waste_env)
```

## Production Command

This command keeps the detector on GPU, keeps heavy/size estimation on CPU, disables preview windows, saves violation clips, and uses the latest-frame RTSP capture path.

```bash
python main.py \
  --video-path "rtsp://admin:12345@192.168.1.115:554/live/0/SUB" \
  --mode stream_event \
  --input-resize-width 640 \
  --input-resize-height 360 \
  --every_n 2 \
  --max-detect-fps 4 \
  --missed_M 6 \
  --show 0 \
  --size-show 0 \
  --preview-scale 0.5 \
  --size-sampling-fps 0.1 \
  --size-trigger-bottom-ratio 0.90 \
  --save-size-artifacts 1 \
  --detect-conf 0.10 \
  --edge_guard 0 \
  --track-confirm-hits 3 \
  --min-event-hits 4 \
  --min-bed-persist-frames 3 \
  --detect-roi-left-ratio 0.0 \
  --detect-roi-right-ratio 0.0 \
  --detect-device cuda \
  --heavy-device cpu \
  --size-device cpu \
  --threaded-capture 1 \
  --summary-only 1 \
  --save-violation-clips 1 \
  --violation-clip-seconds 12 \
  --non-interactive-model-select
```

## Why These Parameters

- `--threaded-capture 1` keeps reading the RTSP stream in the background and keeps only the latest frame, which reduces stale-frame delay.
- `--detect-device cuda` puts the truck detector on GPU.
- `--heavy-device cpu` and `--size-device cpu` keep classification and size estimation off the GPU to reduce CUDA memory pressure.
- `--show 0` avoids OpenCV preview-window overhead during production.
- `--missed_M 6` shortens the event tail after a truck leaves the scene.
- `--size-sampling-fps 0.1` reduces independent size-tracker load. The code has a main-event fallback for fill estimation when the size tracker misses.
- `--save-violation-clips 1` saves a short MP4 for finalized violations.

## Health Logging For Long Tests

Start this before a long production run if a manager report is needed:

```bash
mkdir -p logs
tegrastats --interval 5000 | tee -a logs/tegrastats_$(date +%Y%m%d_%H%M%S).log
```

This records RAM, swap, CPU load, GPU load, temperature, and power every 5 seconds.

## Common Checks

Check the running process:

```bash
ps -eo pid,etime,%cpu,%mem,rss,comm,args --sort=-%mem | head -20
```

Check live Jetson health:

```bash
tegrastats --interval 1000
```

Stop `tegrastats` with `Ctrl+C`.

## Notes

Generated outputs are intentionally not committed:

- `outputs/`
- `logs/`
- `truck_size_2/auto_outputs/`
- `truck_size_2/violations/`
- image files such as `.jpg` and `.png`
- video files such as `.mp4`, `.avi`, `.mov`, `.mkv`
