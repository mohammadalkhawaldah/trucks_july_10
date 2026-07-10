# Orin Cold Start Runbook (Live Stream Event)

This is the step-by-step checklist to go from a powered-off Jetson/Orin to the live RTSP pipeline running in the same way as the current production run.

Generated: 2026-04-26

## 1) Power On And Log In

1. Power on the Orin and wait for Ubuntu to boot.
2. Log in as the `waste` user.

## 2) Basic Sanity Checks

Confirm time, storage, and camera reachability:

```bash
date
df -h / /mnt/ssd
ping -c 2 192.168.1.115
```

If `ping` fails, fix network first (Ethernet, router, IP).

## 3) Go To The Project Folder

This is the Git repo that contains the live pipeline code and the run command docs:

```bash
cd /mnt/ssd/waste_project/truk_pipline-main
```

If `/mnt/ssd` is not available, mount/repair storage first. Do not run from a random folder, because `main.py` must exist in the working directory.

## 4) Update The Code (Recommended)

```bash
git status -sb
git pull --ff-only
```

If `git pull` fails due to auth, either:

- Fix GitHub auth on the machine, or
- Continue with the currently checked-out version.

## 5) Activate The Python Environment

This project uses the shared venv:

```bash
source ~/waste_project/waste_env/bin/activate
python -V
```

Expected:

```text
(waste_env)
Python 3.10.x
```

## 6) Optional: Close Heavy Desktop Apps

To reduce swap pressure and reduce latency, close unnecessary applications before running (Firefox, VS Code, media players).

Quick check:

```bash
free -h
```

## 7) Optional: Start Health Logging (Manager Report)

If you want a real “last N hours” CPU/GPU/temperature report later, start `tegrastats` logging before the pipeline:

```bash
mkdir -p logs
tegrastats --interval 5000 | tee -a logs/tegrastats_$(date +%Y%m%d_%H%M%S).log
```

Stop it with `Ctrl+C` when done (or run it in another terminal tab).

## 8) Run The Live Pipeline (Current Production Command)

This is the current command used to run `stream_event` with the same parameters as the working run:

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

Notes:

- `--threaded-capture 1` is important to reduce RTSP stale-frame delay (keeps latest frame).
- `--detect-device cuda` keeps detector on GPU; heavy/size stay on CPU to reduce GPU memory pressure.
- `--show 0` disables preview windows for stability/performance.

## 9) Quick Runtime Checks

Confirm the process is running and check health:

```bash
ps -eo pid,etime,%cpu,%mem,rss,comm,args --sort=-%mem | head -20
tegrastats --interval 1000
```

If you see repeated:

```text
WARNING | RTSP read failed (x/180). Retrying...
```

That typically means the RTSP source didn’t deliver a fresh frame within timeout. Check camera connectivity and network stability.

## 10) Stop The Pipeline

In the pipeline terminal:

- Press `Ctrl+C` once and wait for exit.

If it does not stop:

```bash
pkill -f "python main.py.*--mode stream_event"
```

## Related Docs

- CPU/GPU snapshot report: `CPU_GPU_HEALTH_REPORT.md`
- Stream pipeline issue/solution summary: `STREAM_EVENT_NOTES.md`
- Short run-only doc: `RUN_STREAM_EVENT.md`
