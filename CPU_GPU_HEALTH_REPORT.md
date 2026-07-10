# CPU/GPU Health Report

Generated: 2026-04-26 19:22 +03

## Scope

This report summarizes the current health of the running truck detection system, including CPU load, GPU activity, memory usage, swap usage, and temperature.

Important limitation: the machine uptime at the time of checking was about 2 hours and 23 minutes, and the current pipeline process had been running for about 1 hour and 7 minutes. Therefore, a complete 3-hour historical health report is not available from the current boot. The findings below are based on the available runtime, current process statistics, `tegrastats`, and recent kernel logs.

## Running Pipeline

The active stream pipeline process was:

```text
PID: 16327
Runtime: about 1 hour 7 minutes
CPU usage: about 72%
Memory usage: about 18.3% of system RAM
Resident memory: about 1.43 GB
Mode: stream_event
Detection device: CUDA/GPU
Heavy model device: CPU
Size model device: CPU
Display preview: disabled with --show 0
```

The pipeline itself is not using excessive memory for this workload. Its memory use is significant but reasonable for a live YOLO/video-processing process.

## System Memory

System memory at the time of checking:

```text
RAM total:      7.4 GiB
RAM used:       5.6 GiB
RAM available:  1.7 GiB
Swap total:     3.7 GiB
Swap used:      2.8 GiB
```

Memory pressure is the main concern. Swap usage is high, which means the system has already moved a large amount of memory to disk-backed swap. Heavy swap usage can increase latency and may contribute to delayed event printing if the system starts paging actively.

Other desktop applications, especially Firefox, VS Code, and the graphical desktop environment, were also consuming substantial RAM alongside the pipeline.

## CPU Health

The CPU was active but not continuously overloaded.

Observed behavior:

```text
Overall system load average: about 2.7-2.9
Pipeline CPU usage: about 72%
Individual CPU cores: mixed usage, with short spikes up to 100% on one core
```

This indicates the CPU has workload pressure, but the system is not fully CPU-saturated across all cores. Short single-core spikes are normal for this type of video pipeline.

## GPU Health

On this Jetson/Orin system, `nvidia-smi` does not provide useful per-process GPU memory or utilization. It reports GPU memory and utilization as not supported. Therefore, `tegrastats` is the correct source for GPU health.

Observed GPU load from `tegrastats`:

```text
GR3D/GPU utilization during sample: about 6% to 59%
```

The GPU is active and being used by the detector, but it was not continuously pinned at 100% during the sample. This is a good sign: GPU acceleration is working, and the GPU still appears to have some headroom.

## Temperature

Temperature readings from `tegrastats`:

```text
CPU temperature: about 66.0-67.2 C
GPU temperature: about 65.9-66.3 C
SoC temperature: about 64.7-66.3 C
```

These temperatures are acceptable for the current workload. No evidence of critical thermal shutdown was found.

The kernel log did show repeated `hot-surface-alert` cooling state changes between about 17:30 and 18:18:

```text
hot-surface-alert cooling state changes: 184 entries
```

These alerts indicate thermal management activity around surface temperature. They do not by themselves prove a critical overheating failure, but they should be monitored if the device is expected to run continuously in production.

## Kernel / Error Health

Recent kernel logs were checked for severe memory or GPU errors.

No recent entries were found for:

```text
OOM kill
Out of memory
Killed process
CUDA allocation failure
CUBLAS failure
NVMap allocation failure
GPU driver crash
```

This means there was no clear evidence of a current memory crash or CUDA failure during the checked period.

## Manager Summary

The system is currently operational. GPU acceleration is active, CPU usage is moderate, and CPU/GPU temperatures are stable around 66-67 C. No critical GPU, CUDA, or out-of-memory errors were found in the recent logs.

The main risk is memory pressure. The system has only about 1.7 GiB available RAM and is already using about 2.8 GiB of swap. High swap usage can increase latency and may contribute to delayed event output.

Recommended actions:

1. Close unnecessary Firefox, VS Code, media player, and desktop applications before production runs.
2. Keep detection on GPU with `--detect-device cuda`.
3. Keep preview disabled with `--show 0` during production.
4. Start continuous `tegrastats` logging for a real 3-hour health report.
5. Monitor repeated `hot-surface-alert` messages during long runs.

## Command For Future 3-Hour Logging

To collect a real historical health report, run this before starting the production test:

```bash
mkdir -p logs
tegrastats --interval 5000 | tee -a logs/tegrastats_$(date +%Y%m%d_%H%M%S).log
```

This will save CPU, GPU, memory, swap, temperature, and power information every 5 seconds.
