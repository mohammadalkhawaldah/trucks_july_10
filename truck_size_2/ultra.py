try:
    import ultralytics
    from ultralytics import YOLO
except ImportError as e:
    raise SystemExit(
        "Ultralytics is missing. Reinstall it with: pip install ultralytics"
    ) from e

print(f"Ultralytics OK: {ultralytics.__version__}")
