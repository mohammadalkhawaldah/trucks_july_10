#!/usr/bin/env python3
"""
Safe TensorRT exporter for YOLO weights.

This avoids Ultralytics' direct TensorRT export path, which fuses the PyTorch
model on CUDA first and can trigger Jetson NVMap memory errors. The safer flow
is:
1. Export a CPU ONNX file with torch.onnx.export.
2. Build an FP16 TensorRT engine with trtexec.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert YOLO .pt to TensorRT .engine safely.")
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to the YOLO .pt weights file.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Square export image size. Default: 416.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output .engine path. Defaults to <weights>.engine.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset used for the intermediate export.",
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=1024,
        help="TensorRT workspace size in MiB passed to trtexec.",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Export a dynamic ONNX profile and build a matching TensorRT engine.",
    )
    parser.add_argument(
        "--keep-onnx",
        action="store_true",
        help="Keep the intermediate ONNX file after engine creation.",
    )
    parser.add_argument(
        "--trtexec",
        type=Path,
        default=None,
        help="Optional path to trtexec. Defaults to /usr/src/tensorrt/bin/trtexec if available.",
    )
    parser.add_argument(
        "--method",
        choices=["trtexec", "ultralytics"],
        default="trtexec",
        help="Export method. trtexec is safer on Jetson and is the default.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Legacy Ultralytics export device. Used only with --method ultralytics.",
    )
    return parser.parse_args()


def _resolve_existing_path(path: Path) -> Path:
    """Resolve a path against common project roots."""
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        script_dir = Path(__file__).resolve().parent
        candidates.append((Path.cwd() / path).resolve())
        candidates.append((script_dir / path).resolve())
        candidates.append((script_dir.parent / path).resolve())

    seen: set[str] = set()
    unique_candidates: list[Path] = []
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if candidate.exists():
            return candidate

    tried = "\n  - ".join(str(candidate) for candidate in unique_candidates)
    raise FileNotFoundError(f"Could not find path:\n  - {tried}")


def _find_trtexec(explicit: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit if explicit.is_absolute() else (Path.cwd() / explicit).resolve())

    which = shutil.which("trtexec")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/usr/src/tensorrt/bin/trtexec"))
    candidates.append(Path("/usr/bin/trtexec"))

    seen: set[str] = set()
    unique_candidates: list[Path] = []
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    tried = "\n  - ".join(str(candidate) for candidate in unique_candidates)
    raise FileNotFoundError(
        "trtexec was not found. Tried:\n  - "
        + tried
        + "\nInstall TensorRT or pass --trtexec /usr/src/tensorrt/bin/trtexec"
    )


def _configure_export_flags(model: torch.nn.Module, *, dynamic: bool, fmt: str) -> None:
    for module in model.modules():
        if hasattr(module, "export"):
            module.export = True
        if hasattr(module, "dynamic"):
            module.dynamic = dynamic
        if hasattr(module, "format"):
            module.format = fmt
        if hasattr(module, "shape"):
            module.shape = None


def _patch_torch_onnx_without_onnx() -> bool:
    """Allow torch.onnx.export to complete when the optional `onnx` package is missing."""
    if importlib.util.find_spec("onnx") is not None:
        return False

    import torch.onnx._internal.onnx_proto_utils as onnx_proto_utils

    def _noop_add_onnxscript_fn(model_bytes: bytes, custom_opsets):
        return model_bytes

    onnx_proto_utils._add_onnxscript_fn = _noop_add_onnxscript_fn
    print("[WARN] Python package 'onnx' is missing; using a lightweight exporter fallback.")
    return True


def _prepare_torch_model(weights: Path, dynamic: bool) -> tuple[YOLO, torch.nn.Module, str]:
    yolo = YOLO(str(weights))
    task = str(getattr(yolo, "task", getattr(yolo.model, "task", "detect")))

    model = yolo.model
    model = model.to("cpu")
    model.eval()
    model.float()

    # Fuse on CPU so we do not allocate extra CUDA memory during export.
    try:
        fused = model.fuse()
        if fused is not None:
            model = fused
    except Exception as exc:
        print(f"[WARN] CPU fuse failed, continuing without fuse: {exc}")

    _configure_export_flags(model, dynamic=dynamic, fmt="onnx")
    return yolo, model, task


def _export_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    imgsz: int,
    opset: int,
    dynamic: bool,
    task: str,
) -> None:
    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32, device="cpu")
    output_names = ["output0", "output1"] if task == "segment" else ["output0"]

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {"images": {0: "batch", 2: "height", 3: "width"}}
        for output_name in output_names:
            dynamic_axes[output_name] = {0: "batch"}

    print(f"[INFO] Exporting ONNX on CPU -> {onnx_path}")
    _patch_torch_onnx_without_onnx()
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            opset_version=opset,
            do_constant_folding=True,
            input_names=["images"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            training=torch.onnx.TrainingMode.EVAL,
        )


def _build_engine_with_trtexec(
    trtexec_path: Path,
    onnx_path: Path,
    engine_path: Path,
    imgsz: int,
    workspace_mb: int,
    dynamic: bool,
) -> None:
    cmd = [
        str(trtexec_path),
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--fp16",
        f"--memPoolSize=workspace:{max(1, int(workspace_mb))}M",
        "--skipInference",
    ]

    if dynamic:
        shape = f"images:1x3x{imgsz}x{imgsz}"
        cmd.extend(
            [
                f"--minShapes={shape}",
                f"--optShapes={shape}",
                f"--maxShapes={shape}",
            ]
        )

    print("[INFO] Building TensorRT engine with trtexec...")
    print(f"[INFO] Command: {' '.join(str(part) for part in cmd)}")
    subprocess.run(cmd, check=True)


def _export_with_ultralytics(weights: Path, output: Path, imgsz: int, device: str, dynamic: bool) -> Path:
    print(
        "[INFO] Using Ultralytics direct engine export. "
        "This path may still be memory heavy on Jetson."
    )
    model = YOLO(str(weights))
    engine_path = model.export(
        format="engine",
        device=device,
        imgsz=imgsz,
        half=True,
        dynamic=dynamic,
        simplify=True,
    )
    return Path(engine_path) if engine_path else output


def main() -> int:
    args = parse_args()
    weights = _resolve_existing_path(args.weights)
    output = args.output if args.output is not None else weights.with_suffix(".engine")
    if not output.is_absolute():
        output = (Path.cwd() / output).resolve()
    else:
        output = output.resolve()

    if args.method == "ultralytics":
        engine_path = _export_with_ultralytics(
            weights=weights,
            output=output,
            imgsz=args.imgsz,
            device=args.device,
            dynamic=args.dynamic,
        )
        print(f"[OK] TensorRT engine saved to: {engine_path}")
        return 0

    trtexec_path = _find_trtexec(args.trtexec)
    onnx_path = output.with_suffix(".onnx")
    keep_onnx = bool(args.keep_onnx)
    success = False

    try:
        print(f"[INFO] Loading weights: {weights}")
        yolo, model, task = _prepare_torch_model(weights, args.dynamic)
        print(f"[INFO] Model task: {task}")
        _export_onnx(
            model=model,
            onnx_path=onnx_path,
            imgsz=args.imgsz,
            opset=args.opset,
            dynamic=args.dynamic,
            task=task,
        )
        del model
        del yolo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _build_engine_with_trtexec(
            trtexec_path=trtexec_path,
            onnx_path=onnx_path,
            engine_path=output,
            imgsz=args.imgsz,
            workspace_mb=args.workspace_mb,
            dynamic=args.dynamic,
        )
        success = True
        print(f"[OK] TensorRT engine saved to: {output}")
        return 0
    finally:
        if success and not keep_onnx and onnx_path.exists():
            onnx_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
