"""Shared, dependency-light helpers for the original graduation programs.

The detection algorithms and default thresholds remain those used by a.py/b.py.
This module only makes paths, configuration, and pure decisions testable.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Thresholds:
    """Original fixed thresholds; override with EXAM_* environment variables."""

    mouth_lip_distance_px: float = 30.0
    direction_degrees: float = 15.0
    pitch_degrees: float = 11.0
    motion_score: float = 0.9
    motion_buffer_frames: int = 90
    texture_laplacian_variance: float = 10.0
    yolo_confidence: float = 0.5
    yolo_nms_score: float = 0.5
    yolo_nms_iou: float = 0.4

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Thresholds":
        env = os.environ if environ is None else environ
        values = {}
        for field_name in cls.__dataclass_fields__:
            key = "EXAM_" + field_name.upper()
            if key in env:
                raw = env[key]
                values[field_name] = int(raw) if field_name.endswith("frames") else float(raw)
        return cls(**values)


def project_path(*parts: str) -> Path:
    """Resolve a repository-relative path independently of the working directory."""
    return PROJECT_ROOT.joinpath(*parts)


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required local file(s): " + ", ".join(missing)
            + ". See README.md#external-models-and-private-data."
        )


def sorted_reference_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Reference-image folder does not exist: {folder}")
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name.casefold(),
    )


def pair_names_with_encodings(names: Sequence[str], image_paths: Sequence[Path], encodings: Sequence[object | None]):
    """Pair each usable encoding with its own image/name, preventing index drift.

    Names and images are paired in sorted-image order before encoding. An image
    with no detected face is skipped together with its name. Extra names/images
    are ignored rather than shifting later matches.
    """
    paired_names: list[str] = []
    paired_encodings: list[object] = []
    for name, _image_path, encoding in zip(names, image_paths, encodings):
        if encoding is not None:
            paired_names.append(name)
            paired_encodings.append(encoding)
    return paired_names, paired_encodings


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def mouth_lip_distance(points: Sequence[tuple[float, float]]) -> float:
    """Original a.py/b.py calculation from mouth landmarks 48..67."""
    if len(points) != 20:
        raise ValueError("Expected 20 mouth landmark points (indices 48-67)")
    top = _distance(points[3], points[9])
    bottom = _distance(points[2], points[10])
    return (top + bottom) / 2


def mouth_is_open(points: Sequence[tuple[float, float]], threshold: float = 30.0) -> bool:
    return mouth_lip_distance(points) > threshold


def direction_changed(initial, current, thresholds: Thresholds = Thresholds()) -> bool:
    initial_yaw, initial_pitch, initial_roll = initial
    yaw, pitch, roll = current
    return (
        abs(yaw - initial_yaw) > thresholds.direction_degrees
        or abs(pitch - initial_pitch) > thresholds.pitch_degrees
        or abs(roll - initial_roll) > thresholds.direction_degrees
    )


def object_warnings(class_names: Iterable[str]) -> tuple[int, int, bool, bool]:
    names = list(class_names)
    person_count = names.count("person")
    phone_count = names.count("cell phone")
    return person_count, phone_count, person_count > 1, phone_count >= 1


def choose_dnn_backend(cuda_available: bool) -> str:
    """Prefer the original CUDA path, otherwise use OpenCV's CPU backend."""
    return "cuda" if cuda_available else "cpu"
