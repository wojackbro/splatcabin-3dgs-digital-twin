"""Extract frames from a video for 3DGS reconstruction.

For use with real car interior captures: record a 1-2 minute phone video
walking around the cabin, then extract sharp, evenly-spaced frames.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def compute_sharpness(frame: np.ndarray) -> float:
    """Laplacian variance as a proxy for image sharpness."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    target_frames: int = 200,
    sharpness_threshold: float = 50.0,
    min_interval_ms: float = 200.0,
) -> list[Path]:
    """Extract evenly-spaced, sharp frames from a video.

    Args:
        video_path: Path to input video.
        output_dir: Directory to save extracted frames.
        target_frames: Approximate number of frames to extract.
        sharpness_threshold: Minimum Laplacian variance to keep a frame.
        min_interval_ms: Minimum time between extracted frames.

    Returns:
        List of paths to saved frames.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration_ms = total_frames / fps * 1000

    target_interval = max(min_interval_ms, duration_ms / target_frames)

    saved_paths = []
    last_saved_ms = -target_interval
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if current_ms - last_saved_ms < target_interval:
            frame_idx += 1
            continue

        sharpness = compute_sharpness(frame)
        if sharpness < sharpness_threshold:
            frame_idx += 1
            continue

        out_path = output_dir / f"{len(saved_paths):04d}.png"
        cv2.imwrite(str(out_path), frame)
        saved_paths.append(out_path)
        last_saved_ms = current_ms
        frame_idx += 1

    cap.release()
    print(f"Extracted {len(saved_paths)} frames from {video_path.name}")
    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from video")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--output", "-o", default="data/raw/frames",
                        help="Output directory")
    parser.add_argument("--num-frames", "-n", type=int, default=200)
    parser.add_argument("--sharpness", type=float, default=50.0)
    args = parser.parse_args()

    extract_frames(args.video, args.output, args.num_frames, args.sharpness)


if __name__ == "__main__":
    main()
