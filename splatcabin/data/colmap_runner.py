"""Automate COLMAP sparse reconstruction from multi-view images.

Produces the directory structure gsplat expects:
    <output_dir>/
        images/          # input images (symlinked or copied)
        sparse/0/        # cameras.bin, images.bin, points3D.bin
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np


def check_colmap_available() -> bool:
    """Check if COLMAP is installed and accessible."""
    return shutil.which("colmap") is not None


def run_colmap_cli(
    image_dir: str | Path,
    output_dir: str | Path,
    camera_model: str = "PINHOLE",
    use_gpu: bool = True,
    matcher: str = "exhaustive",
    max_image_size: int = 1024,
) -> Path:
    """Run the COLMAP SfM pipeline via CLI commands.

    Args:
        image_dir: Directory containing input images.
        output_dir: Directory for COLMAP output.
        camera_model: Camera model (PINHOLE, SIMPLE_RADIAL, etc.).
        use_gpu: Whether to use GPU for feature extraction/matching.
        matcher: Feature matcher type (exhaustive or sequential).
        max_image_size: Maximum image dimension for feature extraction.

    Returns:
        Path to the sparse reconstruction directory.
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    db_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    images_link = output_dir / "images"

    output_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    if not images_link.exists():
        images_link.symlink_to(image_dir.resolve())

    gpu_flag = "1" if use_gpu else "0"

    print("=== Step 1/3: Feature extraction ===")
    subprocess.run([
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--ImageReader.camera_model", camera_model,
        "--ImageReader.single_camera", "1",
        "--SiftExtraction.use_gpu", gpu_flag,
        "--SiftExtraction.max_image_size", str(max_image_size),
    ], check=True)

    print("=== Step 2/3: Feature matching ===")
    if matcher == "exhaustive":
        subprocess.run([
            "colmap", "exhaustive_matcher",
            "--database_path", str(db_path),
            "--SiftMatching.use_gpu", gpu_flag,
        ], check=True)
    elif matcher == "sequential":
        subprocess.run([
            "colmap", "sequential_matcher",
            "--database_path", str(db_path),
            "--SiftMatching.use_gpu", gpu_flag,
        ], check=True)
    else:
        raise ValueError(f"Unknown matcher: {matcher}")

    print("=== Step 3/3: Sparse reconstruction (mapper) ===")
    subprocess.run([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--output_path", str(sparse_dir),
    ], check=True)

    model_dir = sparse_dir / "0"
    if not model_dir.exists():
        candidates = sorted(sparse_dir.iterdir())
        if candidates:
            model_dir = candidates[0]
        else:
            raise RuntimeError("COLMAP mapper produced no output.")

    print(f"Sparse reconstruction complete: {model_dir}")
    return model_dir


def run_colmap_pycolmap(
    image_dir: str | Path,
    output_dir: str | Path,
    camera_model: str = "PINHOLE",
    max_image_size: int = 1024,
) -> Path:
    """Run COLMAP via the pycolmap Python bindings (no CLI needed).

    Requires: pip install pycolmap
    """
    try:
        import pycolmap
    except ImportError:
        raise ImportError("pycolmap not installed. Run: pip install pycolmap")

    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_link = output_dir / "images"
    if not images_link.exists():
        images_link.symlink_to(image_dir.resolve())

    db_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    print("=== Running pycolmap incremental reconstruction ===")
    reconstruction = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(image_dir),
        output_path=str(sparse_dir.parent),
        options=pycolmap.IncrementalPipelineOptions(
            max_image_size=max_image_size,
        ),
    )

    if not reconstruction:
        raise RuntimeError("pycolmap reconstruction failed.")

    print(f"Reconstruction complete: {sparse_dir}")
    return sparse_dir


def create_colmap_from_known_cameras(
    image_dir: str | Path,
    cameras_json: str | Path,
    output_dir: str | Path,
) -> Path:
    """Create COLMAP-format files from known camera parameters.

    When using Blender renders with known camera poses, we can skip
    the SfM pipeline and directly write the COLMAP binary files.
    This is faster and more reliable for synthetic data.
    """
    import json
    import struct

    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    sparse_dir = output_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    images_link = output_dir / "images"
    if not images_link.exists():
        images_link.symlink_to(image_dir.resolve())

    with open(cameras_json) as f:
        cam_data = json.load(f)

    intrinsics = cam_data["intrinsics"]
    frames = cam_data["frames"]

    _write_cameras_bin(sparse_dir / "cameras.bin", intrinsics)
    _write_images_bin(sparse_dir / "images.bin", frames)
    _write_points3d_bin(sparse_dir / "points3D.bin")

    print(f"Created COLMAP files from known cameras: {sparse_dir}")
    return sparse_dir


def _write_cameras_bin(path: Path, intrinsics: dict) -> None:
    """Write cameras.bin in COLMAP binary format (single PINHOLE camera)."""
    with open(path, "wb") as f:
        num_cameras = 1
        f.write(struct.pack("<Q", num_cameras))
        camera_id = 1
        model_id = 1  # PINHOLE
        width = intrinsics["w"]
        height = intrinsics["h"]
        f.write(struct.pack("<I", camera_id))
        f.write(struct.pack("<i", model_id))
        f.write(struct.pack("<Q", width))
        f.write(struct.pack("<Q", height))
        # PINHOLE params: fx, fy, cx, cy
        for param in [intrinsics["fx"], intrinsics["fy"],
                       intrinsics["cx"], intrinsics["cy"]]:
            f.write(struct.pack("<d", param))


def _write_images_bin(path: Path, frames: list[dict]) -> None:
    """Write images.bin in COLMAP binary format."""
    import struct

    def rotation_matrix_to_quaternion(R: list[list[float]]) -> tuple:
        """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
        R = np.array(R)
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        return (w, x, y, z)

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(frames)))
        for i, frame in enumerate(frames):
            image_id = i + 1
            ext = frame["extrinsics"]
            qw, qx, qy, qz = rotation_matrix_to_quaternion(ext["R"])
            tx, ty, tz = ext["t"]
            camera_id = 1

            f.write(struct.pack("<I", image_id))
            f.write(struct.pack("<d", qw))
            f.write(struct.pack("<d", qx))
            f.write(struct.pack("<d", qy))
            f.write(struct.pack("<d", qz))
            f.write(struct.pack("<d", tx))
            f.write(struct.pack("<d", ty))
            f.write(struct.pack("<d", tz))
            f.write(struct.pack("<I", camera_id))

            name = Path(frame["file_path"]).name
            f.write(name.encode("utf-8") + b"\x00")

            # No 2D points for synthetic data
            f.write(struct.pack("<Q", 0))


def _write_points3d_bin(path: Path) -> None:
    """Write an empty points3D.bin."""
    import struct
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run COLMAP on images")
    parser.add_argument("--image-dir", required=True, help="Input image directory")
    parser.add_argument("--output-dir", default="data/colmap")
    parser.add_argument("--cameras-json", default=None,
                        help="If provided, skip SfM and use known cameras")
    parser.add_argument("--camera-model", default="PINHOLE")
    parser.add_argument("--use-gpu", action="store_true", default=True)
    parser.add_argument("--matcher", default="exhaustive")
    parser.add_argument("--max-image-size", type=int, default=1024)
    parser.add_argument("--use-pycolmap", action="store_true",
                        help="Use pycolmap Python bindings instead of CLI")
    args = parser.parse_args()

    if args.cameras_json:
        create_colmap_from_known_cameras(
            args.image_dir, args.cameras_json, args.output_dir,
        )
    elif args.use_pycolmap:
        run_colmap_pycolmap(
            args.image_dir, args.output_dir,
            args.camera_model, args.max_image_size,
        )
    else:
        if not check_colmap_available():
            print("COLMAP CLI not found. Install it or use --use-pycolmap.")
            return
        run_colmap_cli(
            args.image_dir, args.output_dir,
            args.camera_model, args.use_gpu,
            args.matcher, args.max_image_size,
        )


if __name__ == "__main__":
    main()
