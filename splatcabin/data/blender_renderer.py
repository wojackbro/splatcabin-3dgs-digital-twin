"""Render multi-view RGB+depth images of a car interior using Blender's Python API.

This script is designed to be run via Blender's bundled Python:
    blender --background --python splatcabin/data/blender_renderer.py -- --config configs/default.yaml

It can also generate camera intrinsics/extrinsics for COLMAP compatibility.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

# Blender imports -- only available inside Blender's Python
try:
    import bpy
    import mathutils

    HAS_BLENDER = True
except ImportError:
    HAS_BLENDER = False


def setup_scene(resolution: tuple[int, int]) -> None:
    """Configure render settings for RGB + depth output."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 128
    scene.cycles.use_denoising = True
    scene.render.resolution_x = resolution[0]
    scene.render.resolution_y = resolution[1]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = True

    scene.use_nodes = True
    tree = scene.node_tree
    for node in tree.nodes:
        tree.nodes.remove(node)

    render_layers = tree.nodes.new("CompositorNodeRLayers")
    output_rgb = tree.nodes.new("CompositorNodeOutputFile")
    output_rgb.label = "RGB Output"
    output_rgb.base_path = ""
    output_rgb.format.file_format = "PNG"

    output_depth = tree.nodes.new("CompositorNodeOutputFile")
    output_depth.label = "Depth Output"
    output_depth.base_path = ""
    output_depth.format.file_format = "OPEN_EXR"
    output_depth.format.color_depth = "32"

    tree.links.new(render_layers.outputs["Image"], output_rgb.inputs[0])
    tree.links.new(render_layers.outputs["Depth"], output_depth.inputs[0])


def setup_camera(fov: float) -> bpy.types.Object:
    """Create or retrieve the scene camera with given FOV."""
    cam_data = bpy.data.cameras.get("SplatCabinCam")
    if cam_data is None:
        cam_data = bpy.data.cameras.new("SplatCabinCam")
    cam_data.type = "PERSP"
    cam_data.angle = math.radians(fov)
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0

    cam_obj = bpy.data.objects.get("SplatCabinCamObj")
    if cam_obj is None:
        cam_obj = bpy.data.objects.new("SplatCabinCamObj", cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def spherical_to_cartesian(
    radius: float, elevation_deg: float, azimuth_deg: float,
    center: tuple[float, float, float] = (0, 0, 0.5),
) -> tuple[float, float, float]:
    """Convert spherical coordinates to Cartesian, centered at cabin origin."""
    el = math.radians(elevation_deg)
    az = math.radians(azimuth_deg)
    x = center[0] + radius * math.cos(el) * math.cos(az)
    y = center[1] + radius * math.cos(el) * math.sin(az)
    z = center[2] + radius * math.sin(el)
    return (x, y, z)


def look_at(cam_obj: bpy.types.Object, target: tuple[float, float, float]) -> None:
    """Point camera at a target location."""
    loc = cam_obj.location
    direction = mathutils.Vector(target) - mathutils.Vector(loc)
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def get_camera_intrinsics(cam_obj: bpy.types.Object) -> dict:
    """Extract camera intrinsic parameters for COLMAP."""
    scene = bpy.context.scene
    cam = cam_obj.data
    w = scene.render.resolution_x
    h = scene.render.resolution_y
    focal_length_mm = cam.lens
    sensor_width_mm = cam.sensor_width
    fx = focal_length_mm * w / sensor_width_mm
    fy = fx
    cx = w / 2.0
    cy = h / 2.0
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": w, "h": h}


def get_camera_extrinsics(cam_obj: bpy.types.Object) -> dict:
    """Extract camera extrinsic parameters (world-to-camera transform)."""
    mat = cam_obj.matrix_world.inverted()
    R = [[mat[i][j] for j in range(3)] for i in range(3)]
    t = [mat[i][3] for i in range(3)]
    return {"R": R, "t": t}


def sample_viewpoints(
    num_views: int,
    radius_range: tuple[float, float],
    elevation_range: tuple[float, float],
    azimuth_range: tuple[float, float],
    seed: int = 42,
) -> list[dict]:
    """Sample camera viewpoints on a sphere inside the cabin."""
    import random
    random.seed(seed)
    viewpoints = []
    for i in range(num_views):
        r = random.uniform(*radius_range)
        el = random.uniform(*elevation_range)
        az = random.uniform(*azimuth_range)
        viewpoints.append({"index": i, "radius": r, "elevation": el, "azimuth": az})
    return viewpoints


def render_all_views(config: dict) -> None:
    """Main rendering loop: produce multi-view RGB+depth for a car interior."""
    cfg = config["blender"]
    output_dir = Path(cfg["output_dir"])
    rgb_dir = output_dir / "rgb"
    depth_dir = output_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    resolution = tuple(cfg["resolution"])
    setup_scene(resolution)
    cam_obj = setup_camera(cfg["camera"]["fov"])

    viewpoints = sample_viewpoints(
        num_views=cfg["num_views"],
        radius_range=tuple(cfg["camera"]["radius_range"]),
        elevation_range=tuple(cfg["camera"]["elevation_range"]),
        azimuth_range=tuple(cfg["camera"]["azimuth_range"]),
    )

    camera_data = {
        "intrinsics": get_camera_intrinsics(cam_obj),
        "frames": [],
    }

    scene = bpy.context.scene
    tree = scene.node_tree
    rgb_node = [n for n in tree.nodes if n.label == "RGB Output"][0]
    depth_node = [n for n in tree.nodes if n.label == "Depth Output"][0]

    for vp in viewpoints:
        idx = vp["index"]
        pos = spherical_to_cartesian(
            vp["radius"], vp["elevation"], vp["azimuth"],
        )
        cam_obj.location = pos
        look_at(cam_obj, (0, 0, 0.5))

        rgb_path = str(rgb_dir / f"{idx:04d}.png")
        depth_path = str(depth_dir / f"{idx:04d}.exr")

        rgb_node.base_path = str(rgb_dir)
        rgb_node.file_slots[0].path = f"{idx:04d}"
        depth_node.base_path = str(depth_dir)
        depth_node.file_slots[0].path = f"{idx:04d}"

        bpy.ops.render.render(write_still=False)

        camera_data["frames"].append({
            "file_path": f"rgb/{idx:04d}.png",
            "depth_path": f"depth/{idx:04d}.exr",
            "viewpoint": vp,
            "extrinsics": get_camera_extrinsics(cam_obj),
        })

        print(f"Rendered view {idx + 1}/{cfg['num_views']}")

    meta_path = output_dir / "cameras.json"
    with open(meta_path, "w") as f:
        json.dump(camera_data, f, indent=2)
    print(f"Saved camera metadata to {meta_path}")


def main() -> None:
    if not HAS_BLENDER:
        print(
            "ERROR: This script must be run inside Blender:\n"
            "  blender --background --python splatcabin/data/blender_renderer.py "
            "-- --config configs/default.yaml"
        )
        sys.exit(1)

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--blend-file", default=None,
                        help="Override .blend file path")
    args = parser.parse_args(argv)

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    blend_path = args.blend_file or config["blender"]["model_path"]
    if os.path.exists(blend_path):
        bpy.ops.wm.open_mainfile(filepath=blend_path)
    else:
        print(f"WARNING: Blend file not found at {blend_path}. "
              "Using current scene (empty or default).")

    render_all_views(config)


if __name__ == "__main__":
    main()
