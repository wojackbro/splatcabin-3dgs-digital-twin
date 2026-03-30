"""Ground-truth annotation generator for synthetic driver monitoring data.

Produces per-image annotations including action class, bounding boxes,
head pose, and keypoint landmarks from the SMPL-X joints.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from splatcabin.avatar.pose_library import ACTION_CLASSES, POSE_TO_ACTION


def compute_bbox_from_mask(mask: np.ndarray, padding: int = 5) -> dict:
    """Compute bounding box from a binary segmentation mask.

    Returns:
        Dict with 'x', 'y', 'w', 'h' in pixel coordinates (COCO format).
        Empty dict if mask has no positive pixels.
    """
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return {}

    x_min = max(0, int(xs.min()) - padding)
    y_min = max(0, int(ys.min()) - padding)
    x_max = min(mask.shape[1], int(xs.max()) + padding)
    y_max = min(mask.shape[0], int(ys.max()) + padding)

    return {
        "x": x_min,
        "y": y_min,
        "w": x_max - x_min,
        "h": y_max - y_min,
    }


def project_joints_to_image(
    joints_3d: Tensor,
    K: Tensor,
    c2w: Tensor,
) -> np.ndarray:
    """Project 3D SMPL-X joints to 2D image coordinates.

    Args:
        joints_3d: (1, J, 3) or (J, 3) joint positions in world space.
        K: (3, 3) camera intrinsics.
        c2w: (4, 4) camera-to-world transform.

    Returns:
        (J, 2) array of 2D pixel coordinates.
    """
    if joints_3d.dim() == 3:
        joints_3d = joints_3d.squeeze(0)

    w2c = torch.inverse(c2w)
    R = w2c[:3, :3]
    t = w2c[:3, 3]

    joints_cam = (R @ joints_3d.T).T + t
    joints_proj = (K @ joints_cam.T).T
    joints_2d = joints_proj[:, :2] / (joints_proj[:, 2:3] + 1e-8)

    return joints_2d.detach().cpu().numpy()


# Key SMPL-X joint indices for DMS-relevant landmarks
DMS_KEYPOINTS = {
    "nose": 55,
    "left_eye": 56,
    "right_eye": 57,
    "left_ear": 58,
    "right_ear": 59,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
    "neck": 12,
    "head_top": 15,
}


def extract_dms_keypoints(
    joints_2d: np.ndarray,
    image_size: tuple[int, int],
) -> list[dict]:
    """Extract DMS-relevant 2D keypoints from projected joints.

    Args:
        joints_2d: (J, 2) projected joint positions.
        image_size: (height, width) for visibility check.

    Returns:
        List of dicts with 'name', 'x', 'y', 'visible'.
    """
    h, w = image_size
    keypoints = []
    for name, idx in DMS_KEYPOINTS.items():
        if idx >= len(joints_2d):
            continue
        x, y = joints_2d[idx]
        visible = 0 <= x < w and 0 <= y < h
        keypoints.append({
            "name": name,
            "x": float(x),
            "y": float(y),
            "visible": visible,
        })
    return keypoints


def compute_head_pose_from_joints(joints_3d: Tensor) -> dict:
    """Estimate head pose (yaw, pitch, roll) from neck and head joints.

    Approximate method using joint positions.

    Returns:
        Dict with 'yaw', 'pitch', 'roll' in degrees.
    """
    if joints_3d.dim() == 3:
        joints_3d = joints_3d.squeeze(0)

    joints = joints_3d.detach().cpu().numpy()

    neck = joints[12] if len(joints) > 12 else np.zeros(3)
    head = joints[15] if len(joints) > 15 else np.zeros(3)
    left_eye = joints[56] if len(joints) > 56 else np.zeros(3)
    right_eye = joints[57] if len(joints) > 57 else np.zeros(3)

    head_dir = head - neck
    head_dir = head_dir / (np.linalg.norm(head_dir) + 1e-8)

    yaw = np.degrees(np.arctan2(head_dir[0], head_dir[2]))
    pitch = np.degrees(np.arcsin(np.clip(-head_dir[1], -1, 1)))

    eye_vec = right_eye - left_eye
    roll = np.degrees(np.arctan2(eye_vec[1], eye_vec[0]))

    return {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)}


def create_annotation(
    sample_id: int,
    image_path: str,
    pose_name: str,
    mask: np.ndarray,
    joints_3d: Optional[Tensor] = None,
    K: Optional[Tensor] = None,
    c2w: Optional[Tensor] = None,
    image_size: tuple[int, int] = (768, 1024),
) -> dict:
    """Create a complete annotation for one synthetic sample.

    Args:
        sample_id: Unique sample identifier.
        image_path: Relative path to saved RGB image.
        pose_name: Name of the driving pose used.
        mask: (H, W) person segmentation mask.
        joints_3d: (1, J, 3) SMPL-X joints (optional for keypoints).
        K: Camera intrinsics (optional for keypoints).
        c2w: Camera-to-world (optional for keypoints).
        image_size: (height, width).
    """
    action_name = POSE_TO_ACTION.get(pose_name, "safe_driving")
    action_id = ACTION_CLASSES.get(action_name, 0)

    annotation = {
        "id": sample_id,
        "image_path": image_path,
        "pose_name": pose_name,
        "action_class": action_id,
        "action_name": action_name,
        "bbox": compute_bbox_from_mask(mask),
        "image_width": image_size[1],
        "image_height": image_size[0],
    }

    if joints_3d is not None and K is not None and c2w is not None:
        joints_2d = project_joints_to_image(joints_3d, K, c2w)
        annotation["keypoints"] = extract_dms_keypoints(joints_2d, image_size)
        annotation["head_pose"] = compute_head_pose_from_joints(joints_3d)

    return annotation
