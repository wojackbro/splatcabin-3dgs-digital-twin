"""Library of driving-specific poses for SMPL-X.

Defines named poses as axis-angle rotations for SMPL-X body joints.
SMPL-X body_pose has 21 joints x 3 (axis-angle) = 63 dimensions.

Joint indices (key ones for driving):
  0: pelvis (handled by global_orient)
  1: left_hip, 2: right_hip
  3: spine1, 6: spine2, 9: spine3
  12: neck, 15: head
  13: left_collar, 14: right_collar
  16: left_shoulder, 17: right_shoulder
  18: left_elbow, 19: right_elbow
  20: left_wrist, 21: right_wrist (handled via hand model)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor

# SMPL-X has 21 body joints (excluding hands/face)
NUM_BODY_JOINTS = 21
BODY_POSE_DIM = NUM_BODY_JOINTS * 3

# Joint name to index mapping for key driving-relevant joints
JOINT_NAMES = {
    "left_hip": 0, "right_hip": 1,
    "spine1": 2, "left_knee": 3, "right_knee": 4,
    "spine2": 5, "left_ankle": 6, "right_ankle": 7,
    "spine3": 8, "left_foot": 9, "right_foot": 10,
    "neck": 11, "left_collar": 12, "right_collar": 13,
    "head": 14, "left_shoulder": 15, "right_shoulder": 16,
    "left_elbow": 17, "right_elbow": 18,
    "left_wrist": 19, "right_wrist": 20,
}


def _make_pose(**joint_rotations: tuple[float, float, float]) -> Tensor:
    """Create a body_pose tensor from named joint axis-angle rotations.

    Args:
        joint_rotations: Mapping from joint name to (rx, ry, rz) in radians.

    Returns:
        (1, 63) body_pose tensor.
    """
    pose = torch.zeros(1, BODY_POSE_DIM)
    for name, (rx, ry, rz) in joint_rotations.items():
        idx = JOINT_NAMES[name]
        pose[0, idx * 3] = rx
        pose[0, idx * 3 + 1] = ry
        pose[0, idx * 3 + 2] = rz
    return pose


def _deg(x: float) -> float:
    """Convert degrees to radians."""
    return math.radians(x)


# --- Pose Definitions ---

def seated_base() -> dict:
    """Base seated driving pose (hips, knees bent)."""
    return {
        "left_hip": (_deg(-80), 0, _deg(5)),
        "right_hip": (_deg(-80), 0, _deg(-5)),
        "left_knee": (_deg(70), 0, 0),
        "right_knee": (_deg(70), 0, 0),
        "spine1": (_deg(5), 0, 0),
        "spine2": (_deg(5), 0, 0),
    }


def attentive_forward() -> Tensor:
    """Driver looking forward, hands on wheel position."""
    joints = seated_base()
    joints.update({
        "left_shoulder": (_deg(-30), 0, _deg(15)),
        "right_shoulder": (_deg(-30), 0, _deg(-15)),
        "left_elbow": (_deg(-50), _deg(20), 0),
        "right_elbow": (_deg(-50), _deg(-20), 0),
    })
    return _make_pose(**joints)


def drowsy_head_nod(severity: float = 0.5) -> Tensor:
    """Drowsy driver with head nodding forward."""
    joints = seated_base()
    nod_angle = _deg(20 + 25 * severity)
    joints.update({
        "neck": (nod_angle, 0, 0),
        "head": (nod_angle * 0.5, 0, 0),
        "left_shoulder": (_deg(-20), 0, _deg(10)),
        "right_shoulder": (_deg(-20), 0, _deg(-10)),
        "left_elbow": (_deg(-30), _deg(10), 0),
        "right_elbow": (_deg(-30), _deg(-10), 0),
    })
    return _make_pose(**joints)


def drowsy_eyes_closing() -> Tensor:
    """Drowsy driver, head slightly tilted, relaxed posture."""
    joints = seated_base()
    joints.update({
        "neck": (_deg(10), _deg(8), 0),
        "head": (_deg(5), _deg(5), _deg(3)),
        "spine3": (_deg(-5), 0, _deg(3)),
        "left_shoulder": (_deg(-15), 0, _deg(8)),
        "right_shoulder": (_deg(-15), 0, _deg(-8)),
    })
    return _make_pose(**joints)


def distracted_phone_right() -> Tensor:
    """Driver looking at phone in right hand."""
    joints = seated_base()
    joints.update({
        "neck": (_deg(20), _deg(-15), 0),
        "head": (_deg(15), _deg(-20), 0),
        "left_shoulder": (_deg(-30), 0, _deg(15)),
        "left_elbow": (_deg(-50), _deg(20), 0),
        "right_shoulder": (_deg(-40), _deg(-20), _deg(-30)),
        "right_elbow": (_deg(-80), _deg(-30), 0),
    })
    return _make_pose(**joints)


def distracted_look_right() -> Tensor:
    """Driver turning head to look at passenger."""
    joints = seated_base()
    joints.update({
        "neck": (0, _deg(-30), 0),
        "head": (0, _deg(-25), 0),
        "spine3": (0, _deg(-10), 0),
        "left_shoulder": (_deg(-30), 0, _deg(15)),
        "right_shoulder": (_deg(-30), 0, _deg(-15)),
        "left_elbow": (_deg(-50), _deg(20), 0),
        "right_elbow": (_deg(-50), _deg(-20), 0),
    })
    return _make_pose(**joints)


def eating_drinking() -> Tensor:
    """Driver eating or drinking with right hand raised."""
    joints = seated_base()
    joints.update({
        "neck": (_deg(5), 0, 0),
        "head": (_deg(-5), 0, 0),
        "left_shoulder": (_deg(-30), 0, _deg(15)),
        "left_elbow": (_deg(-50), _deg(20), 0),
        "right_shoulder": (_deg(-60), _deg(-10), _deg(-20)),
        "right_elbow": (_deg(-100), _deg(-20), 0),
        "right_wrist": (_deg(20), 0, 0),
    })
    return _make_pose(**joints)


def reaching_back() -> Tensor:
    """Driver reaching back (toward rear seat)."""
    joints = seated_base()
    joints.update({
        "spine3": (0, _deg(-30), _deg(-10)),
        "neck": (0, _deg(-20), 0),
        "head": (0, _deg(-15), 0),
        "left_shoulder": (_deg(-30), 0, _deg(15)),
        "left_elbow": (_deg(-50), _deg(20), 0),
        "right_shoulder": (_deg(20), _deg(-60), _deg(-40)),
        "right_elbow": (_deg(-20), _deg(-30), 0),
    })
    return _make_pose(**joints)


def hands_off_wheel() -> Tensor:
    """Relaxed posture with hands not on the wheel."""
    joints = seated_base()
    joints.update({
        "left_shoulder": (_deg(-10), 0, _deg(5)),
        "right_shoulder": (_deg(-10), 0, _deg(-5)),
        "left_elbow": (_deg(-20), 0, 0),
        "right_elbow": (_deg(-20), 0, 0),
        "spine3": (_deg(-5), 0, 0),
    })
    return _make_pose(**joints)


def texting_lap() -> Tensor:
    """Driver texting with phone in lap, looking down."""
    joints = seated_base()
    joints.update({
        "neck": (_deg(30), 0, 0),
        "head": (_deg(20), 0, 0),
        "spine3": (_deg(10), 0, 0),
        "left_shoulder": (_deg(-40), _deg(10), _deg(20)),
        "right_shoulder": (_deg(-40), _deg(-10), _deg(-20)),
        "left_elbow": (_deg(-60), _deg(30), 0),
        "right_elbow": (_deg(-60), _deg(-30), 0),
    })
    return _make_pose(**joints)


# --- Pose Registry ---

POSE_REGISTRY: dict[str, callable] = {
    "attentive_forward": attentive_forward,
    "drowsy_head_nod_mild": lambda: drowsy_head_nod(0.3),
    "drowsy_head_nod_severe": lambda: drowsy_head_nod(0.8),
    "drowsy_eyes_closing": drowsy_eyes_closing,
    "distracted_phone_right": distracted_phone_right,
    "distracted_look_right": distracted_look_right,
    "eating_drinking": eating_drinking,
    "reaching_back": reaching_back,
    "hands_off_wheel": hands_off_wheel,
    "texting_lap": texting_lap,
}

# Action class mapping (compatible with State Farm dataset classes)
ACTION_CLASSES = {
    "safe_driving": 0,           # c0 in State Farm
    "texting_right": 1,          # c1
    "talking_phone_right": 2,    # c2
    "texting_left": 3,           # c3
    "talking_phone_left": 4,     # c4
    "operating_radio": 5,        # c5
    "drinking": 6,               # c6
    "reaching_behind": 7,        # c7
    "hair_makeup": 8,            # c8
    "talking_passenger": 9,      # c9
}

POSE_TO_ACTION = {
    "attentive_forward": "safe_driving",
    "drowsy_head_nod_mild": "safe_driving",
    "drowsy_head_nod_severe": "safe_driving",
    "drowsy_eyes_closing": "safe_driving",
    "distracted_phone_right": "texting_right",
    "distracted_look_right": "talking_passenger",
    "eating_drinking": "drinking",
    "reaching_back": "reaching_behind",
    "hands_off_wheel": "safe_driving",
    "texting_lap": "texting_right",
}


def get_all_poses() -> dict[str, Tensor]:
    """Return all named poses as body_pose tensors."""
    return {name: fn() for name, fn in POSE_REGISTRY.items()}


def add_pose_noise(pose: Tensor, std: float = 0.05, seed: Optional[int] = None) -> Tensor:
    """Add small random perturbation to a pose for diversity."""
    if seed is not None:
        torch.manual_seed(seed)
    noise = torch.randn_like(pose) * std
    return pose + noise


def get_global_orient_seated() -> Tensor:
    """Default global orientation for a seated driver facing forward."""
    return torch.zeros(1, 3)


def get_jaw_pose_open(amount: float = 0.3) -> Tensor:
    """Jaw opening for yawning simulation."""
    return torch.tensor([[_deg(15 * amount), 0, 0]])
