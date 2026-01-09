# eval_sim/eval_rdt2_maniskill.py
# RDT-2 (Qwen2.5-VL-7B based) evaluation script for ManiSkill

from typing import Optional, Any
import sys
sys.path.append('/')

import os
import argparse
import random
from collections import deque

import gymnasium as gym
from gymnasium.wrappers.time_limit import TimeLimit
import numpy as np
import torch
from PIL import Image
import tqdm
import cv2  # live view

from mani_skill.envs.sapien_env import BaseEnv  # noqa: F401
from mani_skill.utils import common, gym_utils   # noqa: F401
from mani_skill.utils.wrappers.record import RecordEpisode

# RDT-2 dependencies
try:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    HAS_RDT2_DEPS = True
except ImportError:
    HAS_RDT2_DEPS = False
    print("[WARN] RDT-2 dependencies not found. Install transformers>=4.40 and flash-attn")


# -----------------------------
# Rotation conversion utilities
# -----------------------------
def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """
    Convert 6D rotation representation to rotation matrix.
    rot6d: (..., 6) - two 3D vectors (first two columns of rotation matrix)
    Returns: (..., 3, 3) rotation matrix
    """
    # Gram-Schmidt orthogonalization
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]

    # Normalize first vector
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)

    # Make second vector orthogonal to first
    dot = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = a2 - dot * b1
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)

    # Third vector is cross product
    b3 = np.cross(b1, b2)

    # Stack to form rotation matrix
    return np.stack([b1, b2, b3], axis=-1)


def matrix_to_euler(mat: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to euler angles (XYZ convention).
    mat: (..., 3, 3)
    Returns: (..., 3) euler angles in radians
    """
    # Handle batch dimension
    shape = mat.shape[:-2]
    mat = mat.reshape(-1, 3, 3)

    euler = np.zeros((mat.shape[0], 3))

    for i in range(mat.shape[0]):
        m = mat[i]
        # XYZ euler angles
        sy = np.sqrt(m[0, 0]**2 + m[1, 0]**2)
        singular = sy < 1e-6

        if not singular:
            euler[i, 0] = np.arctan2(m[2, 1], m[2, 2])  # roll
            euler[i, 1] = np.arctan2(-m[2, 0], sy)       # pitch
            euler[i, 2] = np.arctan2(m[1, 0], m[0, 0])   # yaw
        else:
            euler[i, 0] = np.arctan2(-m[1, 2], m[1, 1])
            euler[i, 1] = np.arctan2(-m[2, 0], sy)
            euler[i, 2] = 0

    return euler.reshape(*shape, 3)


def rot6d_to_euler(rot6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation to euler angles."""
    mat = rot6d_to_matrix(rot6d)
    return matrix_to_euler(mat)


def euler_to_matrix(euler: np.ndarray) -> np.ndarray:
    """Convert euler angles (XYZ) to rotation matrix."""
    roll, pitch, yaw = euler[0], euler[1], euler[2]

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])

    return Rz @ Ry @ Rx


# -----------------------------
# TCP Frame transformation utilities
# -----------------------------
def pose9d_to_mat(d9: np.ndarray) -> np.ndarray:
    """
    9D pose (pos3 + rot6d) -> 4x4 homogeneous matrix.

    Args:
        d9: (9,) array - pos(3) + rot6d(6)
    Returns:
        (4, 4) homogeneous transformation matrix
    """
    pos = d9[:3]
    rot6d = d9[3:9]
    rotmat = rot6d_to_matrix(rot6d)

    out = np.eye(4, dtype=d9.dtype)
    out[:3, :3] = rotmat
    out[:3, 3] = pos
    return out


def mat_to_pose9d(mat: np.ndarray) -> np.ndarray:
    """
    4x4 homogeneous matrix -> 9D pose (pos3 + rot6d).

    Args:
        mat: (4, 4) homogeneous transformation matrix
    Returns:
        (9,) array - pos(3) + rot6d(6)
    """
    pos = mat[:3, 3]
    rotmat = mat[:3, :3]
    # Convert rotation matrix to 6D (first two columns)
    rot6d = rotmat[:, :2].flatten()  # (6,)
    return np.concatenate([pos, rot6d])


def get_current_ee_pose_from_env(env) -> np.ndarray:
    """
    Extract current EE pose from ManiSkill environment.

    Args:
        env: ManiSkill environment
    Returns:
        (6,) array - pos(3) + euler(3) in XYZ convention
    """
    from scipy.spatial.transform import Rotation

    tcp_pose = env.agent.tcp.pose
    pos = tcp_pose.p.cpu().numpy()[0]  # (3,)
    quat = tcp_pose.q.cpu().numpy()[0]  # (4,) wxyz format

    # Convert wxyz quaternion to scipy's xyzw format
    quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
    euler = Rotation.from_quat(quat_xyzw).as_euler('xyz')

    return np.concatenate([pos, euler])


def convert_policy_to_maniskill_tcp(
    action: np.ndarray,
    T_policy_to_maniskill: np.ndarray = None
) -> np.ndarray:
    """
    Transform RDT2 policy frame action to ManiSkill TCP frame.

    Based on RDT2's convert_policy_to_tcp_space() function.

    Args:
        action: (T, 10) - pos(3) + rot6d(6) + gripper(1)
        T_policy_to_maniskill: 4x4 transform matrix

    Returns:
        (T, 10) - transformed action in ManiSkill TCP frame
    """
    if T_policy_to_maniskill is None:
        # Default: identity transform
        T_policy_to_maniskill = np.eye(4)

    T = action.shape[0]
    converted_actions = []

    for t in range(T):
        action_pose9d = action[t, :9]  # pos + rot6d
        gripper = action[t, 9]

        # Convert to 4x4 homogeneous matrix
        action_mat = pose9d_to_mat(action_pose9d)

        # Apply coordinate frame transformation
        # transformed = T @ action @ T^-1 (similarity transform)
        T_inv = np.linalg.inv(T_policy_to_maniskill)
        converted_mat = T_policy_to_maniskill @ action_mat @ T_inv

        # Convert back to 9D pose
        converted_pose = mat_to_pose9d(converted_mat)

        # Append gripper
        converted_actions.append(np.concatenate([converted_pose, [gripper]]))

    return np.array(converted_actions)


# =============================================================================
# APPROACH 1: Delta-based conversion (original approach with configurable scale)
# =============================================================================
def convert_approach_delta(
    rdt2_action: np.ndarray,
    prev_pos: np.ndarray = None,
    prev_euler: np.ndarray = None,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    Delta-based conversion: compute deltas between consecutive RDT-2 predictions.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        prev_pos: Previous position for first frame delta
        prev_euler: Previous euler for first frame delta
        pos_scale: Scale factor for position deltas
        rot_scale: Scale factor for rotation deltas

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    all_pos = rdt2_action[:, :3]
    all_rot6d = rdt2_action[:, 3:9]
    all_gripper = rdt2_action[:, 9]
    all_euler = np.array([rot6d_to_euler(rot6d) for rot6d in all_rot6d])

    for t in range(T):
        pos = all_pos[t]
        euler = all_euler[t]
        gripper = all_gripper[t]

        if t == 0:
            if prev_pos is not None and prev_euler is not None:
                delta_pos = pos - prev_pos
                delta_euler = euler - prev_euler
            else:
                delta_pos = pos * 0.1
                delta_euler = euler * 0.1
        else:
            delta_pos = pos - all_pos[t - 1]
            delta_euler = euler - all_euler[t - 1]

        delta_pos_scaled = np.clip(delta_pos * pos_scale, -1.0, 1.0)
        delta_euler_scaled = np.clip(delta_euler * rot_scale, -1.0, 1.0)

        # VAE output is normalized [0, 1]: 0=closed, 1=open -> ManiSkill [-1, 1]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos_scaled, delta_euler_scaled, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 2: Raw action (no scaling, direct use of RDT-2 output)
# =============================================================================
def convert_approach_raw(rdt2_action: np.ndarray) -> np.ndarray:
    """
    Raw conversion: use RDT-2 output directly as delta actions.
    Assumes normalizer already produces reasonable values.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    for t in range(T):
        pos = rdt2_action[t, :3]
        rot6d = rdt2_action[t, 3:9]
        gripper = rdt2_action[t, 9]

        euler = rot6d_to_euler(rot6d)

        # Clip to valid range but don't scale
        delta_pos = np.clip(pos, -1.0, 1.0)
        delta_euler = np.clip(euler, -1.0, 1.0)
        gripper_action = np.clip(gripper, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos, delta_euler, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 3: RDT-2 style conversion (based on original RDT2 deploy code)
# =============================================================================
def convert_approach_rdt2_style(
    rdt2_action: np.ndarray,
    current_ee_pos: np.ndarray = None,
    current_ee_euler: np.ndarray = None,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    RDT-2 style conversion: treat RDT-2 output as relative transformation
    and apply it to current EE pose.

    Based on RDT2's get_real_umi_action() logic.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        current_ee_pos: Current end-effector position (3,)
        current_ee_euler: Current end-effector euler angles (3,)
        pos_scale: Scale factor for position
        rot_scale: Scale factor for rotation

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    for t in range(T):
        action_pos = rdt2_action[t, :3]
        action_rot6d = rdt2_action[t, 3:9]
        gripper = rdt2_action[t, 9]

        # Convert 6D rotation to matrix
        action_rot_mat = rot6d_to_matrix(action_rot6d)

        if current_ee_pos is not None and current_ee_euler is not None:
            current_rot_mat = euler_to_matrix(current_ee_euler)

            # RDT-2 uses relative action: target = current @ action
            # So delta = target - current = current @ action - current
            target_pos = current_ee_pos + action_pos  # Simplified: assume action_pos is delta
            target_rot_mat = current_rot_mat @ action_rot_mat

            delta_pos = target_pos - current_ee_pos
            target_euler = matrix_to_euler(target_rot_mat.reshape(1, 3, 3))[0]
            delta_euler = target_euler - current_ee_euler
        else:
            # Without current pose, use action directly
            delta_pos = action_pos
            delta_euler = matrix_to_euler(action_rot_mat.reshape(1, 3, 3))[0]

        delta_pos_scaled = np.clip(delta_pos * pos_scale, -1.0, 1.0)
        delta_euler_scaled = np.clip(delta_euler * rot_scale, -1.0, 1.0)
        gripper_action = np.clip(gripper, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos_scaled, delta_euler_scaled, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 4: Direct use with different scales (sweep approach)
# =============================================================================
def convert_approach_direct(
    rdt2_action: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    Direct conversion: treat RDT-2 position output as delta, scale accordingly.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        pos_scale: Scale factor for position
        rot_scale: Scale factor for rotation

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    for t in range(T):
        pos = rdt2_action[t, :3]
        rot6d = rdt2_action[t, 3:9]
        gripper = rdt2_action[t, 9]

        euler = rot6d_to_euler(rot6d)

        # Scale and clip
        delta_pos = np.clip(pos * pos_scale, -1.0, 1.0)
        delta_euler = np.clip(euler * rot_scale, -1.0, 1.0)

        # VAE output is normalized [0, 1]: 0=closed, 1=open -> ManiSkill [-1, 1]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos, delta_euler, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 5: VAE raw output (skip normalizer)
# =============================================================================
def convert_approach_vae_raw(
    rdt2_action: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    Use raw VAE output directly (assumes normalizer was skipped).
    VAE output is expected to be roughly in [-1, 1] range.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RAW VAE output (not unnormalized)
        pos_scale: Scale factor for position
        rot_scale: Scale factor for rotation

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    for t in range(T):
        # VAE output format: pos(3) + rot6d(6) + gripper(1)
        pos = rdt2_action[t, :3]
        rot6d = rdt2_action[t, 3:9]
        gripper = rdt2_action[t, 9]

        # Convert 6D rotation to euler
        euler = rot6d_to_euler(rot6d)

        # Scale and use as delta (VAE output should be small deltas)
        delta_pos = np.clip(pos * pos_scale, -1.0, 1.0)
        delta_euler = np.clip(euler * rot_scale, -1.0, 1.0)

        # VAE output is normalized [0, 1]: 0=closed, 1=open -> ManiSkill [-1, 1]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos, delta_euler, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 6.5: VAE delta (compute deltas from consecutive VAE outputs)
# =============================================================================
def convert_approach_vae_delta(
    rdt2_action: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    Compute deltas from consecutive VAE outputs.
    This is useful when VAE outputs absolute positions.

    Args:
        rdt2_action: (T, 20) or (T, 10) - VAE output (may be absolute positions)
        pos_scale: Scale factor for position deltas
        rot_scale: Scale factor for rotation deltas

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    # Extract all positions, rotations, grippers
    all_pos = rdt2_action[:, :3]
    all_rot6d = rdt2_action[:, 3:9]
    all_gripper = rdt2_action[:, 9]

    # Convert all 6D rotations to euler angles
    all_euler = np.array([rot6d_to_euler(rot6d) for rot6d in all_rot6d])

    for t in range(T):
        if t == 0:
            # First frame: use small fraction of the value as delta
            delta_pos = all_pos[t] * 0.1
            delta_euler = all_euler[t] * 0.1
        else:
            # Subsequent frames: compute delta from previous
            delta_pos = all_pos[t] - all_pos[t - 1]
            delta_euler = all_euler[t] - all_euler[t - 1]

        # Scale and clip
        delta_pos_scaled = np.clip(delta_pos * pos_scale, -1.0, 1.0)
        delta_euler_scaled = np.clip(delta_euler * rot_scale, -1.0, 1.0)

        # VAE output is normalized [0, 1]: 0=closed, 1=open -> ManiSkill [-1, 1]
        gripper = all_gripper[t]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos_scaled, delta_euler_scaled, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 7: VAE normalize (rescale VAE output to [-1, 1])
# =============================================================================
def convert_approach_vae_normalize(
    rdt2_action: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    Normalize VAE output to [-1, 1] range based on observed min/max,
    then scale for ManiSkill.

    Args:
        rdt2_action: (T, 20) or (T, 10) - VAE output (may be unnormalized with wrong scale)
        pos_scale: Scale factor for position
        rot_scale: Scale factor for rotation

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    # Get statistics for normalization
    pos_all = rdt2_action[:, :3]
    rot6d_all = rdt2_action[:, 3:9]
    gripper_all = rdt2_action[:, 9]

    # Normalize each component to [-1, 1] based on their range
    def normalize_to_range(arr):
        min_val = arr.min()
        max_val = arr.max()
        if max_val - min_val < 1e-8:
            return np.zeros_like(arr)
        return 2 * (arr - min_val) / (max_val - min_val) - 1

    for t in range(T):
        pos = rdt2_action[t, :3]
        rot6d = rdt2_action[t, 3:9]
        gripper = rdt2_action[t, 9]

        # Normalize position based on trajectory range
        pos_normalized = normalize_to_range(pos_all)[t]

        # Convert rotation (6D -> euler)
        euler = rot6d_to_euler(rot6d)

        # Apply scaling
        delta_pos = np.clip(pos_normalized * pos_scale, -1.0, 1.0)
        delta_euler = np.clip(euler * rot_scale, -1.0, 1.0)

        # Gripper: assume it's already reasonable
        gripper_action = np.clip(gripper, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos, delta_euler, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 8: Position only (ignore invalid rotation values)
# =============================================================================
def convert_approach_pos_only(
    rdt2_action: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0
) -> np.ndarray:
    """
    Use only position from VAE output, ignore rotation which may be invalid.
    Set rotation to zero - robot will maintain current orientation.

    Args:
        rdt2_action: (T, 20) or (T, 10) - VAE output
        pos_scale: Scale factor for position
        rot_scale: Not used (kept for API consistency)

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    for t in range(T):
        # Position from VAE output
        pos = rdt2_action[t, :3]
        gripper = rdt2_action[t, 9]

        # Scale position and use as delta
        delta_pos = np.clip(pos * pos_scale, -1.0, 1.0)

        # Set rotation to zero - maintain current orientation
        delta_euler = np.array([0.0, 0.0, 0.0])

        # Gripper scaling: assume wider range since VAE output is different
        # Try direct clipping first
        gripper_action = np.clip(gripper, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([delta_pos, delta_euler, [gripper_action]])

    return maniskill_actions


# =============================================================================
# APPROACH 9: TCP Transform (policy frame -> ManiSkill TCP frame)
# =============================================================================
def convert_approach_tcp_transform(
    rdt2_action: np.ndarray,
    current_ee_pose: np.ndarray = None,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0,
    z_offset: float = -0.17,
) -> np.ndarray:
    """
    TCP frame transformation approach.

    Key insight: RDT2 policy frame has different TCP offset than ManiSkill Panda.
    - UMI TCP Z offset: ~27cm (0.272602m)
    - Panda TCP Z offset: ~10cm (0.1034m)
    - Difference: ~17cm needs adjustment

    Steps:
    1. Apply TCP frame transformation (Z offset adjustment)
    2. Convert absolute pose to delta pose using current EE position
    3. Convert 6D rotation to euler angles
    4. Scale and clip for ManiSkill

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        current_ee_pose: (6,) current EE pose [pos(3), euler(3)] or None
        pos_scale: Scale factor for position deltas
        rot_scale: Scale factor for rotation deltas
        z_offset: TCP Z offset adjustment (default -0.17m = UMI - Panda)

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    # Create TCP transformation matrix
    T_policy_to_maniskill = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, z_offset],
        [0, 0, 0, 1]
    ], dtype=np.float64)

    # Transform policy frame to ManiSkill TCP frame
    transformed = convert_policy_to_maniskill_tcp(rdt2_action, T_policy_to_maniskill)

    # Initialize tracking pose (will accumulate as we process actions)
    if current_ee_pose is not None:
        tracking_pos = current_ee_pose[:3].copy()
        tracking_euler = current_ee_pose[3:6].copy()
    else:
        # If no current pose provided, use first action as reference
        tracking_pos = transformed[0, :3].copy()
        tracking_euler = rot6d_to_euler(transformed[0, 3:9])

    for t in range(T):
        target_pos = transformed[t, :3]
        target_rot6d = transformed[t, 3:9]
        gripper = transformed[t, 9]

        # Convert 6D rotation to euler
        target_euler = rot6d_to_euler(target_rot6d)

        # Compute deltas from tracking pose (absolute -> delta)
        delta_pos = target_pos - tracking_pos
        delta_euler = target_euler - tracking_euler

        # Scale and clip
        delta_pos_scaled = np.clip(delta_pos * pos_scale, -1.0, 1.0)
        delta_euler_scaled = np.clip(delta_euler * rot_scale, -1.0, 1.0)

        # VAE output is normalized [0, 1]: 0=closed, 1=open -> ManiSkill [-1, 1]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([
            delta_pos_scaled,
            delta_euler_scaled,
            [gripper_action]
        ])

        # Update tracking pose for next iteration
        tracking_pos = target_pos.copy()
        tracking_euler = target_euler.copy()

    return maniskill_actions


# =============================================================================
# APPROACH 10: Relative Delta (compute deltas between consecutive timesteps)
# =============================================================================
def convert_approach_relative_delta(
    rdt2_action: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0,
    axis_remap: str = "xyz",  # e.g., "xyz", "xzy", "yxz", etc.
    axis_signs: str = "+++",  # e.g., "+++", "+-+", "-++", etc.
) -> np.ndarray:
    """
    Relative delta approach: compute deltas between consecutive RDT2 timesteps.

    Key insight: RDT2 outputs absolute positions in its policy frame.
    Instead of comparing to ManiSkill's EE position (different frame),
    we compute relative motion between consecutive RDT2 predictions.

    This avoids coordinate frame mismatch because all computations
    are within the same RDT2 policy frame.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        pos_scale: Scale factor for position deltas (may need 10-50x amplification)
        rot_scale: Scale factor for rotation deltas
        axis_remap: Axis remapping string (e.g., "xyz", "xzy", "yxz")
        axis_signs: Sign flipping string (e.g., "+++", "+-+", "-++")

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    # Parse axis remapping
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    remap_indices = [axis_map[c] for c in axis_remap.lower()]
    signs = [1 if s == '+' else -1 for s in axis_signs]

    for t in range(T):
        if t == 0:
            # First timestep: use zero delta (stay in place)
            # RDT2's first position is absolute, not suitable for delta calculation
            delta_pos = np.zeros(3)
        else:
            # Subsequent timesteps: compute delta from previous
            raw_delta = rdt2_action[t, :3] - rdt2_action[t - 1, :3]
            # Apply axis remapping and sign flipping
            delta_pos = np.array([
                signs[0] * raw_delta[remap_indices[0]],
                signs[1] * raw_delta[remap_indices[1]],
                signs[2] * raw_delta[remap_indices[2]],
            ])

        # Rotation: set to zero since 6D rotation values are broken
        # The robot will maintain its current orientation
        delta_euler = np.array([0.0, 0.0, 0.0])

        # Scale position delta (RDT2 deltas are typically small, need amplification)
        delta_pos_scaled = np.clip(delta_pos * pos_scale, -1.0, 1.0)

        # VAE output is normalized [0, 1]: 0=closed, 1=open -> ManiSkill [-1, 1]
        gripper = rdt2_action[t, 9]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([
            delta_pos_scaled,
            delta_euler,
            [gripper_action]
        ])

    return maniskill_actions


def convert_approach_absolute_target(
    rdt2_action: np.ndarray,
    current_ee_pos: np.ndarray,
    current_ee_euler: np.ndarray,
    pos_scale: float = 1.0,
    rot_scale: float = 0.0,
) -> np.ndarray:
    """
    Absolute target approach: compute delta from current EE pose to RDT2 target pose.

    Key insight: RDT2 outputs absolute target poses in its policy frame.
    We compute the difference between the target pose and the current EE pose
    to get the delta action for ManiSkill's pd_ee_delta_pose controller.

    This is the correct interpretation of how RDT2 was designed:
    - Model outputs: where the end-effector SHOULD BE
    - Controller action: how much to MOVE from current position

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        current_ee_pos: (3,) - Current end-effector position [x, y, z]
        current_ee_euler: (3,) - Current end-effector euler angles [roll, pitch, yaw]
        pos_scale: Scale factor for position deltas
        rot_scale: Scale factor for rotation deltas (0 = ignore rotation)

    Returns:
        (T, 7) ManiSkill pd_ee_delta_pose action
    """
    if rdt2_action.shape[-1] == 20:
        rdt2_action = rdt2_action[..., :10]

    T = rdt2_action.shape[0]
    maniskill_actions = np.zeros((T, 7))

    # Handle case where EE pose is not available
    if current_ee_pos is None:
        print("[WARN] absolute_target: current_ee_pos is None, falling back to relative_delta")
        return convert_approach_relative_delta(rdt2_action, pos_scale, rot_scale)
    if current_ee_euler is None:
        current_ee_euler = np.array([0.0, 0.0, 0.0])

    # Track simulated current position for multi-step prediction
    sim_pos = current_ee_pos.copy()
    sim_euler = current_ee_euler.copy()

    for t in range(T):
        # Extract target pose from model output
        target_pos = rdt2_action[t, 0:3]
        target_rot6d = rdt2_action[t, 3:9]
        gripper = rdt2_action[t, 9]

        # Convert 6D rotation to euler (if needed)
        # For now, ignore rotation since it's often unreliable
        # target_euler = rot6d_to_euler(target_rot6d)

        # Compute delta: how much we need to move from current to target
        delta_pos = target_pos - sim_pos

        # Rotation delta (set to 0 for now)
        delta_euler = np.array([0.0, 0.0, 0.0])

        # Scale and clip
        delta_pos_scaled = np.clip(delta_pos * pos_scale, -0.1, 0.1)
        delta_euler_scaled = np.clip(delta_euler * rot_scale, -0.1, 0.1)

        # Gripper: VAE normalized [0, 1] -> ManiSkill [-1, 1]
        gripper_action = np.clip(gripper * 2 - 1, -1.0, 1.0)

        maniskill_actions[t] = np.concatenate([
            delta_pos_scaled,
            delta_euler_scaled,
            [gripper_action]
        ])

        # Update simulated position for next timestep
        # (assuming the action will be executed successfully)
        sim_pos = sim_pos + delta_pos_scaled / max(pos_scale, 0.001)

    return maniskill_actions


# =============================================================================
# Master conversion function that dispatches to appropriate approach
# =============================================================================
def convert_rdt2_to_maniskill_action(
    rdt2_action: np.ndarray,
    approach: str = "delta",
    prev_pos: np.ndarray = None,
    prev_euler: np.ndarray = None,
    current_ee_pos: np.ndarray = None,
    current_ee_euler: np.ndarray = None,
    current_ee_pose: np.ndarray = None,
    pos_scale: float = 1.0,
    rot_scale: float = 1.0,
    z_offset: float = -0.17,
    axis_remap: str = "xyz",
    axis_signs: str = "+++",
) -> np.ndarray:
    """
    Master conversion function that dispatches to the appropriate approach.

    Args:
        rdt2_action: (T, 20) or (T, 10) - RDT-2 action prediction
        approach: Conversion approach ("delta", "raw", "rdt2_style", "direct", "tcp_transform")
        prev_pos: Previous position (for delta approach)
        prev_euler: Previous euler (for delta approach)
        current_ee_pos: Current EE position (for rdt2_style approach)
        current_ee_euler: Current EE euler (for rdt2_style approach)
        current_ee_pose: Current EE pose [pos(3), euler(3)] (for tcp_transform approach)
        pos_scale: Position scale factor
        rot_scale: Rotation scale factor
        z_offset: TCP Z offset adjustment for tcp_transform (default -0.17m)
        axis_remap: Axis remapping for relative_delta (e.g., "xyz", "xzy")
        axis_signs: Axis sign flipping for relative_delta (e.g., "+++", "+-+")

    Returns:
        (T, 7) ManiSkill action
    """
    if approach == "delta":
        return convert_approach_delta(rdt2_action, prev_pos, prev_euler, pos_scale, rot_scale)
    elif approach == "raw":
        return convert_approach_raw(rdt2_action)
    elif approach == "rdt2_style":
        return convert_approach_rdt2_style(rdt2_action, current_ee_pos, current_ee_euler, pos_scale, rot_scale)
    elif approach == "direct":
        return convert_approach_direct(rdt2_action, pos_scale, rot_scale)
    elif approach == "vae_raw":
        return convert_approach_vae_raw(rdt2_action, pos_scale, rot_scale)
    elif approach == "vae_delta":
        return convert_approach_vae_delta(rdt2_action, pos_scale, rot_scale)
    elif approach == "fix_scale":
        # fix_scale is handled at model level, use direct conversion here
        return convert_approach_direct(rdt2_action, pos_scale, rot_scale)
    elif approach == "vae_normalize":
        return convert_approach_vae_normalize(rdt2_action, pos_scale, rot_scale)
    elif approach == "pos_only":
        return convert_approach_pos_only(rdt2_action, pos_scale, rot_scale)
    elif approach == "tcp_transform":
        return convert_approach_tcp_transform(
            rdt2_action, current_ee_pose, pos_scale, rot_scale, z_offset
        )
    elif approach == "relative_delta":
        return convert_approach_relative_delta(rdt2_action, pos_scale, rot_scale, axis_remap, axis_signs)
    elif approach == "absolute_target":
        return convert_approach_absolute_target(rdt2_action, current_ee_pos, current_ee_euler, pos_scale, rot_scale)
    else:
        raise ValueError(f"Unknown approach: {approach}")


# -----------------------------
# Helpers to robustly read RGBs
# -----------------------------
def _to_numpy_rgb(x: Any) -> Optional[np.ndarray]:
    """Convert torch.Tensor/np.ndarray to (H, W, 3) numpy RGB if possible."""
    if torch.is_tensor(x):
        arr = x.detach().cpu()
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr.squeeze(0)
        arr = arr.numpy()
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            return arr
        if arr.ndim == 2:
            return np.stack([arr] * 3, axis=-1)
        return None

    if isinstance(x, np.ndarray):
        arr = x
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = np.squeeze(arr, axis=0)
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            return arr
        if arr.ndim == 2:
            return np.stack([arr] * 3, axis=-1)
        return None
    return None


def _find_first_frame(x: Any) -> Optional[np.ndarray]:
    """Find first RGB frame in nested dict/list/tuple/tensor/ndarray."""
    arr = _to_numpy_rgb(x)
    if arr is not None:
        return arr
    if isinstance(x, (list, tuple)):
        for item in x:
            arr = _find_first_frame(item)
            if arr is not None:
                return arr
    if isinstance(x, dict):
        for v in x.values():
            arr = _find_first_frame(v)
            if arr is not None:
                return arr
    return None


def _extract_rgb(frame: Any, obs: Optional[dict] = None) -> np.ndarray:
    """Try to extract (H, W, 3) numpy RGB from env.render() or obs."""
    arr = _find_first_frame(frame)
    if arr is not None:
        return arr
    if obs is not None:
        arr = _find_first_frame(obs)
        if arr is not None:
            return arr
    raise RuntimeError(
        f"Could not extract an RGB ndarray from env.render()/obs. "
        f"Got types: render={type(frame)}, obs={type(obs)}. "
        f"Try obs_mode='rgb' and render_mode='rgb_array'."
    )


def _extract_rgb_from_sensor_data(obs: dict, camera_name: str = "base_camera") -> Optional[np.ndarray]:
    """
    Extract RGB image from ManiSkill observation sensor_data.

    Args:
        obs: ManiSkill observation dict
        camera_name: Name of the camera to extract from

    Returns:
        (H, W, 3) numpy array or None if not found
    """
    if 'sensor_data' not in obs:
        return None

    sensor_data = obs['sensor_data']
    if camera_name not in sensor_data:
        # Try to find any camera
        for name, data in sensor_data.items():
            if isinstance(data, dict) and 'rgb' in data:
                camera_name = name
                break
        else:
            return None

    cam_data = sensor_data[camera_name]
    if not isinstance(cam_data, dict) or 'rgb' not in cam_data:
        return None

    rgb = cam_data['rgb']

    # Convert to numpy array
    if torch.is_tensor(rgb):
        rgb = rgb.detach().cpu().numpy()

    # Handle batch dimension: (B, H, W, C) -> (H, W, C)
    if rgb.ndim == 4:
        rgb = rgb[0]

    # Ensure uint8
    if rgb.dtype != np.uint8:
        if rgb.max() <= 1.0:
            rgb = (rgb * 255).astype(np.uint8)
        else:
            rgb = rgb.astype(np.uint8)

    return rgb


# Gripper width constants for cross-embodiment transfer
# RDT2 was trained with zhixing gripper (12cm open width)
# ManiSkill Panda has 4cm open width
ZHIXING_GRIPPER_OPEN = 0.12   # RDT2 training data gripper width (meters)
PANDA_GRIPPER_OPEN = 0.04     # ManiSkill Panda gripper width (meters)


# Task instructions for ManiSkill environments
TASK_INSTRUCTIONS = {
    "PickCube-v1": "Pick up the cube.",
    "PushCube-v1": "Push the cube to the target.",
    "StackCube-v1": "Stack the cubes.",
    "PegInsertionSide-v1": "Insert the peg into the hole.",
    "PlugCharger-v1": "Plug in the charger.",
}


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--env-id", type=str, default="PickCube-v1",
                        help="Environment to run")
    parser.add_argument("--robot", type=str, default="panda_wristcam",
                        choices=["panda", "panda_wristcam", "xarm6_robotiq_wristcam"],
                        help="Robot to use. panda_wristcam has hand_camera for wrist view")
    parser.add_argument("-o", "--obs-mode", type=str, default="rgb")
    parser.add_argument("-n", "--num-traj", type=int, default=25)
    parser.add_argument("--only-count-success", action="store_true")
    parser.add_argument("--reward-mode", type=str)
    parser.add_argument("-b", "--sim-backend", type=str, default="auto")
    parser.add_argument("--render-mode", type=str, default="rgb_array",
                        help="'rgb_array' 권장 (human은 모델 입력 프레임 제공 안 함)")
    parser.add_argument("--shader", default="default", type=str)
    parser.add_argument("--num-procs", type=int, default=1)
    parser.add_argument("--pretrained_path", type=str,
                        default="robotics-diffusion-transformer/RDT2-VQ",
                        help="Path or HF model ID for RDT-2")
    parser.add_argument("--vae_path", type=str,
                        default="robotics-diffusion-transformer/RVQActionTokenizer",
                        help="Path or HF model ID for RVQ VAE")
    parser.add_argument("--normalizer_path", type=str,
                        default=None,
                        help="Path to normalizer .pt file")
    parser.add_argument("--random_seed", type=int, default=0)
    parser.add_argument("--instruction", type=str, default=None,
                        help="Custom instruction for the task")

    # 렌더링
    parser.add_argument("--live-view", action="store_true",
                        help="실시간 OpenCV 창으로 프레임 표시")

    # 비디오 저장
    parser.add_argument("--save-video", action="store_true",
                        help="RecordEpisode를 사용하여 비디오 저장")
    parser.add_argument("--output-dir", type=str, default="videos",
                        help="비디오 저장 경로")
    parser.add_argument("--video-fps", type=int, default=30,
                        help="저장할 비디오의 FPS")

    # 에피소드 길이/스텝
    parser.add_argument("--max-steps", type=int, default=400,
                        help="에피소드 최대 스텝 수(TimeLimit). ManiSkill 기본 50을 덮어씀.")
    parser.add_argument("--action-downsample", type=int, default=1,
                        help="RDT-2 24-step 예측에서 몇 스텝마다 실행할지")

    # dtype
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"],
                        help="모델 추론 dtype")

    # Multi-approach experiment arguments
    parser.add_argument("--approach", type=str, default="delta",
                        choices=["delta", "raw", "rdt2_style", "direct",
                                 "vae_raw", "vae_delta", "fix_scale", "vae_normalize",
                                 "pos_only", "tcp_transform", "relative_delta", "absolute_target"],
                        help="Action conversion approach. "
                             "vae_raw: use raw VAE output (skip normalizer). "
                             "vae_delta: compute deltas from VAE output. "
                             "pos_only: use only position, ignore rotation. "
                             "tcp_transform: apply TCP frame transformation. "
                             "relative_delta: compute deltas between consecutive RDT2 timesteps (recommended).")
    parser.add_argument("--pos-scale", type=float, default=1.0,
                        help="Position scale factor for delta/direct approaches")
    parser.add_argument("--rot-scale", type=float, default=1.0,
                        help="Rotation scale factor for delta/direct approaches")
    parser.add_argument("--z-offset", type=float, default=-0.17,
                        help="TCP Z offset for tcp_transform approach. ")
    parser.add_argument("--axis-remap", type=str, default="xyz",
                        help="Axis remapping for relative_delta (e.g., 'xyz', 'xzy', 'yxz')")
    parser.add_argument("--axis-signs", type=str, default="+++",
                        help="Axis sign flipping for relative_delta (e.g., '+++', '+-+', '-++')")

    return parser.parse_args(args)


def set_seeds(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _force_time_limit(env: gym.Env, max_steps: int) -> gym.Env:
    """ManiSkill 기본 50 스텝 TimeLimit을 원하는 값으로 강제 교체."""
    cur = env
    while isinstance(cur, TimeLimit):
        cur = cur.env
    return TimeLimit(cur, max_episode_steps=max_steps)


class RDT2Policy:
    """Wrapper for RDT-2 model inference."""

    def __init__(
        self,
        model_path: str = "robotics-diffusion-transformer/RDT2-VQ",
        vae_path: str = "robotics-diffusion-transformer/RVQActionTokenizer",
        normalizer_path: Optional[str] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.device = device
        self.dtype = dtype

        print(f"[INFO] Loading RDT-2 model from {model_path}...")
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        # Try flash attention, fallback to sdpa
        try:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=dtype,
                attn_implementation="flash_attention_2",
                device_map=device
            ).eval()
        except Exception as e:
            print(f"[WARN] Flash attention failed ({e}), using sdpa...")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=dtype,
                attn_implementation="sdpa",
                device_map=device
            ).eval()

        # Load VAE
        print(f"[INFO] Loading RVQ VAE from {vae_path}...")
        try:
            from vqvae import MultiVQVAE
            self.vae = MultiVQVAE.from_pretrained(vae_path).eval()
            self.vae = self.vae.to(device=device, dtype=torch.float32)
            self.valid_action_id_length = self.vae.pos_id_len + self.vae.rot_id_len + self.vae.grip_id_len
        except ImportError:
            print("[WARN] vqvae module not found. Clone https://github.com/thu-ml/RDT2")
            self.vae = None
            self.valid_action_id_length = None

        # Load normalizer
        self.normalizer = None
        if normalizer_path and os.path.exists(normalizer_path):
            print(f"[INFO] Loading normalizer from {normalizer_path}...")
            try:
                from models.normalizer import LinearNormalizer
                self.normalizer = LinearNormalizer.load(normalizer_path)

                # DEBUG: Print normalizer statistics
                print("[DEBUG NORMALIZER] Normalizer loaded. Checking statistics...")
                if hasattr(self.normalizer, 'params_dict'):
                    for key, params in self.normalizer.params_dict.items():
                        print(f"[DEBUG NORMALIZER] Key: {key}")
                        if hasattr(params, 'scale'):
                            print(f"  scale shape: {params.scale.shape}, range: [{params.scale.min():.6f}, {params.scale.max():.6f}]")
                        if hasattr(params, 'offset'):
                            print(f"  offset shape: {params.offset.shape}, range: [{params.offset.min():.6f}, {params.offset.max():.6f}]")
                        if hasattr(params, 'input_stats'):
                            stats = params.input_stats
                            if 'min' in stats:
                                print(f"  input_stats min[:10]: {stats['min'][:10].tolist()}")
                            if 'max' in stats:
                                print(f"  input_stats max[:10]: {stats['max'][:10].tolist()}")
            except ImportError:
                print("[WARN] normalizer module not found")

    def predict_action(
        self,
        images: list,
        instruction: str,
        approach: str = "delta",
    ) -> np.ndarray:
        """
        Predict action chunk from images and instruction.

        Args:
            images: List of PIL Images or numpy arrays (expects 2 cameras: camera0, camera1)
            instruction: Text instruction for the task
            approach: Action conversion approach (affects normalizer handling)

        Returns:
            action_chunk: (T, D) numpy array where T=24, D=20 (or adapted for ManiSkill)
        """
        if self.vae is None:
            raise RuntimeError("VAE not loaded. Please install RDT2 dependencies.")

        # Prepare observation dict
        obs = {"meta": {"num_camera": len(images)}}
        for i, img in enumerate(images):
            if isinstance(img, np.ndarray):
                # Ensure uint8
                if img.dtype != np.uint8:
                    img = (img * 255).astype(np.uint8) if img.max() <= 1 else img.astype(np.uint8)
                # Resize to 384x384
                if img.shape[:2] != (384, 384):
                    img = cv2.resize(img, (384, 384))
                # Convert to torch tensor (batch_predict_action expects torch tensors)
                img = torch.from_numpy(img).to(self.device)
                img = img.unsqueeze(0)  # (1, 384, 384, 3)
            elif torch.is_tensor(img):
                if img.ndim == 3:
                    img = img.unsqueeze(0)
                img = img.to(self.device)
            obs[f"camera{i}_rgb"] = img

        try:
            from utils import batch_predict_action

            # For vae_raw approach, we need to bypass the normalizer
            # We do this by temporarily replacing the normalizer with an identity function
            original_normalizer = self.normalizer

            if approach in ["vae_raw", "vae_delta", "pos_only", "vae_normalize", "tcp_transform", "relative_delta", "absolute_target"]:
                # Create a dummy normalizer that returns input unchanged
                class IdentityNormalizer:
                    def __getitem__(self, key):
                        return self
                    def unnormalize(self, x):
                        return x  # Return as-is
                self.normalizer = IdentityNormalizer()
                print(f"[DEBUG] Using IdentityNormalizer for approach={approach}")
            elif approach == "fix_scale":
                # Fix small scales in normalizer before prediction
                if self.normalizer is not None and hasattr(self.normalizer, 'params_dict'):
                    import copy
                    # Deep copy to avoid modifying original
                    try:
                        for key in self.normalizer.params_dict:
                            params = self.normalizer.params_dict[key]
                            if hasattr(params, 'scale'):
                                # Replace too-small scales with 1.0
                                mask = params.scale.abs() < 0.01
                                if mask.any():
                                    params.scale.data[mask] = 1.0
                                    print(f"[DEBUG] Fixed {mask.sum()} small scale values in {key}")
                    except Exception as e:
                        print(f"[WARN] Could not fix normalizer scale: {e}")

            # Use modified normalizer for the call
            normalizer_to_use = self.normalizer

            result = batch_predict_action(
                self.model,
                self.processor,
                self.vae,
                normalizer_to_use,
                examples=[{"obs": obs, "meta": obs["meta"]}],
                valid_action_id_length=self.valid_action_id_length,
                apply_jpeg_compression=True,
                instruction=instruction,
            )

            # Restore original normalizer
            self.normalizer = original_normalizer

            return result["action_pred"][0]  # (24, 20) - use first arm only [:, :10]
        except ImportError:
            raise RuntimeError("RDT2 utils not found. Clone https://github.com/thu-ml/RDT2")


def main():
    args = parse_args()

    if not HAS_RDT2_DEPS:
        print("[ERROR] RDT-2 dependencies not available. Please install:")
        print("  pip install transformers>=4.40 flash-attn")
        print("  git clone https://github.com/thu-ml/RDT2")
        return

    # 사람이 보기 위해 human을 주더라도 모델 입력을 위해 rgb_array가 필요
    if args.render_mode != "rgb_array":
        print("[WARN] 'human' viewer는 ndarray 프레임을 돌려주지 않습니다. "
              "모델 입력/라이브뷰를 위해 'rgb_array'로 전환합니다.")
        args.render_mode = "rgb_array"

    set_seeds(args.random_seed)

    # ---------- Gym env ----------
    # Check if we should disable rendering (for headless environments without GPU Vulkan)
    if os.environ.get("MANI_SKILL_NO_RENDER", "0") == "1":
        args.render_mode = "sensors"  # state-based, no visual rendering
        args.save_video = False
        print("[INFO] Rendering disabled (MANI_SKILL_NO_RENDER=1)")

    # Use pd_ee_delta_pose for RDT-2 (outputs EE poses, not joint positions)
    # RDT-2 expects 384x384 images from wrist cameras
    sensor_cfg = dict(shader_pack=args.shader, width=384, height=384)
    print(f"[INFO] Using robot: {args.robot}")

    try:
        env = gym.make(
            args.env_id,
            obs_mode=args.obs_mode,
            control_mode="pd_ee_delta_pose",
            render_mode=args.render_mode,
            reward_mode="dense" if args.reward_mode is None else args.reward_mode,
            robot_uids=args.robot,
            sensor_configs=sensor_cfg,
            human_render_camera_configs=dict(shader_pack=args.shader),
            viewer_camera_configs=dict(shader_pack=args.shader),
            sim_backend=args.sim_backend,
            max_episode_steps=args.max_steps,
        )
    except TypeError:
        env = gym.make(
            args.env_id,
            obs_mode=args.obs_mode,
            control_mode="pd_ee_delta_pose",
            render_mode=args.render_mode,
            reward_mode="dense" if args.reward_mode is None else args.reward_mode,
            robot_uids=args.robot,
            sensor_configs=sensor_cfg,
            human_render_camera_configs=dict(shader_pack=args.shader),
            viewer_camera_configs=dict(shader_pack=args.shader),
            sim_backend=args.sim_backend,
        )
    env = _force_time_limit(env, args.max_steps)

    # ---------- RecordEpisode Wrapper ----------
    if args.save_video:
        os.makedirs(args.output_dir, exist_ok=True)
        env = RecordEpisode(
            env,
            output_dir=args.output_dir,
            save_trajectory=True,
            trajectory_name=f"trajectory_{args.env_id}_rdt2",
            save_video=True,
            video_fps=args.video_fps
        )
        print(f"[INFO] Video recording enabled. Saving to: {args.output_dir}")

    # ---------- DType ----------
    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16

    # ---------- Model ----------
    policy = RDT2Policy(
        model_path=args.pretrained_path,
        vae_path=args.vae_path,
        normalizer_path=args.normalizer_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch_dtype,
    )

    # ---------- Instruction ----------
    instruction = args.instruction or TASK_INSTRUCTIONS.get(args.env_id, "Complete the task.")
    print(f"[INFO] Using instruction: {instruction}")
    print(f"[INFO] Approach: {args.approach}, pos_scale: {args.pos_scale}, rot_scale: {args.rot_scale}")
    if args.approach == "tcp_transform":
        print(f"[INFO] TCP Transform z_offset: {args.z_offset}m")

    # ---------- Eval loop ----------
    MAX_EPISODE_STEPS = args.max_steps
    total_episodes = args.num_traj
    success_count = 0
    base_seed = 20241201
    down = max(1, int(args.action_downsample))

    window_name = f"RDT-2 Live - {args.env_id}"
    if args.live_view:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # Determine which camera to use for model input
    # panda_wristcam has hand_camera (wrist view), others only have base_camera
    use_hand_camera = args.robot in ["panda_wristcam", "xarm6_robotiq_wristcam"]
    model_camera = "hand_camera" if use_hand_camera else "base_camera"
    print(f"[INFO] Using {model_camera} for model input (wrist view: {use_hand_camera})")

    try:
        for episode in tqdm.trange(total_episodes):
            obs_window = deque(maxlen=2)  # For model input (wrist camera)
            obs, _ = env.reset(seed=episode + base_seed)

            # 모델 입력용: hand_camera (wrist view) 사용
            model_img = _extract_rgb_from_sensor_data(obs, model_camera)
            if model_img is None:
                # Fallback to base_camera
                model_img = _extract_rgb_from_sensor_data(obs, "base_camera")
            if model_img is None:
                frame_any = env.render()
                model_img = _extract_rgb(frame_any, obs)
            obs_window.append(np.array(model_img))

            # 시각화용: base_camera (third-person view) 사용
            if args.live_view:
                view_img = _extract_rgb_from_sensor_data(obs, "base_camera")
                if view_img is None:
                    view_img = model_img
                cv2.imshow(window_name, view_img[..., ::-1])  # RGB -> BGR
                cv2.waitKey(1)

            global_steps = 0
            done = False
            info = {}  # Initialize info to avoid UnboundLocalError

            prev_pos = None
            prev_euler = None

            while global_steps < MAX_EPISODE_STEPS and not done:
                # Prepare images for RDT-2 (expects 2 wrist cameras)
                # Use hand_camera (wrist view), duplicate if only 1
                images = list(obs_window)
                if len(images) < 2:
                    images = images + [images[-1]]  # Duplicate wrist view

                # 모델 추론
                try:
                    actions = policy.predict_action(images, instruction, approach=args.approach)
                except Exception as e:
                    print(f"[ERROR] Prediction failed: {e}")
                    break

                # RDT-2 outputs (24, 20): 2 arms × (pos(3) + rot6d(6) + gripper(1))
                # Convert to ManiSkill pd_ee_delta_pose format (7D)
                actions_np = actions.detach().cpu().numpy()
                actions_np = actions_np[::down]  # Downsample temporally

                # Debug: Print raw RDT-2 output values (only first few steps)
                if global_steps < 5:
                    print(f"\n{'='*60}")
                    print(f"[DEBUG] Step {global_steps}, Approach: {args.approach}")
                    print(f"{'='*60}")
                    print(f"  RDT-2 raw output shape: {actions_np.shape}")
                    first_action = actions_np[0, :10]  # First arm, first timestep
                    print(f"  [RAW] pos[:3]    = {first_action[:3]}")
                    print(f"  [RAW] rot6d[3:9] = {first_action[3:9]}")
                    print(f"  [RAW] gripper[9] = {first_action[9]}")
                    # Statistics across all timesteps
                    pos_all = actions_np[:, :3]
                    print(f"  [STATS] pos min/max = [{pos_all.min():.6f}, {pos_all.max():.6f}]")
                    print(f"  [STATS] pos mean/std = [{pos_all.mean():.6f}, {pos_all.std():.6f}]")

                    # Debug for relative_delta: show consecutive deltas
                    if args.approach == "relative_delta":
                        print(f"  [RELATIVE_DELTA] Computing deltas between consecutive timesteps:")
                        # Show first few consecutive position changes
                        for t in range(min(4, actions_np.shape[0])):
                            if t == 0:
                                delta = np.zeros(3)  # t=0 uses zero delta
                                print(f"    t={t}: zero delta (stay in place)")
                            else:
                                delta = actions_np[t, :3] - actions_np[t-1, :3]
                                print(f"    t={t}: pos[{t}]-pos[{t-1}] = {delta}")
                                print(f"         scaled (x{args.pos_scale}): {np.clip(delta * args.pos_scale, -1, 1)}")

                    # Debug for absolute_target: show target vs current
                    if args.approach == "absolute_target":
                        print(f"  [ABSOLUTE_TARGET] Computing delta from current EE to target pose:")
                        print(f"    Model target pos[0] = {actions_np[0, :3]}")

                # Get current EE pose for tcp_transform and absolute_target approaches
                current_ee_pose = None
                current_ee_pos = None
                current_ee_euler = None
                if args.approach in ["tcp_transform", "absolute_target", "rdt2_style"]:
                    try:
                        # Unwrap env to access agent.tcp.pose
                        base_env = env
                        while hasattr(base_env, 'env'):
                            base_env = base_env.env
                        current_ee_pose = get_current_ee_pose_from_env(base_env)
                        current_ee_pos = current_ee_pose[:3]
                        current_ee_euler = current_ee_pose[3:]
                        if global_steps < 5:
                            print(f"  [EE_POSE] Current: pos={current_ee_pos}, euler={current_ee_euler}")
                    except Exception as e:
                        print(f"  [WARN] Could not get EE pose: {e}")

                # Convert RDT-2 format to ManiSkill format using selected approach
                maniskill_actions = convert_rdt2_to_maniskill_action(
                    actions_np,
                    approach=args.approach,
                    prev_pos=prev_pos,
                    prev_euler=prev_euler,
                    current_ee_pos=current_ee_pos,
                    current_ee_euler=current_ee_euler,
                    current_ee_pose=current_ee_pose,
                    pos_scale=args.pos_scale,
                    rot_scale=args.rot_scale,
                    z_offset=args.z_offset,
                    axis_remap=args.axis_remap,
                    axis_signs=args.axis_signs,
                )

                # Debug: Print converted ManiSkill actions
                if global_steps < 5:
                    print(f"  [CONVERTED] ManiSkill action[0]: {maniskill_actions[0]}")
                    print(f"  [CONVERTED] pos_delta  = {maniskill_actions[0, :3]}")
                    print(f"  [CONVERTED] rot_euler  = {maniskill_actions[0, 3:6]}")
                    print(f"  [CONVERTED] gripper    = {maniskill_actions[0, 6]}")
                    # Check if actions are near zero (the suspected issue)
                    action_magnitude = np.abs(maniskill_actions[0]).mean()
                    if action_magnitude < 0.01:
                        print(f"  [WARNING] Action magnitude very small: {action_magnitude:.6f}")
                        print(f"  [WARNING] This may cause robot to not move!")

                # Update prev state from last action for next iteration
                last_action = actions_np[-1, :10] if actions_np.shape[-1] >= 10 else actions_np[-1]
                prev_pos = last_action[:3]
                prev_euler = rot6d_to_euler(last_action[3:9])

                for idx in range(maniskill_actions.shape[0]):
                    action = maniskill_actions[idx].copy()

                    # Get current EE and cube positions for distance-based gripper control
                    try:
                        base_env = env
                        while hasattr(base_env, 'env'):
                            base_env = base_env.env
                        ee_pos = base_env.agent.tcp.pose.p.cpu().numpy()[0]
                        # Get cube position
                        cube_pos = None
                        for attr in ['obj', 'cube', 'target_object', 'manipulated_object']:
                            if hasattr(base_env, attr):
                                obj = getattr(base_env, attr)
                                if hasattr(obj, 'pose'):
                                    cube_pos = obj.pose.p.cpu().numpy()[0]
                                    break

                        if cube_pos is not None:
                            dist = np.linalg.norm(ee_pos - cube_pos)

                            # Distance-based gripper control for small Panda gripper (4cm)
                            # RDT2 was trained with 12cm gripper, so we need to close earlier
                            PANDA_GRASP_DISTANCE = 0.05  # 5cm - close gripper when this close
                            ZHIXING_GRASP_DISTANCE = 0.10  # Original training gripper would grasp at ~10cm

                            if dist < PANDA_GRASP_DISTANCE:
                                # Force gripper to close when very close
                                action[6] = -1.0  # Full close
                                if global_steps % 20 == 0:
                                    print(f"  [GRIPPER] dist={dist:.3f} < {PANDA_GRASP_DISTANCE}, forcing CLOSE")
                            elif dist < ZHIXING_GRASP_DISTANCE:
                                # Partially close - interpolate based on distance
                                close_ratio = 1.0 - (dist - PANDA_GRASP_DISTANCE) / (ZHIXING_GRASP_DISTANCE - PANDA_GRASP_DISTANCE)
                                action[6] = min(action[6], -close_ratio)  # Close more as we get closer

                            # Debug output
                            if global_steps < 10 or global_steps % 50 == 0:
                                print(f"  [STEP {global_steps}] action={action[:3]}, EE={ee_pos}, CUBE={cube_pos}, dist={dist:.4f}, gripper={action[6]:.2f}")
                    except Exception as e:
                        if global_steps < 5:
                            print(f"  [STEP {global_steps}] action={action[:3]}, (tracking failed: {e})")

                    obs, reward, terminated, truncated, info = env.step(action)

                    # 모델 입력용: hand_camera (wrist view) 추출
                    model_img = _extract_rgb_from_sensor_data(obs, model_camera)
                    if model_img is None:
                        model_img = _extract_rgb_from_sensor_data(obs, "base_camera")
                    if model_img is None:
                        frame_any = env.render()
                        try:
                            model_img = _extract_rgb(frame_any, obs)
                        except RuntimeError:
                            model_img = None

                    if model_img is not None:
                        obs_window.append(model_img)

                    # 시각화용: base_camera (third-person view)
                    if args.live_view:
                        view_img = _extract_rgb_from_sensor_data(obs, "base_camera")
                        if view_img is None:
                            view_img = model_img
                        if view_img is not None:
                            cv2.imshow(window_name, view_img[..., ::-1])
                            cv2.waitKey(1)

                    global_steps += 1

                    if terminated or truncated:
                        if info.get('success', False):
                            success_count += 1
                        done = True
                        break

            print(f"Trial {episode+1} finished, success: {info.get('success', False)}, steps: {global_steps}")

    finally:
        if args.live_view:
            cv2.destroyAllWindows()

    success_rate = success_count / total_episodes * 100
    print(f"Success rate: {success_rate:.2f}%")
    env.close()


if __name__ == "__main__":
    main()
