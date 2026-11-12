"""Helpers of the hinge skill that it shares in substance with the sliding skill (../slide/slide_rl/slide_env.py,
slide_teacher.py; copied, so each skill's code stands alone): kinematics, SO(3), the trapezoidal speed profile, grasp
variants and the pad offset."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import torch

ROOT = Path(__file__).resolve().parents[1]
PAD_IN_EEF = (0.0, 0.0, -0.0036)   # pad midpoint in the gripper0_eef frame
SETTLED_SPEED_MPS = 0.01
SETTLED_STEPS = 5
# The sliding skill's mechanism speed envelope (peak drawer speed of a pi0.5 LIBERO-goal top-drawer episode: 17.3 cm/s).
MECH_MAX_SPEED_MPS = 0.173
MECH_BRAKE_MPS2 = 1.0
MECH_SPEED_GAIN = 8.0
VARIANT_ANGLES = (-20.0, -10.0, 0.0, 10.0, 20.0)


def cruise_speed(distance, max_speed, brake, gain):
    """Trapezoidal profile: max_speed, then sqrt(2 brake d) braking, then gain * d in the last millimetres."""
    d = distance.clamp_min(0.0)
    return torch.minimum(torch.minimum(torch.sqrt(2.0 * brake * d), gain * d), torch.full_like(d, max_speed))


def mech_speed_limit(remaining_m, velocity_mps):
    """Speed allowed at remaining_m from the target while moving at velocity_mps towards it (tracking-lag margin)."""
    coast = 0.12 * velocity_mps.clamp_min(0.0) + 0.001
    return cruise_speed(remaining_m - coast, MECH_MAX_SPEED_MPS, MECH_BRAKE_MPS2, MECH_SPEED_GAIN)


def variant_order() -> list[tuple[float, float]]:
    grid = [(a, b) for a in VARIANT_ANGLES for b in VARIANT_ANGLES]
    return sorted(grid, key=lambda v: (abs(v[0]) + abs(v[1]), abs(v[0]), v[0], v[1]))


def grasp_defaults(device):
    """EEF rotation and offset in the handle frame (x = outward normal, z = bar): the reference grasp."""
    saved = json.loads((ROOT / "scene/grasp_defaults.json").read_text())["shared"]
    return (torch.tensor(saved["eef_rotation_handle"], device=device),
            torch.tensor(saved["eef_offset_handle_m"], device=device))


def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    vee = 0.5 * torch.stack((rotation[:, 2, 1] - rotation[:, 1, 2],
                             rotation[:, 0, 2] - rotation[:, 2, 0],
                             rotation[:, 1, 0] - rotation[:, 0, 1]), -1)
    sine = torch.linalg.vector_norm(vee, dim=-1)
    cosine = ((rotation.diagonal(dim1=1, dim2=2).sum(-1) - 1.0) * 0.5).clamp(-1, 1)
    angle = torch.atan2(sine, cosine)
    return vee * (angle / sine.clamp_min(1e-7)).unsqueeze(-1)


def axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrices about unit axes (N, 3) by angles (N,)."""
    k = skew(axis)
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype).expand(len(axis), -1, -1)
    return eye + angle.sin()[:, None, None] * k + (1 - angle.cos())[:, None, None] * (k @ k)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*q.shape[:-1], 3, 3)


class PandaKinematics:
    """Batched FK / Jacobian / IK of the Panda arm in the robot-base frame (the MuJoCo chain in torch)."""

    def __init__(self, model: mujoco.MjModel, base_id: int, eef_id: int, low: torch.Tensor,
                 high: torch.Tensor, home: torch.Tensor, device) -> None:
        chain = []
        body = eef_id
        while body != base_id:
            chain.append(body)
            body = int(model.body_parentid[body])
            if body <= 0:
                raise ValueError("gripper0_eef is not below the robot base")
        chain.reverse()
        self.offsets, self.rotations, self.hinge = [], [], []
        for body in chain:
            joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] == body]
            if joints:
                j = joints[0]
                if (len(joints) != 1 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE
                        or not torch.allclose(torch.tensor(model.jnt_axis[j]), torch.tensor([0., 0., 1.]).double())
                        or abs(model.jnt_pos[j]).max() > 1e-9):
                    raise ValueError("Expected one z-axis hinge at each arm body origin")
            self.offsets.append(torch.tensor(model.body_pos[body], dtype=torch.float32, device=device))
            self.rotations.append(quat_to_matrix(torch.tensor(model.body_quat[body], dtype=torch.float32, device=device)))
            self.hinge.append(bool(joints))
        if sum(self.hinge) != 7:
            raise ValueError("Expected 7 arm hinges")
        self.low, self.high, self.home = low.to(device), high.to(device), home.to(device)
        self.device = device

    def fk(self, q: torch.Tensor):
        """End-effector position (N, 3), rotation (N, 3, 3) and the Jacobian (N, 6, 7)."""
        n = len(q)
        rot = torch.eye(3, device=self.device).expand(n, 3, 3)
        pos = torch.zeros((n, 3), device=self.device)
        axes, origins, k = [], [], 0
        for offset, local, hinge in zip(self.offsets, self.rotations, self.hinge):
            pos = pos + rot @ offset
            rot = rot @ local
            if hinge:
                c, s = q[:, k].cos(), q[:, k].sin()
                zero, one = torch.zeros_like(c), torch.ones_like(c)
                rz = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(n, 3, 3)
                axes.append(rot[:, :, 2])
                origins.append(pos)
                rot = rot @ rz
                k += 1
        axes, origins = torch.stack(axes, -1), torch.stack(origins, -1)
        linear = torch.linalg.cross(axes, pos[:, :, None] - origins, dim=1)
        return pos, rot, torch.cat((linear, axes), 1)

    def solve(self, q: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor, iterations: int):
        """Damped least squares with joint-limit projection (position rows first). Returns q, position error, angle error."""
        weight = torch.tensor([1., 1., 1., .1, .1, .1], device=self.device)
        eye = torch.eye(6, device=self.device)
        for _ in range(iterations):
            pos, rot, jac = self.fk(q)
            error = torch.cat((position - pos, so3_log(rotation @ rot.transpose(1, 2))), -1) * weight
            jac = jac * weight[None, :, None]
            system = jac @ jac.transpose(1, 2) + (0.02 ** 2) * eye
            dq = torch.bmm(jac.transpose(1, 2), torch.linalg.solve(system, error.unsqueeze(-1))).squeeze(-1)
            dq = dq * (0.3 / dq.abs().amax(-1, keepdim=True).clamp_min(0.3))
            q = torch.minimum(torch.maximum(q + dq, self.low), self.high)
        pos, rot, _ = self.fk(q)
        return (q, torch.linalg.vector_norm(position - pos, dim=-1),
                torch.linalg.vector_norm(so3_log(rotation @ rot.transpose(1, 2)), dim=-1))


def quat_from_matrix(r: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (N, 3, 3) -> quaternions (w, x, y, z)."""
    m00, m11, m22 = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    w = torch.sqrt((1 + m00 + m11 + m22).clamp_min(1e-12)) / 2
    x = torch.sqrt((1 + m00 - m11 - m22).clamp_min(1e-12)) / 2
    y = torch.sqrt((1 - m00 + m11 - m22).clamp_min(1e-12)) / 2
    z = torch.sqrt((1 - m00 - m11 + m22).clamp_min(1e-12)) / 2
    x = torch.copysign(x, r[:, 2, 1] - r[:, 1, 2])
    y = torch.copysign(y, r[:, 0, 2] - r[:, 2, 0])
    z = torch.copysign(z, r[:, 1, 0] - r[:, 0, 1])
    q = torch.stack((w, x, y, z), -1)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
