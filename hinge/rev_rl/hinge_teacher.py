"""Markov IK teacher for hinged doors: every label is a function of the current physical state.

The sliding skill's IK teacher (../slide/slide_rl/slide_teacher.py) with the straight slide replaced by the arc:
  ghost     the reference grasp (scene/grasp_defaults.json; per configuration tilted by the pool's grasp tilt)
            relative to a handle frame whose x axis is the door's outward normal (approach direction, turns with the
            door) and z the bar (sign closest to the gripper)
  APPROACH  joint-space leg to a planned standoff configuration (pads standoff_m out along the normal),
            then a Cartesian funnel on the normal line; translation and rotation share one time-to-go
  SEEK      in along -normal (15 cm/s), braking on the gap predicted after seek_lag_s of approach speed
  CLOSE     pads at the bar -> close
  MOVE      fingers closed and settled, not empty, pads at the bar: carry the handle along the current
            tangent (omega x r) towards the target angle, signed; speed and lead are functions of the
            remaining arc R|theta* - theta| only (the sliding skill's speed envelope, <= 17.3 cm/s at the handle,
            plus a lead against the hinge's Coulomb friction). The hand turns with the door: rotation
            error to the (turning) grasp frame + feed-forward omega x arc speed / R. Pads are held on
            the handle (radial and along-bar offsets fed back).
  a gripper closed on nothing or slipped off reopens and approaches again.
Planned approach: per configuration (prop pose, start angle, target: student-observable) a standoff joint
configuration from the pool (rev_rl/prop_pool.py: solved by IK for the configuration's grasp, checked in to the
grasp and along the arc to the target in 1.5 cm steps), stored per world at reset in env.teacher_goal.
Cartesian velocity -> joints by weighted damped least squares (joint-limit weights, singularity damping,
bias to the planned configuration in the null space); joint target = q + qdot * kd / kp.
"""
from __future__ import annotations

import math

import mujoco_warp as mjw
import torch
import warp as wp

from rev_rl.common import (MECH_BRAKE_MPS2, MECH_MAX_SPEED_MPS, MECH_SPEED_GAIN, PAD_IN_EEF, PandaKinematics,
                           cruise_speed, grasp_defaults, so3_log, variant_order)
from rev_rl.prop_env import PropHingeEnv

TEACHER_STANDOFF_M = 0.08
HALF_TURN = (1.0, -1.0, -1.0)          # handle frame (normal, y, bar) -> (normal, -y, -bar)
# IK path checks of the planner (rev_rl/prop_pool.py): in PATH_STEP_M steps, each within POSITION_TOL_M / ANGLE_TOL_DEG
PATH_STEP_M = 0.015
POSITION_TOL_M = 0.005
ANGLE_TOL_DEG = 15.0


class HingeIKTeacher:
    APPROACH, SEEK, CLOSE, MOVE = 0, 1, 2, 3

    def __init__(self, env: PropHingeEnv, approach_speed_mps=0.30, approach_brake_mps2=1.0,
                 approach_gain=8.0, angular_speed_rps=2.5, angular_brake_rps2=6.0, angular_gain=8.0, seek_speed_mps=0.15,
                 seek_brake_mps2=1.0, seek_gain=6.0, seek_lag_s=0.14, lateral_gain=2.0, corridor_closing_m=0.010,
                 corridor_bar_m=0.020, corridor_angle_deg=25.0, position_weight=10.0, close_gap_m=0.008,
                 blend_width=0.5, stop_gap_m=0.004, limit_region_rad=0.1, singular_threshold=0.1,
                 singular_damping=0.3, funnel_gain=1.5, funnel_max_m=0.25, grasp_open_margin_m=0.004,
                 grasp_settled_speed_mps=0.01, move_lead_m=0.04, move_lead_taper_m=0.02, move_margin_m=0.003,
                 joint_step_max_rad=0.6, joint_speed_rps=1.5, joint_brake_rps2=4.0, joint_gain=8.0,
                 line_lateral_m=0.03, line_angle_deg=20.0):
        self.env, self.device = env, env.device
        self.base_rotation, base_offset = grasp_defaults(self.device)
        self.pad_in_eef = torch.tensor(PAD_IN_EEF, device=self.device)
        self.pad_point = base_offset + self.base_rotation @ self.pad_in_eef
        n = env.num_envs
        self.relative_rotation = self.base_rotation.expand(n, -1, -1).clone()
        self.offset = base_offset.expand(n, -1).clone()
        self.approach_profile = (approach_speed_mps, approach_brake_mps2, approach_gain)
        self.angular_profile = (angular_speed_rps, angular_brake_rps2, angular_gain)
        self.seek_profile, self.lateral_gain = (seek_speed_mps, seek_brake_mps2, seek_gain), lateral_gain
        self.corridor_closing, self.corridor_bar = corridor_closing_m, corridor_bar_m
        self.corridor_angle = math.radians(corridor_angle_deg)
        self.position_weight, self.close_gap = position_weight, close_gap_m
        self.blend_width, self.stop_gap = blend_width, stop_gap_m
        self.limit_region, self.singular_threshold, self.singular_damping = limit_region_rad, singular_threshold, singular_damping
        self.funnel_gain, self.funnel_max = funnel_gain, funnel_max_m
        self.seek_lag = seek_lag_s
        self.lead_time = env.task_cfg.libero_kd / env.task_cfg.libero_kp
        finger_range = env.batch.model.jnt_range[7]
        self.closed_below = float(finger_range[1]) - grasp_open_margin_m
        self.settled_speed = grasp_settled_speed_mps
        self.move_lead, self.move_lead_taper, self.move_margin = move_lead_m, move_lead_taper_m, move_margin_m
        self.joint_step_max = joint_step_max_rad
        self.joint_profile = (joint_speed_rps, joint_brake_rps2, joint_gain)
        self.line_lateral_m, self.line_angle = line_lateral_m, math.radians(line_angle_deg)
        b = env.batch
        self.q_goal = b.home[:7].repeat(n, 1)
        self.flip = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.goal_ok = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.variant = torch.zeros(n, dtype=torch.long, device=self.device)
        self._variant_ab = torch.tensor(variant_order(), device=self.device)
        self.plan_theta = torch.zeros(n, device=self.device)
        self.track_m, self.track_iterations, self.tracked = 0.002, 10, 0
        self.standoff = TEACHER_STANDOFF_M
        self.kin = PandaKinematics(b.model, b.base_id, b.eef_id, env._arm_low, env._arm_high, b.home[:7], self.device)
        self.phase = torch.zeros(n, dtype=torch.int8, device=self.device)
        nv = b.model.nv
        self._jac_pos = torch.zeros((n, 3, nv), device=self.device)
        self._jac_rot = torch.zeros_like(self._jac_pos)
        self._point = torch.zeros((n, 3), device=self.device)
        self._body = torch.full((n,), b.eef_id, dtype=torch.int32, device=self.device)
        self._wp = (wp.from_torch(self._jac_pos), wp.from_torch(self._jac_rot),
                    wp.from_torch(self._point, dtype=wp.vec3), wp.from_torch(self._body))
        self._identity6 = torch.eye(6, device=self.device).unsqueeze(0)

    def set_variants(self, ids, a_deg, b_deg):
        """Grasp variant R = R_ghost Ry(b) Rx(a) (a about the closing axis, b about the bar)."""
        a, b = torch.deg2rad(a_deg.float()), torch.deg2rad(b_deg.float())
        one, zero = torch.ones_like(a), torch.zeros_like(a)
        rx = torch.stack((one, zero, zero, zero, a.cos(), -a.sin(), zero, a.sin(), a.cos()), -1).reshape(-1, 3, 3)
        ry = torch.stack((b.cos(), zero, b.sin(), zero, one, zero, -b.sin(), zero, b.cos()), -1).reshape(-1, 3, 3)
        rotation = self.base_rotation @ ry @ rx
        self.relative_rotation[ids] = rotation
        self.offset[ids] = self.pad_point - torch.bmm(rotation, self.pad_in_eef.expand(len(ids), -1).unsqueeze(-1)).squeeze(-1)

    def plan(self, ids):
        """Joint goal, grasp side and grasp tilt of new episodes: the pool's plan, stored per world by the env at
        reset (env.teacher_goal)."""
        env = self.env
        g = env.teacher_goal
        self.q_goal[ids], self.flip[ids], self.goal_ok[ids] = g["q"][ids], g["flip"][ids], g["ok"][ids]
        self.variant[ids] = g["variant"][ids]
        self.plan_theta[ids] = env.state()["theta"][ids]
        # a continuous grasp tilt (a, b) per world (procedural props) instead of an index into variant_order()
        ab = g["tilt"][ids] if "tilt" in g else self._variant_ab[self.variant[ids]]
        self.set_variants(ids, ab[:, 0], ab[:, 1])

    @torch.inference_mode()
    def __call__(self, observations=None) -> torch.Tensor:
        env = self.env
        b, data = env.batch, env.batch.sim.data
        new = (env.episode_length_buf == 0).nonzero().flatten()
        if len(new):
            self.plan(new)
        st = env.state()
        normal, tangent, bar, handle, omega = st["approach"], st["tangent"], st["bar"], st["handle"], st["omega"]
        door_bar = env.body_bar()
        door_bar = torch.where(self.flip[:, None], -door_bar, door_bar)
        chosen = torch.where(((bar * door_bar).sum(-1) < 0)[:, None], -bar, bar)
        bar = torch.where(self.goal_ok[:, None], chosen, bar)
        frame = torch.stack((normal, torch.linalg.cross(bar, normal), bar), -1)       # x normal, z bar
        goal_rotation = torch.bmm(frame, self.relative_rotation)
        goal_position = handle + torch.bmm(frame, self.offset.unsqueeze(-1)).squeeze(-1)
        # The door moved before the grasp (bumped): the planned configuration follows the standoff pose.
        moved = (((st["theta"] - self.plan_theta).abs() * env.radius > self.track_m) & self.goal_ok
                 & (self.phase == self.APPROACH) & (env.episode_length_buf > 0)).nonzero().flatten()
        if len(moved):
            to_base = st["base_rot"][moved].transpose(1, 2)
            standoff = goal_position[moved] + normal[moved] * self.standoff
            target = torch.bmm(to_base, (standoff - st["base_pos"][moved]).unsqueeze(-1)).squeeze(-1)
            q_new, _, _ = self.kin.solve(self.q_goal[moved], target, torch.bmm(to_base, goal_rotation[moved]), self.track_iterations)
            self.q_goal[moved], self.plan_theta[moved] = q_new, st["theta"][moved]
            self.tracked += len(moved)
        position = data.xpos[:, b.eef_id]
        rotation = st["eef_rot"]
        pad = st["tcp"]
        ghost_pad = goal_position + torch.bmm(goal_rotation, self.pad_in_eef.expand(len(pad), -1).unsqueeze(-1)).squeeze(-1)
        gap = ((pad - handle) * normal).sum(-1)
        off_line = pad - ghost_pad
        lateral = off_line - (off_line * normal).sum(-1, keepdim=True) * normal
        closing_dir = torch.linalg.cross(normal, bar)
        along_bar = (lateral * bar).sum(-1).abs()
        along_closing = (lateral * closing_dir).sum(-1).abs()
        rotation_error = so3_log(goal_rotation @ rotation.transpose(1, 2))
        angle = torch.linalg.vector_norm(rotation_error, dim=-1)

        opening = 0.5 * (data.qpos[:, 7] - data.qpos[:, 8])
        rel = pad - handle
        rel_lat = rel - gap[:, None] * normal
        at_bar = ((gap.abs() <= 0.02) & ((rel_lat * closing_dir).sum(-1).abs() <= 0.02)
                  & ((rel_lat * bar).sum(-1).abs() <= env.bar_slack()))
        finger_speed = 0.5 * (data.qvel[:, 7] - data.qvel[:, 8]).abs()
        closing_down = opening < self.closed_below
        settled = (finger_speed < self.settled_speed) | (env.gripper_state[:, 1] >= 0.99)
        empty = opening < 0.003
        lost = closing_down & (empty | ~at_bar)
        move = closing_down & settled & ~empty & at_bar
        in_band = (gap <= 0.065) & (gap >= -0.01) & ~lost
        corridor = (along_closing <= self.corridor_closing) & (along_bar <= self.corridor_bar) & (angle <= self.corridor_angle) & in_band
        close = ~move & ((corridor & (gap <= self.close_gap)) | (closing_down & ~settled & at_bar & ~empty))
        seek = ~move & corridor & ~close
        self.phase = torch.where(move, self.MOVE, torch.where(close, self.CLOSE, torch.where(seek, self.SEEK, self.APPROACH))).to(torch.int8)

        # APPROACH: funnel point on the normal line, translation and rotation on one time-to-go.
        ghost_gap = ((ghost_pad - handle) * normal).sum(-1)
        standoff = torch.minimum(ghost_gap + self.funnel_gain * torch.linalg.vector_norm(lateral, dim=-1),
                                 torch.full_like(ghost_gap, self.funnel_max))
        goal = goal_position + normal * (standoff - ghost_gap).clamp_min(0)[:, None]
        to_goal = goal - position
        distance = torch.linalg.vector_norm(to_goal, dim=-1).clamp_min(1e-7)
        time_to_go = torch.maximum(distance / cruise_speed(distance, *self.approach_profile).clamp_min(1e-7),
                                   angle / cruise_speed(angle, *self.angular_profile).clamp_min(1e-7))
        linear = to_goal / time_to_go[:, None]
        approach_angular = rotation_error / time_to_go[:, None]
        error = torch.maximum(torch.maximum(along_closing / self.corridor_closing, along_bar / self.corridor_bar),
                              angle / self.corridor_angle)
        x = ((1.0 + self.blend_width - error) / self.blend_width).clamp(0, 1)
        blend = torch.where(in_band, x * x * (3 - 2 * x), torch.zeros_like(x))
        blend = torch.where(seek | close, torch.ones_like(blend), blend)
        closing_in = -(env.tcp_velocity * normal).sum(-1)
        seek_speed = cruise_speed(gap - closing_in.clamp_min(0) * self.seek_lag - self.stop_gap, *self.seek_profile)
        seek_linear = -normal * seek_speed[:, None] - self.lateral_gain * lateral
        linear = blend[:, None] * seek_linear + (1 - blend[:, None]) * linear

        # MOVE: signed arc speed along the current tangent (remaining arc only); pads held on the handle.
        e = env.radius * (env.target - st["theta"])
        sign = torch.sign(e)
        remaining = e.abs()
        wanted = cruise_speed(remaining - self.move_margin, MECH_MAX_SPEED_MPS, MECH_BRAKE_MPS2, MECH_SPEED_GAIN)
        x = (remaining / self.move_lead_taper).clamp(0, 1)
        lead = self.move_lead * x * x * (3 - 2 * x)
        axial = sign * (wanted + lead / self.lead_time)
        hold = rel - (rel * tangent).sum(-1, keepdim=True) * tangent
        linear = torch.where(move[:, None], tangent * axial[:, None] - self.lateral_gain * hold, linear)

        angular_speed = cruise_speed(angle, *self.angular_profile)
        angular = rotation_error / angle.clamp_min(1e-7)[:, None] * angular_speed[:, None]
        feed_forward = omega * (sign * wanted / env.radius)[:, None]
        angular = torch.where(move[:, None], angular + feed_forward,
                              blend[:, None] * angular + (1 - blend[:, None]) * approach_angular)
        self.debug = {"distance": distance, "angle": angle, "blend": blend, "gap": gap, "in_band": in_band}

        self._point.copy_(position)
        mjw.jac(b.sim.wp_model, b.sim.wp_data, *self._wp)
        weight = torch.tensor([self.position_weight] * 3 + [1.0] * 3, device=self.device)
        jac = torch.cat((self._jac_pos[:, :, :7], self._jac_rot[:, :, :7]), 1) * weight[None, :, None]
        twist = torch.cat((linear, angular), -1) * weight
        q = data.qpos[:, :7]
        rest_pose = torch.where(self.goal_ok[:, None], self.q_goal, b.home[:7])
        home_velocity = 0.001 * (rest_pose - q) / self.lead_time
        step = self._weighted_step(jac, twist, home_velocity, q, env._arm_low, env._arm_high)
        # Joint-space leg while the hand is off the approach line; on the line the Cartesian funnel / SEEK take over.
        dq = self.q_goal - q
        far = dq.abs().amax(-1)
        joint_step = dq / far.clamp_min(1e-7)[:, None] * (cruise_speed(far, *self.joint_profile) * self.lead_time)[:, None]
        beyond = (gap - ghost_gap - self.standoff).clamp_min(0)
        off = torch.maximum(torch.maximum(torch.linalg.vector_norm(lateral, dim=-1) / self.line_lateral_m,
                                          angle / self.line_angle), beyond / self.line_lateral_m)
        x = (off - 1.0).clamp(0, 1)
        w = torch.where(self.goal_ok & (self.phase == self.APPROACH) & ~lost, x * x * (3 - 2 * x), torch.zeros_like(x))
        step = w[:, None] * joint_step + (1 - w[:, None]) * step
        return self._to_action(step, move | close)

    def _weighted_step(self, jac, twist, home_velocity, q, low, high):
        s_min = torch.linalg.svdvals(jac)[:, -1]
        near = (1 - (s_min / self.singular_threshold).square()).clamp_min(0)
        damping = (0.06 ** 2 + self.singular_damping ** 2 * near)[:, None, None]

        def solve(weight):
            jw = jac * weight[:, None, :]
            system = jw @ jac.transpose(1, 2) + damping * self._identity6
            velocity = torch.bmm(jw.transpose(1, 2), torch.linalg.solve(system, twist.unsqueeze(-1))).squeeze(-1)
            bias = home_velocity * weight
            projected = torch.linalg.solve(system, torch.bmm(jac, bias.unsqueeze(-1))).squeeze(-1)
            return velocity + bias - torch.bmm(jw.transpose(1, 2), projected.unsqueeze(-1)).squeeze(-1)
        velocity = solve(torch.ones_like(q))
        room = torch.where(velocity < 0, q - low, high - q)
        x = (room / self.limit_region).clamp(0, 1)
        return solve(x * x * (3 - 2 * x)) * self.lead_time

    def _to_action(self, joint_delta, closing):
        env = self.env
        q = env.batch.sim.data.qpos[:, :7]
        peak = joint_delta.abs().amax(-1).clamp_min(1e-7)
        joint_delta = joint_delta * (self.joint_step_max / peak).clamp(max=1)[:, None]
        targets = (q + joint_delta).clamp(env._arm_low, env._arm_high)
        if env.ee_actions:                                  # end-effector velocity actions: the same joint step as a twist
            ee = env.ee.from_joint_step(targets - q, env.state()["tcp"])
            return torch.cat((ee, torch.where(closing, 1.0, -1.0).unsqueeze(-1)), -1)
        home = env.batch.home[:7]
        arm = torch.where(targets >= home, (targets - home) / (env._arm_high - home),
                          (targets - home) / (home - env._arm_low)).clamp(-1, 1)
        return torch.cat((arm, torch.where(closing, 1.0, -1.0).unsqueeze(-1)), -1)


class PoolTeacher:
    """The IK teacher over all worlds (per-world plans from the pool via env.teacher_goal), as the trainers call it:
    teacher() gives the labels of every world, teacher.phase its phase (long)."""

    def __init__(self, env: PropHingeEnv):
        self.env = env
        self.teacher = HingeIKTeacher(env)

    @property
    def phase(self) -> torch.Tensor:
        return self.teacher.phase.long()

    @torch.inference_mode()
    def __call__(self) -> torch.Tensor:
        return self.teacher()
