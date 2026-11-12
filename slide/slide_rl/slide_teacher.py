"""Markov IK teacher of the sliding skill: every label is a function of the current physical state.

  ghost     the reference grasp (scene/grasp_defaults.json) relative to a handle frame whose x axis is the panel's
            outward normal (approach direction) and z the bar (sign chosen closest to the gripper), pads 5 cm out
            along the normal; optional per-world grasp variants (variant_order)
  APPROACH  to a funnel point on the normal line (swings out in front of the panel first), blended
            into SEEK near the corridor; translation and rotation share one time-to-go
  SEEK      in along -normal (15 cm/s), stopping at 4 mm; braking (1 m/s^2) on the gap predicted after
            seek_lag_s (0.14 s) of the current approach speed (TCP velocity, observed), so the fingers land
            at ~5-6 cm/s instead of ramming the panel at ~11 cm/s
  every speed is a trapezoid (slide_rl/slide_env.cruise_speed): constant cruise, fixed-deceleration
  braking, so the time grows with the distance
  CLOSE     pads at the bar -> close
  MOVE      fingers closed and settled (or the gripper command run fully closed), not empty, pads at
            the bar (all student-observable): carry the handle along the slide axis towards the
            target, signed (pushes back after an overshoot), pads kept on the handle line. Speed and
            lead are functions of the remaining distance only (the mechanism's stick-slip velocity is not
            fed back, which made the command chatter): the trapezoidal speed envelope plus a constant lead of
            move_lead_m against the Coulomb friction (the joint PD is a ~100 N/m spring at the hand), faded out
            over the last move_lead_taper_m.
  RELEASE   (release_required only) once the env has latched the goal: open the gripper with the hand held still,
            then back off along the approach direction
  a gripper closed on nothing or slipped off reopens and approaches again.
Planned approach: per episode (a deterministic function of student observables: prop pose, current
opening, target; if the mechanism moves before the grasp the configuration follows the standoff pose
by a few IK iterations, same grasp) a joint configuration with the pads standoff_m out along the normal is
solved by IK for the reference grasp on both sides (bar as is / half turned), else the first working grasp
variant, checked on to the grasp and along the slide path (plan_teacher_goals; stored in the pool, solved on the
fly otherwise). While the hand is off the approach line (lateral > 3 cm, orientation > 20 deg or further out than
the standoff; blended over the next such band) the arm moves in joint space towards it at a trapezoidal joint
speed, avoiding the joint-limit traps of the greedy Cartesian approach from home; on the line the Cartesian funnel /
SEEK take over.
Cartesian velocity -> joints by weighted least-norm damped least squares (joint-limit weights,
singularity damping, home bias in the null space); joint target = q + qdot * kd / kp. With end-effector actions
the label is that joint step expressed as an action (slide_rl/ee_control.EEExecutor.from_joint_step).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from slide_rl.slide_env import ENVELOPE_BRAKE_MPS2, ENVELOPE_MAX_SPEED_MPS, ENVELOPE_SPEED_GAIN, SlidePropEnv, cruise_speed
from slide_rl.slide_pool import slide_frames

ROOT = Path(__file__).resolve().parents[1]
TEACHER_STANDOFF_M = 0.08
HALF_TURN = (1.0, -1.0, -1.0)          # handle frame (normal, y, bar) -> (normal, -y, -bar)
PAD_IN_EEF = (0.0, 0.0, -0.0036)       # pad midpoint in the gripper0_eef frame
# IK path checks of the planner: the standoff configuration is tracked in to the grasp and along the slide path in
# PATH_STEP_M steps, each solved within POSITION_TOL_M / ANGLE_TOL_DEG
PATH_STEP_M = 0.015
POSITION_TOL_M = 0.005
ANGLE_TOL_DEG = 15.0   # variants are 10 deg apart; the teacher's corridor allows 25 deg
VARIANT_ANGLES = (-20.0, -10.0, 0.0, 10.0, 20.0)


def variant_order() -> list[tuple[float, float]]:
    """Grasp variants (a about the closing axis, b about the bar, deg): the 5 x 5 grid, smallest tilts first."""
    grid = [(a, b) for a in VARIANT_ANGLES for b in VARIANT_ANGLES]
    return sorted(grid, key=lambda v: (abs(v[0]) + abs(v[1]), abs(v[0]), v[0], v[1]))


def _so3_log(rotation: torch.Tensor) -> torch.Tensor:
    vee = 0.5 * torch.stack((rotation[:, 2, 1] - rotation[:, 1, 2],
                             rotation[:, 0, 2] - rotation[:, 2, 0],
                             rotation[:, 1, 0] - rotation[:, 0, 1]), -1)
    sine = torch.linalg.vector_norm(vee, dim=-1)
    cosine = ((rotation.diagonal(dim1=1, dim2=2).sum(-1) - 1.0) * 0.5).clamp(-1, 1)
    angle = torch.atan2(sine, cosine)
    return vee * (angle / sine.clamp_min(1e-7)).unsqueeze(-1)

def _quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*q.shape[:-1], 3, 3)


class PandaKinematics:
    """Batched FK / Jacobian / IK of the Panda arm in the robot-base frame (the MuJoCo chain robot base ->
    gripper0_eef evaluated in torch, so it matches the simulation)."""

    def __init__(self, model: mujoco.MjModel, base_id: int, eef_id: int, low: torch.Tensor,
                 high: torch.Tensor, home: torch.Tensor, device) -> None:
        chain = []
        body = eef_id
        while body != base_id:
            chain.append(body)
            body = int(model.body_parentid[body])
            if body <= 0:
                raise ValueError('gripper0_eef is not below the robot base')
        chain.reverse()
        self.offsets, self.rotations, self.hinge = [], [], []
        for body in chain:
            joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] == body]
            if joints:
                j = joints[0]
                if (len(joints) != 1 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE
                        or not torch.allclose(torch.tensor(model.jnt_axis[j]), torch.tensor([0., 0., 1.]).double())
                        or abs(model.jnt_pos[j]).max() > 1e-9):
                    raise ValueError('Expected one z-axis hinge at each arm body origin')
            self.offsets.append(torch.tensor(model.body_pos[body], dtype=torch.float32, device=device))
            self.rotations.append(_quat_to_matrix(torch.tensor(model.body_quat[body], dtype=torch.float32, device=device)))
            self.hinge.append(bool(joints))
        if sum(self.hinge) != 7:
            raise ValueError('Expected 7 arm hinges')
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
        axes, origins = torch.stack(axes, -1), torch.stack(origins, -1)          # (N, 3, 7)
        linear = torch.linalg.cross(axes, pos[:, :, None] - origins, dim=1)
        return pos, rot, torch.cat((linear, axes), 1)

    def solve(self, q: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor, iterations: int,
              slide_axis: torch.Tensor | None = None, slide_m: float = 0.0):
        """Damped least squares with joint-limit projection. Returns q, position error, angle error.

        With slide_axis the position target is the segment position +- slide_m along it
        (any grip point along the handle bar).
        """
        def position_error(pos):
            error = position - pos
            if slide_axis is None:
                return error
            along = (error * slide_axis).sum(-1, keepdim=True)
            excess = along.sign() * (along.abs() - slide_m).clamp_min(0)
            return error - slide_axis * (along - excess)
        # Position first (as the IK teacher, whose position rows weigh 10x): at the edge of the
        # workspace the wrist tilts and the orientation error is judged by the tolerance.
        weight = torch.tensor([1., 1., 1., .1, .1, .1], device=self.device)
        for _ in range(iterations):
            pos, rot, jac = self.fk(q)
            error = torch.cat((position_error(pos), _so3_log(rotation @ rot.transpose(1, 2))), -1) * weight
            jac = jac * weight[None, :, None]
            system = jac @ jac.transpose(1, 2) + (0.02 ** 2) * torch.eye(6, device=self.device)
            dq = torch.bmm(jac.transpose(1, 2), torch.linalg.solve(system, error.unsqueeze(-1))).squeeze(-1)
            dq = dq * (0.3 / dq.abs().amax(-1, keepdim=True).clamp_min(0.3))
            q = torch.minimum(torch.maximum(q + dq, self.low), self.high)
        pos, rot, _ = self.fk(q)
        return (q, torch.linalg.vector_norm(position_error(pos), dim=-1),
                torch.linalg.vector_norm(_so3_log(rotation @ rot.transpose(1, 2)), dim=-1))


def _grasp_defaults(device):
    saved = json.loads((ROOT / "scene/grasp_defaults.json").read_text())["shared"]
    return torch.tensor(saved["eef_rotation_handle"], device=device), torch.tensor(saved["eef_offset_handle_m"], device=device)


@torch.no_grad()
def plan_teacher_goals(env: SlidePropEnv, configs: dict, frames, standoff_m: float = TEACHER_STANDOFF_M, seeds: int = 4,
                       seed: int = 0, chunk: int = 65536, solve_iterations: int = 200, track_iterations: int = 60,
                       accept=None) -> dict:
    """Joint goal (pads standoff_m out along the normal), grasp side and grasp variant per configuration.

    Deterministic in the configuration (a function of what the student observes: prop pose, current
    opening s and target s*): the same fixed seeds (home, then a fixed list) for every configuration.
    A candidate grasp counts when its standoff configuration also tracks in to the grasp and along the
    slide path. The reference grasp (both sides: bar as is / half turned) is tried first and the side
    with the smaller max joint distance from home wins; configurations without it take the first
    working grasp variant (variant_order, both sides). Returns q (N, 7),
    flip (N,), variant (N,) and ok (N,); where nothing works q = home and ok = False.
    frames(env, part) gives the handle frame, normal, axis and handle_at(s) in the base frame
    (slide_rl/slide_pool.slide_frames); part holds every per-configuration tensor.
    accept(config_index, q_standoff, q_end) -> bool (e.g. a collision check of the approach and of the arm at the
    end of the slide path) must also hold for a candidate grasp to count.
    """
    device, b = env.device, env.batch
    kin = PandaKinematics(b.model, b.base_id, b.eef_id, env._arm_low, env._arm_high, b.home[:7], device)
    base_rotation, base_offset = _grasp_defaults(device)
    pad_in_eef = torch.tensor(PAD_IN_EEF, device=device)
    pad_point = base_offset + base_rotation @ pad_in_eef
    angle_tol = math.radians(ANGLE_TOL_DEG)
    gen = torch.Generator(device=device).manual_seed(seed)
    fixed_seeds = torch.cat((kin.home[None], kin.low + (kin.high - kin.low) * torch.rand((seeds - 1, 7), generator=gen, device=device)))
    half = torch.diag(torch.tensor(HALF_TURN, device=device))
    grasps = []                                               # (rotation, offset) in the handle frame per variant
    for a_deg, b_deg in variant_order():
        a, bb = math.radians(a_deg), math.radians(b_deg)
        rx = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]], device=device)
        ry = torch.tensor([[math.cos(bb), 0, math.sin(bb)], [0, 1, 0], [-math.sin(bb), 0, math.cos(bb)]], device=device)
        r = base_rotation @ ry @ rx
        grasps.append((r, pad_point - r @ pad_in_eef))
    count = len(configs["start"])
    out = {"q": kin.home.expand(count, -1).clone(), "flip": torch.zeros(count, dtype=torch.bool, device=device),
           "variant": torch.zeros(count, dtype=torch.long, device=device), "ok": torch.zeros(count, dtype=torch.bool, device=device)}

    def attempt(fr, handle0, move, sel, variant, flip):
        """Standoff configuration for the configurations `sel` (indices into the chunk); ok and max joint distance from home."""
        r, offset = grasps[variant]
        frame = fr["frame"][sel] @ half if flip else fr["frame"][sel]
        rotation = frame @ r
        grasp = handle0[sel] + frame @ offset
        normal, axis, mv = fr["normal"][sel], fr["axis"][sel], move[sel]
        pre = grasp + normal * standoff_m
        n = len(sel)
        ok = torch.zeros(n, dtype=torch.bool, device=device)
        q_pre = kin.home.expand(n, -1).clone()
        for k in range(seeds):
            todo = (~ok).nonzero().flatten()
            if len(todo) == 0:
                break
            q, dp, da = kin.solve(fixed_seeds[k].expand(len(todo), -1).clone(), pre[todo], rotation[todo], solve_iterations)
            solved = (dp < POSITION_TOL_M) & (da < angle_tol)
            ok[todo[solved]] = True
            q_pre[todo[solved]] = q[solved]
        q = q_pre.clone()
        for step in range(1, int(math.ceil(standoff_m / PATH_STEP_M)) + 1):      # in along the normal
            live = ok.nonzero().flatten()
            if len(live) == 0:
                break
            gap = max(standoff_m - step * PATH_STEP_M, 0.0)
            qn, dp, da = kin.solve(q[live], (grasp + normal * gap)[live], rotation[live], track_iterations)
            q[live] = qn
            ok[live] = (dp < POSITION_TOL_M) & (da < angle_tol)
        for step in range(1, int(math.ceil(float(mv.abs().max()) / PATH_STEP_M)) + 1):   # along the slide path
            live = (ok & (mv.abs() > (step - 1) * PATH_STEP_M)).nonzero().flatten()
            if len(live) == 0:
                break
            frac = torch.clamp(step * PATH_STEP_M / mv[live].abs().clamp_min(1e-6), max=1.0)
            qn, dp, da = kin.solve(q[live], grasp[live] + axis[live] * (frac * mv[live])[:, None], rotation[live], track_iterations)
            q[live] = qn
            ok[live] = (dp < POSITION_TOL_M) & (da < angle_tol)
        if accept is not None and bool(ok.any()):
            live = ok.nonzero().flatten()
            ok[live] = accept(first + sel[live], q_pre[live], q[live]).to(device)
        cost = torch.where(ok, (q_pre - kin.home).abs().amax(-1), torch.full((n,), float("inf"), device=device))
        return q_pre, ok, cost

    for first in range(0, count, chunk):
        part = {k: v[first:first + chunk].to(device) for k, v in configs.items()
                if torch.is_tensor(v) and len(v) == count}
        fr = frames(env, part)
        n = len(part["start"])
        handle0 = fr["handle_at"](part["start"])
        move = part["target"] - part["start"]
        q_best = kin.home.expand(n, -1).clone()
        flip_best = torch.zeros(n, dtype=torch.bool, device=device)
        variant_best = torch.zeros(n, dtype=torch.long, device=device)
        best = torch.full((n,), float("inf"), device=device)
        everyone = torch.arange(n, device=device)
        for flip in (False, True):                               # the reference grasp: the cheaper side
            q, ok, cost = attempt(fr, handle0, move, everyone, 0, flip)
            better = cost < best
            best = torch.where(better, cost, best)
            q_best[better], flip_best[better] = q[better], flip
        for variant in range(1, len(grasps)):                    # otherwise the first working variant
            for flip in (False, True):
                sel = (~torch.isfinite(best)).nonzero().flatten()
                if len(sel) == 0:
                    break
                q, ok, cost = attempt(fr, handle0, move, sel, variant, flip)
                hit = sel[ok]
                best[hit], q_best[hit], flip_best[hit], variant_best[hit] = cost[ok], q[ok], flip, variant
        sl = slice(first, first + n)
        out["q"][sl], out["flip"][sl], out["variant"][sl], out["ok"][sl] = q_best, flip_best, variant_best, torch.isfinite(best)
    return out


class IKTeacher:
    APPROACH, SEEK, CLOSE, MOVE, RELEASE = 0, 1, 2, 3, 4
    RELEASE_SPEED_MPS = 0.05      # hand speed backing off the handle after the release

    def __init__(self, env: SlidePropEnv, approach_speed_mps=0.30, approach_brake_mps2=1.0, approach_gain=8.0,
                 angular_speed_rps=2.5, angular_brake_rps2=6.0, angular_gain=8.0, seek_speed_mps=0.15,
                 seek_brake_mps2=1.0, seek_gain=6.0, seek_lag_s=0.14, lateral_gain=2.0, corridor_closing_m=0.010,
                 corridor_bar_m=0.020, corridor_angle_deg=25.0, position_weight=10.0, close_gap_m=0.008,
                 blend_width=0.5, stop_gap_m=0.004, limit_region_rad=0.1, singular_threshold=0.1,
                 singular_damping=0.3, funnel_gain=1.5, funnel_max_m=0.25, grasp_open_margin_m=0.004,
                 grasp_settled_speed_mps=0.01, move_lead_m=0.04, move_lead_taper_m=0.02, move_margin_m=0.003, joint_step_max_rad=0.6,
                 joint_speed_rps=1.5, joint_brake_rps2=4.0, joint_gain=8.0, line_lateral_m=0.03, line_angle_deg=20.0,
                 goal_table: dict | None = None):
        self.env, self.device = env, env.device
        self.base_rotation, base_offset = _grasp_defaults(self.device)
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
        self.goal_table = None if goal_table is None else {k: v.to(self.device) for k, v in goal_table.items()}
        self.q_goal = env.batch.home[:7].repeat(n, 1)
        self.flip = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.goal_ok = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.variant = torch.zeros(n, dtype=torch.long, device=self.device)
        self._variant_ab = torch.tensor(variant_order(), device=self.device)
        self.plan_s = torch.zeros(n, device=self.device)
        self.track_m, self.track_iterations, self.tracked = 0.002, 10, 0
        self.standoff = TEACHER_STANDOFF_M
        b = env.batch
        self.kin = PandaKinematics(b.model, b.base_id, b.eef_id, env._arm_low, env._arm_high, b.home[:7], self.device)
        self.phase = torch.zeros(n, dtype=torch.int8, device=self.device)
        nv = env.batch.model.nv
        self._jac_pos = torch.zeros((n, 3, nv), device=self.device)
        self._jac_rot = torch.zeros_like(self._jac_pos)
        self._point = torch.zeros((n, 3), device=self.device)
        self._body = torch.full((n,), env.batch.eef_id, dtype=torch.int32, device=self.device)
        self._wp = (wp.from_torch(self._jac_pos), wp.from_torch(self._jac_rot),
                    wp.from_torch(self._point, dtype=wp.vec3), wp.from_torch(self._body))
        self._identity6 = torch.eye(6, device=self.device).unsqueeze(0)

    def set_variants(self, env_ids, a_deg, b_deg):
        """Grasp variant R = R_ghost Ry(b) Rx(a) (a about the closing axis, b about the bar)."""
        ids = env_ids.to(self.device, dtype=torch.long)
        a = torch.deg2rad(torch.as_tensor(a_deg, device=self.device, dtype=torch.float32)).expand(len(ids))
        b = torch.deg2rad(torch.as_tensor(b_deg, device=self.device, dtype=torch.float32)).expand(len(ids))
        one, zero = torch.ones_like(a), torch.zeros_like(a)
        rx = torch.stack((one, zero, zero, zero, a.cos(), -a.sin(), zero, a.sin(), a.cos()), -1).reshape(-1, 3, 3)
        ry = torch.stack((b.cos(), zero, b.sin(), zero, one, zero, -b.sin(), zero, b.cos()), -1).reshape(-1, 3, 3)
        rotation = self.base_rotation @ ry @ rx
        self.relative_rotation[ids] = rotation
        self.offset[ids] = self.pad_point - torch.bmm(rotation, self.pad_in_eef.expand(len(ids), -1).unsqueeze(-1)).squeeze(-1)

    def plan(self, ids):
        """Joint goal, grasp side and variant of new episodes: the pool plan of known configurations (planned at s0 =
        the current opening), otherwise solved now from the current state."""
        env = self.env
        ids = ids.to(env.device, dtype=torch.long)
        cid = env.episode_config_id[ids]
        known = cid >= 0
        s_now = env.batch.sim.data.qpos[ids, env.batch.door_qpos]
        self.plan_s[ids] = s_now
        if bool(known.any()):
            k = ids[known]
            for name, buf in (("q", self.q_goal), ("flip", self.flip), ("ok", self.goal_ok), ("variant", self.variant)):
                buf[k] = self.goal_table[name][cid[known]]
        rest = ids[~known]
        if len(rest):
            st = env.state()
            to_base = st["base_rot"][rest].transpose(1, 2)
            rot = torch.bmm(to_base, env.batch.sim.data.xmat[rest, env.batch.door_body].reshape(-1, 3, 3))
            handle0 = torch.bmm(to_base, (st["handle"][rest] - st["base_pos"][rest]).unsqueeze(-1)).squeeze(-1)
            goals = plan_teacher_goals(env, {"rot": rot, "handle0": handle0, "bar_p": env.batch.bar_local[rest],
                                             "axis_p": env.batch.axis_local[rest], "start": s_now[~known],
                                             "target": env.target[rest]}, frames=slide_frames)
            self.q_goal[rest], self.flip[rest], self.goal_ok[rest] = goals["q"], goals["flip"], goals["ok"]
            self.variant[rest] = goals["variant"]
        ab = self._variant_ab[self.variant[ids]]
        self.set_variants(ids, ab[:, 0], ab[:, 1])

    @torch.inference_mode()
    def __call__(self, observations=None) -> torch.Tensor:
        env = self.env
        data = env.batch.sim.data
        new = (env.episode_length_buf == 0).nonzero().flatten()
        if len(new):
            self.plan(new)
        st = env.state()
        normal, axis, bar, handle = st["approach"], st["axis"], st["bar"], st["handle"]
        door_rot = data.xmat[:, env.batch.door_body].reshape(-1, 3, 3)
        door_bar = torch.bmm(door_rot, env.batch.bar_local.unsqueeze(-1)).squeeze(-1)
        door_bar = torch.where(self.flip[:, None], -door_bar, door_bar)
        chosen = torch.where(((bar * door_bar).sum(-1) < 0)[:, None], -bar, bar)
        bar = torch.where(self.goal_ok[:, None], chosen, bar)
        frame = torch.stack((normal, torch.linalg.cross(bar, normal), bar), -1)       # x normal, z bar
        goal_rotation = torch.bmm(frame, self.relative_rotation)
        goal_position = handle + torch.bmm(frame, self.offset.unsqueeze(-1)).squeeze(-1)
        # The mechanism moved before the grasp (bumped): the planned configuration follows the standoff
        # pose (same grasp) with a few IK iterations from where it was.
        moved = (((st["s"] - self.plan_s).abs() > self.track_m) & self.goal_ok & (self.phase == self.APPROACH)
                 & (env.episode_length_buf > 0)).nonzero().flatten()
        if len(moved):
            to_base = st["base_rot"][moved].transpose(1, 2)
            standoff = goal_position[moved] + normal[moved] * self.standoff
            target = torch.bmm(to_base, (standoff - st["base_pos"][moved]).unsqueeze(-1)).squeeze(-1)
            q_new, _, _ = self.kin.solve(self.q_goal[moved], target, torch.bmm(to_base, goal_rotation[moved]), self.track_iterations)
            self.q_goal[moved], self.plan_s[moved] = q_new, st["s"][moved]
            self.tracked += len(moved)
        position = data.xpos[:, env.batch.eef_id]
        rotation = st["eef_rot"]
        pad = st["tcp"]
        ghost_pad = goal_position + torch.bmm(goal_rotation, self.pad_in_eef.expand(len(pad), -1).unsqueeze(-1)).squeeze(-1)
        gap = ((pad - handle) * normal).sum(-1)
        off_line = pad - ghost_pad
        lateral = off_line - (off_line * normal).sum(-1, keepdim=True) * normal
        closing_dir = torch.linalg.cross(normal, bar)
        along_bar = (lateral * bar).sum(-1).abs()
        along_closing = (lateral * closing_dir).sum(-1).abs()
        rotation_error = _so3_log(goal_rotation @ rotation.transpose(1, 2))
        angle = torch.linalg.vector_norm(rotation_error, dim=-1)

        opening = 0.5 * (data.qpos[:, 7] - data.qpos[:, 8])
        rel = pad - handle
        rel_lat = rel - gap[:, None] * normal
        at_bar = (gap.abs() <= 0.02) & ((rel_lat * closing_dir).sum(-1).abs() <= 0.02) & ((rel_lat * bar).sum(-1).abs() <= 0.04)
        finger_speed = 0.5 * (data.qvel[:, 7] - data.qvel[:, 8]).abs()
        closing_down = opening < self.closed_below
        settled = finger_speed < self.settled_speed
        # or the gripper's internal command has run fully to closed (observation 55)
        settled = settled | (env.gripper_state[:, 1] >= 0.99)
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
        # Brake on where the pads will be after the PD lag (TCP velocity, observation 16-18), gently.
        closing_in = -(env.tcp_velocity * normal).sum(-1)
        lag = self.lead_time if self.seek_lag is None else self.seek_lag
        seek_speed = cruise_speed(gap - closing_in.clamp_min(0) * lag - self.stop_gap, *self.seek_profile)
        seek_linear = -normal * seek_speed[:, None] - self.lateral_gain * lateral
        linear = blend[:, None] * seek_linear + (1 - blend[:, None]) * linear
        self.debug = {"distance": distance, "angle": angle, "blend": blend, "along_closing": along_closing,
                      "along_bar": along_bar, "gap": gap, "in_band": in_band}

        # MOVE: signed coast-aware speed along the slide axis; pads kept on the handle line.
        # A function of the remaining distance only (the mechanism's stick-slip velocity is not fed back).
        e = env.goal() - st["s"]
        sign = torch.sign(e)
        remaining = e.abs()
        wanted = cruise_speed(remaining - self.move_margin, ENVELOPE_MAX_SPEED_MPS, ENVELOPE_BRAKE_MPS2,
                              ENVELOPE_SPEED_GAIN)
        x = (remaining / self.move_lead_taper).clamp(0, 1)
        lead = self.move_lead * x * x * (3 - 2 * x)
        axial = sign * (wanted + lead / self.lead_time)
        hold = rel - (rel * axis).sum(-1, keepdim=True) * axis
        linear = torch.where(move[:, None], axis * axial[:, None] - self.lateral_gain * hold, linear)

        angular_speed = cruise_speed(angle, *self.angular_profile)
        angular = rotation_error / angle.clamp_min(1e-7)[:, None] * angular_speed[:, None]
        angular = torch.where(move[:, None], angular, blend[:, None] * angular + (1 - blend[:, None]) * approach_angular)

        # RELEASE (only with release_required): once the env has latched the goal (reached at rest while holding the
        # handle), open the gripper with the hand held still, and back it off along the approach direction only after
        # both pads have left the handle (backing off earlier drags a drawer-like prop past its target, since its
        # sliding axis is the approach direction). No rotation and no re-grasp.
        release = env.goal_reached
        if not env.task_cfg.release_required:
            release = torch.zeros_like(move)
            touching = release
        else:
            left, right = env._pad_contacts()
            touching = left | right
        back_off = normal * self.RELEASE_SPEED_MPS * (~touching).float()[:, None]
        linear = torch.where(release[:, None], back_off, linear)
        angular = torch.where(release[:, None], torch.zeros_like(angular), angular)
        self.phase = torch.where(release, torch.full_like(self.phase, self.RELEASE), self.phase)

        self._point.copy_(position)
        mjw.jac(env.batch.sim.wp_model, env.batch.sim.wp_data, *self._wp)
        weight = torch.tensor([self.position_weight] * 3 + [1.0] * 3, device=self.device)
        jac = torch.cat((self._jac_pos[:, :, :7], self._jac_rot[:, :, :7]), 1) * weight[None, :, None]
        twist = torch.cat((linear, angular), -1) * weight
        q = data.qpos[:, :7]
        rest_pose = torch.where(self.goal_ok[:, None], self.q_goal, env.batch.home[:7])
        home_velocity = 0.001 * (rest_pose - q) / self.lead_time
        step = self._weighted_step(jac, twist, home_velocity, q, env._arm_low, env._arm_high)
        # Joint-space leg of the approach while the hand is off the approach line (lateral offset,
        # orientation, or further out than the standoff); on the line the Cartesian funnel / SEEK
        # alone carry it in (a joint-distance switch would pull it back out to the standoff).
        dq = self.q_goal - q
        far = dq.abs().amax(-1)
        joint_step = dq / far.clamp_min(1e-7)[:, None] * (cruise_speed(far, *self.joint_profile) * self.lead_time)[:, None]
        beyond = (gap - ghost_gap - self.standoff).clamp_min(0)
        off = torch.maximum(torch.maximum(torch.linalg.vector_norm(lateral, dim=-1) / self.line_lateral_m,
                                          angle / self.line_angle), beyond / self.line_lateral_m)
        x = (off - 1.0).clamp(0, 1)
        w = torch.where(self.goal_ok & (self.phase == self.APPROACH) & ~lost, x * x * (3 - 2 * x), torch.zeros_like(x))
        step = w[:, None] * joint_step + (1 - w[:, None]) * step
        return self._to_action(step, (move | close) & ~release)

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
        # end-effector velocity actions: the same joint step as a twist
        ee = env.ee.from_joint_step(targets - q, env.state()["tcp"])
        return torch.cat((ee, torch.where(closing, 1.0, -1.0).unsqueeze(-1)), -1)


class SlideTeacher:
    """The IK teacher on the env's pool configurations (their stored plans), as the trainers call it: teacher()
    gives the labels of every world, teacher.phase its phase (long)."""

    def __init__(self, env: SlidePropEnv, **kw):
        self.env = env
        self.inner = IKTeacher(env, goal_table=env.pool["teacher_goals"], **kw)

    @property
    def phase(self) -> torch.Tensor:
        return self.inner.phase.long()

    def __call__(self) -> torch.Tensor:
        return self.inner()
