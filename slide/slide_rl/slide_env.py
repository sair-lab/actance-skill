"""Generic 1-D slide task on procedural props (sim/slide_prop_batch.py; configurations: slide_rl/slide_pool.py).

One procedural panel + bar handle per world whose slide direction, travel, pose and physics come from the pool.

Control: 8 actions, end-effector velocity (slide_rl/ee_control.py): TCP linear / angular velocity in the base frame,
null-space velocity, gripper sign; the IK executor gives the joint step that the LIBERO joint PD tracks (20 Hz over
5 x 10 ms substeps, tau = M(q)(kp e - kd qdot) + qfrc_bias with actuator clipping, gripper increment scaled to the
substep).

Observation slide57 (SI units):
   0- 6  arm joint angles normalized to the (margin-adjusted) limits: -1 lower, +1 upper
   7-13  arm joint velocities       14 gripper width   15 gripper width velocity
  16-18  TCP linear velocity (base frame); TCP = midpoint of the two finger pads
  base frame:     19-21 handle - TCP   22-24 approach (face outward normal)   25-27 slide axis (+s)   28-30 bar axis
                  (sign: closer to the gripper's +y)
  gripper frame:  31-42 the same four vectors
  43 s   44 target s*   45 travel L   46 ds/dt   47-54 previous action   55 gripper internal command state
  56 push-to-the-end flag (1: s* is an end stop; drive into it)
Push-to-the-end episodes: success = s within press_tolerance_m of the stop (any step, no settling); teacher and dense
reward drive towards press_beyond_m past the stop (goal()), so they keep pushing into it. Other episodes: the
settling rule (|s* - s| <= min(5 mm, 20 % of the move), |ds/dt| < 1 cm/s for 5 steps). With
SlideEnvCfg.success_requires_grasp (no release) either rule counts only while the hand holds the handle.

Reward: a nonpositive dense cost (target error, handle distance, speed along the axis against the trapezoidal speed
envelope, perpendicular hand motion, end-point speed, action rate and jerk, joint speeds, elapsed time; weights in
REWARD_WEIGHTS), plus these costs (all from the first PPO iteration; weights 0 = statistics only):
  no_hold     the mechanism moves while the hand does not hold the handle (both pads on the bar and the gripper
              commanded closed): no_hold_weight x |delta s| / 1 cm per step (distance, so pushing fast does not
              pay less)
  collision   the robot touches the prop anywhere but the bar while not holding: collision_weight x
              min(1 + (|TCP velocity| / 5 cm/s)^2, 5)
  poke        such a contact while the TCP moves into the face faster than 3 cm/s: poke_weight x
              min(((into speed - 3 cm/s) / 5 cm/s)^2, 10)
  speed       speed limits (hand HAND_MAX_MPS while holding, else 5 cm/s + near_handle_slope x the pad-handle
              distance; joints JOINT_MAX_RPS; mechanism MECH_MAX_MPS), speed_weight x cost
  off_axis    the net force the robot applies to the prop perpendicular to the slide axis beyond off_axis_free_n
              (default 3 N): off_axis_weight x min(((F_off - off_axis_free_n) / off_axis_scale_n)^2, 4) (the grip
              squeeze cancels in the net force); before the first grasp of the episode off_axis_pregrasp_weight and
              off_axis_pregrasp_scale_n instead, if given
Statistics: that net force split along the slide axis and off it (N), while holding.
Release after success (SlideEnvCfg.release_required): reaching the goal (the rule above) while still holding the
handle with the mechanism at rest is latched (letting go early and sliding onto the target does not count); the
episode succeeds only once both pads are off the handle with the gripper commanded open and the mechanism still at
rest within release_tolerance_m of s*; + release_bonus once at that success.

Critic: actor observation + 20 privileged values (pad contacts, time left, settled fraction, a_{t-2}, normalized
mass / handle mass / damping / armature / friction, net robot force on the prop / 20 N in the base frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp
from tensordict import TensorDict

from sim.slide_prop_batch import SlidePropBatch
from slide_rl.ee_control import EEExecutor

OBS_DIM = 57
PREV_ACTION = (47, 55)
PRIVILEGED_DIM = 20
CRITIC_DIM = OBS_DIM + PRIVILEGED_DIM
BROKEN_PENALTY = 500.0        # one-time reward of an episode whose physics went non-finite
REWARD_FLOOR = 150.0          # per-step reward lower bound (-150)
PHYSICS_RANGES = {"mass": (0.1, 6.0, True), "handle_mass": (0.02, 0.30, False), "damping": (0.05, 20.0, True),
                  "armature": (0.001, 0.3, True), "friction": (0.5, 8.0, False)}
REWARD_WEIGHTS = {
    "target_error_fraction": 0.5, "target_error_near": 0.1, "handle_distance_fraction": 0.3,
    "axial_velocity_error": 0.2, "perpendicular_motion": 0.03, "endpoint_speed": 0.1,
    "action_rate_penalty": 0.002, "action_jerk_penalty": 0.01, "robot_speed_penalty": 0.00005,
    "elapsed": 0.01,
}
ACTION_JERK_CLIP = 25.0
SETTLED_SPEED_MPS = 0.01      # success: the mechanism slower than this ...
SETTLED_STEPS = 5             # ... for this many consecutive policy steps
# Speed envelope along the slide axis (teacher command and reward reference): cruise at a constant speed, brake at a
# fixed deceleration, so the time grows with the distance. The maximum is the peak drawer speed of a pi0.5 LIBERO-goal
# top-drawer episode (~13 cm/s on average, 17.3 cm/s peak).
ENVELOPE_MAX_SPEED_MPS = 0.173
ENVELOPE_BRAKE_MPS2 = 1.0
ENVELOPE_SPEED_GAIN = 8.0
# Speed limits of the speed cost (that pi0.5 episode, 3.1 s: hand peak 23.5 cm/s, contact at ~5 cm/s, drawer peak
# 17.3 cm/s, joints <= 0.76 rad/s)
HAND_MAX_MPS = 0.235
MECH_MAX_MPS = 0.173
JOINT_MAX_RPS = 0.76


def cruise_speed(distance, max_speed, brake, gain):
    """Trapezoidal profile (torch): max_speed, then sqrt(2 brake d) braking, then gain * d in the last millimetres."""
    d = distance.clamp_min(0.0)
    return torch.minimum(torch.minimum(torch.sqrt(2.0 * brake * d), gain * d), torch.full_like(d, max_speed))


def speed_limit(remaining_m, velocity_mps):
    """Speed allowed at remaining_m from the target while moving at velocity_mps towards it (tracking-lag margin)."""
    coast = 0.12 * velocity_mps.clamp_min(0.0) + 0.001
    return cruise_speed(remaining_m - coast, ENVELOPE_MAX_SPEED_MPS, ENVELOPE_BRAKE_MPS2, ENVELOPE_SPEED_GAIN)


def settled_at_goal(remaining_m, velocity_mps, tolerance_m, speed_limit=SETTLED_SPEED_MPS):
    return (abs(remaining_m) <= tolerance_m) & (abs(velocity_mps) < speed_limit)


@wp.kernel
def _prepare_pd(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                joint_targets: wp.array2d(dtype=float), gripper_sign: wp.array(dtype=float),
                gripper_state: wp.array2d(dtype=float), gripper_direction: wp.array(dtype=float),
                desired_acceleration: wp.array2d(dtype=float), nv: int, gripper_increment: float,
                kp: float, kd: float):
    world = wp.tid()
    for finger in range(2):
        value = gripper_state[world, finger] + gripper_increment * gripper_sign[world] * gripper_direction[finger]
        gripper_state[world, finger] = wp.clamp(value, -1.0, 1.0)
    for dof in range(7):
        desired_acceleration[world, dof] = kp * (joint_targets[world, dof] - qpos[world, dof]) - kd * qvel[world, dof]
    for dof in range(7, nv):
        desired_acceleration[world, dof] = 0.0


@wp.kernel
def _write_controls(mass_torque: wp.array2d(dtype=float), qfrc_bias: wp.array2d(dtype=float),
                    gripper_state: wp.array2d(dtype=float), gripper_bias: wp.array(dtype=float),
                    gripper_weight: wp.array(dtype=float), ctrl_low: wp.array(dtype=float),
                    ctrl_high: wp.array(dtype=float), ctrl: wp.array2d(dtype=float)):
    world = wp.tid()
    for dof in range(7):
        ctrl[world, dof] = wp.clamp(mass_torque[world, dof] + qfrc_bias[world, dof], ctrl_low[dof], ctrl_high[dof])
    for finger in range(2):
        actuator = 7 + finger
        value = gripper_bias[finger] + gripper_weight[finger] * gripper_state[world, finger]
        ctrl[world, actuator] = wp.clamp(value, ctrl_low[actuator], ctrl_high[actuator])


@dataclass
class SlideEnvCfg:
    num_envs: int = 1024
    seed: int = 42
    decimation: int = 5
    episode_length_s: float = 20.0
    libero_kp: float = 50.0
    libero_kd: float = 2.0 * math.sqrt(50.0)
    joint_limit_margin_rad: float = 0.035
    nconmax: int = 48
    njmax: int = 256
    physics_only: bool = False
    fused_control_graph: bool = True
    success_tolerance_m: float = 0.005
    success_velocity_mps: float = SETTLED_SPEED_MPS
    success_hold_steps: int = SETTLED_STEPS
    action_jerk_scale: float = 0.002
    press_tolerance_m: float = 0.002
    press_beyond_m: float = 0.01
    # release after success: the goal (the settling rule, met while still holding the handle and the mechanism at
    # rest, |ds/dt| < success_velocity_mps) is latched; success = latched, both pads off the handle with the gripper
    # commanded open (internal state < 0), the mechanism still within release_tolerance_m of s* and at rest; the
    # latch drops if it drifts more than release_drift_m away. release_bonus is paid once at success.
    release_required: bool = False
    release_bonus: float = 0.0
    # without the release: success also needs the handle held (both pads on it, gripper commanded closed) at that step,
    # so pushing the mechanism onto the goal with an open hand does not end the episode
    success_requires_grasp: bool = False
    release_tolerance_m: float = 0.005
    release_drift_m: float = 0.01


class _Source:
    def __init__(self, ids: torch.Tensor, device, seed: int):
        self.ids = ids.to(device)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def sample(self, count):
        return self.ids[torch.randint(len(self.ids), (count,), generator=self.gen, device=self.ids.device)]


class SlidePropEnv:
    num_actions = 8

    def __init__(self, cfg: SlideEnvCfg, pool: dict | None, train_ids: torch.Tensor | None = None,
                 no_hold_weight: float = 0.0, collision_weight: float = 0.0, poke_weight: float = 0.0,
                 speed_weight: float = 0.0, near_handle_slope: float = 2.0, off_axis_weight: float = 0.0,
                 off_axis_free_n: float = 3.0, off_axis_scale_n: float = 10.0, off_axis_pregrasp_weight: float | None = None,
                 off_axis_pregrasp_scale_n: float = 10.0):
        """pool: slide_rl/slide_pool.load_slide_pool(...) (None: an empty batch, configurations loaded explicitly with
        load_configs); train_ids: the configurations new episodes are drawn from (default: the pool's training ids)."""
        self.pool = pool
        self.no_hold_weight, self.collision_weight = no_hold_weight, collision_weight
        self.poke_weight, self.speed_weight, self.near_handle_slope = poke_weight, speed_weight, near_handle_slope
        self.off_axis_weight, self.off_axis_free, self.off_axis_scale = off_axis_weight, off_axis_free_n, off_axis_scale_n
        self.off_axis_pregrasp_weight, self.off_axis_pregrasp_scale = off_axis_pregrasp_weight, off_axis_pregrasp_scale_n
        self.broken_total = 0
        self.task_cfg = cfg
        self.batch = SlidePropBatch(cfg.num_envs, cfg.nconmax, cfg.njmax, cfg.physics_only)
        b, m = self.batch, self.batch.model
        self.device = torch.device(b.device)
        self.num_envs = n = cfg.num_envs
        self.step_dt = b.timestep * cfg.decimation
        self.max_episode_length = round(cfg.episode_length_s / self.step_dt)
        self.num_observations = OBS_DIM
        self._all_ids = torch.arange(n, device=self.device)
        geom = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)  # noqa: E731
        self._pads = (geom("unit/gripper0_finger1_pad_collision"), geom("unit/gripper0_finger2_pad_collision"))
        self._handle_geoms = torch.tensor(b.handle_geoms, dtype=torch.int32, device=self.device)
        contact = b.sim.wp_data.contact
        self._contact_geoms = wp.to_torch(contact.geom)
        self._contact_world = wp.to_torch(contact.worldid)
        self._contact_count = wp.to_torch(b.sim.wp_data.nacon)
        self._contact_slots = torch.arange(self._contact_world.numel(), device=self.device)
        rng = lambda i: torch.tensor(m.jnt_range[:7, i], dtype=torch.float32, device=self.device)  # noqa: E731
        self._arm_low = rng(0) + cfg.joint_limit_margin_rad
        self._arm_high = rng(1) - cfg.joint_limit_margin_rad
        self._ctrl_low = torch.tensor(m.actuator_ctrlrange[:, 0], dtype=torch.float32, device=self.device)
        self._ctrl_high = torch.tensor(m.actuator_ctrlrange[:, 1], dtype=torch.float32, device=self.device)
        self._gripper_bias = 0.5 * (self._ctrl_low[7:9] + self._ctrl_high[7:9])
        self._gripper_weight = 0.5 * (self._ctrl_high[7:9] - self._ctrl_low[7:9])
        self._gripper_direction = torch.tensor([-1.0, 1.0], device=self.device)
        self._gripper_increment = 0.01 * b.timestep / 0.002
        self._gripper_sign = torch.zeros(n, device=self.device)
        self.gripper_state = torch.zeros((n, 2), device=self.device)
        self._desired_acc = torch.zeros((n, m.nv), device=self.device)
        self._mass_torque = torch.zeros_like(self._desired_acc)
        self.joint_targets = b.home[:7].repeat(n, 1)
        self.last_actions = torch.zeros((n, 8), device=self.device)
        self.previous_last_actions = torch.zeros_like(self.last_actions)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=self.device)
        self.stable_steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.start = torch.zeros(n, device=self.device)
        self.target = torch.zeros(n, device=self.device)
        self._previous_tcp = torch.zeros((n, 3), device=self.device)
        self.tcp_velocity = torch.zeros((n, 3), device=self.device)
        self.episode_config_id = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self._wp = {name: wp.from_torch(t) for name, t in (
            ("desired", self._desired_acc), ("mass", self._mass_torque), ("targets", self.joint_targets),
            ("sign", self._gripper_sign), ("state", self.gripper_state), ("direction", self._gripper_direction),
            ("bias", self._gripper_bias), ("weight", self._gripper_weight), ("low", self._ctrl_low),
            ("high", self._ctrl_high))}
        self._graph = self._capture_control() if cfg.fused_control_graph else None
        dev = self.device

        def under(body):
            while body > 0:
                if body == b.base_id:
                    return True
                body = int(m.body_parentid[body])
            return False
        self._robot_geoms = torch.tensor([under(int(m.geom_bodyid[g])) for g in range(m.ngeom)], device=dev)
        self._prop_geoms = torch.zeros(m.ngeom, dtype=torch.bool, device=dev)
        self._prop_geoms[self.batch.prop_geoms] = True
        self._bar_geoms = torch.zeros(m.ngeom, dtype=torch.bool, device=dev)
        self._bar_geoms[self.batch.handle_geoms] = True
        self.press = torch.zeros(n, dtype=torch.bool, device=dev)
        self.goal_reached = torch.zeros(n, dtype=torch.bool, device=dev)
        self.held_once = torch.zeros(n, dtype=torch.bool, device=dev)
        self.physics = {k: torch.zeros(n, device=dev) for k in PHYSICS_RANGES}
        self._previous_s = torch.zeros(n, device=dev)
        self.prop_force = torch.zeros((n, 3), device=dev)
        self.ee = EEExecutor(self)
        self._configs = None if pool is None else {k: v.to(dev) for k, v in pool["configs"].items()}
        self.source = None
        if pool is not None:
            self.set_training_ids(pool["train"] if train_ids is None else train_ids, cfg.seed)
            self.reset()

    def set_training_ids(self, ids: torch.Tensor, seed: int = 0) -> None:
        self.source = _Source(ids, self.device, seed + 7)

    # ------------------------------------------------------------------ control
    def _control_substep(self):
        sim, w, cfg = self.batch.sim, self._wp, self.task_cfg
        wp.launch(_prepare_pd, dim=self.num_envs, inputs=[
            sim.wp_data.qpos, sim.wp_data.qvel, w["targets"], w["sign"], w["state"], w["direction"], w["desired"],
            self.batch.model.nv, self._gripper_increment, cfg.libero_kp, cfg.libero_kd])
        mjw.mul_m(sim.wp_model, sim.wp_data, w["mass"], w["desired"])
        wp.launch(_write_controls, dim=self.num_envs, inputs=[
            w["mass"], sim.wp_data.qfrc_bias, w["state"], w["bias"], w["weight"], w["low"], w["high"], sim.wp_data.ctrl])
        mjw.step(sim.wp_model, sim.wp_data)

    def _capture_control(self):
        with wp.ScopedDevice(self.batch.sim.wp_device), wp.ScopedCapture() as capture:
            for _ in range(self.task_cfg.decimation):
                self._control_substep()
        return capture.graph

    # ------------------------------------------------------------------ geometry
    def state(self) -> dict[str, torch.Tensor]:
        b, data = self.batch, self.batch.sim.data
        rot = data.xmat[:, b.door_body].reshape(-1, 3, 3)
        mv = lambda x: torch.bmm(rot, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        base_pos, base_rot = data.xpos[:, b.base_id], data.xmat[:, b.base_id].reshape(-1, 3, 3)
        eef_rot = data.xmat[:, b.eef_id].reshape(-1, 3, 3)
        bar = mv(b.bar_local)
        bar = torch.where(((bar * eef_rot[:, :, 1]).sum(-1) < 0)[:, None], -bar, bar)        # gripper sign rule
        tcp = 0.5 * (data.geom_xpos[:, self._pads[0]] + data.geom_xpos[:, self._pads[1]])
        return {"handle": data.xpos[:, b.door_body] + mv(b.handle_local), "approach": rot[:, :, 1], "axis": mv(b.axis_local),
                "bar": bar, "tcp": tcp, "eef_rot": eef_rot, "base_pos": base_pos, "base_rot": base_rot,
                "s": data.qpos[:, b.door_qpos], "v": data.qvel[:, b.door_dof]}

    def _contacts(self):
        n = self.num_envs
        active = (self._contact_slots < self._contact_count[0]) & (self._contact_world >= 0) & (self._contact_world < n)
        world = self._contact_world.clamp(0, n - 1).long()
        return active, world, self._contact_geoms[:, 0].long().clamp_min(0), self._contact_geoms[:, 1].long().clamp_min(0)

    def _pad_contacts(self):
        active = self._contact_slots < self._contact_count[0]
        world_ok = (self._contact_world >= 0) & (self._contact_world < self.num_envs)
        world = self._contact_world.clamp(0, self.num_envs - 1).long()
        a, b = self._contact_geoms[:, 0], self._contact_geoms[:, 1]
        handle = torch.isin(a, self._handle_geoms) | torch.isin(b, self._handle_geoms)
        out = []
        for pad in self._pads:
            hit = (active & world_ok & handle & ((a == pad) | (b == pad))).int()
            count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
            count.scatter_add_(0, world, hit)
            out.append(count > 0)
        return out

    def holding(self) -> torch.Tensor:
        left, right = self._pad_contacts()
        return left & right & (self.last_actions[:, 7] > 0)

    def goal(self) -> torch.Tensor:
        """Where the mechanism is driven: the target, or press_beyond_m past the stop in push-to-the-end episodes."""
        beyond = torch.sign(self.target - self.start) * self.task_cfg.press_beyond_m
        return torch.where(self.press, self.target + beyond, self.target)

    # ------------------------------------------------------------------ observations
    def get_observations(self) -> TensorDict:
        data, st = self.batch.sim.data, self.state()
        to_base = st["base_rot"].transpose(1, 2)
        to_eef = st["eef_rot"].transpose(1, 2)
        vec = lambda r, x: torch.bmm(r, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        directions = (st["handle"] - st["tcp"], st["approach"], st["axis"], st["bar"])
        q = data.qpos[:, :7]
        obs = torch.cat((
            2.0 * (q - self._arm_low) / (self._arm_high - self._arm_low) - 1.0, data.qvel[:, :7],
            (data.qpos[:, 7] - data.qpos[:, 8])[:, None], (data.qvel[:, 7] - data.qvel[:, 8])[:, None],
            vec(to_base, self.tcp_velocity),
            *(vec(to_base, x) for x in directions), *(vec(to_eef, x) for x in directions),
            st["s"][:, None], self.target[:, None], self.batch.travel[:, None], st["v"][:, None],
            self.last_actions, self.gripper_state[:, 1:2], self.press.float()[:, None]), -1)
        return TensorDict({"actor": obs, "critic": torch.cat((obs, self.privileged()), -1)}, batch_size=[self.num_envs])

    def privileged(self) -> torch.Tensor:
        left, right = self._pad_contacts()
        time_left = 1.0 - self.episode_length_buf.float() / self.max_episode_length
        phys = []
        for k, (lo, hi, log) in PHYSICS_RANGES.items():
            x = self.physics[k]
            phys.append(2 * ((x.clamp_min(1e-6).log() - math.log(lo)) / math.log(hi / lo) if log else (x - lo) / (hi - lo)) - 1)
        return torch.cat((left.float()[:, None], right.float()[:, None], time_left[:, None],
                          (self.stable_steps.float() / self.task_cfg.success_hold_steps)[:, None],
                          self.previous_last_actions, torch.stack(phys, -1), (self.prop_force / 20.0).clamp(-5, 5)), -1)

    # ------------------------------------------------------------------ reset
    def load_configs(self, c: dict, ids: torch.Tensor) -> None:
        """Write configurations c (per-world tensors, len(ids)) into worlds ids and reset them."""
        b = self.batch
        b.set_geometry(ids, {k: c[k] for k in ("W", "H", "t", "hshape", "aspect", "rb", "Lb", "d", "hx", "hz", "alpha",
                                                "axis_p", "travel")})
        physics = {k: c[k] for k in PHYSICS_RANGES}
        b.reset(ids, c["rot"], c["handle0"], c["start"], physics)
        for k, v in physics.items():
            self.physics[k][ids] = v.float()
        self.start[ids], self.target[ids] = c["start"].float(), c["target"].float()
        self.press[ids] = c["press"].bool()

    def reset(self, env_ids: torch.Tensor | None = None):
        ids = self._all_ids if env_ids is None else env_ids
        if ids.numel() == 0:
            return self.get_observations()
        return self.reset_to(ids, self.source.sample(ids.numel()))

    def reset_to(self, ids, config_ids):
        ids = ids.to(self.device, dtype=torch.long)
        cid = config_ids.to(self.device, dtype=torch.long)
        self.load_configs({k: v[cid] for k, v in self._configs.items()}, ids)
        self.episode_config_id[ids] = cid
        self.joint_targets[ids] = self.batch.home[:7]
        self.last_actions[ids] = 0.0
        self.previous_last_actions[ids] = 0.0
        self.gripper_state[ids] = 0.0
        self.episode_length_buf[ids] = 0
        self.stable_steps[ids] = 0
        self.goal_reached[ids] = False
        self.held_once[ids] = False
        self.prop_force[ids] = 0.0
        st = self.state()
        self._previous_tcp[ids] = st["tcp"][ids]
        self._previous_s[ids] = st["s"][ids]
        self.tcp_velocity[ids] = 0.0
        return self.get_observations()

    # ------------------------------------------------------------------ costs
    def _collision(self, holding: torch.Tensor) -> torch.Tensor:
        """Robot touches the prop anywhere but the bar while not holding."""
        active, w, g0, g1 = self._contacts()
        r0, r1 = self._robot_geoms[g0], self._robot_geoms[g1]
        other = torch.where(r0, g1, g0)
        bad = active & (r0 ^ r1) & self._prop_geoms[other] & ~self._bar_geoms[other]
        return (torch.zeros(self.num_envs, device=self.device).index_add_(0, w, bad.float()) > 0) & ~holding

    def speed_excess(self, st, holding) -> torch.Tensor:
        dist = torch.linalg.vector_norm(st["tcp"] - st["handle"], dim=-1)
        hand = torch.linalg.vector_norm(self.tcp_velocity, dim=-1)
        qdot = self.batch.sim.data.qvel[:, :7].abs()
        limit = torch.where(holding, torch.full_like(dist, HAND_MAX_MPS), (0.05 + self.near_handle_slope * dist).clamp(max=HAND_MAX_MPS))
        excess = ((hand - limit).clamp_min(0) / 0.05, (qdot - JOINT_MAX_RPS).clamp_min(0) / 0.25,
                  (st["v"].abs() - MECH_MAX_MPS).clamp_min(0) / 0.03)
        return (excess[0] + excess[1].sum(-1) + excess[2]).clamp(max=20.0)   # linear hinges, capped at 20

    # ------------------------------------------------------------------ step
    def _reward(self, actions, st):
        e = self.goal() - st["s"]
        err = e.abs()
        move = (self.target - self.start).abs().clamp_min(0.01)
        tol = torch.minimum(torch.full_like(err, self.task_cfg.success_tolerance_m), 0.2 * move)
        distance = torch.linalg.vector_norm(st["handle"] - st["tcp"], dim=-1)
        near_handle = torch.exp(-distance / 0.04)
        par = (self.tcp_velocity * st["axis"]).sum(-1)
        perp = torch.linalg.vector_norm(self.tcp_velocity - par[:, None] * st["axis"], dim=-1)
        sign = torch.sign(e)
        desired = sign * speed_limit(err, sign * st["v"])
        speed = st["v"].abs()
        coast = 0.12 * speed + speed.square() / (2.0 * 0.5) + 0.001
        window = torch.maximum(2.0 * tol, coast + tol).clamp_min(1e-6)
        near_goal = 1.0 / (1.0 + (err / window).square())
        arm_now, arm_last, arm_before = actions[:, :7], self.last_actions[:, :7], self.previous_last_actions[:, :7]
        k = self.episode_length_buf
        zero = torch.zeros_like(err)
        terms = {
            "target_error_fraction": err / move,
            "target_error_near": err / (err + tol.clamp_min(1e-6)),
            "handle_distance_fraction": distance / (distance + 0.05),
            "axial_velocity_error": near_handle * ((par - desired) / 0.06).square().clamp(max=4.0),
            "perpendicular_motion": near_handle * (perp / 0.06).square().clamp(max=4.0),
            "endpoint_speed": near_goal * near_handle * ((torch.linalg.vector_norm(self.tcp_velocity, dim=-1) / 0.06).square()
                                                         + (st["v"] / 0.06).square()).clamp(max=4.0),
            "action_rate_penalty": torch.where(k >= 2, (arm_now - arm_last).square().sum(-1), zero),
            "action_jerk_penalty": torch.where(k >= 3, ((arm_now - 2 * arm_last + arm_before) / self.task_cfg.action_jerk_scale)
                                               .square().mean(-1).clamp(max=ACTION_JERK_CLIP), zero),
            "robot_speed_penalty": self.batch.sim.data.qvel[:, :9].square().sum(-1),
            "elapsed": torch.full_like(err, self.step_dt / 0.05),
        }
        reward = -sum(w * terms[name] for name, w in REWARD_WEIGHTS.items())
        stable = settled_at_goal(e, st["v"], tol, self.task_cfg.success_velocity_mps)
        self.stable_steps.copy_(torch.where(stable, self.stable_steps + 1, torch.zeros_like(self.stable_steps)))
        terms.update(distance=distance, error=err, tolerance=tol)
        return reward, terms

    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device).clamp(-1.0, 1.0)
        q = self.batch.sim.data.qpos[:, :7]
        step = self.ee.to_joint_step(actions, self.state()["tcp"])
        self.joint_targets.copy_((q + step).clamp(self._arm_low, self._arm_high))
        self._gripper_sign.copy_(torch.sign(actions[:, 7]))
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            for _ in range(self.task_cfg.decimation):
                self._control_substep()
        self.batch.sim.forward()
        self.batch.scene.update(self.step_dt)
        self.episode_length_buf += 1
        st = self.state()
        self.tcp_velocity.copy_((st["tcp"] - self._previous_tcp) / self.step_dt)
        reward, terms = self._reward(actions, st)
        self.previous_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(actions)
        holding = self.holding()
        pressed = self.press & ((st["s"] - self.target).abs() <= self.task_cfg.press_tolerance_m)
        reached = torch.where(self.press, pressed, self.stable_steps >= self.task_cfg.success_hold_steps)
        cfg = self.task_cfg
        released = torch.zeros_like(reached)
        if cfg.release_required:
            left, right = self._pad_contacts()
            released = ~(left | right) & (self.gripper_state[:, 1] < 0)
            err = (self.target - st["s"]).abs()
            still = st["v"].abs() < cfg.success_velocity_mps
            # the goal counts only when reached at rest WHILE HOLDING: letting go early and letting the mechanism slide
            # onto the target never latches it (it has to be re-grasped)
            self.goal_reached.copy_((self.goal_reached | (reached & holding & still)) & (err <= cfg.release_drift_m))
            success = self.goal_reached & released & (err <= cfg.release_tolerance_m) & still
        else:
            success = reached & holding if cfg.success_requires_grasp else reached
        time_outs = self.episode_length_buf >= self.max_episode_length
        broken = ~(torch.isfinite(self.batch.sim.data.qpos).all(-1) & torch.isfinite(self.batch.sim.data.qvel).all(-1)
                   & torch.isfinite(reward))
        success = success & ~broken
        # costs and statistics
        moved = (st["s"] - self._previous_s).abs()
        no_hold = torch.where(holding, torch.zeros_like(moved), moved / 0.01)
        collision = self._collision(holding) & ~broken
        speed = torch.linalg.vector_norm(self.tcp_velocity, dim=-1)
        collision_cost = collision.float() * (1.0 + (speed / 0.05).square()).clamp(max=5.0)
        into = -(self.tcp_velocity * st["approach"]).sum(-1)
        poke = collision & (into > 0.03)
        poke_cost = torch.where(poke, ((into - 0.03) / 0.05).square().clamp(max=10.0), torch.zeros_like(into))
        overspeed = self.speed_excess(st, holding)
        self.prop_force.copy_(self.ee.prop_force())
        axial = (self.prop_force * st["axis"]).sum(-1)
        off_axis = torch.linalg.vector_norm(self.prop_force - axial[:, None] * st["axis"], dim=-1)
        off_axis_cost = (((off_axis - self.off_axis_free).clamp_min(0) / self.off_axis_scale).square()).clamp(max=4.0)
        off_axis_term = self.off_axis_weight * off_axis_cost
        self.held_once |= holding
        if self.off_axis_pregrasp_weight is not None:   # before the first grasp its own (gentler) weight and scale: the
            # touch of a pad closing on the bar costs little, a hard bump still does
            pre = (((off_axis - self.off_axis_free).clamp_min(0) / self.off_axis_pregrasp_scale).square()).clamp(max=4.0)
            off_axis_term = torch.where(self.held_once, off_axis_term, self.off_axis_pregrasp_weight * pre)
        reward = (reward - self.no_hold_weight * no_hold - self.collision_weight * collision_cost
                  - self.poke_weight * poke_cost - self.speed_weight * overspeed - off_axis_term)
        zero = torch.zeros_like(reward)
        # a diverged world ends with a one-time BROKEN_PENALTY: every reward is negative, so "reward 0 and the episode
        # ends" would pay the policy for blowing up the physics (a policy trained that way learnt exactly that)
        reward = torch.where(broken, torch.full_like(reward, -BROKEN_PENALTY), reward.nan_to_num(0.0).clamp_min(-REWARD_FLOOR))
        if cfg.release_bonus:
            reward = reward + cfg.release_bonus * success.float()
        dones = success | time_outs | broken
        self._previous_tcp.copy_(st["tcp"])
        self._previous_s.copy_(st["s"])
        extras = {"time_outs": time_outs, "success": success, "config_id": self.episode_config_id.clone(),
                  "goal_reached": self.goal_reached | reached, "released": released,
                  "broken": broken, "press": self.press.clone(), "holding": holding, "no_hold_cost": torch.where(broken, zero, no_hold),
                  "collision": collision, "collision_cost": collision_cost, "poke": poke, "poke_cost": poke_cost,
                  "speed_cost": torch.where(broken, zero, overspeed), "hand_speed": speed,
                  "off_axis_cost": torch.where(broken, zero, off_axis_cost),
                  "force_axial": torch.where(holding, axial.abs(), zero), "force_off_axis": torch.where(holding, off_axis, zero),
                  "log": {"Task/success": success.float(), "Task/error_cm": terms["error"] * 100,
                          "Task/handle_distance_cm": terms["distance"] * 100}}
        done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if bool(broken.any()):
            self.broken_total += int(broken.sum())
        if done_ids.numel():
            self.reset(done_ids)
        return self.get_observations(), reward, dones.long(), extras


    def close(self):
        self.batch.close()

