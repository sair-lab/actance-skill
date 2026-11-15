"""Vectorized hinge-rotation task on procedural hinged props (sim/prop_batch.py; configurations: rev_rl/prop_pool.py).

One simulation: every world has its own prop (a panel on a hinge with a handle, or a lid gripped at its free edge),
whose geometry is rewritten at every reset; the robot is the LIBERO Panda of ../slide/scene.

Actions (ee_actions, the hinge skill): end-effector velocity (rev_rl/ee_control.py): TCP twist in the robot-base frame
+ null-space velocity + gripper sign, executed by IK as joint targets. Otherwise: 7 normalized absolute arm joint
targets (0 = home, +-1 = joint limit minus 0.035 rad) + 1 gripper sign. Either way 20 Hz over 5 x 10 ms substeps,
LIBERO JOINT_POSITION torques tau = M(q)(kp e - kd qdot) + qfrc_bias with actuator clipping, gripper increment scaled
to the substep.

Hinge coordinate: theta = sigma (q - q_closed) in [0, theta_max], opening positive; omega = sigma x joint
axis (right-handed: +theta turns about +omega). R = handle distance from the hinge axis (constant per prop).

Observation (59, SI units; the actor normalizes them):
   0- 6  arm joint angles (norm_q: in limit units, -1 low, +1 high)    7-13 arm joint velocities
  14     gripper width (finger1 - finger2)       15 gripper width velocity
  16-18  TCP linear velocity (base frame); TCP = midpoint of the two finger pads
  base frame:     19-21 handle - TCP   22-24 approach direction (door outward normal / in-plate edge
                  direction; turns with the door)   25-27 rotation direction omega
                  28-30 bar axis (sign: closer to the gripper's +y; plate edges: the edge)
  gripper frame:  31-33 handle - TCP   34-36 approach   37-39 omega   40-42 bar
  1-D mechanism:  43 angle theta   44 target theta*   45 limit theta_max   46 angular velocity dtheta/dt
  47-54  previous action (masked for imitation, unmasked for PPO)   55 gripper internal command state
  56-58  radius vector r (base frame): hinge axis -> handle, perpendicular to omega (|r| = R; where the axis is)
  then (pad_obs) the two finger-pad normal forces, then (press_obs) the press-to-stop flag.
Reward: nonpositive continuous cost in arc length R*theta (REWARD_WEIGHTS) + collision / poke / speed costs.
Success: arc error R|theta* - theta| <= min(5 mm, 20% of the commanded arc) and |R dtheta/dt| < 1 cm/s for 5 policy
steps (press-to-stop episodes: the true angle past the closed stop, at any step).
Collision: a robot geom touches a prop geom other than the handle while both pads do not hold the handle; poke: a
collision while the TCP moves into the door face (against its outward normal) > 3 cm/s.

Configurations come from a prop pool (held-out / training ids, fixed evaluation physics, the IK teacher's planned
goals, stored per world at reset in `teacher_goal` for rev_rl/hinge_teacher.HingeIKTeacher). The per-instance tables
(instance "prop") index the pool's configurations. Press-to-stop episodes: handle props only (edge props = lids:
flag 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp
from tensordict import TensorDict

from rev_rl.common import SETTLED_SPEED_MPS, SETTLED_STEPS, axis_angle, mech_speed_limit
from rev_rl.ee_control import PAD_FORCE_SCALE, PAD_TANH_SCALE, EEExecutor
from sim.prop_batch import PROP_MASS_RANGE, PropBatch

OBS_DIM = 59
PREV_ACTION = (47, 55)
PRIVILEGED_DIM = 17
REWARD_WEIGHTS = {
    "target_error_fraction": 0.5, "target_error_near": 0.1, "handle_distance_fraction": 0.3,
    "axial_velocity_error": 0.2, "perpendicular_motion": 0.03, "endpoint_speed": 0.1,
    "action_rate_penalty": 0.002, "action_jerk_penalty": 0.01, "robot_speed_penalty": 0.00005,
    "elapsed": 0.01,
}
ACTION_JERK_CLIP = 25.0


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


CRITIC_DIM = OBS_DIM + PRIVILEGED_DIM
NO_PAD_LAYOUTS = ("abl_a1q1p0", "ee59", "ee60p")    # end-effector actors without pad forces (ablation)
GEMBENCH_Q0 = (0.0, 0.175, 0.0, -0.873, 0.0, 1.222, 0.785)     # every GemBench / RLBench episode starts here
BROKEN_PENALTY = 500.0          # one-off reward of a world whose simulation diverged (non-finite), then reset
REWARD_FLOOR = -150.0           # per-step reward floor (the worst regular step, a fast poke, is about -100)
PRESS_MARGIN_DEG = 0.1          # press-to-stop success: the true angle at or beyond -0.1 deg (past fully closed)
PRESS_REWARD_EXTRA_DEG = 0.3    # the dense reward's target lies this much further into the stop
# Light actance domain randomization of the ACTOR observation ("estimated actance"): drawn per world at every
# reset and held for the whole episode (a systematic estimation error, not per-step noise), defined in the moving
# (hinge) body's frame so it turns with the door. Magnitudes are uniform in [0, max] (angles / distances, random
# directions) or in [-max, +max] (theta / theta_max biases). The target theta* is a command and is not perturbed.
ACTANCE_DR = {
    "axis_deg": 5.0,          # hinge axis: rotated about a random direction perpendicular to it
    "axis_shift_m": 0.015,    # hinge axis line: shifted along a random direction perpendicular to it (r recomputed)
    "theta_deg": None,        # theta bias (+-, degrees); None -> theta_arc_m
    "theta_arc_m": 0.005,     # theta bias as handle arc length (+-): theta_arc_m / radius per object, = the 5 mm success
                              # tolerance; a fixed angle bias (e.g. +-2 deg) is a large arc on large-radius objects and
                              # let their angle calibration drift in PPO
    "theta_max_deg": 5.0,     # theta_max bias (+-)
    "handle_m": 0.005,        # handle point: shifted in a random direction
    "frame_deg": 5.0,         # approach and bar: rotated together about a random axis
}
# speed limits of the speed cost (a pi0.5 LIBERO-goal top-drawer episode: hand peak 23.5 cm/s, drawer peak 17.3 cm/s,
# joints <= 0.76 rad/s); the mechanism limit applies to the handle's arc speed
HAND_MAX_MPS = 0.235
MECH_MAX_MPS = 0.173
JOINT_MAX_RPS = 0.76


def layout_of(obs_dim: int) -> str:
    """Observation layout name of a joint-action actor: hinge59 (59 values) or hinge60p (hinge59 + the press-to-stop
    flag)."""
    return {OBS_DIM: "hinge59", OBS_DIM + 1: "hinge60p"}[obs_dim]


def widen_actor_state(state: dict, obs_dim: int) -> dict:
    """An actor state dict -> obs_dim inputs (e.g. + the press-to-stop flag): extra first-layer columns 0 (the policy
    is unchanged) and normalizer mean 0 / var 1 for the extra values."""
    state = dict(state)
    old = state["mlp.0.weight"].shape[1]
    extra = obs_dim - old
    if extra < 0:
        raise ValueError(f"cannot narrow a {old}-input actor to {obs_dim}")
    if extra == 0:
        return state
    w = state["mlp.0.weight"]
    state["mlp.0.weight"] = torch.cat((w, torch.zeros((w.shape[0], extra), dtype=w.dtype, device=w.device)), 1)
    for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
        v = state[key]
        state[key] = torch.cat((v, torch.full((*v.shape[:-1], extra), fill, dtype=v.dtype, device=v.device)), -1)
    return state


def parse_init_q(spec: str | None):
    """'' -> None (LIBERO home); 'gembench' -> GEMBENCH_Q0; '0,0.175,...' -> 7 floats."""
    if not spec:
        return None
    if spec.strip().lower() in ("gembench", "q0"):
        return list(GEMBENCH_Q0)
    q = [float(v) for v in spec.split(",")]
    if len(q) != 7:
        raise ValueError("--init-q needs 7 joint angles")
    return q


@dataclass
class _TaskCfg:
    decimation: int = 5
    episode_length_s: float = 20.0
    libero_kp: float = 50.0
    libero_kd: float = 2.0 * math.sqrt(50.0)
    joint_limit_margin_rad: float = 0.035
    friction_range_n: tuple = (1.0, 6.0)
    success_tolerance_m: float = 0.005
    success_velocity_mps: float = SETTLED_SPEED_MPS
    success_hold_steps: int = SETTLED_STEPS
    action_jerk_scale: float = 0.002


GEO_KEYS = ("mode", "W", "H", "t", "D", "theta_max", "hx", "hz", "alpha", "L", "rb", "d", "s",
            "damping", "armature", "inertia_scale", "com_frac", "handle_mass")
HANDLE_SHAPE_KEYS = ("hshape", "aspect", "lever", "rose", "obst")   # optional (sim/prop_batch handle shapes and
                                                                     # obstacles; pools without them: square bar, none)
APPROACH_KEY = "approach_cmd"         # door-frame approach command (rev_rl/prop_pool.approach_command), optional


def prop_pool_view(pool: dict, holdout: int, seed: int, friction_range_n=(1.0, 6.0)) -> dict:
    """A prop pool with held-out / training ids (feasible: planned and no start overlap; *_all: no start overlap) and
    fixed evaluation physics per configuration (hinge friction at the handle, panel mass; seeded)."""
    count = len(pool["configs"]["start"])
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(count, generator=gen)
    keep, keep_all = pool["feasible"].bool(), ~pool["overlap"].bool()
    held, train = perm[:holdout], perm[holdout:]
    lo, hi = friction_range_n
    a, b = PROP_MASS_RANGE
    physics = {"friction": lo + (hi - lo) * torch.rand(count, generator=gen), "mass": a + (b - a) * torch.rand(count, generator=gen)}
    configs = {k: v for k, v in pool["configs"].items() if k != "tilt"}      # the tilt lives in teacher_goals
    return {**pool, "configs": configs, "holdout": held[keep[held]], "train": train[keep[train]],
            "holdout_all": held[keep_all[held]], "train_all": train[keep_all[train]], "eval_physics": physics,
            "direction": None, "path": pool.get("path", "")}


class PropHingeEnv:
    num_actions = 8

    def __init__(self, pool_view: dict, worlds: int, seed: int = 0, train_ids=None, check_ids: bool = True,
                 approach_cmd_prob: float = 1.0, push_prob: float = 0.0, physics_only: bool = True,
                 action_jerk_scale: float | None = None, collision_weight: float = 0.0, poke_weight: float = 0.0,
                 speed_weight: float = 0.0, center_weight: float = 0.0, near_handle_slope: float = 2.0, nconmax: int = 64, njmax: int = 384,
                 no_hold_weight: float = 0.0, torque_weight: float = 0.0, torque_free_nm: float = 1.0,
                 torque_scale_nm: float = 3.0,
                 fused_control_graph: bool = True, actance_dr: bool = False,
                 init_q=None, press_obs: bool = False, press_instances=None, press_prob: float = 0.0,
                 ee_mode: bool = False, ee_actions: bool | None = None, norm_q: bool | None = None,
                 pad_obs: bool | None = None, pad_encoding: str = "clip",
                 press_margin_deg: float = PRESS_MARGIN_DEG, press_reward_extra_deg: float = PRESS_REWARD_EXTRA_DEG):
        """pool_view: prop_pool_view(...); worlds: number of simulated worlds; train_ids: configuration ids new
        episodes are drawn from (default: the view's feasible training ids).
        approach_cmd_prob: per episode, the observation shows the teacher's approach command (the pool's
        approach_cmd) with this probability, otherwise the plain door normal (as GemBench / deployment).
        push_prob: handle props swing away from the handle face (push doors) with this probability per training
        episode; explicit (evaluation) resets: every odd configuration id when push_prob > 0.
        actance_dr: perturb the actor observation's actance geometry per episode (ACTANCE_DR); the critic input, the
        teacher (state()) and the success test always use the true geometry.
        init_q: 7 arm joint angles every episode starts from (GEMBENCH_Q0 for GemBench); default the LIBERO home.
        Press-to-stop ("close all the way"): press_obs appends the press flag to the observation. A closing
        episode of a press_instances object ("prop", the default with press_obs) becomes, with probability press_prob, a
        press episode: flag 1, target theta* = 0 (fully closed), success = the TRUE angle at or beyond
        -press_margin_deg (past the closed stop, pressed into the soft joint limit), reached at any step (no settling);
        the dense reward's target lies press_reward_extra_deg further beyond, so it keeps pulling into the stop. Other
        episodes: flag 0, unchanged."""
        if check_ids and train_ids is None and len(pool_view["train"]) == 0:
            raise ValueError("no training configurations")
        ids = train_ids if train_ids is not None else (pool_view["train"] if len(pool_view["train"]) else torch.arange(len(pool_view["feasible"])))
        if press_instances is None:
            press_instances = ("prop",) if press_obs else ()
        self.approach_cmd_prob = float(approach_cmd_prob)
        self._use_cmd = None
        self.push_prob = float(push_prob)
        self._push_by_id = False
        self._push_rng = torch.Generator(device="cuda:0").manual_seed(seed + 37)
        pools, worlds, train_ids = {"prop": pool_view}, {"prop": worlds}, {"prop": ids}
        self.actance_dr = bool(actance_dr)
        self.actance_dr_scale = dict(ACTANCE_DR)
        self.instances = [k for k in pools if worlds.get(k, 0) > 0]
        self.pools = pools
        self.device = "cuda:0"
        dev = self.device
        counts = [int(worlds[k]) for k in self.instances]
        self.instance_index = torch.cat([torch.full((c,), i, dtype=torch.long, device=dev) for i, c in enumerate(counts)])
        self.num_envs = n = int(self.instance_index.numel())
        self.task_cfg = cfg = _TaskCfg(**({} if action_jerk_scale is None else {"action_jerk_scale": action_jerk_scale}))
        self.batch = b = PropBatch(self.instance_index, nconmax, njmax, physics_only)
        if init_q is not None:
            b.set_init_arm(init_q)
        m = b.model
        self.step_dt = b.timestep * cfg.decimation
        self.max_episode_length = round(cfg.episode_length_s / self.step_dt)
        self.press_obs = bool(press_obs)
        self.obs_dim = OBS_DIM + int(self.press_obs)
        # ee_mode (rev_rl/ee_control.py): actions = TCP twist + null-space velocity + gripper, executed by IK; the
        # observation shows the joint positions normalised to their limits (-1 low, +1 high) instead of radians,
        # the previous action in the same units, and the two finger-pad normal forces (after the radius vector)
        self.ee_mode = bool(ee_mode)
        # the three parts of ee_mode can be switched separately (ablations): actions, joint-limit units, pad forces
        self.ee_actions = self.ee_mode if ee_actions is None else bool(ee_actions)
        self.norm_q = self.ee_mode if norm_q is None else bool(norm_q)
        self.pad_obs = self.ee_mode if pad_obs is None else bool(pad_obs)
        self.pad_encoding = pad_encoding                    # "clip": force / 20 N capped at 3; "tanh": tanh(force / 30 N)
        self.obs_dim += 2 * int(self.pad_obs)
        self.num_observations = self.obs_dim
        self.press_prob = float(press_prob)
        self.press_margin = math.radians(press_margin_deg)
        self.press_reward_target = -math.radians(press_margin_deg + press_reward_extra_deg)
        unknown = set(press_instances) - set(self.instances)
        if unknown:
            raise ValueError(f"unknown press instances {sorted(unknown)}")
        self._press_inst = torch.tensor([k in set(press_instances) for k in self.instances], dtype=torch.bool, device=dev)
        self.press = torch.zeros(n, dtype=torch.bool, device=dev)
        self._press_rng = torch.Generator(device=dev).manual_seed(seed + 29)
        self.collision_weight, self.poke_weight, self.speed_weight = collision_weight, poke_weight, speed_weight
        self.center_weight = center_weight
        self.near_handle_slope = near_handle_slope
        # no-hold: the object turns while the hand does not hold the handle (both pads on it): no_hold_weight x the arc
        # length at the handle per cm; torque: the robot's torque on the object perpendicular to the hinge axis (about
        # the axis point closest to the handle; the torque about the axis turns the object, the rest loads the hinge)
        # beyond torque_free_nm: torque_weight x min(((tau_perp - torque_free_nm) / torque_scale_nm)^2, 4)
        self.no_hold_weight, self.torque_weight = no_hold_weight, torque_weight
        self.torque_free_nm, self.torque_scale_nm = torque_free_nm, torque_scale_nm
        self.radius, self.theta_max = b.w_radius, b.w_theta_max
        self._all_ids = torch.arange(n, device=dev)
        self._rng = torch.Generator(device=dev).manual_seed(seed + 17)
        geom = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)  # noqa: E731
        self._pads = (geom("unit/gripper0_finger1_pad_collision"), geom("unit/gripper0_finger2_pad_collision"))

        def under(body):
            while body > 0:
                if body == b.base_id:
                    return True
                body = int(m.body_parentid[body])
            return False
        self._robot_geoms = torch.tensor([under(int(m.geom_bodyid[g])) for g in range(m.ngeom)], device=dev)
        contact = b.sim.wp_data.contact
        self._contact_geoms = wp.to_torch(contact.geom)
        self._contact_world = wp.to_torch(contact.worldid)
        self._contact_count = wp.to_torch(b.sim.wp_data.nacon)
        self._contact_slots = torch.arange(self._contact_world.numel(), device=dev)
        rng = lambda i: torch.tensor(m.jnt_range[:7, i], dtype=torch.float32, device=dev)  # noqa: E731
        self._arm_low = rng(0) + cfg.joint_limit_margin_rad
        self._arm_high = rng(1) - cfg.joint_limit_margin_rad
        self._ctrl_low = torch.tensor(m.actuator_ctrlrange[:, 0], dtype=torch.float32, device=dev)
        self._ctrl_high = torch.tensor(m.actuator_ctrlrange[:, 1], dtype=torch.float32, device=dev)
        self._gripper_bias = 0.5 * (self._ctrl_low[7:9] + self._ctrl_high[7:9])
        self._gripper_weight = 0.5 * (self._ctrl_high[7:9] - self._ctrl_low[7:9])
        self._gripper_direction = torch.tensor([-1.0, 1.0], device=dev)
        self._gripper_increment = 0.01 * b.timestep / 0.002
        self._gripper_sign = torch.zeros(n, device=dev)
        self.gripper_state = torch.zeros((n, 2), device=dev)
        self._desired_acc = torch.zeros((n, m.nv), device=dev)
        self._mass_torque = torch.zeros_like(self._desired_acc)
        self.joint_targets = b.home[:7].repeat(n, 1)
        self.last_actions = torch.zeros((n, 8), device=dev)
        self.previous_last_actions = torch.zeros_like(self.last_actions)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=dev)
        self.stable_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.start = torch.zeros(n, device=dev)
        self.target = torch.zeros(n, device=dev)
        self.friction = torch.zeros(n, device=dev)
        self.mass = torch.zeros(n, device=dev)
        self._previous_tcp = torch.zeros((n, 3), device=dev)
        self._previous_theta = torch.zeros(n, device=dev)
        self.tcp_velocity = torch.zeros((n, 3), device=dev)
        self.episode_config_id = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._frontier = None                                 # learnability curriculum (set_frontier), off by default
        self._broken_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self._scrubbed, self._scrub_reports, self._stuck_dumps = 0, 0, 0
        self._efc_views = None                               # torch views of the per-world solver arrays (efc.*)
        self.dump_dir = None                                  # set by the trainer: stuck-world snapshots go there
        # per-world actance DR (identity / zero when off); its own generator, so the configuration / physics
        # streams are the same with DR on or off
        self._dr_rng = torch.Generator(device=dev).manual_seed(seed + 23)
        eye = torch.eye(3, device=dev)
        self.dr_axis_rot = eye.repeat(n, 1, 1)             # applied to the hinge axis (body frame)
        self.dr_frame_rot = eye.repeat(n, 1, 1)            # applied to approach and bar (body frame)
        self.dr_anchor_shift = torch.zeros((n, 3), device=dev)
        self.dr_handle_shift = torch.zeros((n, 3), device=dev)
        self.dr_theta = torch.zeros(n, device=dev)
        self.dr_theta_max = torch.zeros(n, device=dev)
        # concatenated pool tables (instance offsets) and per-instance padded id lists
        self._offset = {}
        # every configuration field (poses / start / target, plus e.g. a procedural prop's geometry) and every
        # teacher-goal field of the pools (the first pool defines the keys)
        first = pools[self.instances[0]]
        self._config_keys = list(first["configs"])
        self._goal_keys = list(first["teacher_goals"])
        tables = {k: [] for k in self._config_keys + self._goal_keys + ["friction", "mass"]}
        total = 0
        for k in self.instances:
            p = pools[k]
            self._offset[k] = total
            total += len(p["feasible"])
            for key in self._config_keys:
                tables[key].append(p["configs"][key].float() if key == "poses" else p["configs"][key])
            for key in self._goal_keys:
                tables[key].append(p["teacher_goals"][key])
            tables["friction"].append(p["eval_physics"]["friction"])
            tables["mass"].append(p["eval_physics"]["mass"])
        self._table = {k: torch.cat(v).to(dev) for k, v in tables.items()}
        self.teacher_goal = {k: torch.zeros((n, *self._table[k].shape[1:]), dtype=self._table[k].dtype, device=dev)
                             for k in self._goal_keys}
        self._inst_offset = torch.tensor([self._offset[k] for k in self.instances], device=dev)
        self.set_training_ids(train_ids or {k: pools[k]["train"] for k in self.instances})
        self._wp = {name: wp.from_torch(t) for name, t in (
            ("desired", self._desired_acc), ("mass", self._mass_torque), ("targets", self.joint_targets),
            ("sign", self._gripper_sign), ("state", self.gripper_state), ("direction", self._gripper_direction),
            ("bias", self._gripper_bias), ("weight", self._gripper_weight), ("low", self._ctrl_low),
            ("high", self._ctrl_high))}
        self._graph = self._capture_control() if fused_control_graph else None
        self.ee = None                        # end-effector velocity executor (actions) / pad force reader
        if self.ee_actions or self.pad_obs:
            self.ee = EEExecutor(self)
        self.reset()

    # ------------------------------------------------------------------ per-world props
    def _apply_config(self, ids, g) -> None:
        """Per-world model changes of the configurations g (global table rows) before worlds ids reset: the prop
        geometry, push or pull, and whether the observation shows the approach command."""
        geo = {k: self._table[k][g] for k in (*GEO_KEYS, *HANDLE_SHAPE_KEYS) if k in self._table}
        if self.push_prob > 0:
            geo["push"] = (g % 2 == 1) if self._push_by_id else \
                torch.rand(len(ids), generator=self._push_rng, device=self.device) < self.push_prob
            if "ok_push" in self._table:                  # a pool with push teacher goals: push only where planned
                geo["push"] = geo["push"] & self._table["ok_push"][g].bool()
        self.batch.set_geometry(ids, geo)
        if APPROACH_KEY in self._table:
            if self._use_cmd is None:
                self._use_cmd = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self._cmd_rng = torch.Generator(device=self.device).manual_seed(31)
            self.batch.w_approach_cmd[ids] = self._table[APPROACH_KEY][g].float()
            self._use_cmd[ids] = torch.rand(len(ids), generator=self._cmd_rng, device=self.device) < self.approach_cmd_prob

    def _press_eligible(self, ids) -> torch.Tensor:
        """Worlds whose closing episodes may be press-to-stop episodes: handle props (not lids)."""
        return self._press_inst[self.instance_index[ids]] & (self.batch.w_mode[ids] == 0)

    def _geom_handle(self, world, geom):
        """Is geom a handle geom in world? (per-world table: handle props grip the bar, edge props the panel)"""
        return self.batch.geom_handle[world, geom]

    # ------------------------------------------------------------------ configuration sources
    def set_training_ids(self, ids: dict) -> None:
        """Pool configurations new episodes are drawn from, per instance (local ids)."""
        width = max(len(ids[k]) for k in self.instances)
        pad = torch.zeros((len(self.instances), width), dtype=torch.long, device=self.device)
        for i, k in enumerate(self.instances):
            pad[i, :len(ids[k])] = ids[k].to(self.device)
        self._train_pad = pad
        self._train_len = torch.tensor([len(ids[k]) for k in self.instances], device=self.device)

    def set_frontier(self, ids: dict, frac: float, ema: float = 0.25, floor: float = 0.005) -> None:
        """Learnability curriculum (as SFL, Rutherford et al. 2024): a fraction frac of new episodes draws from the
        candidate configurations ids (per instance, local ids) with weight p (1 - p) + floor, p = the configuration's
        running success rate (EMA with weight ema per finished episode, starting at 0.5 = the largest weight); the
        others stay uniform over the training ids. PPO then works on configurations it solves only sometimes, also
        beyond the teacher's set, without the dilution of uniform sampling over all of them (most never succeed)."""
        dev = self.device
        total = int(self._table["start"].shape[0])
        self._frontier = {"frac": float(frac), "ema": float(ema), "floor": float(floor),
                          "p": torch.full((total,), 0.5, device=dev), "visits": torch.zeros(total, device=dev),
                          "cand": [self._offset[k] + ids[k].to(dev) for k in self.instances],
                          "drawn": torch.zeros(self.num_envs, dtype=torch.bool, device=dev),
                          "count": torch.zeros(4, device=dev)}   # done / success of frontier and of uniform episodes

    def frontier_state(self) -> dict | None:
        f = self._frontier
        return None if f is None else {"p": f["p"].cpu(), "visits": f["visits"].cpu()}

    def load_frontier_state(self, state: dict) -> bool:
        """Restore the per-configuration estimates; a shorter state (a pool extended by appended configurations,
        same ids for the old ones) fills the leading entries, the new configurations keep p = 0.5."""
        f = self._frontier
        if f is None or state is None or len(state["p"]) > len(f["p"]):
            return False
        k = len(state["p"])
        f["p"][:k].copy_(state["p"].to(self.device))
        f["visits"][:k].copy_(state["visits"].to(self.device))
        return True

    def frontier_stats(self) -> dict:
        """Curriculum state over the candidates (and success of the episodes finished since the last call)."""
        f = self._frontier
        if f is None:
            return {}
        cand = torch.cat(f["cand"])
        p, seen = f["p"][cand], f["visits"][cand] > 0
        c = f["count"].tolist()
        f["count"].zero_()
        return {"frontier_learnable_frac": float(((p > 0.1) & (p < 0.9) & seen).float().mean()),
                "frontier_solved_frac": float(((p >= 0.9) & seen).float().mean()),
                "frontier_seen_frac": float(seen.float().mean()), "frontier_mean_p": float(p[seen].mean()) if bool(seen.any()) else None,
                "frontier_success_iter": c[1] / c[0] if c[0] else None, "uniform_success_iter": c[3] / c[2] if c[2] else None}

    def _frontier_update(self, done_ids, success, stuck) -> None:
        f = self._frontier
        drawn = f["drawn"][done_ids]
        ok = success[done_ids].float()
        f["count"] += torch.stack((drawn.float().sum(), (drawn.float() * ok).sum(), (~drawn).float().sum(), ((~drawn).float() * ok).sum()))
        keep = ~stuck[done_ids]                              # a stuck world's divergence is not the policy's doing
        g = (self._inst_offset[self.instance_index[done_ids]] + self.episode_config_id[done_ids])[keep]
        f["p"][g] = (1 - f["ema"]) * f["p"][g] + f["ema"] * ok[keep]
        f["visits"][g] += 1

    def sample_physics(self, inst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = self.task_cfg.friction_range_n
        friction = lo + (hi - lo) * torch.rand(len(inst), generator=self._rng, device=self.device)
        mr = self.batch.inst_mass_range[inst]
        mass = mr[:, 0] + (mr[:, 1] - mr[:, 0]) * torch.rand(len(inst), generator=self._rng, device=self.device)
        return friction, mass

    def encode_arm(self, q: torch.Tensor) -> torch.Tensor:
        """Absolute arm joint targets -> the normalized action (0 = LIBERO home, +-1 = limits minus the margin)."""
        home = self.batch.home[:7]
        return torch.where(q >= home, (q - home) / (self._arm_high - home), (q - home) / (home - self._arm_low)).clamp(-1, 1)

    # ------------------------------------------------------------------ control
    def _control_kernels(self):
        sim, w, cfg = self.batch.sim, self._wp, self.task_cfg
        wp.launch(_prepare_pd, dim=self.num_envs, inputs=[
            sim.wp_data.qpos, sim.wp_data.qvel, w["targets"], w["sign"], w["state"], w["direction"], w["desired"],
            self.batch.model.nv, self._gripper_increment, cfg.libero_kp, cfg.libero_kd])
        mjw.mul_m(sim.wp_model, sim.wp_data, w["mass"], w["desired"])
        wp.launch(_write_controls, dim=self.num_envs, inputs=[
            w["mass"], sim.wp_data.qfrc_bias, w["state"], w["bias"], w["weight"], w["low"], w["high"], sim.wp_data.ctrl])

    def _capture_control(self):
        # controller kernels only; the physics step is mjlab's own step graph (a second physics capture would
        # hold another collision scratch)
        with wp.ScopedDevice(self.batch.sim.wp_device), wp.ScopedCapture() as capture:
            self._control_kernels()
        return capture.graph

    def _control_substep(self):
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._control_kernels()
        self.batch.sim.step()

    # ------------------------------------------------------------------ geometry
    def state(self) -> dict[str, torch.Tensor]:
        """The true geometry; + approach_obs: the observed approach direction = the teacher's approach command (the
        direction the gripper comes from; the door normal for a straight approach) when the pool has one."""
        b, data = self.batch, self.batch.sim.data
        ids = b.world_ids
        rot = data.xmat[ids, b.w_door].reshape(-1, 3, 3)
        pos = data.xpos[ids, b.w_door]
        base_pos, base_rot = data.xpos[:, b.base_id], data.xmat[:, b.base_id].reshape(-1, 3, 3)
        eef_rot = data.xmat[:, b.eef_id].reshape(-1, 3, 3)
        mv = lambda r, x: torch.bmm(r, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        handle = pos + mv(rot, b.w_handle)
        anchor = pos + mv(rot, b.w_anchor)
        omega = b.w_sigma[:, None] * mv(rot, b.w_axis)
        r = handle - anchor
        r = r - (r * omega).sum(-1, keepdim=True) * omega
        tangent = torch.linalg.cross(omega, r) / torch.linalg.vector_norm(r, dim=-1, keepdim=True).clamp_min(1e-6)
        bar = mv(rot, b.w_bar)
        bar = torch.where(((bar * eef_rot[:, :, 1]).sum(-1) < 0)[:, None], -bar, bar)
        tcp = 0.5 * (data.geom_xpos[:, self._pads[0]] + data.geom_xpos[:, self._pads[1]])
        theta = b.w_sigma * (data.qpos[ids, b.w_qpos] - b.w_q_closed)
        st = {"handle": handle, "approach": mv(rot, b.w_normal), "tangent": tangent, "bar": bar, "omega": omega,
              "radius": r, "anchor": anchor, "tcp": tcp, "eef_rot": eef_rot, "base_pos": base_pos, "base_rot": base_rot,
              "theta": theta, "omega_dot": b.w_sigma * data.qvel[ids, b.w_dof]}
        if APPROACH_KEY in self._table:
            rot = b.sim.data.xmat[b.world_ids, b.w_door].reshape(-1, 3, 3)
            cmd = torch.bmm(rot, b.w_approach_cmd.unsqueeze(-1)).squeeze(-1)
            st["approach_obs"] = torch.where(self._use_cmd[:, None], cmd, st["approach"])
        return st

    def body_bar(self) -> torch.Tensor:
        b = self.batch
        rot = b.sim.data.xmat[b.world_ids, b.w_door].reshape(-1, 3, 3)
        return torch.bmm(rot, b.w_bar.unsqueeze(-1)).squeeze(-1)

    def bar_slack(self) -> torch.Tensor:
        return self.batch.w_slack

    def _contacts(self):
        active = (self._contact_slots < self._contact_count[0]) & (self._contact_world >= 0) & (self._contact_world < self.num_envs)
        world = self._contact_world.clamp(0, self.num_envs - 1).long()
        g0, g1 = self._contact_geoms[:, 0].long().clamp_min(0), self._contact_geoms[:, 1].long().clamp_min(0)
        return active, world, g0, g1

    def pad_contacts(self):
        active, world, a, b = self._contacts()
        handle = self._geom_handle(world, a) | self._geom_handle(world, b)
        out = []
        for pad in self._pads:
            hit = (active & handle & ((a == pad) | (b == pad))).float()
            out.append(torch.zeros(self.num_envs, device=self.device).scatter_add_(0, world, hit) > 0)
        return out

    def _collision_and_overlap(self):
        """(collision: robot touches a non-handle object geom while not holding with both pads; any robot-object contact)."""
        active, world, g0, g1 = self._contacts()
        r0, r1 = self._robot_geoms[g0], self._robot_geoms[g1]
        other = torch.where(r0, g1, g0)
        obj = active & (r0 ^ r1) & (self.batch.geom_instance[other] >= 0)
        bad = obj & ~self._geom_handle(world, other)
        z = torch.zeros(self.num_envs, device=self.device)
        return z.scatter_add(0, world, bad.float()) > 0, z.scatter_add(0, world, obj.float()) > 0

    # ------------------------------------------------------------------ actance DR
    def _sample_actance_dr(self, ids):
        """Draw the per-episode actance estimation error of worlds ids (body-frame, see ACTANCE_DR)."""
        b, s, g, dev = self.batch, self.actance_dr_scale, self._dr_rng, self.device
        n = len(ids)
        axis = b.w_axis[ids]

        def unit(v):
            return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-9)

        def perpendicular(a):
            v = torch.randn((n, 3), generator=g, device=dev)
            return unit(v - (v * a).sum(-1, keepdim=True) * a)

        def magnitude(limit):
            return limit * torch.rand(n, generator=g, device=dev)

        def signed(limit):
            return limit * (2 * torch.rand(n, generator=g, device=dev) - 1)

        self.dr_axis_rot[ids] = axis_angle(perpendicular(axis), torch.deg2rad(magnitude(s["axis_deg"])))
        self.dr_anchor_shift[ids] = perpendicular(axis) * magnitude(s["axis_shift_m"])[:, None]
        self.dr_handle_shift[ids] = unit(torch.randn((n, 3), generator=g, device=dev)) * magnitude(s["handle_m"])[:, None]
        self.dr_frame_rot[ids] = axis_angle(unit(torch.randn((n, 3), generator=g, device=dev)),
                                            torch.deg2rad(magnitude(s["frame_deg"])))
        if s.get("theta_deg") is not None:
            self.dr_theta[ids] = torch.deg2rad(signed(s["theta_deg"]))
        else:
            self.dr_theta[ids] = signed(s["theta_arc_m"]) / self.radius[ids]
        self.dr_theta_max[ids] = torch.deg2rad(signed(s["theta_max_deg"]))

    def perceived_state(self, st: dict | None = None) -> dict[str, torch.Tensor]:
        """The actance geometry the actor observes: the true state with the episode's DR applied to the hinge-body
        frame quantities (axis, axis line, handle point, approach, bar), then everything recomputed from that one
        perturbed geometry; theta / theta_max biased; theta* untouched. Equals state() when DR is off."""
        st = self.state() if st is None else st
        if not self.actance_dr:
            return {**st, "theta_max": self.theta_max}
        b, data = self.batch, self.batch.sim.data
        ids = b.world_ids
        rot = data.xmat[ids, b.w_door].reshape(-1, 3, 3)
        pos = data.xpos[ids, b.w_door]
        mv = lambda r, x: torch.bmm(r, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        # the axis is tilted about its point closest to the (true) handle, so the tilt alone does not move the axis
        # line at the handle; the axis-line position error is the explicit perpendicular shift (<= axis_shift_m)
        foot = b.w_anchor + ((b.w_handle - b.w_anchor) * b.w_axis).sum(-1, keepdim=True) * b.w_axis
        handle = pos + mv(rot, b.w_handle + self.dr_handle_shift)
        anchor = pos + mv(rot, foot + self.dr_anchor_shift)
        omega = b.w_sigma[:, None] * mv(rot, mv(self.dr_axis_rot, b.w_axis))
        r = handle - anchor
        r = r - (r * omega).sum(-1, keepdim=True) * omega
        bar = mv(rot, mv(self.dr_frame_rot, b.w_bar))
        bar = torch.where(((bar * st["eef_rot"][:, :, 1]).sum(-1) < 0)[:, None], -bar, bar)
        return {**st, "handle": handle, "anchor": anchor, "omega": omega, "radius": r, "bar": bar,
                "approach": mv(rot, mv(self.dr_frame_rot, b.w_normal)), "theta": st["theta"] + self.dr_theta,
                "theta_max": self.theta_max + self.dr_theta_max}

    # ------------------------------------------------------------------ observations
    def _observation(self, st: dict) -> torch.Tensor:
        """The 59-value hinge59 observation from a (true or perceived) geometry; st['theta_max'] per world. With
        press_obs a 60th value (layout hinge60p): the press-to-stop flag (1 = close all the way, past the stop)."""
        data = self.batch.sim.data
        to_base = st["base_rot"].transpose(1, 2)
        to_eef = st["eef_rot"].transpose(1, 2)
        vec = lambda r, x: torch.bmm(r, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        # "approach": the direction the gripper should come from; the door normal, or (procedural props) the
        # teacher's chosen approach command when the state provides one (approach_obs)
        directions = (st["handle"] - st["tcp"], st.get("approach_obs", st["approach"]), st["omega"], st["bar"])
        q_obs = data.qpos[:, :7]
        if self.norm_q:
            q_obs = 2.0 * (q_obs - self._arm_low) / (self._arm_high - self._arm_low) - 1.0
        return torch.cat((
            q_obs, data.qvel[:, :7],
            (data.qpos[:, 7] - data.qpos[:, 8])[:, None], (data.qvel[:, 7] - data.qvel[:, 8])[:, None],
            vec(to_base, self.tcp_velocity),
            *(vec(to_base, x) for x in directions), *(vec(to_eef, x) for x in directions),
            st["theta"][:, None], self.target[:, None], st["theta_max"][:, None], st["omega_dot"][:, None],
            self.last_actions, self.gripper_state[:, 1:2], vec(to_base, st["radius"]),
            *((self._pad_force_obs(),) if self.pad_obs else ()),
            *((self.press.float()[:, None],) if self.press_obs else ())), -1)

    def _pad_force_obs(self) -> torch.Tensor:
        if self.pad_encoding == "tanh":
            return torch.tanh(self.ee.pad_forces() / PAD_TANH_SCALE)
        return (self.ee.pad_forces() / PAD_FORCE_SCALE).clamp(max=3.0)

    def get_observations(self) -> TensorDict:
        """actor: the perceived (DR) observation; critic: the TRUE observation + privileged values."""
        st = self.state()
        true = self._observation({**st, "theta_max": self.theta_max})
        actor = self._observation(self.perceived_state(st)) if self.actance_dr else true
        return TensorDict({"actor": actor, "critic": torch.cat((true, self.privileged()), -1)}, batch_size=[self.num_envs])

    def privileged(self) -> torch.Tensor:
        b = self.batch
        left, right = self.pad_contacts()
        pose = 2 * (b.poses - b.w_pose_low) / (b.w_pose_high - b.w_pose_low).clamp_min(1e-6) - 1
        lo, hi = self.task_cfg.friction_range_n
        friction = 2 * (self.friction - lo) / (hi - lo) - 1
        mr = b.w_mass_range
        mass = 2 * (self.mass - mr[:, 0]) / (mr[:, 1] - mr[:, 0]).clamp_min(1e-6) - 1
        time_left = 1.0 - self.episode_length_buf.float() / self.max_episode_length
        return torch.cat((left.float()[:, None], right.float()[:, None], time_left[:, None],
                          (self.stable_steps.float() / self.task_cfg.success_hold_steps)[:, None],
                          self.previous_last_actions, pose, friction[:, None], mass[:, None]), -1)

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids: torch.Tensor | None = None):
        ids = self._all_ids if env_ids is None else env_ids
        if ids.numel():
            self._sample_reset(ids)
        return self.get_observations()

    def _sample_reset(self, ids):
        """New training episodes: a uniform training configuration of the world's instance, random physics."""
        inst = self.instance_index[ids]
        pick = (torch.rand(len(ids), generator=self._rng, device=self.device) * self._train_len[inst]).long()
        local = self._train_pad[inst, pick.clamp(max=self._train_pad.shape[1] - 1)]
        f = self._frontier
        if f is not None:
            drawn = torch.rand(len(ids), generator=self._rng, device=self.device) < f["frac"]
            f["drawn"][ids] = drawn
            for i, cand in enumerate(f["cand"]):
                sel = drawn & (inst == i)
                k = int(sel.sum())
                if k:
                    p = f["p"][cand]
                    j = torch.multinomial(p * (1 - p) + f["floor"], k, replacement=True, generator=self._rng)
                    local[sel] = cand[j] - self._inst_offset[i]
        friction, mass = self.sample_physics(inst)
        self._reset_worlds(ids, local, friction, mass)

    def _reset_worlds(self, ids, local, friction, mass):
        g = self._inst_offset[self.instance_index[ids]] + local
        t = self._table
        self._clear_solver_rows(ids)
        self._apply_config(ids, g)
        self.batch.reset(ids, t["poses"][g], t["start"][g], friction, mass)
        self.friction[ids], self.mass[ids] = friction, mass
        self.start[ids], self.target[ids] = t["start"][g], t["target"][g]
        if self.press_prob > 0:
            eligible = self._press_eligible(ids) & (self.target[ids] < self.start[ids])
            draw = torch.rand(len(ids), generator=self._press_rng, device=self.device) < self.press_prob
            self.press[ids] = eligible & draw
            self.target[ids] = torch.where(self.press[ids], torch.zeros_like(self.target[ids]), self.target[ids])
        else:
            self.press[ids] = False
        self.episode_config_id[ids] = local
        for key in self._goal_keys:
            self.teacher_goal[key][ids] = t[key][g]
        # hold the start pose until the first action; the "previous action" is the one that holds it
        self.joint_targets[ids] = self.batch.init_qpos[:7]
        self.last_actions[ids] = 0.0
        if not self.ee_actions:
            self.last_actions[ids, :7] = self.encode_arm(self.batch.init_qpos[:7])
        self.previous_last_actions[ids] = 0.0
        self.gripper_state[ids] = 0.0
        self.episode_length_buf[ids] = 0
        self.stable_steps[ids] = 0
        if self.actance_dr:
            self._sample_actance_dr(ids)
        st = self.state()
        self._previous_tcp[ids] = st["tcp"][ids]
        self._previous_theta[ids] = st["theta"][ids]
        self.tcp_velocity[ids] = 0.0
        if self.push_prob > 0 and "q_push" in self._table:  # push episodes: the teacher's push-door plan
            g = self._inst_offset[self.instance_index[ids]] + local
            push = self.batch.w_push[ids]
            for key in ("q", "flip"):
                if key in self.teacher_goal:
                    self.teacher_goal[key][ids] = torch.where(push.view(-1, *[1] * (self.teacher_goal[key].dim() - 1)),
                                                              self._table[key + "_push"][g].to(self.teacher_goal[key].dtype),
                                                              self.teacher_goal[key][ids])

    def reset_to(self, config_ids: dict) -> TensorDict:
        """Explicit held-out configurations with their fixed evaluation physics (lengths = the instances' world counts).
        With push_prob > 0 the odd configuration ids are push episodes."""
        self._push_by_id = True
        try:
            local = torch.cat([config_ids[k].to(self.device) for k in self.instances])
            g = self._inst_offset[self.instance_index] + local
            self._reset_worlds(self._all_ids, local, self._table["friction"][g], self._table["mass"][g])
            return self.get_observations()
        finally:
            self._push_by_id = False

    def eval_groups(self) -> dict:
        """Evaluation split of the current episodes: handle / edge props (handle: pull / push doors)."""
        b = self.batch
        out = {"handle": b.w_mode == 0, "edge": b.w_mode == 1}
        if self.push_prob > 0:
            out |= {"pull": (b.w_mode == 0) & ~b.w_push, "push": b.w_push.clone()}
        return out

    def overlap(self) -> torch.Tensor:
        return self._collision_and_overlap()[1]

    # ------------------------------------------------------------------ step
    def _reward(self, actions, st):
        target = torch.where(self.press, torch.full_like(self.target, self.press_reward_target), self.target)
        e = self.radius * (target - st["theta"])
        v = self.radius * st["omega_dot"]
        err = e.abs()
        move = (self.radius * (target - self.start)).abs().clamp_min(0.01)
        tol = torch.minimum(torch.full_like(err, self.task_cfg.success_tolerance_m), 0.2 * move)
        distance = torch.linalg.vector_norm(st["handle"] - st["tcp"], dim=-1)
        near_handle = torch.exp(-distance / 0.04)
        par = (self.tcp_velocity * st["tangent"]).sum(-1)
        perp = torch.linalg.vector_norm(self.tcp_velocity - par[:, None] * st["tangent"], dim=-1)
        sign = torch.sign(e)
        desired = sign * mech_speed_limit(err, sign * v)
        speed = v.abs()
        coast = 0.12 * speed + speed.square() / (2.0 * 0.5) + 0.001
        window = torch.maximum(2.0 * tol, coast + tol).clamp_min(1e-6)
        near_goal = 1.0 / (1.0 + (err / window).square())
        arm_now, arm_last, arm_before = actions[:, :7], self.last_actions[:, :7], self.previous_last_actions[:, :7]
        k = self.episode_length_buf
        zero = torch.zeros_like(err)
        hand = torch.linalg.vector_norm(self.tcp_velocity, dim=-1)
        terms = {
            "target_error_fraction": err / move,
            "target_error_near": err / (err + tol.clamp_min(1e-6)),
            "handle_distance_fraction": distance / (distance + 0.05),
            "axial_velocity_error": near_handle * ((par - desired) / 0.06).square().clamp(max=4.0),
            "perpendicular_motion": near_handle * (perp / 0.06).square().clamp(max=4.0),
            "endpoint_speed": near_goal * near_handle * ((hand / 0.06).square() + (v / 0.06).square()).clamp(max=4.0),
            "action_rate_penalty": torch.where(k >= 2, (arm_now - arm_last).square().sum(-1), zero),
            "action_jerk_penalty": torch.where(k >= 3, ((arm_now - 2 * arm_last + arm_before) / self.task_cfg.action_jerk_scale)
                                               .square().mean(-1).clamp(max=ACTION_JERK_CLIP), zero),
            "robot_speed_penalty": self.batch.sim.data.qvel[:, :9].square().sum(-1),
            "elapsed": torch.full_like(err, self.step_dt / 0.05),
        }
        reward = -sum(w * terms[name] for name, w in REWARD_WEIGHTS.items())
        stable = (err <= tol) & (v.abs() < self.task_cfg.success_velocity_mps) & ~self.press
        self.stable_steps.copy_(torch.where(stable, self.stable_steps + 1, torch.zeros_like(self.stable_steps)))
        return reward, distance, hand, v

    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device).clamp(-1.0, 1.0)
        home = self.batch.home[:7]
        arm = actions[:, :7]
        if self.ee_actions:
            q = self.batch.sim.data.qpos[:, :7]
            step = self.ee.to_joint_step(actions, self.state()["tcp"])
            self.joint_targets.copy_((q + step).clamp(self._arm_low, self._arm_high))
        else:
            self.joint_targets.copy_(home + torch.where(arm >= 0, arm * (self._arm_high - home), arm * (home - self._arm_low)))
        self._gripper_sign.copy_(torch.sign(actions[:, 7]))
        for _ in range(self.task_cfg.decimation):
            self._control_substep()
        self.batch.sim.forward()
        self.batch.scene.update(self.step_dt)
        self.episode_length_buf += 1
        st = self.state()
        self.tcp_velocity.copy_((st["tcp"] - self._previous_tcp) / self.step_dt)
        reward, distance, hand, arc_v = self._reward(actions, st)
        success = (self.stable_steps >= self.task_cfg.success_hold_steps) | (self.press & (st["theta"] <= -self.press_margin))
        time_outs = self.episode_length_buf >= self.max_episode_length
        broken = ~(torch.isfinite(self.batch.sim.data.qpos).all(-1) & torch.isfinite(reward))
        success = success & ~broken
        dones = success | time_outs | broken
        left, right = self.pad_contacts()
        holding = left & right
        touch, _ = self._collision_and_overlap()
        live = ~dones
        collision = touch & ~holding & live
        into = -(self.tcp_velocity * st["approach"]).sum(-1)
        poke = collision & (into > 0.03)
        zero = torch.zeros_like(reward)
        collision_cost = collision.float() * (1.0 + (hand / 0.05).square()).clamp(max=5.0)
        poke_cost = torch.where(poke, ((into - 0.03) / 0.05).square().clamp(max=10.0), zero)
        limit = torch.where(holding, torch.full_like(distance, HAND_MAX_MPS),
                            (0.05 + self.near_handle_slope * distance).clamp(max=HAND_MAX_MPS))
        qdot = self.batch.sim.data.qvel[:, :7].abs()
        speed_cost = torch.where(live, (((hand - limit).clamp_min(0) / 0.05).square()
                                        + ((qdot - JOINT_MAX_RPS).clamp_min(0) / 0.25).square().sum(-1)
                                        + ((arc_v.abs() - MECH_MAX_MPS).clamp_min(0) / 0.03).square()).clamp(max=10.0), zero)
        reward = reward - self.collision_weight * collision_cost - self.poke_weight * poke_cost - self.speed_weight * speed_cost
        # held off the grip's centre: the TCP's offset along the bar from the handle point beyond 1 cm (the policy
        # closed ~2-3 cm short, at the grip's robot-side end: on GemBench's 7 cm door grips that is the neck)
        along = ((st["tcp"] - st["handle"]) * st["bar"]).sum(-1).abs()
        center_cost = torch.where(holding & live, ((along - 0.01).clamp_min(0) / 0.01).square().clamp(max=4.0), zero)
        if self.center_weight > 0:
            reward = reward - self.center_weight * center_cost
        if self.no_hold_weight > 0:
            no_hold = torch.where(holding, zero, self.radius * (st["theta"] - self._previous_theta).abs() / 0.01)
            reward = reward - self.no_hold_weight * no_hold
        if self.torque_weight > 0 and self.ee is not None:
            omega = st["omega"]
            point = st["anchor"] + ((st["handle"] - st["anchor"]) * omega).sum(-1, keepdim=True) * omega
            _, torque = self.ee.prop_wrench(point)
            tau_perp = torch.linalg.vector_norm(torque - (torque * omega).sum(-1, keepdim=True) * omega, dim=-1)
            torque_cost = ((tau_perp - self.torque_free_nm).clamp_min(0) / self.torque_scale_nm).square().clamp(max=4.0)
            reward = reward - self.torque_weight * torque_cost
        # a diverged world ends with a large one-off penalty (as a reward of 0 plus termination it was as good as a
        # success, and PPO learnt to blow the physics up on procedural props); finite blow-ups are floored
        reward = torch.where(broken, torch.full_like(reward, -BROKEN_PENALTY), reward.clamp(min=REWARD_FLOOR))
        self.previous_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(actions)
        self._previous_tcp.copy_(st["tcp"])
        self._previous_theta.copy_(st["theta"])
        extras = {"time_outs": time_outs, "success": success, "config_id": self.episode_config_id.clone(), "broken": broken,
                  "collision": collision, "poke": poke, "collision_cost": collision_cost, "poke_cost": poke_cost,
                  "speed_cost": speed_cost, "center_cost": center_cost, "grip_offset": torch.where(holding & live, along, zero),
                  "holding": holding & live, "hand_speed": hand, "instance": self.instance_index, "press": self.press.clone()}
        done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        stuck = broken & self._broken_prev                   # diverged again right after a reset
        extras["stuck"] = stuck.clone()                      # not the policy's doing: PPO drops these samples
        self._broken_prev.copy_(broken)
        if bool(stuck.any()):
            self._scrub(stuck.nonzero().flatten())
        if done_ids.numel():
            if self._frontier is not None:
                self._frontier_update(done_ids, success, stuck)
            self._sample_reset(done_ids)
        return self.get_observations(), reward, dones.long(), extras

    def _clear_solver_rows(self, ids) -> None:
        """Zero the constraint-solver arrays (mjwarp Data.efc.*, njmax rows per world) of worlds ids at a reset.

        mjwarp's reset_data leaves them alone and a step rewrites only the rows it uses. After a divergence with many
        constraint rows, NaN left in rows that a later step no longer writes but still reads made the world diverge at
        the first step of every following episode (verified: NaN in efc rows 10-49 kept a world dead through resets;
        zeroing them here heals it)."""
        import dataclasses
        efc, n = getattr(self.batch.sim.wp_data, "efc", None), self.num_envs
        if efc is None:
            return
        if self._efc_views is None:
            self._efc_views = []
            for f in dataclasses.fields(efc):
                arr = getattr(efc, f.name, None)
                if isinstance(arr, wp.array) and arr.ndim >= 1 and arr.shape[0] == n and arr.size:
                    try:
                        self._efc_views.append(wp.to_torch(arr))
                    except Exception:
                        pass
        for t in self._efc_views:
            t[ids] = 0

    def _scrub(self, ids) -> None:
        """Worlds that diverge again right after a reset: replace non-finite values in every per-world model and
        data array of theirs (a reset rewrites only what it knows about) and log which fields held them."""
        import dataclasses
        sim, n = self.batch.sim, self.num_envs
        found = []
        ok = torch.ones(n, dtype=torch.bool, device=self.device)
        ok[ids] = False
        healthy = int(ok.nonzero()[0]) if bool(ok.any()) else 0
        if self._stuck_dumps < 3 and self.dump_dir is not None:
            self._dump_stuck(int(ids[0]), healthy)
        for obj, tag in ((sim.wp_model, "model"), (sim.wp_data, "data")):
            for f in dataclasses.fields(obj):
                arr = getattr(obj, f.name, None)
                if not isinstance(arr, wp.array) or arr.ndim == 0 or arr.shape[0] != n:
                    continue
                try:
                    t = wp.to_torch(arr)
                except Exception:
                    continue
                if tag == "data":
                    # data: the WHOLE row from a healthy world, every dtype (solver warm starts, factorizations,
                    # counters, anything a reset does not rewrite; mjwarp / newton issue: a NaN warm start keeps a world
                    # dead after a reset); the reset that follows writes the episode's own state
                    if t.is_floating_point() and bool((~torch.isfinite(t[ids])).any()):
                        found.append(f"data.{f.name}")
                    t[ids] = t[healthy].expand_as(t[ids]).clone()
                elif t.is_floating_point():
                    # model: non-finite entries from a healthy world (a reset rewrites the per-world object values)
                    sel = t[ids]
                    bad = ~torch.isfinite(sel)
                    if bool(bad.any()):
                        found.append(f"model.{f.name}")
                        t[ids] = torch.where(bad, t[healthy].expand_as(sel), sel)
        for name in ("_desired_acc", "_mass_torque", "gripper_state", "last_actions", "previous_last_actions", "tcp_velocity"):
            buf = getattr(self, name, None)
            if torch.is_tensor(buf):
                buf[ids] = 0.0
        self._scrubbed += len(ids)
        if self._scrub_reports < 20:
            self._scrub_reports += 1
            print(f"[env] scrubbed {len(ids)} stuck world(s) {ids[:8].tolist()}: non-finite in {found[:12]}", flush=True)
            if self._scrub_reports <= 5:
                self._stuck_report(int(ids[0]), healthy)

    def _dump_stuck(self, w: int, h: int) -> None:
        """Snapshot of a stuck world (and a healthy one) for offline reproduction: every per-world model / data row,
        the env's per-world buffers, the configuration row and the actance DR draw."""
        import dataclasses
        from pathlib import Path
        sim, n = self.batch.sim, self.num_envs
        snap = {"world": w, "healthy": h, "config_local": int(self.episode_config_id[w]),
                "instance": int(self.instance_index[w]), "model": {}, "data": {}, "env": {}}
        for obj, tag in ((sim.wp_model, "model"), (sim.wp_data, "data")):
            for f in dataclasses.fields(obj):
                arr = getattr(obj, f.name, None)
                if isinstance(arr, wp.array) and arr.ndim and arr.shape[0] == n:
                    try:
                        t = wp.to_torch(arr)
                        snap[tag][f.name] = (t[w].detach().cpu().clone(), t[h].detach().cpu().clone())
                    except Exception:
                        pass
        g = int(self._inst_offset[self.instance_index[w]] + self.episode_config_id[w])
        snap["config"] = {k: v[g].detach().cpu().clone() for k, v in self._table.items()}
        for name, buf in vars(self).items():
            if torch.is_tensor(buf) and buf.ndim and buf.shape[0] == n:
                snap["env"][name] = buf[w].detach().cpu().clone()
        for name in dir(self.batch):
            buf = getattr(self.batch, name, None)
            if name.startswith("w_") and torch.is_tensor(buf) and buf.ndim and buf.shape[0] == n:
                snap["env"]["batch." + name] = buf[w].detach().cpu().clone()
        path = Path(self.dump_dir) / f"stuck_world_{w}_{self._stuck_dumps}.pt"
        torch.save(snap, path)
        self._stuck_dumps += 1
        print(f"[env] stuck world {w} snapshot -> {path}", flush=True)

    def _stuck_report(self, w: int, h: int) -> None:
        """Finite-but-wrong values of a stuck world w: every per-world model array compared with a healthy world h
        (entries of w that are far larger in magnitude, or differ where h equals the compiled value shared by most
        worlds), plus the env's per-world control buffers."""
        import dataclasses
        sim, n = self.batch.sim, self.num_envs
        rows = []
        for f in dataclasses.fields(sim.wp_model):
            arr = getattr(sim.wp_model, f.name, None)
            if not isinstance(arr, wp.array) or arr.ndim == 0 or arr.shape[0] != n:
                continue
            try:
                t = wp.to_torch(arr).float()
            except Exception:
                continue
            a, b = t[w].flatten(), t[h].flatten()
            big = a.abs() > 100.0 * b.abs() + 1.0
            if bool(big.any()):
                k = int(big.nonzero()[0])
                rows.append(f"{f.name}[{k}] stuck {float(a[k]):.4g} healthy {float(b[k]):.4g} ({int(big.sum())} entries)")
        buffers = {name: getattr(self, name)[w] for name in ("joint_targets", "last_actions", "gripper_state", "_gripper_sign",
                                                              "_desired_acc", "_mass_torque", "friction", "mass", "start", "target")
                   if torch.is_tensor(getattr(self, name, None))}
        bad = {k: v.flatten()[:9].tolist() for k, v in buffers.items() if not bool(torch.isfinite(v).all()) or bool((v.abs() > 1e4).any())}
        print(f"[env] stuck world {w} vs healthy {h}: model entries far larger: {rows[:10] or 'none'}; "
              f"control buffers non-finite / > 1e4: {bad or 'none'}; config {int(self.episode_config_id[w])}", flush=True)

    def close(self) -> None:
        self.batch.close()


