"""GemBench hinged-task harness: the hinge-rotation skill on GemBench's hinged tasks (20 GemBench episodes each) in
plain (CPU) MuJoCo, with the policy's training robot and controller (LIBERO Panda, JOINT_POSITION PD kp 50,
10 ms x 5 substeps, 20 Hz) and its end-effector action executor, under gravity (9.81 m/s^2; training uses none).
Used by ee_gembench_eval.py.

Per task and episode (assets/gembench/objects/<task>/<task>.json = GemBench seed300 test episodes):
- object: the instance MJCF of that object model (sim/hinge_batch.py INSTANCES); the episode's task-root pose
  (robot-base frame) is mapped to the instance root through the shared hinge-joint frame (close_door / close_box
  roots differ from open_door / open_box by 5 / 25 cm);
- start: the arm at GemBench q0 (the action encoding still uses the LIBERO home); the object at the episode's initial
  joint value, raised to the instance theta_min (0 deg for box/box2/toilet, 10 deg for laptops, whose GemBench starts
  are already ~14 deg), so no GemBench start is raised;
- success (GemBench / RLBench JointCondition): |q - q_init| > threshold, q_init = the episode's initial joint
  value, checked every control step, success as soon as it holds; 400 steps (20 s) max;
- command theta*: opening tasks theta_init + threshold + 5 deg (clipped to theta_max); closing tasks
  theta_init - threshold - 5 deg (floored at 0);
- object joints as in the task's RLBench (CoppeliaSim) scene, read from export/<task>_ep0/scene.json:
  range = the joint interval; motor off -> free joint; motor on with target velocity 0 and maximum force F ->
  Coulomb friction F; motor in position control (the door's lever handle) -> torque-limited position servo to its
  start angle (maximum torque F); the lever handle is a joint, not welded as in training;
  door lock: RLBench's open_door / open_door2 keep the door locked until its lever handle has turned more than
  25 deg. The skill has no handle-turning step, so the lock is removed by default (the door then has friction F
  from the start); DOOR_LOCK = True (ee_gembench_eval.py --door-lock) restores it: the motor locked at zero velocity
  becomes a joint equality, released when the handle has turned more than 25 deg;
  moving-part mass from the MJCF (no randomisation);
- actance: ground truth.
The policy's observation (the training environment's, rev_rl/prop_env.py): arm q in joint-limit units
2 (q - low) / (high - low) - 1 (low / high = the joint limits -+ 0.035 rad), previous action = the policy's own
previous output (zeros at the start), after the radius vector the two finger-pad normal forces (N, summed over
contacts with non-robot geoms) encoded as min(F / 20 N, 3) ("clip") or tanh(F / 30 N) ("tanh") when the actor
observes them; the press flag is added by the policy. Action (8): TCP twist in the robot-base frame (/ 1 m/s,
/ 2.5 rad/s), null-space velocity (/ 2 rad/s), gripper; executed by the damped-least-squares IK step of
rev_rl/ee_control.EEExecutor (position rows x 10, limit weighting, lead time kd / kp, largest joint step <= 0.6 rad):
joint targets = clip(q + step, low, high) for the same PD.
Logged per episode: success, time, grasp (both finger pads on the handle / gripped edge at the same control step),
handle_touch (any robot geom on the handle / edge: pushing counts),
collision (robot touches another object part while not holding), poke (a collision moving > 3 cm/s into the
part), start overlap (robot at home already touching the object), final / max joint change.
"""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
HINGE = HERE.parent                                # hinge/
EXPORT = HINGE / "assets" / "gembench" / "export"    # <task>_ep0/scene.json of every task (GemBench export)
OBJECTS = HINGE / "assets" / "gembench" / "objects"  # <task>/<task>.{xml,json}: MJCF + the 20 seed300 test episodes
sys.path.insert(0, str(HINGE))
from sim.hinge_batch import INSTANCES, hinge_unit_spec, object_geometry  # noqa: E402  (incl. the door2 collision fix)

CONFIG = json.loads((HINGE / "scene/config.json").read_text())
GRAVITY = [0.0, 0.0, -9.81]
for _info in INSTANCES.values():       # evaluation only: the door's lever handle keeps its joint (welded in training)
    _info.pop("weld", None)
DOOR_LOCK = False                      # RLBench's door lock (see the module docstring)
# RLBench task logic: task -> (locked joint, joint that unlocks it, angle it must turn)
UNLOCK = {"open_door": ("door_frame_joint", "door_handle_joint", math.radians(25.0)),
          "open_door2": ("door_frame_joint", "door_handle_joint", math.radians(25.0))}
SERVO_KP, SERVO_KV = 5.0, 0.2          # position servo of a joint in position control (the door's lever handle)
HOME9 = json.loads((HINGE / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:9]
GEMBENCH_Q0 = [0.0, 0.175, 0.0, -0.873, 0.0, 1.222, 0.785]   # = rev_rl/prop_env.GEMBENCH_Q0 (start arm pose)
START9 = GEMBENCH_Q0 + list(HOME9[7:9])                        # start pose; HOME9 stays the action origin
DT, DECIMATION, MAX_STEPS = 0.01, 5, 400
KP, KD = 50.0, 2.0 * math.sqrt(50.0)
GRIPPER_INC = 0.01 * DT / 0.002
MARGIN = math.radians(5.0)
VIDEO_BACKGROUND = (212, 218, 225)   # mid-light grey instead of MuJoCo's black empty background (videos only)
# end-effector action executor (rev_rl/ee_control.py) and pad-force encoding (rev_rl/prop_env.py)
V_LIN, V_ANG, V_NULL = 1.0, 2.5, 2.0
LIMIT_REGION, SINGULAR_THRESHOLD, SINGULAR_DAMPING = 0.1, 0.1, 0.3
JOINT_STEP_MAX, POSITION_WEIGHT = 0.6, 10.0
PAD_FORCE_SCALE, PAD_TANH_SCALE = 20.0, 30.0
SCALE = np.array([V_LIN] * 3 + [V_ANG] * 3)
ROW_WEIGHT = np.array([POSITION_WEIGHT] * 3 + [1.0] * 3)

# Press-to-stop flag (the policy's last observation) for the GemBench tasks whose success needs the door pushed into its
# closed stop: closing a handled door. Fixed by task type before testing; every other task gets 0.
PRESS_TASKS = {"close_microwave", "close_microwave2", "close_fridge", "close_fridge2", "close_door"}

# task -> (group, trained instance, direction); the instance's MJCF is INSTANCES[instance]["xml"]
TASKS = {
    "close_microwave": ("L1", "microwave", "close"), "close_fridge": ("L1", "fridge", "close"),
    "close_laptop_lid": ("L1", "laptop", "close"), "open_door": ("L1", "door", "open"), "open_box": ("L1", "box", "open"),
    "close_microwave2": ("novel_instance", "microwave2", "close"), "close_fridge2": ("novel_instance", "fridge2", "close"),
    "close_laptop_lid2": ("novel_instance", "laptop2", "close"), "open_door2": ("novel_instance", "door2", "open"),
    "open_box2": ("novel_instance", "box2", "open"),
    "open_microwave": ("reversed", "microwave", "open"), "open_fridge": ("reversed", "fridge", "open"),
    "open_laptop_lid": ("reversed", "laptop", "open"), "close_door": ("reversed", "door", "close"),
    "close_box": ("reversed", "box", "close"),
    "close_grill": ("novel_category", "grill", "close"), "toilet_seat_up": ("novel_category", "toilet", "open"),
}


def _root_and_joint(task):
    scene = json.loads((EXPORT / f"{task}_ep0" / "scene.json").read_text())
    meta = json.loads((OBJECTS / task / f"{task}.json").read_text())
    objs = {r["name"]: r for k in ("shapes", "joints", "dummies", "others") for r in scene[k]}
    root = np.array(objs[meta["task_root_body"]]["matrix"])
    joint = np.array(objs[meta["success"]["joint"]]["matrix"])
    return np.linalg.inv(root) @ joint, meta


def instance_in_task_root(task, instance):
    """Pose of the instance MJCF root in the task root frame, via the (static) hinge-joint frame both share."""
    j_task, _ = _root_and_joint(task)
    j_inst, _ = _root_and_joint(INSTANCES[instance]["xml"])
    return j_task @ np.linalg.inv(j_inst)


def pose_matrix(p):
    m = np.eye(4)
    m[:3, 3] = p["pos"]
    w, x, y, z = p["quat_wxyz"]
    m[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
    return m


def dls(jac, twist, q, low, high):
    """ee_control.EEExecutor._dls for one arm (numpy)."""
    jac, twist = jac * ROW_WEIGHT[:, None], twist * ROW_WEIGHT
    s_min = np.linalg.svd(jac, compute_uv=False)[-1]
    near = max(0.0, 1.0 - (s_min / SINGULAR_THRESHOLD) ** 2)
    damping = 0.06 ** 2 + SINGULAR_DAMPING ** 2 * near

    def solve(weight):
        jw = jac * weight[None, :]
        return jw.T @ np.linalg.solve(jw @ jac.T + damping * np.eye(6), twist)
    velocity = solve(np.ones(7))
    room = np.where(velocity < 0, q - low, high - q)
    x = np.clip(room / LIMIT_REGION, 0.0, 1.0)
    return solve(x * x * (3 - 2 * x))


def null_vector(jac):
    v = np.linalg.svd(jac, full_matrices=True)[2][-1]
    key = v[2] if abs(v[2]) > 0.05 else v[0]
    return -v if key < 0 else v


def joint_step(action, jac, q, low, high, lead_time):
    a = np.clip(action, -1, 1)
    velocity = dls(jac, a[:6] * SCALE, q, low, high) + a[6] * V_NULL * null_vector(jac)
    step = np.nan_to_num(velocity * lead_time, nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(np.abs(step).max(), 1e-7)
    return step * min(1.0, JOINT_STEP_MAX / peak)


def task_joints(task):
    """The object joints of the task's RLBench scene (name -> scene.json record)."""
    scene = json.loads((EXPORT / f"{task}_ep0" / "scene.json").read_text())
    return {j["name"]: j for j in scene["joints"] if not j["name"].startswith("Panda")}


class Episode:
    def __init__(self, instance, policy, video=False, task=None):
        """policy: the actor (ee_gembench_eval.EEPolicy); its .pads / .pad_encoding tell the observation whether it
        includes the finger-pad forces. task: the GemBench task whose RLBench joint settings apply (default: the
        instance's own MJCF task)."""
        self.task = task or INSTANCES[instance]["xml"]
        joints = task_joints(self.task)
        spec = hinge_unit_spec(instance)
        for name, j in joints.items():
            try:
                spec.joint("obj/" + name)
            except Exception:
                continue
            if DOOR_LOCK and j["motor_enabled"] and j["locked_at_zero_velocity"] and abs(j["target_velocity"]) < 1e-6:
                spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name="lock/" + name, name1="obj/" + name,
                                  objtype=mujoco.mjtObj.mjOBJ_JOINT)
            if j["motor_enabled"] and j["control_loop_enabled"]:
                a = spec.add_actuator(name="servo/" + name, target="obj/" + name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
                a.set_to_position(kp=SERVO_KP, kv=SERVO_KV)
                a.forcelimited = 1
                a.forcerange = [-j["max_force"], j["max_force"]]
        ph = CONFIG["physics"]
        spec.option.timestep = DT
        spec.option.gravity = GRAVITY
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = ph["impratio"]
        spec.option.density = ph["density"]
        spec.option.viscosity = ph["viscosity"]
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        info = INSTANCES[instance]
        meta = json.loads((OBJECTS / info["xml"] / f"{info['xml']}.json").read_text())
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)  # noqa: E731
        self.root = nid(mujoco.mjtObj.mjOBJ_BODY, "obj/" + meta["task_root_body"])
        self.base = nid(mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        self.eef = nid(mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        self.pads = (nid(mujoco.mjtObj.mjOBJ_GEOM, "gripper0_finger1_pad_collision"),
                     nid(mujoco.mjtObj.mjOBJ_GEOM, "gripper0_finger2_pad_collision"))
        j = nid(mujoco.mjtObj.mjOBJ_JOINT, "obj/" + info["joint"])
        assert min(self.root, self.base, self.eef, j, *self.pads) >= 0
        self.door = int(m.jnt_bodyid[j])
        self.hq, self.hv = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        g = object_geometry(instance)
        self.g = g
        self.R, self.sigma, self.q_closed, self.theta_max = g["radius"], g["sigma"], g["q_closed"], g["theta_max"]
        self.theta_min = g["theta_min"]
        self.handle_geoms = {nid(mujoco.mjtObj.mjOBJ_GEOM, "obj/" + h) for h in info["handle"]}
        body_name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""  # noqa: E731
        self.object_geom = np.array([body_name(m.geom_bodyid[i]).startswith("obj/") and
                                     bool(m.geom_contype[i] or m.geom_conaffinity[i]) for i in range(m.ngeom)])
        self.robot_geom = np.array([body_name(m.geom_bodyid[i]).startswith(("robot0", "gripper0")) for i in range(m.ngeom)])
        self.lo, self.hi = m.jnt_range[:7, 0] + 0.035, m.jnt_range[:7, 1] - 0.035
        cr = m.actuator_ctrlrange
        self.c_lo, self.c_hi = cr[:, 0], cr[:, 1]
        self.g_bias, self.g_weight = 0.5 * (cr[7:9, 0] + cr[7:9, 1]), 0.5 * (cr[7:9, 1] - cr[7:9, 0])
        self.video = video
        self.renderer = mujoco.Renderer(m, 360, 480) if video else None
        self.policy = policy
        self.lead_time = KD / KP
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self._f6 = np.zeros(6)
        self.rl = {}                       # RLBench joint settings, applied after compiling
        for name, j in joints.items():
            jid = nid(mujoco.mjtObj.mjOBJ_JOINT, "obj/" + name)
            if jid < 0:
                continue
            m.jnt_range[jid] = j["interval"]
            m.jnt_limited[jid] = 1
            dof = int(m.jnt_dofadr[jid])
            free = (not j["motor_enabled"]) or abs(j["target_velocity"]) > 1e-6 or j["control_loop_enabled"]
            m.dof_frictionloss[dof] = 0.0 if free else j["max_force"]
            self.rl[name] = dict(qadr=int(m.jnt_qposadr[jid]), dof=dof, F=j["max_force"],
                                 eq=nid(mujoco.mjtObj.mjOBJ_EQUALITY, "lock/" + name),
                                 act=nid(mujoco.mjtObj.mjOBJ_ACTUATOR, "servo/" + name))
        self.unlock = UNLOCK.get(self.task) if DOOR_LOCK else None
        self.unlock_step = None

    # ---------------------------------------------------------------- reset
    def reset(self, root_in_base, q_start, target_theta):
        m, d = self.m, self.d
        if self.unlock:                    # locked again: no friction until unlocked
            m.dof_frictionloss[self.rl[self.unlock[0]]["dof"]] = 0.0
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        base = d.xpos[self.base].copy()
        m.body_pos[self.root] = base + root_in_base[:3, 3]
        w = R.from_matrix(root_in_base[:3, :3]).as_quat()
        m.body_quat[self.root] = [w[3], w[0], w[1], w[2]]
        d.qpos[:9] = START9
        d.qpos[self.hq] = q_start
        d.ctrl[:] = 0
        d.ctrl[7:9] = HOME9[7:9]
        mujoco.mj_forward(m, d)
        self.start_overlap = bool(self.contacts()["any_object"])
        self.home = np.array(HOME9[:7])
        # As in training (rev_rl/prop_env.py reset): hold the start pose until the first action; end-effector actions:
        # the previous action starts at zero.
        self.targets = np.array(START9[:7])
        self.gstate, self.gsign = np.zeros(2), 0.0
        self.target = target_theta
        self.prev_tcp = self.tcp()
        self.tcp_vel = np.zeros(3)
        self.frames = []
        self.last_action = np.zeros(8)
        obs = self.obs()
        for r in self.rl.values():         # locks hold, and the servo holds, the start angle
            if r["eq"] >= 0:
                m.eq_data[r["eq"], :] = 0
                m.eq_data[r["eq"], 0] = d.qpos[r["qadr"]]
                d.eq_active[r["eq"]] = 1
            if r["act"] >= 0:
                d.ctrl[r["act"]] = d.qpos[r["qadr"]]
        self.q0 = {n: float(d.qpos[r["qadr"]]) for n, r in self.rl.items()}
        self.nstep, self.unlock_step = 0, None
        mujoco.mj_forward(m, d)
        return obs

    # ---------------------------------------------------------------- geometry / observation
    def tcp(self):
        return 0.5 * (self.d.geom_xpos[self.pads[0]] + self.d.geom_xpos[self.pads[1]])

    def geometry(self):
        d, g = self.d, self.g
        rot, pos = d.xmat[self.door].reshape(3, 3), d.xpos[self.door]
        handle_l, anchor_l, axis_l, bar_l, normal_l = g["handle"], g["anchor"], g["axis"], g["bar"], g["normal"]
        theta_bias, theta_max = 0.0, self.theta_max
        handle, anchor = pos + rot @ handle_l, pos + rot @ anchor_l
        omega = self.sigma * (rot @ axis_l)
        r = handle - anchor
        r = r - (r @ omega) * omega
        bar = rot @ bar_l
        eef_rot = d.xmat[self.eef].reshape(3, 3)
        if bar @ eef_rot[:, 1] < 0:
            bar = -bar
        theta = self.sigma * (d.qpos[self.hq] - self.q_closed)
        return dict(handle=handle, approach=rot @ normal_l, omega=omega, bar=bar, r=r, eef_rot=eef_rot,
                    theta=theta + theta_bias, theta_true=theta, theta_max=theta_max,
                    theta_dot=self.sigma * d.qvel[self.hv])

    def jacobian(self):
        mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, self.tcp(), self.eef)
        base_rot = self.d.xmat[self.base].reshape(3, 3)          # twist is in the base frame
        return np.vstack((base_rot.T @ self.jacp[:, :7], base_rot.T @ self.jacr[:, :7]))

    def pad_forces(self):
        out = np.zeros(2)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for k, pad in enumerate(self.pads):
                if (c.geom1 == pad and not self.robot_geom[c.geom2]) or (c.geom2 == pad and not self.robot_geom[c.geom1]):
                    mujoco.mj_contactForce(self.m, self.d, i, self._f6)
                    out[k] += abs(self._f6[0])
        return out

    def obs(self):
        d, st, pol = self.d, self.geometry(), self.policy
        base_rot = d.xmat[self.base].reshape(3, 3)
        dirs = (st["handle"] - self.tcp(), st["approach"], st["omega"], st["bar"])
        q_obs = 2.0 * (d.qpos[:7] - self.lo) / (self.hi - self.lo) - 1.0
        parts = [q_obs, d.qvel[:7], [d.qpos[7] - d.qpos[8]], [d.qvel[7] - d.qvel[8]], base_rot.T @ self.tcp_vel,
                 *(base_rot.T @ x for x in dirs), *(st["eef_rot"].T @ x for x in dirs),
                 [st["theta"], self.target, st["theta_max"], st["theta_dot"]], self.last_action, [self.gstate[1]],
                 base_rot.T @ st["r"]]
        if pol is not None and pol.pads:
            f = self.pad_forces()
            parts.append(np.tanh(f / PAD_TANH_SCALE) if pol.pad_encoding == "tanh" else np.minimum(f / PAD_FORCE_SCALE, 3.0))
        return np.concatenate(parts).astype(np.float32)

    def contacts(self):
        d = self.d
        left = right = other = touch = False
        any_object = False
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for a, b in ((g1, g2), (g2, g1)):
                if self.robot_geom[a] and self.object_geom[b]:
                    any_object = True
                    if b in self.handle_geoms:
                        left |= a == self.pads[0]
                        right |= a == self.pads[1]
                        touch = True
                    else:
                        other = True
        return dict(holding=left and right, touch=touch, other=other, any_object=any_object)

    # ---------------------------------------------------------------- stepping
    def step(self, action):
        m, d = self.m, self.d
        a = np.clip(action, -1, 1)
        q = d.qpos[:7].copy()
        self.targets = np.clip(q + joint_step(a, self.jacobian(), q, self.lo, self.hi, self.lead_time), self.lo, self.hi)
        self.gsign = float(np.sign(a[7]))
        for _ in range(DECIMATION):
            self.gstate = np.clip(self.gstate + GRIPPER_INC * self.gsign * np.array([-1.0, 1.0]), -1, 1)
            acc = np.zeros(m.nv)
            acc[:7] = KP * (self.targets - d.qpos[:7]) - KD * d.qvel[:7]
            tau = np.zeros(m.nv)
            mujoco.mj_mulM(m, d, tau, acc)
            d.ctrl[:7] = np.clip(tau[:7] + d.qfrc_bias[:7], self.c_lo[:7], self.c_hi[:7])
            d.ctrl[7:9] = np.clip(self.g_bias + self.g_weight * self.gstate, self.c_lo[7:9], self.c_hi[7:9])
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.nstep += 1
        if self.unlock and self.unlock_step is None:
            locked, key, angle = self.unlock
            r = self.rl[locked]
            if abs(d.qpos[self.rl[key]["qadr"]] - self.q0[key]) > angle:
                d.eq_active[r["eq"]] = 0
                m.dof_frictionloss[r["dof"]] = r["F"]     # unlocked: its zero-velocity motor of force F remains
                self.unlock_step = self.nstep
        tcp = self.tcp()
        self.tcp_vel = (tcp - self.prev_tcp) / (DT * DECIMATION)
        self.prev_tcp = tcp
        self.last_action = a
        if self.video:
            self.render()
        return self.obs()

    def render(self):
        if not hasattr(self, "_opt"):
            self._opt = mujoco.MjvOption()
            self._opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
            self.m.vis.headlight.ambient[:] = 0.45
            self.m.vis.headlight.diffuse[:] = 0.6
            # Segmentation pass marks the empty background exactly, so it can be painted light grey (video only).
            self._seg = mujoco.Renderer(self.m, self.renderer.height, self.renderer.width)
            self._seg.enable_segmentation_rendering()
        cam = mujoco.MjvCamera()
        base, obj = self.d.xpos[self.base], self.d.xpos[self.door]
        cam.lookat[:] = 0.4 * base + 0.6 * obj + np.array([0.0, 0.0, 0.1])
        cam.azimuth = math.degrees(math.atan2(obj[1] - base[1], obj[0] - base[0])) + 35
        cam.distance, cam.elevation = 1.6, -28
        self.renderer.update_scene(self.d, cam, scene_option=self._opt)
        frame = self.renderer.render().copy()
        self._seg.update_scene(self.d, cam, scene_option=self._opt)
        frame[self._seg.render()[..., 0] < 0] = VIDEO_BACKGROUND
        self.frames.append(frame)


def run_task(task, policy, video, n_eps, press_rule=False, video_dir=HERE, video_tail_s=1.0):
    press = 1.0 if press_rule and task in PRESS_TASKS else 0.0
    group, inst, direction = TASKS[task]
    meta = json.loads((OBJECTS / task / f"{task}.json").read_text())
    T_inst = instance_in_task_root(task, inst)
    env = Episode(inst, policy, video=video, task=task)
    sj, thr = meta["success"]["joint"], meta["success"]["threshold_rad"]
    assert sj == INSTANCES[inst]["joint"], (sj, INSTANCES[inst]["joint"])
    rows, video_saved = [], False
    for ep in meta["episodes"][:n_eps]:
        root_in_base = pose_matrix(ep["in_robot_base"]) @ T_inst
        q_init = ep["joints"][sj]
        theta_init = env.sigma * (q_init - env.q_closed)
        theta_start = max(theta_init, env.theta_min)            # v2 theta_min: box/toilet 0, laptops 10 deg
        q_start = env.q_closed + env.sigma * theta_start
        if direction == "open":
            target = min(theta_init + thr + MARGIN, env.theta_max)
        else:
            target = max(theta_init - thr - MARGIN, 0.0)
        obs = env.reset(root_in_base, q_start, target)
        success, grasp, touch, collision, poke, max_dq, k = False, False, False, False, False, 0.0, 0
        t0 = time.time()
        for k in range(1, MAX_STEPS + 1):
            obs = env.step(policy(torch.from_numpy(obs)[None], press=press)[0].numpy())
            q = env.d.qpos[env.hq]
            dq = abs(q - q_init)
            max_dq = max(max_dq, dq)
            c = env.contacts()
            grasp |= c["holding"]
            touch |= c["touch"]
            if c["other"] and not c["holding"]:
                collision = True
                approach = env.geometry()["approach"]
                if -(env.tcp_vel @ approach) > 0.03:
                    poke = True
            if dq > thr:                                     # RLBench JointCondition, checked every step
                success = True
                break
        final_theta = env.sigma * (env.d.qpos[env.hq] - env.q_closed)
        rows.append(dict(episode=ep["episode"], success=success, time_s=round(k * 0.05, 2), grasp=grasp, handle_touch=touch,
                         collision=collision, poke=poke, start_overlap=env.start_overlap,
                         q_init=round(q_init, 4), theta_init_deg=round(math.degrees(theta_init), 1),
                         theta_start_deg=round(math.degrees(theta_start), 1), theta_target_deg=round(math.degrees(target), 1),
                         final_theta_deg=round(math.degrees(final_theta), 1),
                         final_dq_deg=round(math.degrees(abs(env.d.qpos[env.hq] - q_init)), 1),
                         max_dq_deg=round(math.degrees(max_dq), 1), unlock_step=env.unlock_step,
                         wall_s=round(time.time() - t0, 2)))
        if video and ep is meta["episodes"][0] and env.frames:     # opening view of the task's first episode
            import imageio
            vdir = video_dir / "videos_ours"
            vdir.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(vdir / f"{task}_start.png", env.frames[0])
        if video and success and not video_saved:
            import imageio
            # Keep filming for video_tail_s after success so the final state is visible. The episode's row is
            # already recorded, and the next episode resets the scene, so this does not change any result.
            for _ in range(round(video_tail_s / (DT * DECIMATION))):
                obs = env.step(policy(torch.from_numpy(obs)[None], press=press)[0].numpy())
            vdir = video_dir / "videos_ours"
            vdir.mkdir(parents=True, exist_ok=True)
            imageio.mimwrite(vdir / f"{task}.mp4", env.frames, fps=20, codec="libx264", pixelformat="yuv420p",
                             macro_block_size=1)
            video_saved = True
    n = len(rows)
    summary = dict(group=group, instance=inst, direction=direction, success=sum(r["success"] for r in rows), n=n,
                   grasp=sum(r["grasp"] for r in rows), handle_touch=sum(r["handle_touch"] for r in rows),
                   collision=sum(r["collision"] for r in rows),
                   poke=sum(r["poke"] for r in rows), start_overlap=sum(r["start_overlap"] for r in rows),
                   success_condition=dict(joint=sj, rule="|q - q_init| > threshold, q_init = GemBench episode value",
                                          threshold_deg=meta["success"]["threshold_deg"]),
                   theta_star_rule=("theta_init + threshold + 5 deg, clipped to theta_max" if direction == "open"
                                    else "theta_init - threshold - 5 deg, floored at 0"),
                   theta_min_deg=round(math.degrees(env.theta_min), 1), theta_max_deg=round(math.degrees(env.theta_max), 1),
                   instance_root_offset_in_task_root_m=np.round(T_inst[:3, 3], 4).tolist())
    return summary, rows
