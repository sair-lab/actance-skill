"""The sliding skill's robot and controller in the MuJoCo CALVIN scene (sliding door).

The CALVIN Panda is replaced by the training Panda of scene/wooden_cabinet.xml (robosuite
model, torque motors, position-controlled gripper), attached at CALVIN's robot base
(-0.34, -0.46, 0.24). The robot is driven like the training environment: 20 Hz normalized absolute
joint targets, LIBERO JOINT_POSITION torques tau = M(q)(kp e - kd qdot) + qfrc_bias (kp=50,
kd=2*sqrt(50), actuator clipping) every physics substep (1/240 s here, 12 per policy step),
robosuite's gripper increment scaled to the substep length. The door handle = the centre of its
collision parts, the bar axis = their principal axis (in the slide body's frame). Runs in the training
environment; tools/calvin_slider_record.py turns the skill's end-effector actions into these joint targets.
"""

from __future__ import annotations

import json
import math
import pathlib

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CALVIN_XML = ROOT / "assets/calvin_mujoco/calvin_scene_D.xml"
UNIT_XML = ROOT / "scene/wooden_cabinet.xml"
ROBOT_BASE = (-0.34, -0.46, 0.24)
POLICY_DT = 0.05
KP = 50.0
KD = 2.0 * math.sqrt(KP)
JOINT_LIMIT_MARGIN = 0.035
HANDLE_PARTS = ("table_slide_link_slide_link_vhacd2_c1", "table_slide_link_slide_link_vhacd2_c2",
                "table_slide_link_slide_link_vhacd2_c3", "table_slide_link_slide_link_vhacd2_c4")
ROBOT_COLLISION = (2, 1 | 4 | 8)       # CALVIN scene "robot" collision group (see build_calvin_mjcf.py)
BLOCKS = ("block_red", "block_blue", "block_pink")
DOORS = {"base__slide": 0, "base__drawer": 1, "base__button": 2, "base__switch": 3}


def full_mass(m, d, dst) -> None:
    """Dense mass matrix; mj_fullM's arguments changed to (m, d, dst) in newer MuJoCo."""
    try:
        mujoco.mj_fullM(m, d, dst)
    except TypeError:
        mujoco.mj_fullM(m, dst, d.qM)


def build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(CALVIN_XML))
    spec.delete(spec.body("panda_link0"))
    for element in list(spec.actuators) + list(spec.equalities):
        spec.delete(element)
    unit = mujoco.MjSpec.from_file(str(UNIT_XML))
    base_dir = UNIT_XML.parent
    for asset in list(unit.meshes) + list(unit.textures):
        if asset.file and not pathlib.Path(asset.file).is_absolute():
            asset.file = str((base_dir / (unit.meshdir if hasattr(asset, "scale") else unit.texturedir)
                              / asset.file).resolve())
    robot = unit.body("robot0_base")
    robot.pos = [0, 0, 0]
    frame = spec.worldbody.add_frame()
    frame.pos = list(ROBOT_BASE)
    frame.attach_body(robot, "unit/", "")
    # Collision bits go into the spec BEFORE compiling: the compiler derives per-body masks (body_contype /
    # body_conaffinity) that the broad phase filters with. Rewriting geom bits on the compiled model left the
    # robot bodies at 1/1, which never pass the table's 4/10, so the robot went through the desk and the handle.
    for geom in spec.geoms:
        if (geom.name or "").startswith("unit/") and (geom.contype or geom.conaffinity):
            geom.contype, geom.conaffinity = ROBOT_COLLISION
    return spec.compile()


class ActanceCalvinEnv:
    def __init__(self):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        arm = [jid(f"unit/robot0_joint{i}") for i in range(1, 8)]
        fingers = [jid(f"unit/gripper0_finger_joint{i}") for i in (1, 2)]
        self.qpos_idx = np.array([m.jnt_qposadr[j] for j in arm + fingers])
        self.dof_idx = np.array([m.jnt_dofadr[j] for j in arm + fingers])
        act = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)  # noqa: E731
        self.arm_act = [act(f"unit/robot0_torq_j{i}") for i in range(1, 8)]
        self.finger_act = [act(f"unit/gripper0_gripper_finger_joint{i}") for i in (1, 2)]
        self.ctrl_low = m.actuator_ctrlrange[self.arm_act + self.finger_act, 0]
        self.ctrl_high = m.actuator_ctrlrange[self.arm_act + self.finger_act, 1]
        self.base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "unit/robot0_base")
        self.eef_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "unit/gripper0_eef")
        self.slide_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table_slide_link")
        self.door_qpos = {k: m.jnt_qposadr[jid(f"table_{k}")] for k in DOORS}
        self.slide_axis_local = m.jnt_axis[jid("table_base__slide")].copy()
        self.block_qpos = {b: m.jnt_qposadr[jid(b)] for b in BLOCKS}
        layout = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"]
        self.home = np.asarray(layout[:9])
        self.arm_low = m.jnt_range[arm, 0] + JOINT_LIMIT_MARGIN
        self.arm_high = m.jnt_range[arm, 1] - JOINT_LIMIT_MARGIN
        self.substeps = round(POLICY_DT / m.opt.timestep)
        self.gripper_increment = 0.01 * m.opt.timestep / 0.002
        self.gripper_bias = 0.5 * (self.ctrl_low[7:] + self.ctrl_high[7:])
        self.gripper_weight = 0.5 * (self.ctrl_high[7:] - self.ctrl_low[7:])
        self.full_mass = np.zeros((m.nv, m.nv))
        self._handle_frame()
        self.substep_hook = None    # optional callable run after every physics substep (wrench recording)

    def _handle_frame(self) -> None:
        """Handle centre and bar axis in the slide body frame from the handle's collision parts."""
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        body_pos, body_mat = d.xpos[self.slide_body], d.xmat[self.slide_body].reshape(3, 3)
        points = []
        # Collision geoms are unnamed; find them by their mesh.
        meshes = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, name) for name in HANDLE_PARTS]
        geoms = [int(np.flatnonzero((m.geom_dataid == mesh) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH))[0])
                 for mesh in meshes]
        for g, mesh in zip(geoms, meshes):
            v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            world = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            points.append((world - body_pos) @ body_mat)
        points = np.concatenate(points)
        self.handle_local = 0.5 * (points.min(0) + points.max(0))
        _, _, vt = np.linalg.svd(points - points.mean(0))
        self.bar_local = vt[0] / np.linalg.norm(vt[0])

    # ---------------------------------------------------------------- reset / state
    def reset(self, scene_obs, task: str) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        scene_obs = np.asarray(scene_obs, dtype=float)
        for k, i in DOORS.items():
            d.qpos[self.door_qpos[k]] = scene_obs[i]
        for j, b in enumerate(BLOCKS):
            pos, euler = scene_obs[6 + 6 * j:9 + 6 * j], scene_obs[9 + 6 * j:12 + 6 * j]
            quat = np.zeros(4)
            mujoco.mju_euler2Quat(quat, euler, "XYZ")
            d.qpos[self.block_qpos[b]:self.block_qpos[b] + 7] = [*pos, *quat]
        d.qpos[self.qpos_idx] = self.home
        d.ctrl[self.finger_act] = self.home[7:]
        self.sign = 1.0 if task == "move_slider_left" else -1.0
        self.gripper_state = np.zeros(2)
        mujoco.mj_forward(m, d)

    # ---------------------------------------------------------------- control
    def step(self, action: np.ndarray) -> None:
        m, d = self.model, self.data
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        arm, home = action[:7], self.home[:7]
        targets = home + np.where(arm >= 0.0, arm * (self.arm_high - home), arm * (home - self.arm_low))
        sign = float(np.sign(action[7]))
        arm_dof = self.dof_idx[:7]
        for _ in range(self.substeps):
            mujoco.mj_step1(m, d)
            self.gripper_state = np.clip(self.gripper_state + self.gripper_increment * sign * np.array([-1.0, 1.0]),
                                         -1.0, 1.0)
            desired = KP * (targets - d.qpos[self.qpos_idx[:7]]) - KD * d.qvel[arm_dof]
            full_mass(m, d, self.full_mass)
            torque = self.full_mass[np.ix_(arm_dof, arm_dof)] @ desired + d.qfrc_bias[arm_dof]
            d.ctrl[self.arm_act] = np.clip(torque, self.ctrl_low[:7], self.ctrl_high[:7])
            d.ctrl[self.finger_act] = np.clip(self.gripper_bias + self.gripper_weight * self.gripper_state,
                                              self.ctrl_low[7:], self.ctrl_high[7:])
            mujoco.mj_step2(m, d)
            if self.substep_hook is not None:
                self.substep_hook()
        mujoco.mj_forward(m, d)
