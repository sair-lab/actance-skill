"""Handle wrench sensor and per-episode recording (YAML + frontview MP4) for LIBERO scenes.

Used by tools/libero_drawer_gui.py (the sliding skill on a LIBERO drawer); other LIBERO policies can record with it in
the same format.

Handle sensor: every physics substep, the contact forces acting on the selected
handle's collision geoms (bar + two posts) are summed with mj_contactForce into a
net force F and a torque T about the bar center, in LIBERO world coordinates, and
averaged over the substeps of each 20 Hz policy step.

Episode directory <record_dir>/<timestamp>_<suite>_t<task>_i<init>/:
  episode.yaml    meta, outcome, full initial sim state and per-step trajectories
  frontview.mp4   the LIBERO "frontview" camera at the policy rate
State arrays have N+1 rows (row 0 = start, row k = after policy step k); action
arrays have N rows (action k is applied from row k to row k+1).
"""

from __future__ import annotations

import pathlib
import time

import mujoco
import numpy as np
import yaml

DRAWERS = ("top", "middle", "bottom")
# Handle collision geoms of the top/middle/bottom drawers: bar first, then its two posts.
HANDLE_GEOMS = (("g18", "g19", "g20"), ("g29", "g30", "g31"), ("g40", "g41", "g42"))
FORCE_ARROW_M_PER_N = 0.01
TORQUE_ARROW_M_PER_NM = 0.2
ARROW_MAX_M = 0.3
VIDEO_CAMERA = "frontview"
VIDEO_SIZE = (480, 640)          # height, width (LIBERO's offscreen buffer is 640 x 480)


class HandleSensor:
    """6-axis contact wrench on one cabinet handle plus the cabinet's drawer state."""

    def __init__(self, model, data, cabinet: str = "wooden_cabinet", drawer: int = 0):
        self.m, self.d = model, data
        name = lambda kind, n: mujoco.mj_name2id(model, kind, n)  # noqa: E731
        self.cabinet_id = name(mujoco.mjtObj.mjOBJ_BODY, f"{cabinet}_1_base")
        self.handle_sets = [np.array([name(mujoco.mjtObj.mjOBJ_GEOM, f"{cabinet}_1_{g}") for g in geoms])
                            for geoms in HANDLE_GEOMS]
        self.handle_ids = [int(geoms[0]) for geoms in self.handle_sets]
        joints = [name(mujoco.mjtObj.mjOBJ_JOINT, f"{cabinet}_1_{level}_level") for level in DRAWERS]
        if min([self.cabinet_id, *np.concatenate(self.handle_sets), *joints]) < 0:
            raise KeyError(f"scene has no {cabinet}_1 with the expected handles and drawers")
        for geoms, joint in zip(self.handle_sets, joints):
            if not (model.geom_bodyid[geoms] == model.jnt_bodyid[joint]).all():
                raise KeyError("handle geoms do not belong to their drawer body")
        self.drawer_qpos = np.array([int(model.jnt_qposadr[j]) for j in joints])
        self.drawer_dof = np.array([int(model.jnt_dofadr[j]) for j in joints])
        # Closed drawers sit at qpos 0; the opening limit is the negative joint range.
        self.opening_max = [-float(model.jnt_range[j, 0]) for j in joints]
        self.drawer = drawer
        self._force6 = np.zeros(6)
        self.begin_step()
        self.wrench, self.contacts = np.zeros(6), 0

    def opening(self, drawer: int | None = None) -> float:
        drawer = self.drawer if drawer is None else drawer
        return float(np.clip(-self.d.qpos[self.drawer_qpos[drawer]], 0.0, self.opening_max[drawer])) + 0.0

    def opening_velocity(self, drawer: int | None = None) -> float:
        return -float(self.d.qvel[self.drawer_dof[self.drawer if drawer is None else drawer]])

    def open_direction(self) -> np.ndarray:
        return self.d.xmat[self.cabinet_id].reshape(3, 3) @ np.array([0.0, -1.0, 0.0])

    def handle_center(self) -> np.ndarray:
        return self.d.geom_xpos[self.handle_ids[self.drawer]].copy()

    def wrench_now(self) -> tuple[np.ndarray, int]:
        """Net contact force and torque about the bar center on the selected handle (world, 6), contact count."""
        m, d = self.m, self.d
        geoms = self.handle_sets[self.drawer]
        center = d.geom_xpos[geoms[0]]
        wrench, count = np.zeros(6), 0
        if d.ncon == 0:
            return wrench, count
        on1 = np.isin(d.contact.geom1[:d.ncon], geoms)
        on2 = np.isin(d.contact.geom2[:d.ncon], geoms)
        for i in np.flatnonzero(on1 ^ on2):
            contact = d.contact[i]
            if contact.efc_address < 0:
                continue
            # mj_contactForce gives the force of geom1 on geom2 in the contact frame
            # (rows of frame = normal, tangents); negate when the handle is geom1.
            mujoco.mj_contactForce(m, d, i, self._force6)
            frame = contact.frame.reshape(3, 3)
            sign = -1.0 if on1[i] else 1.0
            force = sign * frame.T @ self._force6[:3]
            wrench[:3] += force
            wrench[3:] += np.cross(contact.pos - center, force) + sign * frame.T @ self._force6[3:]
            count += 1
        return wrench, count

    def begin_step(self) -> None:
        self._sum, self._substeps, self._contacts = np.zeros(6), 0, 0

    def after_substep(self) -> None:
        """Call right after each mj_step: its contacts and constraint forces are current."""
        wrench, count = self.wrench_now()
        self._sum += wrench
        self._substeps += 1
        self._contacts = max(self._contacts, count)

    def end_step(self) -> None:
        self.wrench = self._sum / max(self._substeps, 1)
        self.contacts = self._contacts

    def format(self, step: int) -> str:
        w = self.wrench
        return (f"step={step:03d} opening={self.opening() * 100:5.1f} cm  "
                f"F=({w[0]:+7.2f}, {w[1]:+7.2f}, {w[2]:+7.2f}) N  "
                f"T=({w[3]:+6.3f}, {w[4]:+6.3f}, {w[5]:+6.3f}) Nm  contacts={self.contacts}")

    def draw(self, scene) -> None:
        """Force (green, 1 cm/N) and torque (blue, 20 cm/Nm) arrows from the bar center."""
        scene.ngeom = 0
        origin = self.handle_center()
        for vector, scale, rgba in ((self.wrench[:3], FORCE_ARROW_M_PER_N, (0.1, 0.85, 0.1, 1.0)),
                                    (self.wrench[3:], TORQUE_ARROW_M_PER_NM, (0.15, 0.35, 1.0, 1.0))):
            norm = float(np.linalg.norm(vector))
            if norm < 1e-6 or scene.ngeom >= scene.maxgeom:
                continue
            end = origin + vector / norm * min(norm * scale, ARROW_MAX_M)
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.asarray(rgba, dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.004, origin, end)
            scene.ngeom += 1


def _round(values) -> list:
    return [float(f"{v:.6g}") for v in np.asarray(values, dtype=np.float64).ravel()]


def _qpos_layout(model) -> dict:
    """Joint name -> [qpos start, qpos size, dof start, dof size] for the world state rows."""
    sizes = {mujoco.mjtJoint.mjJNT_FREE: (7, 6), mujoco.mjtJoint.mjJNT_BALL: (4, 3),
             mujoco.mjtJoint.mjJNT_SLIDE: (1, 1), mujoco.mjtJoint.mjJNT_HINGE: (1, 1)}
    layout = {}
    for j in range(model.njnt):
        nq, nv = sizes[mujoco.mjtJoint(model.jnt_type[j])]
        layout[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"] = [
            int(model.jnt_qposadr[j]), nq, int(model.jnt_dofadr[j]), nv]
    return layout


class EpisodeRecorder:
    """Records one episode; call record() after every policy step and finish() once."""

    def __init__(self, record_dir: pathlib.Path, stem: str, env, sensor: HandleSensor, meta: dict,
                 action_names: list[str], video: bool = True):
        import imageio.v2 as imageio

        self.dir = pathlib.Path(record_dir) / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{stem}"
        suffix = 1
        while self.dir.exists():
            self.dir = self.dir.with_name(f"{self.dir.name.rsplit('__', 1)[0]}__{suffix}")
            suffix += 1
        self.dir.mkdir(parents=True)
        self.env, self.sensor = env, sensor
        self.m, self.d = sensor.m, sensor.d
        self.meta, self.action_names = meta, action_names
        self.eef_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        self.initial_state = _round(env.sim.get_state().flatten())
        self.rows: dict[str, list] = {key: [] for key in (
            "time_s", "joint_qpos", "joint_qvel", "eef_pos", "eef_quat_wxyz", "drawer_qpos",
            "opening_m", "opening_velocity_mps", "handle_pos", "handle_wrench", "handle_contacts",
            "world_qpos", "world_qvel")}
        self.actions: list[list[float]] = []
        self.events: list[dict] = []
        self.video = None
        if video:
            # robosuite's own offscreen context (visual meshes only): a second GL context
            # next to it fails under GLX, so the env must be built with has_offscreen_renderer.
            if getattr(env.sim, "_render_context_offscreen", None) is None:
                raise RuntimeError("video needs a LIBERO env created with has_offscreen_renderer=True")
            self.video_size = (min(VIDEO_SIZE[0], self.m.vis.global_.offheight),
                               min(VIDEO_SIZE[1], self.m.vis.global_.offwidth))
            self.video = imageio.get_writer(str(self.dir / f"{VIDEO_CAMERA}.mp4"), fps=20, codec="libx264",
                                            pixelformat="yuv420p", macro_block_size=1)
        self._record_state(0)

    @property
    def steps(self) -> int:
        return len(self.actions)

    def _record_state(self, step: int) -> None:
        d, s, r = self.d, self.sensor, self.rows
        r["time_s"].append(round(step * 0.05, 4))
        r["joint_qpos"].append(_round(d.qpos[:9]))
        r["joint_qvel"].append(_round(d.qvel[:9]))
        r["eef_pos"].append(_round(d.xpos[self.eef_id]))
        r["eef_quat_wxyz"].append(_round(d.xquat[self.eef_id]))
        r["drawer_qpos"].append(_round(d.qpos[s.drawer_qpos]))
        r["opening_m"].append(_round([s.opening()])[0])
        r["opening_velocity_mps"].append(_round([s.opening_velocity()])[0])
        r["handle_pos"].append(_round(s.handle_center()))
        r["handle_wrench"].append(_round(s.wrench if step else np.zeros(6)))
        r["handle_contacts"].append(int(s.contacts if step else 0))
        r["world_qpos"].append(_round(d.qpos))
        r["world_qvel"].append(_round(d.qvel))
        if self.video is not None:
            height, width = self.video_size
            frame = self.env.sim.render(width=width, height=height, camera_name=VIDEO_CAMERA)
            self.video.append_data(np.ascontiguousarray(frame[::-1]))   # OpenGL rows are bottom-up

    def record(self, action) -> None:
        """Log the action just applied and the resulting state (after sensor.end_step)."""
        self.actions.append(_round(action))
        self._record_state(self.steps)

    def event(self, **fields) -> None:
        self.events.append({"step": self.steps, **fields})

    def finish(self, outcome: dict) -> pathlib.Path:
        if self.video is not None:
            self.video.close()
            self.video = None
        m = self.m
        wrench = np.asarray(self.rows["handle_wrench"][1:]).reshape(-1, 6)
        contact = np.asarray(self.rows["handle_contacts"][1:]) > 0
        summary = {"steps": self.steps, "duration_s": round(self.steps * 0.05, 3),
                   "final_opening_m": self.rows["opening_m"][-1],
                   "max_opening_m": max(self.rows["opening_m"]),
                   "handle_contact_steps": int(contact.sum())}
        if len(wrench):
            peak = int(np.linalg.norm(wrench[:, :3], axis=1).argmax())
            summary["peak_force_N"] = _round([np.linalg.norm(wrench[peak, :3])])[0]
            summary["peak_force_step"] = peak + 1
        if contact.any():
            summary["mean_wrench_in_contact"] = _round(wrench[contact].mean(0))
            summary["mean_pull_along_opening_N"] = _round([(wrench[contact, :3] @ self.sensor.open_direction()).mean()])[0]
        document = {
            "meta": {
                **self.meta,
                "drawer": DRAWERS[self.sensor.drawer],
                "frames": {
                    "world": "LIBERO world (robot base at (-0.66, 0, 0.912), identity orientation)",
                    "handle_wrench": "[Fx, Fy, Fz, Tx, Ty, Tz] in N / Nm, world axes, net contact wrench on "
                                     "the handle collision geoms (bar + posts), torque about the bar center, "
                                     "averaged over the physics substeps of each policy step",
                    "open_direction_world": _round(self.sensor.open_direction()),
                },
                "timing": {"policy_dt_s": 0.05, "physics_dt_s": float(m.opt.timestep),
                           "substeps": round(0.05 / m.opt.timestep)},
                "rows": "state arrays have steps+1 rows (row 0 = start, row k = after step k); "
                        "actions[k] is applied from row k to row k+1",
                "joint_names": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(9)],
                "drawer_joints": [f"wooden_cabinet_1_{level}_level" for level in DRAWERS],
                "world_qpos_layout": _qpos_layout(m),
                "action_names": self.action_names,
                "video": f"{VIDEO_CAMERA}.mp4" if hasattr(self, "video_size") else None,
            },
            "outcome": {**outcome, **summary},
            "events": self.events,
            "initial_sim_state": self.initial_state,
            "trajectory": {**self.rows, "actions": self.actions},
        }
        path = self.dir / "episode.yaml"
        with path.open("w") as f:
            yaml.safe_dump(document, f, sort_keys=False, default_flow_style=None, width=1_000_000,
                           allow_unicode=True)
        return path
