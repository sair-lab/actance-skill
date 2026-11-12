"""Handle wrench sensor and episode recorder for the MuJoCo CALVIN sliding door.

Works with any MuJoCo CALVIN environment that calls a substep_hook after every physics substep (the sliding skill's:
sim/calvin/actance_calvin_env.py).

Sensor: every physics substep, the contact forces on the door handle's collision parts
(table_slide_link vhacd2_c1..c4) are summed with mj_contactForce into a net force F and a
torque T about the handle centre (centre of the parts' bounding box), in world axes, then
averaged over the substeps of each policy step (handle_wrench). door_wrench is the same over
all the door body's collision geoms (panel + handle), for policies that push the panel. World axes here: x along the slide (the door
moves along world x; move_slider_left = world -x), y horizontal into the cabinet, z up.

Recorder: <out>/<timestamp>_<stem>/episode.yaml (same layout as tools/libero_episode_recorder.py:
meta, outcome, initial state, per-step trajectory incl. handle_wrench) and frontview.mp4
(CALVIN static camera, with the door wrench drawn as force (green, 1 cm/N) and torque
(blue, 20 cm/Nm) arrows at the handle centre). State rows: steps+1 (row 0 = start); actions: steps rows.
"""

from __future__ import annotations

import pathlib
import time

import mujoco
import numpy as np
import yaml

HANDLE_PARTS = tuple(f"table_slide_link_slide_link_vhacd2_c{i}" for i in (1, 2, 3, 4))
SLIDE_JOINT = "table_base__slide"
FORCE_M_PER_N, TORQUE_M_PER_NM, ARROW_MAX_M = 0.01, 0.2, 0.3
AXES_NOTE = ("World axes: x along the slide (move_slider_left moves the door toward -x), y horizontal "
             "into the cabinet, z up.")
AXIS_LABELS = ["along slide (x)", "into cabinet (y)", "vertical (z)",
               "about slide axis", "about y", "about vertical"]


def _round(values) -> list:
    return [float(f"{v:.6g}") for v in np.asarray(values, dtype=np.float64).ravel()]


class SlideHandleSensor:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table_slide_link")
        meshes = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, n) for n in HANDLE_PARTS]
        self.geoms = np.array([int(np.flatnonzero((model.geom_dataid == mesh) &
                                                  (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))[0]) for mesh in meshes])
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, SLIDE_JOINT)
        self.qpos, self.dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        mujoco.mj_forward(model, data)
        pos, rot = data.xpos[self.body], data.xmat[self.body].reshape(3, 3)
        points = []
        for g, mesh in zip(self.geoms, meshes):
            v = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            points.append((v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - pos) @ rot)
        points = np.concatenate(points)
        self.center_local = 0.5 * (points.min(0) + points.max(0))
        self.door_geoms = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] == self.body
                                    and (model.geom_contype[g] or model.geom_conaffinity[g])])
        self._force6 = np.zeros(6)
        self.wrench, self.contacts = np.zeros(6), 0
        self.door_wrench, self.door_contacts = np.zeros(6), 0
        self.begin_step()

    def center(self) -> np.ndarray:
        return self.d.xpos[self.body] + self.d.xmat[self.body].reshape(3, 3) @ self.center_local

    def door(self) -> float:
        return float(self.d.qpos[self.qpos])

    def door_velocity(self) -> float:
        return float(self.d.qvel[self.dof])

    def wrench_now(self) -> tuple[np.ndarray, int, np.ndarray, int]:
        """(handle wrench, handle contacts, door wrench, door contacts), torques about the handle centre."""
        m, d = self.m, self.d
        handle, door, n_handle, n_door = np.zeros(6), np.zeros(6), 0, 0
        if d.ncon == 0:
            return handle, 0, door, 0
        on1 = np.isin(d.contact.geom1[:d.ncon], self.door_geoms)
        on2 = np.isin(d.contact.geom2[:d.ncon], self.door_geoms)
        centre = self.center()
        for i in np.flatnonzero(on1 ^ on2):
            contact = d.contact[i]
            if contact.efc_address < 0:
                continue
            # Force of geom1 on geom2 in the contact frame; negate when the door is geom1.
            mujoco.mj_contactForce(m, d, i, self._force6)
            frame = contact.frame.reshape(3, 3)
            sign = -1.0 if on1[i] else 1.0
            force = sign * frame.T @ self._force6[:3]
            wrench = np.concatenate([force, np.cross(contact.pos - centre, force) + sign * frame.T @ self._force6[3:]])
            door += wrench
            n_door += 1
            if (contact.geom1 if on1[i] else contact.geom2) in self.geoms:
                handle += wrench
                n_handle += 1
        return handle, n_handle, door, n_door

    def begin_step(self) -> None:
        self._sum, self._n, self._max_contacts = np.zeros(6), 0, 0
        self._door_sum, self._door_max = np.zeros(6), 0

    def after_substep(self) -> None:
        handle, n_handle, door, n_door = self.wrench_now()
        self._sum += handle
        self._door_sum += door
        self._n += 1
        self._max_contacts = max(self._max_contacts, n_handle)
        self._door_max = max(self._door_max, n_door)

    def end_step(self) -> None:
        self.wrench = self._sum / max(self._n, 1)
        self.contacts = self._max_contacts
        self.door_wrench = self._door_sum / max(self._n, 1)
        self.door_contacts = self._door_max


class CalvinRecorder:
    def __init__(self, out_dir: pathlib.Path, stem: str, model, data, sensor: SlideHandleSensor, meta: dict,
                 robot_qpos, robot_dof, eef_body: str, action_names: list[str], policy_dt: float, sign: float,
                 size: int = 480):
        self.dir = pathlib.Path(out_dir) / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{stem}"
        self.dir.mkdir(parents=True)
        self.m, self.d, self.sensor, self.meta = model, data, sensor, meta
        self.robot_qpos, self.robot_dof = np.asarray(robot_qpos), np.asarray(robot_dof)
        self.eef = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, eef_body)
        self.action_names, self.dt, self.sign = action_names, policy_dt, sign
        self.door_start = sensor.door()
        self.initial = {"qpos": _round(data.qpos), "qvel": _round(data.qvel)}
        self.rows = {k: [] for k in ("time_s", "joint_qpos", "joint_qvel", "eef_pos", "eef_quat_wxyz", "door_qpos",
                                     "opening_m", "opening_velocity_mps", "handle_pos", "handle_wrench",
                                     "handle_contacts", "door_wrench", "door_contacts", "world_qpos", "world_qvel")}
        self.actions: list[list[float]] = []
        self.renderer = mujoco.Renderer(model, size, size)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[0] = 0             # robosuite collision meshes (CALVIN's are group 3)
        self.close = mujoco.MjvCamera()
        self.close.lookat[:] = sensor.center()
        self.close.distance, self.close.azimuth, self.close.elevation = 0.9, 110, -18
        import imageio.v2 as imageio
        self.video = imageio.get_writer(str(self.dir / "frontview.mp4"), fps=round(1 / policy_dt), codec="libx264",
                                        pixelformat="yuv420p", macro_block_size=1)
        self._record(0)

    @property
    def steps(self) -> int:
        return len(self.actions)

    def _arrows(self, scene) -> None:
        origin = self.sensor.center()
        # Whole-door wrench (panel + handle) at the handle centre.
        for vector, scale, rgba in ((self.sensor.door_wrench[:3], FORCE_M_PER_N, (0.1, 0.85, 0.1, 1)),
                                    (self.sensor.door_wrench[3:], TORQUE_M_PER_NM, (0.15, 0.35, 1.0, 1))):
            norm = float(np.linalg.norm(vector))
            if norm < 1e-6 or scene.ngeom >= scene.maxgeom:
                continue
            end = origin + vector / norm * min(norm * scale, ARROW_MAX_M)
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.asarray(rgba, dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.005, origin, end)
            scene.ngeom += 1

    def _frame(self) -> np.ndarray:
        """CALVIN's static (front) camera with the door wrench arrows at the handle centre."""
        r = self.renderer
        r.update_scene(self.d, camera="static", scene_option=self.option)
        self._arrows(r.scene)
        return r.render().copy()

    def _record(self, step: int) -> None:
        d, s, r = self.d, self.sensor, self.rows
        r["time_s"].append(round(step * self.dt, 4))
        r["joint_qpos"].append(_round(d.qpos[self.robot_qpos]))
        r["joint_qvel"].append(_round(d.qvel[self.robot_dof]))
        r["eef_pos"].append(_round(d.xpos[self.eef]))
        r["eef_quat_wxyz"].append(_round(d.xquat[self.eef]))
        r["door_qpos"].append(_round([s.door()])[0])
        r["opening_m"].append(_round([self.sign * (s.door() - self.door_start)])[0])
        r["opening_velocity_mps"].append(_round([self.sign * s.door_velocity()])[0])
        r["handle_pos"].append(_round(s.center()))
        r["handle_wrench"].append(_round(s.wrench if step else np.zeros(6)))
        r["handle_contacts"].append(int(s.contacts if step else 0))
        r["door_wrench"].append(_round(s.door_wrench if step else np.zeros(6)))
        r["door_contacts"].append(int(s.door_contacts if step else 0))
        r["world_qpos"].append(_round(d.qpos))
        r["world_qvel"].append(_round(d.qvel))
        self.video.append_data(self._frame())

    def record(self, action) -> None:
        self.actions.append(_round(action))
        self._record(self.steps)

    def finish(self, outcome: dict) -> pathlib.Path:
        # No held frames: frontview.mp4 has exactly one frame per trajectory row, so it stays frame-aligned
        # with the per-step trajectories (e.g. for a wrench plot video).
        self.video.close()
        self.renderer.close()
        wrench = np.asarray(self.rows["handle_wrench"][1:]).reshape(-1, 6)
        contact = np.asarray(self.rows["handle_contacts"][1:]) > 0
        summary = {"steps": self.steps, "duration_s": round(self.steps * self.dt, 3),
                   "final_opening_m": self.rows["opening_m"][-1], "handle_contact_steps": int(contact.sum())}
        if len(wrench):
            peak = int(np.linalg.norm(wrench[:, :3], axis=1).argmax())
            summary.update(peak_force_N=_round([np.linalg.norm(wrench[peak, :3])])[0], peak_force_step=peak + 1)
        if contact.any():
            summary["mean_wrench_in_contact"] = _round(wrench[contact].mean(0))
        door = np.asarray(self.rows["door_wrench"][1:]).reshape(-1, 6)
        door_contact = np.asarray(self.rows["door_contacts"][1:]) > 0
        summary["door_contact_steps"] = int(door_contact.sum())
        if len(door):
            peak = int(np.linalg.norm(door[:, :3], axis=1).argmax())
            summary.update(door_peak_force_N=_round([np.linalg.norm(door[peak, :3])])[0], door_peak_force_step=peak + 1)
        if door_contact.any():
            summary["door_mean_wrench_in_contact"] = _round(door[door_contact].mean(0))
        document = {
            "meta": {**self.meta,
                     "frames": {"world": "MuJoCo CALVIN scene D world", "handle_wrench":
                                "[Fx, Fy, Fz, Tx, Ty, Tz] in N / Nm, world axes, net contact wrench on the handle "
                                "collision parts, torque about the handle centre, averaged over the physics "
                                "substeps of each policy step", "door_wrench": "same, over all the door body's "
                                "collision geoms (panel + handle), torque about the handle centre",
                                "axes_note": AXES_NOTE, "axis_labels": AXIS_LABELS},
                     "timing": {"policy_dt_s": self.dt, "physics_dt_s": float(self.m.opt.timestep)},
                     "rows": "state arrays have steps+1 rows (row 0 = start); actions[k] applies from row k to k+1",
                     "action_names": self.action_names, "video": "frontview.mp4"},
            "outcome": {**outcome, **summary},
            "initial_state": self.initial,
            "trajectory": {**self.rows, "actions": self.actions},
        }
        path = self.dir / "episode.yaml"
        with path.open("w") as f:
            yaml.safe_dump(document, f, sort_keys=False, default_flow_style=None, width=1_000_000)
        return path
