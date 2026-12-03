#!/usr/bin/env python
"""Record one CALVIN sliding-door episode (MuJoCo port of scene D) of the sliding skill with the handle wrench sensor.

--policy actance: a slide57 checkpoint on the training Panda and controller (sim/calvin/actance_calvin_env.py), with
the skill's observation and end-effector action executor (CalvinSlide below); commanded s* = s0 +- 0.165 m (clamped to
the joint range). Run with ../.venv/bin/python.

After success the policy keeps running (still recorded) until the door has had no
contact for --release-quiet-s (the wrench is back to zero), at most --release-tail-s longer.

The initial state is assets/calvin_mujoco/initial_states/<task>_<i>.npz (CALVIN's evaluation initial conditions,
recorded in its PyBullet simulator). The episode stops at success (door moved 0.14 m, the LIBERO evaluation's opening threshold) or --max-steps.
Output: <out>/<timestamp>_<task>_i<i>/episode.yaml + frontview.mp4 (see sim/calvin/calvin_recording.py).
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import warnings

import mujoco
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim/calvin")]
from actance_calvin_env import KD, KP, ActanceCalvinEnv  # noqa: E402
from calvin_recording import CalvinRecorder, SlideHandleSensor  # noqa: E402
from slide_rl.actor import load_actor, policy  # noqa: E402
from slide_rl.ee_control import ee_joint_step  # noqa: E402

STATES = ROOT / "assets/calvin_mujoco/initial_states"
TASKS = ("move_slider_left", "move_slider_right")
CALVIN_SUCCESS_M = 0.14          # success: the door moved 0.14 m the task's way (as LIBERO's > 14 cm)
CALVIN_COMMAND_M = 0.165         # commanded travel s* - s0


class CalvinSlide:
    """ActanceCalvinEnv + the slide57 observation and the end-effector action executor for CALVIN's sliding door:
    handle = centre of the handle collision parts, bar = their principal axis, approach normal = slide body +z,
    +s = the joint axis, L = 0.28 m; push-to-the-end flag 0."""

    def __init__(self):
        self.env = e = ActanceCalvinEnv()
        m = e.model
        self.lead = KD / KP
        self.pads = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"unit/gripper0_finger{i}_pad_collision") for i in (1, 2)]
        if min(self.pads) < 0:
            raise KeyError("pad geoms not found")
        self.low, self.high = torch.tensor(e.arm_low, dtype=torch.float32), torch.tensor(e.arm_high, dtype=torch.float32)
        self.home = torch.tensor(e.home[:7], dtype=torch.float32)
        joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "table_base__slide")
        self.body, self.handle_local, self.bar_local = e.slide_body, e.handle_local, e.bar_local
        self.axis_local, self.normal_local, self.travel = e.slide_axis_local, np.array([0.0, 0.0, 1.0]), 0.28
        self.qadr, self.dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        self.range = m.jnt_range[joint].copy()

    def tcp(self):
        d = self.env.data
        return 0.5 * (d.geom_xpos[self.pads[0]] + d.geom_xpos[self.pads[1]])

    def s(self) -> float:
        return float(self.env.data.qpos[self.qadr])

    def reset(self, scene_obs, task):
        e = self.env
        scene_obs = np.array(scene_obs, dtype=float)
        e.reset(scene_obs, task)
        self.s0 = self.s()
        self.press = 0.0
        self.sign = e.sign
        self.target = float(np.clip(self.s0 + self.sign * CALVIN_COMMAND_M, *self.range))
        self.prev_tcp = self.tcp()
        self.tcp_vel = np.zeros(3)
        self.prev = np.zeros(8)

    def frame(self):
        """handle, approach normal, +s axis, bar (world)."""
        d = self.env.data
        rot = d.xmat[self.body].reshape(3, 3)
        return (d.xpos[self.body] + rot @ self.handle_local, rot @ self.normal_local, rot @ self.axis_local,
                rot @ self.bar_local)

    def features(self):
        """The slide57 observation (1, 57)."""
        e, d = self.env, self.env.data
        handle, normal, axis, bar = self.frame()
        eef_rot = d.xmat[e.eef_id].reshape(3, 3)
        to_base, to_eef = d.xmat[e.base_id].reshape(3, 3).T, eef_rot.T
        q, qd = d.qpos[e.qpos_idx], d.qvel[e.dof_idx]
        if bar @ eef_rot[:, 1] < 0:                           # gripper sign rule of the training environment
            bar = -bar
        dirs = (handle - self.tcp(), normal, axis, bar)
        qn = 2 * (q[:7] - e.arm_low) / (e.arm_high - e.arm_low) - 1
        prev = self.prev
        x = np.concatenate([qn, qd[:7], [q[7] - q[8], qd[7] - qd[8]], to_base @ self.tcp_vel,
                            *[to_base @ v for v in dirs], *[to_eef @ v for v in dirs],
                            [self.s(), self.target, self.travel, d.qvel[self.dof]], prev, [e.gripper_state[1]]])
        x = np.concatenate([x, [self.press]])
        return torch.tensor(x, dtype=torch.float32)[None]

    def step(self, a: np.ndarray):
        """End-effector action -> joint target q + step (slide_rl/ee_control.ee_joint_step, the training executor) ->
        the env's normalized joint-target action."""
        e, d, m = self.env, self.env.data, self.env.model
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, self.tcp(), e.eef_id)
        arm = e.dof_idx[:7]
        to_base = d.xmat[e.base_id].reshape(3, 3).T              # twist in the robot-base frame
        jac = torch.tensor(np.concatenate([to_base @ jp[:, arm], to_base @ jr[:, arm]]), dtype=torch.float32)[None]
        q = torch.tensor(d.qpos[e.qpos_idx[:7]], dtype=torch.float32)[None]
        step = ee_joint_step(jac, torch.tensor(a, dtype=torch.float32)[None], q, self.low, self.high, self.lead)
        t = (q + step).clamp(self.low, self.high)[0]
        arm_action = torch.where(t >= self.home, (t - self.home) / (self.high - self.home),
                                 (t - self.home) / (self.home - self.low)).clamp(-1, 1).numpy()
        self.prev = np.clip(a, -1, 1)
        e.step(np.concatenate([arm_action, a[7:8]]))
        tcp = self.tcp()
        self.tcp_vel = (tcp - self.prev_tcp) / 0.05
        self.prev_tcp = tcp


def slide57_setup(args, checkpoint, device, scene_obs, sign, stem):
    """The sliding skill on the CALVIN sliding door: its observation, policy and executor, and the recorder."""
    actor = load_actor(checkpoint, device)
    layout = "slide57"
    sim = CalvinSlide()
    sim.reset(scene_obs, args.task)
    env = sim.env
    sensor = SlideHandleSensor(env.model, env.data)
    env.substep_hook = sensor.after_substep
    meta = {"policy": "actance", "checkpoint": str(checkpoint), "title":
            f"actance ({checkpoint.stem}, {layout}) — CALVIN D (MuJoCo), {args.task}, init {args.init}, "
            f"target s* = {sim.target:.3f} m",
            "suite": "calvin_D_mujoco", "task": args.task, "init_state": args.init, "observation_layout": layout,
            "command": {"target_s_m": sim.target, "start_s_m": sim.s0},
            "controller": "end-effector velocity (base frame) -> slide_rl/ee_control.ee_joint_step -> joint targets -> "
                          "LIBERO JOINT_POSITION, kp=50, kd=2*sqrt(50), 20 Hz, 12 x 1/240 s substeps"}
    recorder = CalvinRecorder(args.out, stem, env.model, env.data, sensor, meta, env.qpos_idx, env.dof_idx,
                              "unit/gripper0_eef", ["tcp_vx", "tcp_vy", "tcp_vz", "wx", "wy", "wz", "null_space",
                                                    "gripper"], 0.05, sign)

    def act(obs) -> np.ndarray:
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1)).to(device)
            return policy(actor, x).nan_to_num(0.0).clamp(-1, 1)[0].cpu().numpy()

    def step(action=None) -> None:
        """One policy step (or the given action)."""
        if action is None:
            action = act(sim.features()[0].numpy())
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        sensor.begin_step()
        sim.step(action)
        sensor.end_step()
        recorder.record(action)

    step.act, step.observe = act, (lambda: sim.features()[0].numpy())
    return step, env, recorder, sensor


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=("actance",), required=True)
    p.add_argument("--checkpoint", type=pathlib.Path, required=True, help="slide57 actor")
    p.add_argument("--task", choices=TASKS, default="move_slider_left")
    p.add_argument("--init", type=int, default=0, help="Index of the initial state file.")
    p.add_argument("--max-steps", type=int, default=None, help="Default 400 (20 Hz).")
    p.add_argument("--release-tail-s", type=float, default=5.0, help="Max recording after success; 0 stops at success.")
    p.add_argument("--release-quiet-s", type=float, default=0.5, help="Door contact-free time that ends the episode.")
    p.add_argument("--terminate", action="store_true",
                   help="The skill stops at its goal, then the gripper opens and the hand backs off "
                        "(tools/actance_release.py); replaces the release tail.")
    p.add_argument("--backoff-cm", type=float, default=5.0, help="Back-off distance after --terminate.")
    p.add_argument("--device", default=None, help="Torch device (default cuda if available).")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    warnings.filterwarnings("ignore", message="Attach conflict")
    start = np.load(STATES / f"{args.task}_{args.init}.npz")
    scene_obs = start["scene_obs"][0]
    sign = 1.0 if args.task == "move_slider_left" else -1.0
    stem = f"{args.task}_i{args.init}"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    step, env, recorder, sensor = slide57_setup(args, args.checkpoint, device, scene_obs, sign, stem)
    steps, dt = args.max_steps or 400, 0.05

    done, success_step, released_step, quiet = False, None, None, 0
    extra = {}
    if args.terminate:   # the skill until it ends at its goal, then the scripted release (tools/actance_release.py)
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from actance_release import ActanceRelease
        release = ActanceRelease(backoff_m=args.backoff_cm / 100)
        while recorder.steps < steps + round(5.0 / dt):
            action = (release.act(step.observe(), step.act)
                      if recorder.steps < steps or release.phase != "skill" else None)
            if action is None:
                break
            step(action)
            if not done and sign * (sensor.door() - recorder.door_start) >= CALVIN_SUCCESS_M:
                done, success_step = True, recorder.steps
            if release.phase != "skill" and released_step is None and sensor.door_contacts == 0:
                released_step = recorder.steps
        extra = {"skill_end_step": release.terminated_step, "release_routine": release.describe(),
                 "release_phase": release.phase}
    for _ in range(0 if args.terminate else steps):
        step()
        if sign * (sensor.door() - recorder.door_start) >= CALVIN_SUCCESS_M:
            done, success_step = True, recorder.steps
            break
    # Keep recording until the hand has let go of the door, so the wrench returns to zero.
    if done and args.release_tail_s > 0 and not args.terminate:
        quiet_steps = round(args.release_quiet_s / dt)
        for _ in range(round(args.release_tail_s / dt)):
            step()
            quiet = quiet + 1 if sensor.door_contacts == 0 else 0
            if quiet >= quiet_steps:
                released_step = recorder.steps - quiet_steps + 1
                break
    path = recorder.finish({"success": done, "end_reason": "calvin_success" if done else "step_limit",
                            "success_step": success_step, "door_released_step": released_step,
                            "recorded_after_success_s": round((recorder.steps - success_step) * dt, 3) if done else 0.0,
                            "success_rule": "base__slide moved 0.14 m the task's way", **extra})
    print(f"[{args.policy}] {args.task} init {args.init}: success={done} at step {success_step}, released at "
          f"{released_step}, recorded {recorder.steps} steps; door moved "
          f"{sign * (sensor.door() - recorder.door_start) * 100:+.1f} cm -> {path}", flush=True)


if __name__ == "__main__":
    main()
