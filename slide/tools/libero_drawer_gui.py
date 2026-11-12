#!/usr/bin/env python
"""Run the sliding skill (a slide57 checkpoint) on a LIBERO drawer, headless or with a native MuJoCo GUI.

LIBERO task init state, 10 settling steps with the dummy OSC action (as OpenPI's LIBERO evaluator), then the policy
runs. The episode ends with the policy's own training success rule (default): the opening is within min(0.5 cm, 20% of
the command) of the command and the drawer is slower than 1 cm/s for 5 consecutive policy steps. --success-rule
libero uses LIBERO's Open predicate instead (joint qpos < -0.14, i.e. opening > 14 cm); the step where it first holds
is recorded either way. Headless, the recording continues after success until the handle has had no contact for
--release-quiet-s (at most --release-tail-s), so the handle wrench returns to zero. In the GUI the remaining actions
are dropped at the end and the GUI pauses.
With --terminate (headless), the skill ends by itself once the drawer is settled at the command (its training rule,
on its own observation) and tools/actance_release.py opens the gripper and backs the hand off --backoff-cm along the
observed approach direction; the episode ends there. The release step is the first step after the skill ended
without handle contact.

The policy replaces LIBERO's OSC controller with the training controller: the end-effector velocity action becomes
the joint target q + step through slide_rl/ee_control.ee_joint_step (the training executor, TCP Jacobian in the
robot-base frame), tracked at 20 Hz over 25 x 2 ms LIBERO substeps, each substep
tau = M(q)*(kp*(q_target - q) - kd*qdot) + qfrc_bias clipped to the actuator range (kp=50, kd=2*sqrt(50)), and
robosuite's own PandaGripper increment. The 57 observations (slide_rl/slide_env.py) are computed from the LIBERO
MuJoCo state: TCP = finger-pad midpoint, approach = axis = opening direction, bar sign closest to the gripper's +y,
opening s / target s* / limit L / ds/dt, the policy's own previous action, push-to-the-end flag 0.

Each episode is saved to <record-dir>/<timestamp>_.../ as episode.yaml (handle wrench, joint / drawer / world
trajectories, see tools/libero_episode_recorder.py) and frontview.mp4. The GUI draws the handle force (green, 1 cm/N)
and torque (blue, 20 cm/Nm) as arrows at the bar center.

Runs in the LIBERO Python environment; the policy itself runs in the training environment
(tools/libero_policy_worker.py, <repo>/.venv), started automatically.

  <LIBERO python> tools/libero_drawer_gui.py --checkpoint <slide57 actor>
  ... --headless --episodes 10       # no window; print per-episode results
  ... --print-wrench-every 5          # print the handle wrench every 5 policy steps
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import pickle
import queue
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
DEFAULT_WORKER_PYTHON = pathlib.Path(os.environ.get("ACTANCE_PYTHON", ROOT.parent / ".venv/bin/python"))  # training env
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
DUMMY_ACTION = [0.0] * 6 + [-1.0]            # OpenPI's LIBERO settling action
KP = 50.0
KD = 2.0 * math.sqrt(KP)
JOINT_LIMIT_MARGIN = 0.035                   # SlideEnvCfg.joint_limit_margin_rad
POLICY_DT = 0.05
# The training success rule (slide_rl/slide_env.py): tolerance min(5 mm, 20% of command), speed below 1 cm/s, 5 steps.
SUCCESS_TOLERANCE_M = 0.005
SUCCESS_SPEED_MPS = 0.01
SUCCESS_HOLD_STEPS = 5
# end-effector velocity in the robot-base frame, executed by slide_rl/ee_control.py
EE_ACTION_NAMES = ["tcp_vx", "tcp_vy", "tcp_vz", "wx", "wy", "wz", "null_space", "gripper_close_sign"]


def load_ee_joint_step():
    """slide_rl/ee_control.ee_joint_step, loaded from its file: the LIBERO environment has torch but not the
    training environment's packages."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ee_control", ROOT / "slide_rl/ee_control.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ee_joint_step


class PolicyWorker:
    """The checkpoint's actor in the training environment, one observation in, one action out."""

    def __init__(self, python: pathlib.Path, checkpoint: pathlib.Path, device: str):
        self.process = subprocess.Popen(
            [str(python), str(ROOT / "tools/libero_policy_worker.py"), str(checkpoint), "--device", device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT)
        self.meta = pickle.load(self.process.stdout)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        pickle.dump(obs.astype(np.float32), self.process.stdin, protocol=4)
        self.process.stdin.flush()
        return np.asarray(pickle.load(self.process.stdout), dtype=np.float64)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=10)


class SlideDriver:
    """The sliding skill's action executor, controller, observation and success rule on a LIBERO scene."""

    def __init__(self, env, sensor, target_m: float):
        import mujoco
        import torch
        self.mujoco = mujoco
        self.env, self.sensor = env, sensor
        self.m, self.d = sensor.m, sensor.d
        self.robot = env.robots[0]
        self.base_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        self.eef_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef")
        if min(self.base_id, self.eef_id) < 0:
            raise KeyError("LIBERO scene has no robot0_base / gripper0_eef")
        self.arm_low = self.m.jnt_range[:7, 0] + JOINT_LIMIT_MARGIN
        self.arm_high = self.m.jnt_range[:7, 1] - JOINT_LIMIT_MARGIN
        saved = json.loads((ROOT / "scene/grasp_defaults.json").read_text())
        bar = np.asarray(saved["shared"]["eef_rotation_handle"], dtype=np.float64)[2]
        self.bar_axis_in_eef = bar / np.linalg.norm(bar)
        self.pads = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"gripper0_finger{i}_pad_collision")
                     for i in (1, 2)]
        self.substeps = round(POLICY_DT / self.m.opt.timestep)
        self.full_mass = np.zeros((self.m.nv, self.m.nv))
        self.torch, self.ee_joint_step = torch, load_ee_joint_step()
        self.press = 0.0                           # push-to-the-end flag: not used for opening the drawer
        self.set_target(target_m)
        self.start_episode()

    def set_target(self, target_m: float) -> None:
        maximum = self.sensor.opening_max[self.sensor.drawer]
        if not 0.0 <= target_m <= maximum:
            raise ValueError(f"target must be in [0, {maximum * 100:.0f}] cm")
        self.target = target_m
        self.stable_steps = 0

    def start_episode(self) -> None:
        self.mujoco.mj_forward(self.m, self.d)
        self.last_action = np.zeros(8)
        self.previous_tcp = self.tcp()
        self.tcp_velocity = np.zeros(3)
        self.stable_steps = 0

    def tcp(self) -> np.ndarray:
        return 0.5 * (self.d.geom_xpos[self.pads[0]] + self.d.geom_xpos[self.pads[1]])

    def succeeded(self) -> bool:
        """The training settling rule (no grasp requirement)."""
        return self.stable_steps >= SUCCESS_HOLD_STEPS

    def observation(self) -> np.ndarray:
        """slide57: the 56 features with the arm angles normalized to the margin-adjusted limits
        (2(q - low)/(high - low) - 1), the policy's own previous end-effector action at 47-54 (self.last_action) and the
        push-to-the-end flag at 56 (the bar sign rules agree: bar_axis_in_eef = gripper +y)."""
        x = self._features()
        x[:7] = 2.0 * (x[:7] - self.arm_low) / (self.arm_high - self.arm_low) - 1.0
        return np.concatenate([x, [self.press]])

    def _ee_targets(self, action: np.ndarray) -> np.ndarray:
        """End-effector velocity action -> absolute joint targets: the training executor (slide_rl/ee_control.py
        ee_joint_step with the 6x7 TCP Jacobian in the robot-base frame, lead time kd/kp), clamped to the limits."""
        torch, mj, m, d = self.torch, self.mujoco, self.m, self.d
        mj.mj_forward(m, d)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_jac(m, d, jp, jr, self.tcp(), self.eef_id)
        to_base = d.xmat[self.base_id].reshape(3, 3).T
        jac = torch.tensor(np.concatenate([to_base @ jp[:, :7], to_base @ jr[:, :7]]), dtype=torch.float32)[None]
        q = torch.tensor(d.qpos[:7], dtype=torch.float32)[None]
        low = torch.tensor(self.arm_low, dtype=torch.float32)
        high = torch.tensor(self.arm_high, dtype=torch.float32)
        step = self.ee_joint_step(jac, torch.tensor(action, dtype=torch.float32)[None], q, low, high, KD / KP)
        return (q + step).clamp(low, high)[0].numpy().astype(np.float64)

    def _features(self) -> np.ndarray:
        """The first 56 observation values on the LIBERO state, arm angles in radians (no clipping)."""
        d, s = self.d, self.sensor
        eef_rot = d.xmat[self.eef_id].reshape(3, 3)
        bar = d.geom_xmat[s.handle_ids[s.drawer]].reshape(3, 3)[:, 2]
        if bar @ (eef_rot @ self.bar_axis_in_eef) < 0.0:
            bar = -bar
        open_world = s.open_direction()
        directions = (d.geom_xpos[s.handle_ids[s.drawer]] - self.tcp(), open_world, open_world, bar)
        to_base, to_eef = d.xmat[self.base_id].reshape(3, 3).T, eef_rot.T
        q, v = d.qpos[:9], d.qvel[:9]
        return np.concatenate([
            q[:7], v[:7], [q[7] - q[8]], [v[7] - v[8]], to_base @ self.tcp_velocity,
            *(to_base @ x for x in directions), *(to_eef @ x for x in directions),
            [s.opening(), self.target, s.opening_max[s.drawer], s.opening_velocity()],
            self.last_action, [self.robot.gripper.current_action[1]]])

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply one 20 Hz policy action; returns the clipped action that was applied."""
        mj, m, d = self.mujoco, self.m, self.d
        action = np.clip(action, -1.0, 1.0)
        targets = self._ee_targets(action)
        gripper = [float(np.sign(action[7]))]
        self.sensor.begin_step()
        for _ in range(self.substeps):
            # robosuite's order: forward, controller torques + gripper increment, step.
            mj.mj_forward(m, d)
            mj.mj_fullM(m, self.full_mass, d.qM)
            desired = KP * (targets - d.qpos[:7]) - KD * d.qvel[:7]
            torque = self.full_mass[:7, :7] @ desired + d.qfrc_bias[:7]
            d.ctrl[:7] = np.clip(torque, m.actuator_ctrlrange[:7, 0], m.actuator_ctrlrange[:7, 1])
            self.robot.grip_action(gripper=self.robot.gripper, gripper_action=gripper)
            mj.mj_step(m, d)
            self.sensor.after_substep()
        self.sensor.end_step()
        mj.mj_forward(m, d)
        tcp = self.tcp()
        self.tcp_velocity = (tcp - self.previous_tcp) / POLICY_DT
        self.previous_tcp = tcp
        self.last_action = action
        tolerance = min(SUCCESS_TOLERANCE_M, 0.2 * self.target)
        settled = (abs(self.target - self.sensor.opening()) <= tolerance
                   and abs(self.sensor.opening_velocity()) < SUCCESS_SPEED_MPS)
        self.stable_steps = self.stable_steps + 1 if settled else 0
        return action


class Episode:
    """One recorded episode: stop rule, LIBERO Open bookkeeping and saving."""

    def __init__(self, args, env, task, init_index: int, driver: SlideDriver, video: bool):
        from libero_episode_recorder import EpisodeRecorder

        self.args, self.driver = args, driver
        self.site = env.env.object_states_dict[drawer_site(env, args.drawer)]
        meta = {
            "policy": "actance",
            "checkpoint": str(args.checkpoint),
            "observation_layout": args.layout,
            "suite": args.suite, "task_id": args.task_id, "task_language": str(task.language),
            "init_state": init_index, "seed": args.seed,
            "command": {"drawer": args.drawer, "target_opening_m": driver.target},
            "success_rule": (f"policy: |target - opening| <= min(0.005, 0.2*target) m and drawer speed < "
                             f"{SUCCESS_SPEED_MPS} m/s for {SUCCESS_HOLD_STEPS} consecutive steps"
                             if args.success_rule == "policy" else
                             "libero: Open(<cabinet>_<drawer>_region), drawer joint qpos < -0.14 (opening > 14 cm)"),
            "controller": ("end-effector velocity (base frame) -> slide_rl/ee_control.ee_joint_step -> joint targets -> "
                           "LIBERO/robosuite JOINT_POSITION equation, kp=50, kd=2*sqrt(50), per 2 ms substep"),
        }
        stem = f"{args.suite}_t{args.task_id}_i{init_index}_{args.drawer}"
        self.recorder = EpisodeRecorder(args.record_dir, stem, env.env, driver.sensor, meta, EE_ACTION_NAMES, video)
        self.success = False
        self.libero_open_step = None

    @property
    def steps(self) -> int:
        return self.recorder.steps

    def step(self, action: np.ndarray) -> bool:
        """Apply one action and record it; True once the episode's stop rule holds."""
        applied = self.driver.step(action)
        self.recorder.record(applied)
        if self.libero_open_step is None and self.site.is_open():
            self.libero_open_step = self.steps
            self.recorder.event(kind="libero_open", opening_m=self.driver.sensor.opening())
        rule = self.driver.succeeded() if self.args.success_rule == "policy" else self.libero_open_step is not None
        self.success = self.success or rule
        return self.success

    def finish(self, reason: str, extra: dict | None = None) -> str:
        return str(self.recorder.finish({"success": self.success, "end_reason": reason,
                                         "libero_open": self.libero_open_step is not None,
                                         "libero_open_step": self.libero_open_step, **(extra or {})}))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=pathlib.Path, required=True, help="slide57 actor")
    p.add_argument("--worker-python", type=pathlib.Path, default=DEFAULT_WORKER_PYTHON)
    p.add_argument("--device", default="cpu", help="Torch device of the policy worker.")
    p.add_argument("--suite", choices=SUITES, default="libero_goal")
    p.add_argument("--task-id", type=int, default=3)
    p.add_argument("--init-state", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--drawer", choices=("top", "middle", "bottom"), default="top")
    p.add_argument("--target-cm", type=float, default=14.0, help="Commanded opening given to the policy.")
    p.add_argument("--success-rule", choices=("policy", "libero"), default="policy")
    p.add_argument("--max-steps", type=int, default=0,
                   help="Optional step limit; 0 = unlimited in the GUI, 400 (20 s) with --headless.")
    p.add_argument("--paused", action="store_true")
    p.add_argument("--headless", action="store_true", help="No window; run --episodes init states and report.")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--release-tail-s", type=float, default=5.0,
                   help="Headless: after success keep running the policy (recording) until the handle has had no "
                        "contact for --release-quiet-s, at most this long; 0 stops at success.")
    p.add_argument("--release-quiet-s", type=float, default=0.5)
    p.add_argument("--terminate", action="store_true",
                   help="Headless: the skill stops at its goal, then the gripper opens and the hand backs off "
                        "(tools/actance_release.py); replaces the release tail.")
    p.add_argument("--backoff-cm", type=float, default=5.0, help="Back-off distance after --terminate.")
    p.add_argument("--record-dir", type=pathlib.Path, default=ROOT / "test/actance")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--print-wrench-every", type=int, default=None,
                   help="Print the handle wrench every N policy steps (default 5 in the GUI, 0 = off headless).")
    return p.parse_args()


def make_env(args):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    # The policy uses no images: camera observations are off, the offscreen renderer only
    # records the frontview video.
    env = ControlEnv(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=not args.no_video,
                     use_camera_obs=False, hard_reset=False, ignore_done=True)
    env.seed(args.seed)
    return env, task, suite.get_task_init_states(args.task_id)


def reset(env, init_state) -> None:
    env.reset()
    # robosuite keeps each gripper's internal command (gripper.current_action) across env.reset(). Clear it, so every
    # episode starts exactly like the first one in a fresh process; otherwise the previous episode's closed gripper
    # changes the settling steps below and observation slot 55 (found 2026-10-07: batch sweeps were not reproducible).
    for robot in env.env.robots:
        robot.gripper.current_action = np.zeros_like(robot.gripper.current_action)
    env.set_init_state(init_state)
    # As OpenPI's LIBERO evaluator: let objects settle before the policy.
    for _ in range(10):
        env.step(DUMMY_ACTION)


def drawer_site(env, drawer: str) -> str:
    sites = [n for n, s in env.env.object_sites_dict.items() if n.endswith(f"_{drawer}_region") and getattr(s, "joints", None)]
    if not sites:
        raise KeyError(f"no cabinet {drawer}_region in this scene")
    return sites[0]


def make_driver(args, env) -> SlideDriver:
    from libero_episode_recorder import DRAWERS, HandleSensor

    sim = env.env.sim
    sensor = HandleSensor(sim.model._model, sim.data._data, "wooden_cabinet", DRAWERS.index(args.drawer))
    return SlideDriver(env.env, sensor, args.target_cm / 100)


def run_terminated(args, episode, driver, policy, max_steps: int) -> dict:
    """--terminate: the skill until it ends at its goal, then the scripted release (tools/actance_release.py).
    Returns success (the episode's success rule), its step, the skill's end step and the release step (first step
    after the skill ended without handle contact)."""
    from actance_release import ActanceRelease

    release = ActanceRelease(backoff_m=args.backoff_cm / 100)
    success_step = released_step = None
    while episode.steps < max_steps + round(5.0 / POLICY_DT):
        action = release.act(driver.observation(), policy) if episode.steps < max_steps or release.phase != "skill" else None
        if action is None:
            break
        if episode.step(action) and success_step is None:
            success_step = episode.steps
        if release.phase != "skill" and released_step is None and driver.sensor.contacts == 0:
            released_step = episode.steps
    return {"success": success_step is not None, "success_step": success_step, "skill_end_step": release.terminated_step,
            "handle_released_step": released_step, "release_routine": release.describe(), "release_phase": release.phase}


def run_headless(args, env, task, init_states, policy) -> None:
    max_steps = args.max_steps or 400
    results = []
    for episode_index in range(args.episodes):
        index = (args.init_state + episode_index) % len(init_states)
        reset(env, init_states[index])
        driver = make_driver(args, env)
        episode = Episode(args, env, task, index, driver, not args.no_video)
        if args.terminate:
            r = run_terminated(args, episode, driver, policy, max_steps)
            done = r["success"]
            path = episode.finish("success" if done else "step_limit", {k: v for k, v in r.items() if k != "success"})
            results.append(done)
            print(f"init_state={index:2d}  success={done} at step {r['success_step']}  skill ended at "
                  f"{r['skill_end_step']}  released at {r['handle_released_step']}  recorded {episode.steps:3d} steps "
                  f"({episode.steps * POLICY_DT:4.1f} s)  opening={driver.sensor.opening() * 100:5.2f} cm  "
                  f"libero_open_step={episode.libero_open_step}\n  {path}", flush=True)
            continue
        done = False
        while episode.steps < max_steps and not done:
            done = episode.step(policy(driver.observation()))
            if args.print_wrench_every and episode.steps % args.print_wrench_every == 0:
                print("  " + driver.sensor.format(episode.steps))
        # Record the release too: the wrench goes back to zero only after the hand lets go.
        success_step, released_step, quiet = episode.steps if done else None, None, 0
        if done and args.release_tail_s > 0:
            quiet_steps = round(args.release_quiet_s / POLICY_DT)
            for _ in range(round(args.release_tail_s / POLICY_DT)):
                episode.step(policy(driver.observation()))
                quiet = quiet + 1 if driver.sensor.contacts == 0 else 0
                if quiet >= quiet_steps:
                    released_step = episode.steps - quiet_steps + 1
                    break
        path = episode.finish("success" if done else "step_limit",
                              {"success_step": success_step, "handle_released_step": released_step,
                               "recorded_after_success_s": round((episode.steps - success_step) * POLICY_DT, 3) if done else 0.0})
        results.append(done)
        print(f"init_state={index:2d}  success={done} at step {success_step}  released at {released_step}  "
              f"recorded {episode.steps:3d} steps ({episode.steps * POLICY_DT:4.1f} s)  "
              f"opening={driver.sensor.opening() * 100:5.2f} cm  libero_open_step={episode.libero_open_step}\n"
              f"  {path}", flush=True)
    print(f"success {sum(results)}/{len(results)} within {max_steps} steps ({args.success_rule} rule)")


def terminal_reader(commands: queue.SimpleQueue) -> None:
    while True:
        try:
            line = input("drawer> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not line:
            continue
        command, _, argument = line.lstrip("/").partition(" ")
        if command.lower() in {"run", "pause", "step", "reset", "status", "wrench", "target", "help", "quit"}:
            handled = threading.Event()
            commands.put((command.lower(), argument.strip(), handled))
            handled.wait()
        else:
            print("Unknown command. Type /help.")


def run_gui(args, env, task, init_states, policy) -> None:
    import mujoco.viewer

    if not 0 <= args.init_state < len(init_states):
        raise ValueError(f"init-state must be in [0, {len(init_states) - 1}]")
    reset(env, init_states[args.init_state])
    driver = make_driver(args, env)
    sensor = driver.sensor
    episode = Episode(args, env, task, args.init_state, driver, not args.no_video)
    model, data = driver.m, driver.d
    commands: queue.SimpleQueue = queue.SimpleQueue()
    running, single_step = not args.paused, False
    print_every = 5 if args.print_wrench_every is None else args.print_wrench_every
    next_step_at = time.monotonic()

    def end_episode(reason: str) -> None:
        nonlocal episode
        if episode is not None:
            path = episode.finish(reason)
            print(f"Saved episode ({reason}, success={episode.success}, steps={episode.steps}): {path}")
            episode = None

    def on_key(keycode: int) -> None:
        mapping = {32: "toggle", ord("N"): "step", ord("R"): "reset", ord("Q"): "quit"}
        if keycode in mapping:
            commands.put((mapping[keycode], "", None))

    print(f"Scene: {args.suite}/{args.task_id}/{args.init_state}  ({task.language})")
    print(f"Policy: {args.checkpoint}")
    print(f"Command: {args.drawer} drawer, target {args.target_cm:.1f} cm; stop rule: {args.success_rule}.")
    print("MuJoCo keys: Space=run/pause, N=single step, R=reset, Q=quit")
    print("Terminal commands: /pause /run /step /reset /status /wrench /target <cm> /help /quit")
    print("Handle wrench in LIBERO world axes; arrows at the bar center: green force (1 cm/N), "
          f"blue torque (20 cm/Nm). Recording to {episode.recorder.dir}")
    print("Policy is running." if running else "Policy is paused.")

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = model.stat.center
                viewer.cam.distance = model.stat.extent * 1.65
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -25
            viewer.sync()
            threading.Thread(target=terminal_reader, args=(commands,), daemon=True).start()
            quit_requested = False
            while viewer.is_running() and not quit_requested:
                while not commands.empty():
                    command, argument, handled = commands.get()
                    if command == "toggle":
                        running = not running
                        print("Running." if running else "Paused.")
                    elif command in ("run", "pause"):
                        running = command == "run"
                        print("Running." if running else "Paused.")
                    elif command == "step":
                        single_step = True
                    elif command == "reset":
                        end_episode("reset")
                        with viewer.lock():
                            reset(env, init_states[args.init_state])
                            driver.start_episode()
                            viewer.user_scn.ngeom = 0
                            episode = Episode(args, env, task, args.init_state, driver, not args.no_video)
                        running = False
                        print(f"Reset. Paused; press Space to run. Recording to {episode.recorder.dir}")
                    elif command == "target":
                        try:
                            driver.set_target(float(argument) / 100)
                            if episode is not None:
                                episode.recorder.event(kind="target", target_opening_m=driver.target)
                            print(f"Target opening: {float(argument):.1f} cm")
                        except ValueError as error:
                            print(error)
                    elif command == "status":
                        steps = episode.steps if episode is not None else "-"
                        print(f"\nmode={'running' if running else 'paused'} step={steps} {args.drawer} "
                              f"opening={sensor.opening() * 100:.2f} cm target={driver.target * 100:.1f} cm")
                    elif command == "wrench":
                        print(sensor.format(episode.steps if episode is not None else 0))
                    elif command == "help":
                        print("/pause /run /step /reset /status /wrench /target <cm> /help /quit")
                    elif command == "quit":
                        quit_requested = True
                    if handled is not None:
                        handled.set()
                if episode is None and (running or single_step):
                    running = single_step = False
                    print("Episode already saved; /reset (or R) to record a new one.")
                steps = episode.steps if episode is not None else 0
                below_limit = args.max_steps <= 0 or steps < args.max_steps
                if (running or single_step) and below_limit and time.monotonic() >= next_step_at:
                    single_step = False
                    action = policy(driver.observation())
                    with viewer.lock():
                        done = episode.step(action)
                        sensor.draw(viewer.user_scn)
                    viewer.sync()
                    if print_every and episode.steps % print_every == 0:
                        print(sensor.format(episode.steps))
                    if done:
                        running = False
                        print(f"\nSuccess at step {episode.steps} ({episode.steps * POLICY_DT:.2f} s): "
                              f"opening={sensor.opening() * 100:.2f} cm. Remaining actions dropped; paused.")
                        end_episode("success")
                    elif args.max_steps > 0 and episode.steps >= args.max_steps:
                        running = False
                        print("Step limit reached.")
                        end_episode("step_limit")
                    next_step_at = time.monotonic() + POLICY_DT
                else:
                    viewer.sync()
                    time.sleep(0.005)
    finally:
        end_episode("quit")


def main() -> None:
    args = parse_args()
    os.environ["MUJOCO_GL"] = "egl" if args.headless else "glfw"
    env, task, init_states = make_env(args)
    policy = PolicyWorker(args.worker_python, args.checkpoint, args.device)
    try:
        args.layout = policy.meta["observation_layout"]
        if (args.layout, policy.meta["observation_dim"]) != ("slide57", 57) or policy.meta["bar_axis_sign"] != "gripper":
            raise ValueError(f"expected a slide57 'gripper' bar-sign checkpoint, got {policy.meta}")
        if args.headless:
            run_headless(args, env, task, init_states, policy)
        else:
            run_gui(args, env, task, init_states, policy)
    finally:
        policy.close()
        env.close()


if __name__ == "__main__":
    main()
