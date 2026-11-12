"""The end of a sliding actance: the skill stops at its goal, then the gripper lets go and the hand backs off.

The sliding skill is trained to bring the mechanism to its goal s* and hold it there; it is not trained for what comes
after. At evaluation, ActanceRelease decides from the skill's own observation (slide57, slide_rl/slide_env.py) when the
actance is complete and then releases the handle with a fixed routine, also driven only by the observed actance:

  skill    the policy acts until the mechanism is settled at its goal: |s* - s| <= min(5 mm, 20% of the commanded
           travel) and |ds/dt| < 1 cm/s for 5 consecutive steps (the settling rule of training, on observations 43,
           44 and 46);
  open     the gripper opens with the hand held still (open_s);
  retreat  the hand backs off along the observed approach direction (observation 22-24, the outward normal of the
           handle's face, robot-base frame) at speed_mps until the observed handle-TCP distance (observation 19-21)
           is at least backoff_m, or max_retreat_s has passed;
  done     the episode ends.

The action is the slide57 end-effector action: TCP velocity in the robot-base frame (1 = 1 m/s, slide_rl/ee_control.py
V_LIN), angular velocity, null-space, gripper sign (< 0 opens).
"""
from __future__ import annotations

import numpy as np

S, TARGET, VELOCITY = 43, 44, 46
HANDLE_MINUS_TCP = slice(19, 22)
APPROACH = slice(22, 25)
V_LIN = 1.0   # m/s at action 1 (slide_rl/ee_control.py)


class ActanceRelease:
    def __init__(self, backoff_m: float = 0.05, speed_mps: float = 0.05, open_s: float = 0.5,
                 tolerance_m: float = 0.005, still_mps: float = 0.01, hold_steps: int = 5,
                 max_retreat_s: float = 3.0, dt: float = 0.05):
        self.backoff_m, self.speed_mps, self.tolerance_m, self.still_mps = backoff_m, speed_mps, tolerance_m, still_mps
        self.hold_steps = hold_steps
        self.open_steps, self.max_retreat_steps = round(open_s / dt), round(max_retreat_s / dt)
        self.phase, self.start, self.settled, self.count, self.steps = "skill", None, 0, 0, 0
        self.terminated_step = None   # number of actions taken when the skill ended

    def describe(self) -> str:
        return (f"skill ends when |s* - s| <= min({self.tolerance_m} m, 0.2 x travel) and |ds/dt| < {self.still_mps} m/s "
                f"for {self.hold_steps} steps (observed); then gripper open for {self.open_steps} steps with the hand "
                f"still, then back off along the observed approach at {self.speed_mps} m/s until the observed "
                f"handle-TCP distance >= {self.backoff_m} m (at most {self.max_retreat_steps} steps)")

    def act(self, obs: np.ndarray, policy) -> np.ndarray | None:
        """The next action, or None once the routine is done (the caller ends the episode)."""
        obs = np.asarray(obs, dtype=np.float64).ravel()
        if self.phase == "skill":
            if self.start is None:
                self.start = obs[S]
            tolerance = min(self.tolerance_m, 0.2 * abs(obs[TARGET] - self.start))
            settled = abs(obs[TARGET] - obs[S]) <= tolerance and abs(obs[VELOCITY]) < self.still_mps
            self.settled = self.settled + 1 if settled else 0
            if self.settled < self.hold_steps:
                self.steps += 1
                return np.asarray(policy(obs), dtype=np.float64)
            self.phase, self.terminated_step = "open", self.steps
        action = np.zeros(8)
        action[7] = -1.0
        if self.phase == "open":
            self.count += 1
            if self.count >= self.open_steps:
                self.phase, self.count = "retreat", 0
        elif self.phase == "retreat":
            if np.linalg.norm(obs[HANDLE_MINUS_TCP]) >= self.backoff_m or self.count >= self.max_retreat_steps:
                self.phase = "done"
                return None
            approach = obs[APPROACH] / max(np.linalg.norm(obs[APPROACH]), 1e-9)
            action[:3] = approach * self.speed_mps / V_LIN
            self.count += 1
        self.steps += 1
        return action
