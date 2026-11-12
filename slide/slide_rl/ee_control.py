"""End-effector velocity actions for the Panda (the same method as hinge/rev_rl/ee_control.py): the policy
commands a Cartesian twist of the TCP (the midpoint of the finger pads) in the robot-base frame plus one null-space
velocity; an inverse-kinematics executor turns it into the joint-position step the LIBERO joint PD tracks.

Action (8 values in [-1, 1]): [0:3] TCP linear velocity / V_LIN (base frame), [3:6] angular velocity / V_ANG,
[6] null-space joint velocity / V_NULL (the arm's 7th degree of freedom: motion that keeps the TCP pose, e.g. the
elbow swivel), [7] gripper (sign).

Executor (the IK teachers' solver without their rest-pose bias): damped least squares on the 6 x 7 TCP Jacobian,
position rows weighted x POSITION_WEIGHT, damping raised near singularities, joints moving towards a limit weighted
down inside LIMIT_REGION; + the null-space component along the unit null vector of the Jacobian (sign: positive
along joint 3, else joint 1); joint step = velocity x lead time (kd / kp of the joint PD), scaled so the largest joint
step is at most JOINT_STEP_MAX. Teacher labels are the inverse map of the teacher's own joint step (from_joint_step).

Contact forces (statistics): the net force the robot applies to the prop (world frame, N), from all robot-prop
contacts.
"""
from __future__ import annotations

import torch

V_LIN = 1.0            # m/s at action 1
V_ANG = 2.5            # rad/s at action 1
V_NULL = 2.0           # rad/s along the unit null-space vector at action 1
LIMIT_REGION = 0.1     # rad: joints moving towards a limit are weighted down inside this margin
SINGULAR_THRESHOLD, SINGULAR_DAMPING = 0.1, 0.3
JOINT_STEP_MAX = 0.6   # rad per control step (the teachers')
POSITION_WEIGHT = 10.0 # Jacobian position rows weighted against the damping (the teachers')


_ROW_WEIGHT = (POSITION_WEIGHT,) * 3 + (1.0,) * 3
_SCALE = (V_LIN,) * 3 + (V_ANG,) * 3


def ee_joint_step(jac: torch.Tensor, action: torch.Tensor, q: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
                  lead_time: float) -> torch.Tensor:
    """The executor's map for any scene: (n, 6, 7) TCP Jacobian (world / base orientation), (n, 8) action, (n, 7) arm
    angles and margin-adjusted limits -> (n, 7) joint position step (EEExecutor.to_joint_step uses exactly this)."""
    weight = torch.tensor(_ROW_WEIGHT, device=jac.device, dtype=jac.dtype)
    jw_rows = jac * weight[None, :, None]
    twist = action[:, :6].clamp(-1, 1) * torch.tensor(_SCALE, device=jac.device, dtype=jac.dtype) * weight
    # one SVD of the row-weighted Jacobian gives both the damping's smallest singular value and the null vector
    # (positive row weights do not change the null space)
    _, sv, vh = torch.linalg.svd(jw_rows, full_matrices=True)
    v = vh[:, -1, :]
    key = torch.where(v[:, 2].abs() > 0.05, v[:, 2], v[:, 0])
    null = v * torch.where(key < 0, -1.0, 1.0)[:, None]
    near = (1 - (sv[:, -1] / SINGULAR_THRESHOLD).square()).clamp_min(0)
    damping = (0.06 ** 2 + SINGULAR_DAMPING ** 2 * near)[:, None, None]
    eye = torch.eye(6, device=jac.device, dtype=jac.dtype).unsqueeze(0)

    def solve(w):
        jw = jw_rows * w[:, None, :]
        system = jw @ jw_rows.transpose(1, 2) + damping * eye
        return torch.bmm(jw.transpose(1, 2), torch.linalg.solve(system, twist.unsqueeze(-1))).squeeze(-1)
    velocity = solve(torch.ones_like(q))
    room = torch.where(velocity < 0, q - low, high - q)
    x = (room / LIMIT_REGION).clamp(0, 1)
    velocity = solve(x * x * (3 - 2 * x)) + (action[:, 6:7].clamp(-1, 1) * V_NULL) * null
    step = torch.nan_to_num(velocity * lead_time, nan=0.0, posinf=0.0, neginf=0.0)
    peak = step.abs().amax(-1).clamp_min(1e-7)
    return step * (JOINT_STEP_MAX / peak).clamp(max=1)[:, None]


class EEExecutor:
    def __init__(self, env):
        import mujoco_warp as mjw
        import warp as wp
        self.env, self.device = env, env.device
        b = env.batch
        n, nv = env.num_envs, b.model.nv
        self.lead_time = env.task_cfg.libero_kd / env.task_cfg.libero_kp
        self._jac_pos = torch.zeros((n, 3, nv), device=self.device)
        self._jac_rot = torch.zeros_like(self._jac_pos)
        self._point = torch.zeros((n, 3), device=self.device)
        self._body = torch.full((n,), b.eef_id, dtype=torch.int32, device=self.device)
        self._wp = (wp.from_torch(self._jac_pos), wp.from_torch(self._jac_rot),
                    wp.from_torch(self._point, dtype=wp.vec3), wp.from_torch(self._body))
        self._mjw, self._wpmod = mjw, wp
        self._eye6 = torch.eye(6, device=self.device).unsqueeze(0)
        self.scale = torch.tensor([V_LIN] * 3 + [V_ANG] * 3, device=self.device)
        self._row_weight = torch.tensor([POSITION_WEIGHT] * 3 + [1.0] * 3, device=self.device)
        slots = env._contact_slots.numel()
        self._ids = wp.from_torch(torch.arange(slots, device=self.device, dtype=torch.int32))
        self._force = wp.zeros(slots, dtype=wp.spatial_vector, device=str(self.device))

    # ------------------------------------------------------------------ kinematics
    def jacobian(self, tcp: torch.Tensor) -> torch.Tensor:
        """(n, 6, 7) TCP Jacobian (linear; angular) in the world frame (= base frame orientation)."""
        b = self.env.batch
        self._point.copy_(tcp)
        self._mjw.jac(b.sim.wp_model, b.sim.wp_data, *self._wp)
        return torch.cat((self._jac_pos[:, :, :7], self._jac_rot[:, :, :7]), 1)

    @staticmethod
    def null_vector(jac: torch.Tensor) -> torch.Tensor:
        """Unit vector spanning the (1-dimensional) null space of the 6 x 7 Jacobian, sign fixed (joint 3 >= 0)."""
        _, _, vh = torch.linalg.svd(jac, full_matrices=True)
        v = vh[:, -1, :]
        key = torch.where(v[:, 2].abs() > 0.05, v[:, 2], v[:, 0])
        return v * torch.where(key < 0, -1.0, 1.0)[:, None]

    def _dls(self, jac, twist, q, s_min=None):
        """Weighted damped least squares; s_min: the smallest singular value of the row-weighted Jacobian if known."""
        env = self.env
        jac = jac * self._row_weight[None, :, None]
        twist = twist * self._row_weight
        if s_min is None:
            s_min = torch.linalg.svdvals(jac)[:, -1]
        near = (1 - (s_min / SINGULAR_THRESHOLD).square()).clamp_min(0)
        damping = (0.06 ** 2 + SINGULAR_DAMPING ** 2 * near)[:, None, None]

        def solve(weight):
            jw = jac * weight[:, None, :]
            system = jw @ jac.transpose(1, 2) + damping * self._eye6
            return torch.bmm(jw.transpose(1, 2), torch.linalg.solve(system, twist.unsqueeze(-1))).squeeze(-1)
        velocity = solve(torch.ones_like(q))
        room = torch.where(velocity < 0, q - env._arm_low, env._arm_high - q)
        x = (room / LIMIT_REGION).clamp(0, 1)
        return solve(x * x * (3 - 2 * x))

    # ------------------------------------------------------------------ action <-> joint step
    def to_joint_step(self, action: torch.Tensor, tcp: torch.Tensor) -> torch.Tensor:
        """(n, 8) action -> (n, 7) joint position step (rad) for this control step."""
        q = self.env.batch.sim.data.qpos[:, :7]
        return ee_joint_step(self.jacobian(tcp), action, q, self.env._arm_low, self.env._arm_high, self.lead_time)

    def from_joint_step(self, step: torch.Tensor, tcp: torch.Tensor) -> torch.Tensor:
        """Inverse map (teacher labels): (n, 7) joint step -> (n, 7) action [twist / scale, null / V_NULL]."""
        jac = self.jacobian(tcp)
        velocity = step / self.lead_time
        twist = torch.bmm(jac, velocity.unsqueeze(-1)).squeeze(-1) / self.scale
        null = (velocity * self.null_vector(jac)).sum(-1, keepdim=True) / V_NULL
        return torch.cat((twist, null), -1).clamp(-1, 1)

    # ------------------------------------------------------------------ contact forces
    @torch.no_grad()
    def prop_force(self) -> torch.Tensor:
        """(n, 3) net force (world frame, N) the robot applies to the prop over all robot-prop contacts."""
        env, b = self.env, self.env.batch
        self._mjw.contact_force(b.sim.wp_model, b.sim.wp_data, self._ids, True, self._force)
        f = self._wpmod.to_torch(self._force)[:, :3]
        active, world, g0, g1 = env._contacts()
        r0, r1 = env._robot_geoms[g0], env._robot_geoms[g1]
        p0, p1 = env._prop_geoms[g0], env._prop_geoms[g1]
        # MuJoCo's contact force acts on geom 2 (along the normal from geom 1 to geom 2)
        sign = torch.where(r0 & p1, 1.0, torch.where(r1 & p0, -1.0, 0.0)) * active.float()
        out = torch.zeros((env.num_envs, 3), device=self.device).index_add_(0, world, f * sign[:, None])
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
