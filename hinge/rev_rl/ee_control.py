"""End-effector velocity control for the Panda (action mode "ee"): the policy commands a Cartesian twist of the TCP
(the midpoint of the finger pads) in the robot-base frame plus one null-space velocity; an inverse-kinematics
executor turns it into the joint-position targets the existing joint PD controller tracks.

Action (8 values in [-1, 1]): [0:3] linear velocity / V_LIN, [3:6] angular velocity / V_ANG (base frame, rad/s),
[6] null-space joint velocity / V_NULL (the arm's 7th degree of freedom: the motion that keeps the TCP pose, e.g.
the elbow swivel), [7] gripper (sign, as before).

Executor (the IK teacher's solver, rev_rl/hinge_teacher.HingeIKTeacher._weighted_step without its rest-pose bias):
damped least squares on the 6 x 7 TCP Jacobian, damping raised near singularities, joints moving towards a limit
weighted down inside LIMIT_REGION; + the null-space component along the unit null vector of the Jacobian (sign:
positive along joint 3, else joint 1); joint step = velocity x lead time (kd / kp of the joint PD), scaled so the
largest joint step is at most JOINT_STEP_MAX. The teacher's labels are the inverse map of its own joint step.

Finger pressure: the normal contact force on each finger pad (N, summed over its contacts with non-robot geoms).
"""
from __future__ import annotations

import torch

V_LIN = 1.0            # m/s at action 1
V_ANG = 2.5            # rad/s at action 1
V_NULL = 2.0           # rad/s along the unit null-space vector at action 1
LIMIT_REGION = 0.1     # rad: joints moving towards a limit are weighted down inside this margin
SINGULAR_THRESHOLD, SINGULAR_DAMPING = 0.1, 0.3
JOINT_STEP_MAX = 0.6   # rad per control step (the teacher's)
POSITION_WEIGHT = 10.0 # Jacobian position rows weighted against the damping (the teacher's)
PAD_FORCE_SCALE = 20.0 # N -> observation value 1
PAD_TANH_SCALE = 30.0  # N; pad encoding 'tanh': tanh(force / 30 N) (13 N -> 0.41, 30 N -> 0.76, 60 N -> 0.96)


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
        # contact forces (finger pressure)
        contact = b.sim.wp_data.contact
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

    def _dls(self, jac, twist, q):
        env = self.env
        jac = jac * self._row_weight[None, :, None]           # position rows weighted as the teacher's solver
        twist = twist * self._row_weight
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
        jac = self.jacobian(tcp)
        twist = action[:, :6].clamp(-1, 1) * self.scale
        velocity = self._dls(jac, twist, q) + (action[:, 6:7].clamp(-1, 1) * V_NULL) * self.null_vector(jac)
        step = torch.nan_to_num(velocity * self.lead_time, nan=0.0, posinf=0.0, neginf=0.0)
        peak = step.abs().amax(-1).clamp_min(1e-7)
        return step * (JOINT_STEP_MAX / peak).clamp(max=1)[:, None]

    def from_joint_step(self, step: torch.Tensor, tcp: torch.Tensor) -> torch.Tensor:
        """Inverse map (teacher labels): (n, 7) joint step -> (n, 7) action [twist / scale, null / V_NULL]."""
        jac = self.jacobian(tcp)
        velocity = step / self.lead_time
        twist = torch.bmm(jac, velocity.unsqueeze(-1)).squeeze(-1) / self.scale
        null = (velocity * self.null_vector(jac)).sum(-1, keepdim=True) / V_NULL
        return torch.cat((twist, null), -1).clamp(-1, 1)

    # ------------------------------------------------------------------ robot wrench on the object
    @torch.no_grad()
    def prop_wrench(self, point: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(n, 3) net force (world frame, N) the robot applies to the object over all robot-object contacts and (n, 3)
        its torque (N m) about point (n, 3)."""
        env, b = self.env, self.env.batch
        self._mjw.contact_force(b.sim.wp_model, b.sim.wp_data, self._ids, True, self._force)
        f = self._wpmod.to_torch(self._force)[:, :3]
        pos = self._wpmod.to_torch(b.sim.wp_data.contact.pos)
        active, world, g0, g1 = env._contacts()
        r0, r1 = env._robot_geoms[g0], env._robot_geoms[g1]
        other = torch.where(r0, g1, g0)
        obj = active & (r0 ^ r1) & (b.geom_instance[other] >= 0)
        # MuJoCo's contact force acts on geom 2 (along the normal from geom 1 to geom 2)
        fw = f * (torch.where(r0, 1.0, -1.0) * obj.float())[:, None]
        zero = torch.zeros((env.num_envs, 3), device=self.device)
        force = zero.index_add(0, world, fw)
        torque = zero.index_add(0, world, torch.linalg.cross(pos - point[world], fw))
        # a diverged world's contacts carry non-finite forces
        return (torch.nan_to_num(force, nan=0.0, posinf=0.0, neginf=0.0),
                torch.nan_to_num(torque, nan=0.0, posinf=0.0, neginf=0.0))

    # ------------------------------------------------------------------ finger pressure
    @torch.no_grad()
    def pad_forces(self) -> torch.Tensor:
        """(n, 2) normal force (N) on each finger pad from contacts with non-robot geoms."""
        env, b = self.env, self.env.batch
        self._mjw.contact_force(b.sim.wp_model, b.sim.wp_data, self._ids, False, self._force)
        normal = self._wpmod.to_torch(self._force)[:, 0].abs()
        active, world, g0, g1 = env._contacts()
        robot = env._robot_geoms
        out = []
        for pad in env._pads:
            hit = active & (((g0 == pad) & ~robot[g1]) | ((g1 == pad) & ~robot[g0]))
            out.append(torch.zeros(env.num_envs, device=self.device).scatter_add_(0, world, torch.where(hit, normal, 0.0)))
        # a diverged world's contacts carry non-finite forces (also right after its reset, before the next step)
        return torch.nan_to_num(torch.stack(out, -1), nan=0.0, posinf=0.0, neginf=0.0)
