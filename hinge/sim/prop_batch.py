"""A procedural hinged prop in ONE mjlab simulation: every world has its own door geometry, pose and handle.

The training objects of the hinge skill: one parametric object is compiled once and its per-world model fields are rewritten at every reset (mjlab expand_model_fields; mujoco_warp keeps body_pos /
body_quat / body_ipos / body_mass / body_inertia / jnt_range / geom_size / geom_pos / geom_rbound / geom_aabb /
dof_frictionloss per world).

  prop_root   posed per world (position + orientation in the robot-base frame); geom: cabinet (box behind the
              closed panel, the "frame" the door closes onto)
  prop_door   hinge joint about its local +z through its origin (= the root origin), range [0, theta_max] per
              world, theta = q (sigma +1, closed at 0; opening swings the panel towards its outer face +y);
              geom: panel, a box x in [0, W] (the hinge edge at x = 0), y in [0, t] (outer face y = t), z in +-H/2
  prop_handle a bar (square-section box along its local z; boxes, not capsules: capsule-mesh pairs get a single
              contact, box-mesh pairs several, so the fingers hold it) with two posts back to the panel; posed in the door frame at
              (hx, t + d, hz) and turned by alpha about the panel normal (y): the bar direction is
              (sin alpha, 0, cos alpha), alpha = 0 parallel to the hinge axis (microwave / fridge), 90 deg
              perpendicular (a door lever)
Handle shape (optional configuration keys, defaults = the original square bar with two posts): hshape 0 square,
1 round (a second box turned 45 deg about the bar: an octagonal bar, still box-box contacts), 2 flat (section
aspect x rb by rb); lever 1 = one post only (at the +z end) with a round-ish base plate (rose, half size) on the
panel, like a door lever (GemBench door handles: 18 mm round grips only 7 cm long). Unused parts hide inside the bar.
Push doors (optional key push, per world): the panel swings AWAY from its handle face (into where the cabinet would be;
the cabinet is removed): joint range [-theta_max, 0], sigma -1 (theta = -q >= 0), like GemBench's door / door2 (the
procedural props were all pull doors, and the policy learnt "open = pull" instead of reading the hinge geometry).
The root is shifted so that the grasp point at the start angle stays where the configuration put it.
Obstacles (optional key obst, (4, 6) per world: box centre + half sizes in the root frame, half sizes 0 = none): static
boxes on the root next to the door, outside its swept volume (a door frame beside the free / hinge edge, a lintel or
shelf above / below; GemBench door2 has a 12 x 65 x 134 cm frame slab 9 cm from its handle). Collided with like the
cabinet.

Modes: 0 = handle (grasp the bar, approach along the panel's outer normal); 1 = edge (no handle, the handle body
is parked far away; grasp the panel's free edge 1.5 cm in, approach radially outward in the panel plane, like
the laptop / box / toilet lids). Collision bits: robot 1/3, prop 2/1 (the prop's parts never collide with each
other).

Physics per world (zero gravity always): panel mass (per episode), its inertia = the uniform box's x inertia_scale,
its centre of mass at com_frac of the width, handle mass, hinge damping and armature (per configuration), hinge
Coulomb friction (per episode, N at the grasp point). The derived constants the solver scales constraint softness
with (dof_invweight0, body_invweight0; mjwarp set_const would redo them for ALL worlds) are computed analytically
for the one-hinge door at every reset.

Per-world handle / bar / approach / axis / anchor / radius (door frame) are exposed as w_* tensors for the
observation, reward, press-to-stop, actance DR and the IK teacher (rev_rl/prop_env.py, rev_rl/hinge_teacher.py).
"""
from __future__ import annotations

import json
import math

from sim.hinge_batch import ROOT, UNIT_XML, _absolute_assets

PROP_MASS_RANGE = (0.1, 6.0)              # moving panel, kg (per episode, rev_rl/prop_env sample_physics)
HANDLE_MASS_KG = 0.05                     # nominal; per configuration: handle_mass
EDGE_INSET_M = 0.015                      # edge mode: grasp point this far in from the free edge (as the lids)
PARK_HANDLE = (0.0, 0.0, -40.0)           # edge mode: the handle body in the door frame, far from everything
PROP_COLOR = (0.62, 0.64, 0.68, 1.0)
N_OBSTACLES = 4                           # free-edge frame, hinge-edge frame, top, bottom
HANDLE_COLOR = (0.15, 0.15, 0.17, 1.0)
CABINET_COLOR = (0.80, 0.78, 0.74, 1.0)
GAP_M = 0.003                             # cabinet front face behind the closed panel's inner face


def prop_unit_spec(physics_only: bool = False):
    """The Panda of ../slide/scene/wooden_cabinet.xml (cabinet removed) + the parametric prop (nominal sizes; rewritten
    per world)."""
    import mujoco
    unit = mujoco.MjSpec.from_file(str(UNIT_XML))
    _absolute_assets(unit, UNIT_XML)
    unit.delete(unit.body("wooden_cabinet_1_main"))
    for geom in unit.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 1, 3
    box = mujoco.mjtGeom.mjGEOM_BOX

    def geom(body, name, kind, size, pos, rgba):
        g = body.add_geom(name=name, type=kind, size=list(size), pos=list(pos), rgba=list(rgba))
        g.contype, g.conaffinity, g.group = 2, 1, 2
        g.friction = [1.0, 0.005, 0.0001]
        return g

    root = unit.worldbody.add_body(name="prop_root", pos=[5.0, 0.0, 0.0])
    geom(root, "prop_cabinet", box, (0.2, 0.1, 0.2), (0.2, -GAP_M - 0.1, 0.0), CABINET_COLOR)
    door = root.add_body(name="prop_door")
    door.add_joint(name="prop_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[0.0, 2.7],
                   limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=0.01, armature=0.01, frictionloss=1.0)
    door.explicitinertial = True
    door.mass, door.ipos, door.inertia = 1.0, [0.2, 0.01, 0.0], [0.01, 0.01, 0.01]
    geom(door, "prop_panel", box, (0.2, 0.01, 0.2), (0.2, 0.01, 0.0), PROP_COLOR)
    handle = door.add_body(name="prop_handle", pos=[0.3, 0.06, 0.0])
    handle.explicitinertial = True
    handle.mass, handle.ipos, handle.inertia = HANDLE_MASS_KG, [0, 0, 0], [1e-4, 1e-4, 1e-4]
    geom(handle, "prop_bar", box, (0.01, 0.01, 0.08), (0, 0, 0), HANDLE_COLOR)
    geom(handle, "prop_post_a", box, (0.006, 0.02, 0.006), (0, -0.02, 0.08), HANDLE_COLOR)
    geom(handle, "prop_post_b", box, (0.006, 0.02, 0.006), (0, -0.02, -0.08), HANDLE_COLOR)
    turn = math.radians(45.0) / 2
    bar_b = geom(handle, "prop_bar_b", box, (0.01, 0.01, 0.08), (0, 0, 0), HANDLE_COLOR)
    bar_b.quat = [math.cos(turn), 0.0, 0.0, math.sin(turn)]
    geom(handle, "prop_rose", box, (0.02, 0.004, 0.02), (0, -0.05, 0.08), HANDLE_COLOR)
    for i in range(N_OBSTACLES):
        geom(root, f"prop_obstacle_{i}", box, (0.01, 0.01, 0.01), PARK_HANDLE, CABINET_COLOR)
    home = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:9]
    unit.add_key(name="revolute_home", qpos=list(home) + [0.0])
    if physics_only:
        for g in list(unit.geoms):
            if g.contype == 0 and g.conaffinity == 0:
                unit.delete(g)
    return unit


class PropBatch:
    """MultiHingeBatch-compatible batch of procedural props (one instance "prop"; per-world geometry)."""

    def __init__(self, world_instance, nconmax=64, njmax=384, physics_only=False):
        import mujoco
        import numpy as np
        import torch
        import warp as wp
        from mjlab.actuator import XmlActuatorCfg
        from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        self.torch, self.wp, self.device = torch, wp, "cuda:0"
        self.instances = ["prop"]
        self.world_instance = world_instance.to(self.device)
        self.num_envs = n = len(world_instance)
        self.config = json.loads((ROOT / "scene/config.json").read_text())
        self.timestep = self.config["physics_timestep"]
        wp.config.kernel_cache_dir = str(ROOT / "cache/warp")
        articulation = EntityArticulationInfoCfg(actuators=(
            XmlActuatorCfg(target_names_expr=("robot0_joint[1-7]",)),
            XmlActuatorCfg(target_names_expr=("gripper0_finger_joint[12]",))))
        entity = EntityCfg(articulation=articulation, spec_fn=lambda: prop_unit_spec(physics_only),
                           init_state=EntityCfg.InitialStateCfg(joint_pos=None))
        self.scene = Scene(SceneCfg(num_envs=n, terrain=None, entities={"unit": entity}), device=self.device)
        physics = self.config["physics"]
        self.scene.spec.option.density = physics["density"]
        self.scene.spec.option.viscosity = physics["viscosity"]
        self.sim = Simulation(num_envs=n, cfg=SimulationCfg(
            mujoco=MujocoCfg(timestep=self.timestep, gravity=tuple(physics["gravity"]), integrator=physics["integrator"],
                             cone=physics["cone"], impratio=physics["impratio"]), nconmax=nconmax, njmax=njmax),
            spec=self.scene.spec, device=self.device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.model = m = self.sim.mj_model
        name = lambda kind, nm: mujoco.mj_name2id(m, kind, nm)  # noqa: E731
        body = lambda nm: name(mujoco.mjtObj.mjOBJ_BODY, "unit/" + nm)  # noqa: E731
        geom = lambda nm: name(mujoco.mjtObj.mjOBJ_GEOM, "unit/" + nm)  # noqa: E731
        self.base_id, self.eef_id = body("robot0_base"), body("gripper0_eef")
        self.root_id, self.door_id, self.handle_id = body("prop_root"), body("prop_door"), body("prop_handle")
        self.g_cabinet, self.g_panel, self.g_bar = geom("prop_cabinet"), geom("prop_panel"), geom("prop_bar")
        self.g_posts = (geom("prop_post_a"), geom("prop_post_b"))
        self.g_bar_b, self.g_rose = geom("prop_bar_b"), geom("prop_rose")
        self.g_obstacles = tuple(geom(f"prop_obstacle_{i}") for i in range(N_OBSTACLES))
        joint = name(mujoco.mjtObj.mjOBJ_JOINT, "unit/prop_hinge")
        if m.nu != 9 or min(self.base_id, self.eef_id, self.root_id, self.door_id, self.handle_id, joint, self.g_bar) < 0:
            raise ValueError(f"unexpected layout nu={m.nu}")
        self.joint_id = joint
        t = lambda x, dtype=torch.float32: torch.tensor(np.asarray(x), dtype=dtype, device=self.device)  # noqa: E731
        self.sim.expand_model_fields(("body_pos", "body_quat", "body_ipos", "body_mass", "body_inertia", "jnt_range",
                                      "dof_frictionloss", "dof_damping", "dof_armature", "dof_invweight0",
                                      "body_invweight0", "geom_size", "geom_pos", "geom_rbound", "geom_aabb"))
        home = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:9]
        self.home = t(m.qpos0).clone()
        self.home[:9] = t(home)
        self.init_qpos = self.home.clone()
        cpu = mujoco.MjData(m)
        mujoco.mj_forward(m, cpu)
        self.base_world = t(cpu.xpos[self.base_id])
        if abs(cpu.xmat[self.base_id].reshape(3, 3) - np.eye(3)).max() > 1e-6:
            raise ValueError("robot base is expected to be world-aligned")
        if abs(cpu.xpos[int(m.body_parentid[self.root_id])]).max() > 1e-9:
            raise ValueError("prop root's parent must sit at the world origin")
        z = lambda *shape: torch.zeros(shape, device=self.device)  # noqa: E731
        # instance tables (one instance) and per-world geometry (w_*, door frame), set by set_geometry()
        self.root_body = t([self.root_id], torch.long)
        self.door_body = t([self.door_id], torch.long)
        self.hinge_qpos = t([m.jnt_qposadr[joint]], torch.long)
        self.hinge_dof = t([m.jnt_dofadr[joint]], torch.long)
        self.inst_mass_range = t([PROP_MASS_RANGE])
        self.w_door = self.door_body.expand(n).clone()
        self.w_qpos, self.w_dof = self.hinge_qpos.expand(n).clone(), self.hinge_dof.expand(n).clone()
        self.w_sigma, self.w_q_closed = torch.ones(n, device=self.device), z(n)
        self.w_theta_max, self.w_theta_min = torch.full((n,), math.radians(90.0), device=self.device), z(n)
        self.w_radius, self.w_slack = torch.full((n,), 0.3, device=self.device), torch.full((n,), 0.04, device=self.device)
        self.w_handle, self.w_bar, self.w_normal, self.w_anchor = z(n, 3), z(n, 3), z(n, 3), z(n, 3)
        self.w_axis = t([0.0, 0.0, 1.0]).expand(n, 3).clone()
        self.w_bar[:, 2] = 1.0
        self.w_normal[:, 1] = 1.0
        self.w_mode = torch.zeros(n, dtype=torch.long, device=self.device)
        self.w_push = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.w_approach_cmd = torch.tensor([0.0, 1.0, 0.0], device=self.device).expand(n, 3).clone()   # door frame
        self.w_inertia_scale, self.w_com_frac = torch.ones(n, device=self.device), torch.full((n,), 0.5, device=self.device)
        self.w_handle_mass, self.w_armature = torch.full((n,), HANDLE_MASS_KG, device=self.device), torch.full((n,), 0.01, device=self.device)
        # privileged pose features: the root position, normalised with these ranges (base frame)
        self.w_pose_low = t([0.0, -1.0, -0.4]).expand(n, 3).clone()
        self.w_pose_high = t([1.4, 1.0, 1.2]).expand(n, 3).clone()
        self.w_mass_range = self.inst_mass_range.expand(n, 2).clone()
        self.geom_instance = torch.full((m.ngeom,), -1, dtype=torch.long, device=self.device)
        for g in (self.g_cabinet, self.g_panel, self.g_bar, *self.g_posts, self.g_bar_b, self.g_rose, *self.g_obstacles):
            self.geom_instance[g] = 0
        # handle geoms per world: the bar (handle mode) or the panel (edge mode: the grasped edge is the panel)
        self.geom_handle = torch.zeros((n, m.ngeom), dtype=torch.bool, device=self.device)
        self.geom_handle[:, self.g_bar] = True
        self.geom_handle[:, self.g_bar_b] = True
        self.poses = z(n, 3)
        self.world_ids = torch.arange(n, device=self.device)
        self.bar_local = t([0.0, 0.0, 1.0])

    # ------------------------------------------------------------------ per-world geometry
    def set_geometry(self, ids, geo: dict) -> None:
        """Write the props of worlds ids. geo (per world): mode (0 handle / 1 edge), W, H, t (panel), D (cabinet
        depth), theta_max, hx, hz (handle centre in the door frame), alpha (bar angle to the axis), L (bar
        length), rb (bar half-width), d (bar standoff from the panel's outer face), s (grasp point along the bar /
        edge: offset from the bar centre, or the edge height); physics: damping, armature (hinge), inertia_scale,
        com_frac (panel), handle_mass."""
        torch = self.torch
        model = self.sim.model
        n = len(ids)
        f = {k: v.to(self.device).float() for k, v in geo.items() if k != "mode"}
        mode = geo["mode"].to(self.device).long()
        W, H, th, D = f["W"], f["H"], f["t"], f["D"]
        zero = torch.zeros(n, device=self.device)

        def set_geom(g, half, pos):                       # boxes: half sizes
            model.geom_size[ids, g] = half
            model.geom_pos[ids, g] = pos
            model.geom_rbound[ids, g] = torch.linalg.vector_norm(half, dim=-1)
            model.geom_aabb[ids, g, 0] = 0.0
            model.geom_aabb[ids, g, 1] = half

        set_geom(self.g_panel, torch.stack((W / 2, th / 2, H / 2), -1), torch.stack((W / 2, th / 2, zero), -1))
        push = geo["push"].to(self.device).bool() if "push" in geo else torch.zeros(n, dtype=torch.bool, device=self.device)
        push = push & (mode == 0)
        park3 = torch.tensor(PARK_HANDLE, device=self.device).expand(n, 3)
        set_geom(self.g_cabinet, torch.where(push[:, None], torch.full((n, 3), 0.005, device=self.device),
                                             torch.stack((W / 2 + 0.01, D / 2, H / 2 + 0.01), -1)),
                 torch.where(push[:, None], park3, torch.stack((W / 2, -GAP_M - D / 2, zero), -1)))
        L, rb, d = f["L"], f["rb"], f["d"]
        hshape = geo["hshape"].to(self.device).long() if "hshape" in geo else torch.zeros(n, dtype=torch.long, device=self.device)
        aspect = torch.where(hshape == 2, f["aspect"], torch.ones_like(rb)) if "aspect" in f else torch.ones_like(rb)
        lever = (geo["lever"].to(self.device).long() == 1) if "lever" in geo else torch.zeros(n, dtype=torch.bool, device=self.device)
        rose = f["rose"] if "rose" in f else torch.full_like(rb, 0.02)
        set_geom(self.g_bar, torch.stack((rb * aspect, rb, L / 2), -1), torch.stack((zero, zero, zero), -1))
        # the 45-deg twin: the full bar for a round grip, else hidden inside (its corners at 0.71 x half the
        # smaller side)
        inner = 0.5 * torch.minimum(rb * aspect, rb)
        twin = torch.where((hshape == 1)[:, None], torch.stack((rb, rb, L / 2), -1), torch.stack((inner, inner, 0.9 * L / 2), -1))
        set_geom(self.g_bar_b, twin, torch.stack((zero, zero, zero), -1))
        post_r = (0.6 * torch.minimum(rb * aspect, rb)).clamp(min=0.004)
        hidden = torch.stack((0.5 * inner, 0.5 * inner, 0.5 * inner), -1)
        for g, sign in zip(self.g_posts, (1.0, -1.0)):
            size = torch.stack((post_r, d / 2, post_r), -1)
            pos = torch.stack((zero, -d / 2, sign * (L / 2 - post_r)), -1)
            if sign < 0:                                   # a lever has the +z post only
                size = torch.where(lever[:, None], hidden, size)
                pos = torch.where(lever[:, None], torch.zeros_like(pos), pos)
            set_geom(g, size, pos)
        rose_size = torch.where(lever[:, None], torch.stack((rose, torch.full_like(rose, 0.004), rose), -1), hidden)
        rose_pos = torch.where(lever[:, None], torch.stack((zero, -d + 0.004, L / 2 - post_r), -1), torch.zeros_like(rose_size))
        set_geom(self.g_rose, rose_size, rose_pos)
        handle_pos = torch.stack((f["hx"], th + d, f["hz"]), -1)
        park = torch.tensor(PARK_HANDLE, device=self.device).expand(n, 3)
        edge = (mode == 1)[:, None]
        model.body_pos[ids, self.handle_id] = torch.where(edge, park, handle_pos)
        half = f["alpha"] / 2
        model.body_quat[ids, self.handle_id] = torch.stack((half.cos(), zero, half.sin(), zero), -1)
        model.jnt_range[ids, self.joint_id] = torch.where(push[:, None], torch.stack((-f["theta_max"], zero), -1),
                                                          torch.stack((zero, f["theta_max"]), -1))
        self.w_push[ids] = push
        self.w_sigma[ids] = torch.where(push, -torch.ones_like(zero), torch.ones_like(zero))
        dof = self.hinge_dof[0]
        model.dof_damping[ids, dof] = f["damping"]
        model.dof_armature[ids, dof] = f["armature"]
        self.w_armature[ids], self.w_inertia_scale[ids], self.w_com_frac[ids] = f["armature"], f["inertia_scale"], f["com_frac"]
        self.w_handle_mass[ids] = torch.where(mode == 1, torch.zeros_like(f["handle_mass"]), f["handle_mass"])
        # per-world door-frame geometry (w_*)
        bar = torch.stack((f["alpha"].sin(), zero, f["alpha"].cos()), -1)
        grasp_handle = handle_pos + f["s"][:, None] * bar
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(n, 3)
        grasp_edge = torch.stack((W - EDGE_INSET_M, th / 2, f["s"]), -1)
        grasp = torch.where(edge, grasp_edge, grasp_handle)
        self.w_handle[ids] = grasp
        self.w_bar[ids] = torch.where(edge, z_axis, bar)
        self.w_normal[ids] = torch.where(edge, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(n, 3),
                                         torch.tensor([0.0, 1.0, 0.0], device=self.device).expand(n, 3))
        self.w_anchor[ids] = torch.stack((zero, zero, grasp[:, 2]), -1)
        self.w_radius[ids] = torch.linalg.vector_norm(grasp[:, :2], dim=-1)
        slack_handle = (L / 2 - f["s"].abs() - 0.01).clamp(min=0.02)
        slack_edge = (H / 2 - f["s"].abs() - 0.01).clamp(min=0.02)
        self.w_slack[ids] = torch.where(mode == 1, slack_edge, slack_handle)
        self.w_theta_max[ids] = f["theta_max"]
        self.w_mode[ids] = mode
        self.geom_handle[ids, self.g_bar] = mode == 0
        self.geom_handle[ids, self.g_bar_b] = mode == 0
        self.geom_handle[ids, self.g_panel] = mode == 1
        obst = geo["obst"].to(self.device).float() if "obst" in geo else torch.zeros((n, N_OBSTACLES, 6), device=self.device)
        park = torch.tensor(PARK_HANDLE, device=self.device).expand(n, 3)
        for i, g in enumerate(self.g_obstacles):
            on = (obst[:, i, 3:] > 0).all(-1)[:, None]
            set_geom(g, torch.where(on, obst[:, i, 3:], torch.full_like(obst[:, i, 3:], 0.005)),
                     torch.where(on, obst[:, i, :3], park))

    def reset(self, ids, poses, theta0, friction_n, mass_kg):
        """poses (n, 7): root position (base frame) + orientation quaternion (w, x, y, z, base frame); hinge
        angle, hinge friction (N at the grasp point) and panel mass (kg). set_geometry(ids, ...) comes first."""
        torch = self.torch
        n = len(ids)
        self.sim.reset(ids)
        model = self.sim.model
        push = self.w_push[ids]
        position = poses[:, :3]
        if bool(push.any()):
            # push door: q = -theta; keep the grasp point at the start angle where the configuration placed it
            w_, x_, y_, z_ = poses[:, 3:7].unbind(-1)
            rot = torch.stack((1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_),
                               2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_),
                               2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)), -1).reshape(-1, 3, 3)
            h = self.w_handle[ids]
            def rz(a):
                c, s_ = a.cos(), a.sin()
                return torch.stack((c * h[:, 0] - s_ * h[:, 1], s_ * h[:, 0] + c * h[:, 1], h[:, 2]), -1)
            shift = torch.bmm(rot, (rz(theta0) - rz(-theta0)).unsqueeze(-1)).squeeze(-1)
            position = torch.where(push[:, None], position + shift, position)
        model.body_pos[ids, self.root_id] = self.base_world + position
        model.body_quat[ids, self.root_id] = poses[:, 3:7]
        self.poses[ids] = position
        model.dof_frictionloss[ids, self.hinge_dof[0]] = friction_n * self.w_radius[ids]
        W, H, th = (model.geom_size[ids, self.g_panel, i] * 2 for i in range(3))
        zero = torch.zeros_like(W)
        com = torch.stack((self.w_com_frac[ids] * W, th / 2, zero), -1)
        inertia = self.w_inertia_scale[ids, None] * mass_kg[:, None] / 12 * torch.stack(
            (th ** 2 + H ** 2, W ** 2 + H ** 2, W ** 2 + th ** 2), -1)
        model.body_mass[ids, self.door_id] = mass_kg
        model.body_ipos[ids, self.door_id] = com
        model.body_inertia[ids, self.door_id] = inertia
        mh = self.w_handle_mass[ids]
        model.body_mass[ids, self.handle_id] = mh.clamp_min(1e-4)
        model.body_inertia[ids, self.handle_id] = (mh.clamp_min(1e-4) * 1e-3)[:, None].expand(-1, 3)
        # derived constants of the single hinge (what mjwarp set_const_0 / set_const would give): inertia about
        # the axis incl. armature -> dof_invweight0; per body: translational J M^-1 J^T mean over 3 axes at the COM
        # (r^2 / 3M, r = distance of the COM from the axis), rotational 1 / 3M
        hpos = model.body_pos[ids, self.handle_id]
        r_door2 = com[:, 0] ** 2 + com[:, 1] ** 2
        r_handle2 = hpos[:, 0] ** 2 + hpos[:, 1] ** 2
        axis_inertia = inertia[:, 2] + mass_kg * r_door2 + mh * r_handle2 + self.w_armature[ids]
        model.dof_invweight0[ids, self.hinge_dof[0]] = 1.0 / axis_inertia
        for body, r2 in ((self.door_id, r_door2), (self.handle_id, r_handle2)):
            model.body_invweight0[ids, body] = torch.stack((r2 / (3 * axis_inertia), 1.0 / (3 * axis_inertia)), -1)
        qpos = self.init_qpos.expand(n, -1).clone()
        qpos[:, self.hinge_qpos[0]] = self.w_sigma[ids] * theta0
        self.sim.data.qpos[ids] = qpos
        self.sim.data.qvel[ids] = 0
        self.sim.data.ctrl[ids] = 0
        self.sim.data.ctrl[ids, 7:] = self.home[7:9]
        self.sim.forward()
        self.scene.update(0.0)

    def set_init_arm(self, q7) -> None:
        q = self.torch.as_tensor(q7, dtype=self.torch.float32, device=self.device)
        if q.shape != (7,):
            raise ValueError("expected 7 arm joint angles")
        self.init_qpos = self.home.clone()
        self.init_qpos[:7] = q

    def close(self):
        self.wp.synchronize_device(self.device)
