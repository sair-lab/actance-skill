"""A procedural 1-D slide prop in ONE mjlab simulation: every world has its own panel, bar handle, slide direction,
travel, pose and physics (generic 1-D slide pretraining: drawers, sliding doors / windows, anything that translates).

Only the moving part exists: a panel with a bar handle, no cabinet, frame, table or floor. The model is compiled once
and its per-world fields are rewritten at every reset (mjlab expand_model_fields; mujoco_warp keeps body_pos /
body_quat / body_ipos / body_mass / body_inertia / jnt_range / dof_* / geom_size / geom_pos / geom_rbound /
geom_aabb per world), as hinge/sim/prop_batch.py does for hinged props.

Bodies
  prop_root     posed per world (robot-base frame); its local +x is the slide direction ("rail frame")
  prop_slider   slide joint along the root's +x, range [0, L] per world; s = joint position
  prop_panel    turned by Q (per world) relative to the slider, so the slide direction in the panel frame is
                a_p = Q^T e_x (normal, in-plane or oblique). Panel frame: the outer face is y = 0, outward normal
                +y (the side the hand comes from), the panel box spans x +-W/2, y in [-t, 0], z +-H/2
  prop_handle   bar centre at (hx, d, hz) in the panel frame, turned by alpha about the normal (y): bar
                direction (sin alpha, 0, cos alpha); a box bar with two posts back to the face
Handle shapes (bar only): 0 square, 1 round (a second box turned 45 deg about the bar: octagonal), 2 flat (in-plane
half width rb x aspect). Collision bits: prop geoms contype / conaffinity 1 / 1, as the robot's (parts of the prop
never touch each other: parent-child pairs are filtered).

Physics per world (zero gravity always): moving mass (panel + handle), slide damping, armature and Coulomb friction
(N). The derived constants the solver scales constraint softness with (dof_invweight0, body_invweight0; mjwarp
set_const would redo them for ALL worlds) are written analytically for the single slide joint.

Per-world panel-frame quantities used by slide_rl/slide_env.py: handle_local (bar centre), bar_local, axis_local
(a_p), normal_local (+y), travel L.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT_XML = ROOT / "scene/wooden_cabinet.xml"

PROP_COLOR = (0.62, 0.64, 0.68, 1.0)
HANDLE_COLOR = (0.15, 0.15, 0.17, 1.0)
SLIDER_MASS_KG = 1e-3
HANDLE_GEOMS = ("prop_bar", "prop_bar_b")          # the grasped parts (pads on these = holding)


def _absolute_assets(spec, xml: Path) -> None:
    import mujoco
    for asset in list(spec.meshes) + list(spec.textures):
        if asset.file and not Path(asset.file).is_absolute():
            sub = spec.meshdir if isinstance(asset, mujoco.MjsMesh) else spec.texturedir
            asset.file = str((xml.parent / (sub or "") / asset.file).resolve())


def slide_unit_spec(physics_only: bool = False):
    """The Panda of scene/wooden_cabinet.xml (cabinet removed) + the parametric slide prop (nominal sizes; rewritten
    per world)."""
    import mujoco
    unit = mujoco.MjSpec.from_file(str(UNIT_XML))
    _absolute_assets(unit, UNIT_XML)
    unit.delete(unit.body("wooden_cabinet_1_main"))
    box = mujoco.mjtGeom.mjGEOM_BOX

    def geom(body, name, size, pos, rgba, quat=None):
        g = body.add_geom(name=name, type=box, size=list(size), pos=list(pos), rgba=list(rgba))
        g.contype, g.conaffinity, g.group = 1, 1, 2
        g.friction = [1.0, 0.005, 0.0001]
        if quat is not None:
            g.quat = list(quat)
        return g

    root = unit.worldbody.add_body(name="prop_root", pos=[5.0, 0.0, 0.0])
    slider = root.add_body(name="prop_slider")
    slider.add_joint(name="prop_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0.0, 0.3],
                     limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=1.0, armature=0.01, frictionloss=2.0)
    slider.explicitinertial = True
    slider.mass, slider.ipos, slider.inertia = SLIDER_MASS_KG, [0, 0, 0], [1e-6, 1e-6, 1e-6]
    panel = slider.add_body(name="prop_panel")
    panel.explicitinertial = True
    panel.mass, panel.ipos, panel.inertia = 1.0, [0.0, -0.01, 0.0], [0.01, 0.01, 0.01]
    geom(panel, "prop_panel_box", (0.2, 0.01, 0.2), (0.0, -0.01, 0.0), PROP_COLOR)
    handle = panel.add_body(name="prop_handle", pos=[0.0, 0.04, 0.0])
    handle.explicitinertial = True
    handle.mass, handle.ipos, handle.inertia = 0.05, [0, 0, 0], [1e-4, 1e-4, 1e-4]
    geom(handle, "prop_bar", (0.01, 0.01, 0.08), (0, 0, 0), HANDLE_COLOR)
    turn = math.radians(45.0) / 2
    geom(handle, "prop_bar_b", (0.01, 0.01, 0.08), (0, 0, 0), HANDLE_COLOR, (math.cos(turn), 0.0, 0.0, math.sin(turn)))
    geom(handle, "prop_post_a", (0.006, 0.02, 0.006), (0, -0.02, 0.07), HANDLE_COLOR)
    geom(handle, "prop_post_b", (0.006, 0.02, 0.006), (0, -0.02, -0.07), HANDLE_COLOR)
    home = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:9]
    for key in list(unit.keys):
        unit.delete(key)
    unit.add_key(name="home", qpos=list(home) + [0.0])
    if physics_only:
        for g in list(unit.geoms):
            if g.contype == 0 and g.conaffinity == 0:
                unit.delete(g)
    return unit


def rail_rotation(axis_p, torch):
    """Q (N, 3, 3) with first row a_p: the panel's rotation relative to the slider (Q^T e_x = a_p)."""
    ref = torch.where((axis_p[:, 2].abs() < 0.9)[:, None], torch.tensor([0.0, 0.0, 1.0], device=axis_p.device),
                      torch.tensor([1.0, 0.0, 0.0], device=axis_p.device))
    u = torch.linalg.cross(ref, axis_p)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    w = torch.linalg.cross(axis_p, u)
    return torch.stack((axis_p, u, w), 1)


class SlidePropBatch:
    def __init__(self, num_envs=1024, nconmax=48, njmax=256, physics_only=False):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        import mujoco
        import numpy as np
        import torch
        import warp as wp
        from mjlab.actuator import XmlActuatorCfg
        from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        self.torch, self.wp, self.num_envs, self.device = torch, wp, num_envs, "cuda:0"
        n = num_envs
        self.config = json.loads((ROOT / "scene/config.json").read_text())
        self.timestep = self.config["physics_timestep"]
        wp.config.kernel_cache_dir = str(ROOT / "cache/warp")
        articulation = EntityArticulationInfoCfg(actuators=(
            XmlActuatorCfg(target_names_expr=("robot0_joint[1-7]",)),
            XmlActuatorCfg(target_names_expr=("gripper0_finger_joint[12]",))))
        entity = EntityCfg(articulation=articulation, spec_fn=lambda: slide_unit_spec(physics_only),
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
        name = lambda kind, nm: mujoco.mj_name2id(m, kind, "unit/" + nm)  # noqa: E731
        body = lambda nm: name(mujoco.mjtObj.mjOBJ_BODY, nm)  # noqa: E731
        geom = lambda nm: name(mujoco.mjtObj.mjOBJ_GEOM, nm)  # noqa: E731
        self.base_id, self.eef_id = body("robot0_base"), body("gripper0_eef")
        self.root_id, self.slider_id = body("prop_root"), body("prop_slider")
        self.door_body, self.handle_id = body("prop_panel"), body("prop_handle")      # door_body: the moving panel
        self.g_panel, self.g_bar, self.g_bar_b = geom("prop_panel_box"), geom("prop_bar"), geom("prop_bar_b")
        self.g_posts = (geom("prop_post_a"), geom("prop_post_b"))
        self.handle_geoms = [self.g_bar, self.g_bar_b]
        self.prop_geoms = [self.g_panel, self.g_bar, self.g_bar_b, *self.g_posts]
        joint = name(mujoco.mjtObj.mjOBJ_JOINT, "prop_slide")
        if m.nu != 9 or min(self.base_id, self.eef_id, self.root_id, self.door_body, self.handle_id, joint, *self.prop_geoms) < 0:
            raise ValueError(f"unexpected layout nu={m.nu}")
        self.joint_id = joint
        self.door_qpos, self.door_dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        if self.door_qpos != 9 or m.nq != 10 or m.nv != 10:
            raise ValueError(f"unexpected layout nq={m.nq} nv={m.nv}")
        self.sim.expand_model_fields(("body_pos", "body_quat", "body_ipos", "body_mass", "body_inertia", "jnt_range",
                                      "dof_frictionloss", "dof_damping", "dof_armature", "dof_invweight0",
                                      "body_invweight0", "geom_size", "geom_pos", "geom_rbound", "geom_aabb"))
        home = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:9]
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=self.device)  # noqa: E731
        self.home = torch.zeros(m.nq, device=self.device)
        self.home[:9] = t(home)
        cpu = mujoco.MjData(m)
        mujoco.mj_forward(m, cpu)
        self.base_world = t(cpu.xpos[self.base_id])
        if abs(cpu.xmat[self.base_id].reshape(3, 3) - np.eye(3)).max() > 1e-6:
            raise ValueError("robot base is expected to be world-aligned")
        parent = int(m.body_parentid[self.root_id])
        if abs(cpu.xpos[parent]).max() > 1e-9 or abs(cpu.xmat[parent].reshape(3, 3) - np.eye(3)).max() > 1e-9:
            raise ValueError("prop root's parent must be the world frame (origin, unrotated)")
        z = lambda *shape: torch.zeros(shape, device=self.device)  # noqa: E731
        self.handle_local, self.bar_local, self.axis_local = z(n, 3), z(n, 3), z(n, 3)
        self.bar_local[:, 2] = 1.0
        self.axis_local[:, 1] = 1.0
        self.normal_local = t([0.0, 1.0, 0.0])
        self.travel = torch.full((n,), 0.3, device=self.device)
        self.rotations = torch.eye(3, device=self.device).repeat(n, 1, 1)     # panel rotation, base frame
        self.handle_start = z(n, 3)                                           # bar centre at s0, base frame

    # ------------------------------------------------------------------ per-world geometry
    def set_geometry(self, ids, geo: dict) -> None:
        """Write the props of worlds ids. geo (per world): W, H, t (panel), hshape (0 square / 1 round / 2 flat), aspect,
        rb (bar half thickness), Lb (bar length), d (bar centre to the outer face), hx, hz (bar centre on the face),
        alpha (bar angle about the normal), axis_p (slide direction, panel frame), travel."""
        torch = self.torch
        model = self.sim.model
        n = len(ids)
        f = {k: v.to(self.device).float() for k, v in geo.items()}
        W, H, th = f["W"], f["H"], f["t"]
        zero = torch.zeros(n, device=self.device)

        def set_geom(g, half, pos):
            model.geom_size[ids, g] = half
            model.geom_pos[ids, g] = pos
            model.geom_rbound[ids, g] = torch.linalg.vector_norm(half, dim=-1)
            model.geom_aabb[ids, g, 0] = 0.0
            model.geom_aabb[ids, g, 1] = half

        set_geom(self.g_panel, torch.stack((W / 2, th / 2, H / 2), -1), torch.stack((zero, -th / 2, zero), -1))
        hshape = f["hshape"].long()
        rb, Lb, d = f["rb"], f["Lb"], f["d"]
        aspect = torch.where(hshape == 2, f["aspect"], torch.ones_like(rb))
        set_geom(self.g_bar, torch.stack((rb * aspect, rb, Lb / 2), -1), torch.stack((zero, zero, zero), -1))
        inner = 0.5 * torch.minimum(rb * aspect, rb)
        twin = torch.where((hshape == 1)[:, None], torch.stack((rb, rb, Lb / 2), -1), torch.stack((inner, inner, 0.9 * Lb / 2), -1))
        set_geom(self.g_bar_b, twin, torch.stack((zero, zero, zero), -1))
        post_r = (0.6 * torch.minimum(rb * aspect, rb)).clamp(min=0.004)
        for g, sign in zip(self.g_posts, (1.0, -1.0)):
            set_geom(g, torch.stack((post_r, d / 2, post_r), -1), torch.stack((zero, -d / 2, sign * (Lb / 2 - post_r)), -1))
        handle_pos = torch.stack((f["hx"], d, f["hz"]), -1)
        model.body_pos[ids, self.handle_id] = handle_pos
        half = f["alpha"] / 2
        model.body_quat[ids, self.handle_id] = torch.stack((half.cos(), zero, half.sin(), zero), -1)
        axis_p = f["axis_p"] / torch.linalg.vector_norm(f["axis_p"], dim=-1, keepdim=True)
        model.body_quat[ids, self.door_body] = _quat_from_matrix(rail_rotation(axis_p, torch), torch)
        model.jnt_range[ids, self.joint_id] = torch.stack((zero, f["travel"]), -1)
        self.handle_local[ids] = handle_pos
        self.bar_local[ids] = torch.stack((f["alpha"].sin(), zero, f["alpha"].cos()), -1)
        self.axis_local[ids] = axis_p
        self.travel[ids] = f["travel"]

    def reset(self, ids, rotation, handle_start, start, physics: dict) -> None:
        """Pose (panel rotation (n, 3, 3) and bar centre at s0 (n, 3), base frame), s0 and physics (mass, handle_mass,
        damping, armature, friction per world) for worlds ids; set_geometry(ids, ...) comes first."""
        torch = self.torch
        model = self.sim.model
        n = len(ids)
        self.sim.reset(ids)
        axis = torch.bmm(rotation, self.axis_local[ids].unsqueeze(-1)).squeeze(-1)
        root_pos = handle_start - start[:, None] * axis - torch.bmm(rotation, self.handle_local[ids].unsqueeze(-1)).squeeze(-1)
        q = rail_rotation(self.axis_local[ids], torch)
        model.body_pos[ids, self.root_id] = self.base_world + root_pos
        model.body_quat[ids, self.root_id] = _quat_from_matrix(rotation @ q.transpose(1, 2), torch)
        self.rotations[ids], self.handle_start[ids] = rotation, handle_start
        p = {k: v.to(self.device).float() for k, v in physics.items()}
        mass, mh = p["mass"], p["handle_mass"]
        W, th, H = (model.geom_size[ids, self.g_panel, i] * 2 for i in range(3))
        model.body_mass[ids, self.door_body] = mass
        model.body_ipos[ids, self.door_body] = torch.stack((torch.zeros_like(W), -th / 2, torch.zeros_like(W)), -1)
        model.body_inertia[ids, self.door_body] = mass[:, None] / 12 * torch.stack((th ** 2 + H ** 2, W ** 2 + H ** 2, W ** 2 + th ** 2), -1)
        model.body_mass[ids, self.handle_id] = mh
        model.body_inertia[ids, self.handle_id] = (mh * 1e-3)[:, None].expand(-1, 3)
        dof = self.door_dof
        model.dof_damping[ids, dof] = p["damping"]
        model.dof_armature[ids, dof] = p["armature"]
        model.dof_frictionloss[ids, dof] = p["friction"]
        # derived constants of the single slide joint (mjwarp set_const would give these): 1 / (moving mass +
        # armature) for the dof; per moving body translational trace(J M^-1 J^T) / 3 = 1 / (3 (M + armature)),
        # rotational 0 (a slide joint does not rotate anything)
        total = mass + mh + SLIDER_MASS_KG + p["armature"]
        model.dof_invweight0[ids, dof] = 1.0 / total
        for b in (self.slider_id, self.door_body, self.handle_id):
            model.body_invweight0[ids, b] = torch.stack((1.0 / (3 * total), torch.zeros_like(total)), -1)
        qpos = self.home.expand(n, -1).clone()
        qpos[:, self.door_qpos] = start
        self.sim.data.qpos[ids] = qpos
        self.sim.data.qvel[ids] = 0
        self.sim.data.ctrl[ids] = 0
        self.sim.data.ctrl[ids, 7:] = self.home[7:9]
        self.sim.forward()
        self.scene.update(0.0)

    def close(self):
        self.wp.synchronize_device(self.device)


def _quat_from_matrix(r, torch):
    """Rotation matrices (N, 3, 3) -> quaternions (w, x, y, z)."""
    m00, m11, m22 = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    w = torch.sqrt((1 + m00 + m11 + m22).clamp_min(1e-12)) / 2
    x = torch.sqrt((1 + m00 - m11 - m22).clamp_min(1e-12)) / 2
    y = torch.sqrt((1 - m00 + m11 - m22).clamp_min(1e-12)) / 2
    z = torch.sqrt((1 - m00 - m11 + m22).clamp_min(1e-12)) / 2
    x = torch.copysign(x, r[:, 2, 1] - r[:, 1, 2])
    y = torch.copysign(y, r[:, 0, 2] - r[:, 2, 0])
    z = torch.copysign(z, r[:, 1, 0] - r[:, 0, 1])
    q = torch.stack((w, x, y, z), -1)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
