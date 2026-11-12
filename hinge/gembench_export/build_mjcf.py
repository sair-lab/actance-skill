"""Rebuild an exported RLBench/CoppeliaSim scene (export_rlbench_scene.py) as a MuJoCo MJCF.

Every CoppeliaSim joint becomes a MuJoCo body whose frame is the joint frame (axis = local z); shapes,
dummies and cameras attach to the body of their nearest ancestor joint (or the world). Joint `ref`
equals the exported CoppeliaSim position, so MuJoCo qpos reads the same values as CoppeliaSim.
Geoms, one per compound-shape element:
  respondable & renderable -> collides and renders (group 0)
  renderable only          -> visual (group 1, no contacts)
  respondable only         -> collision (group 3, hidden from cameras)
Only objects in visible layers 1-8 render, as for CoppeliaSim vision sensors.
  python build_mjcf.py <export_dir>   -> <export_dir>/mjcf/scene.xml
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation as R

VISIBLE_LAYERS = 0x00FF
# CoppeliaSim vision sensors look along +z with image x to the left; MuJoCo cameras look along -z.
CAM_FLIP = np.diag([-1.0, 1.0, -1.0])


def T(m):
    return np.array(m, dtype=float)


def quat_wxyz(rot):
    x, y, z, w = R.from_matrix(rot).as_quat()
    return f"{w:.8f} {x:.8f} {y:.8f} {z:.8f}"


def vec(v):
    return " ".join(f"{x:.8f}" for x in v)


class Builder:
    def __init__(self, export_dir: Path):
        self.src = export_dir
        self.out = export_dir / "mjcf"
        (self.out / "assets").mkdir(parents=True, exist_ok=True)
        self.scene = json.loads((export_dir / "scene.json").read_text())
        s = self.scene
        self.objs = {r["name"]: r for k in ("shapes", "joints", "dummies", "others") for r in s[k]}
        self.joints = {r["name"]: r for r in s["joints"]}
        self.assets, self.body_items = [], {}
        self.massive_bodies = set()

    def owner(self, name):
        """Nearest ancestor joint (the object itself excluded) or None for the world."""
        p = self.objs[name]["parent"]
        while p is not None:
            if p in self.joints:
                return p
            p = self.objs[p]["parent"] if p in self.objs else None
        return None

    def root(self, name):
        """Top-level ancestor (the CoppeliaSim model the object belongs to)."""
        while self.objs.get(name, {}).get("parent") is not None:
            name = self.objs[name]["parent"]
        return name

    def body_T(self, owner):
        return np.eye(4) if owner is None else T(self.joints[owner]["matrix"])

    def add(self, owner, xml):
        self.body_items.setdefault(owner, []).append(xml)

    def mesh_asset(self, shape, idx, el, rel, inertia="shell"):
        d = np.load(self.src / "meshes" / el["file"])
        v, f = d["vertices"], d["faces"].astype(int)
        v = (rel[:3, :3] @ v.T).T + rel[:3, 3]  # bake shape->body transform into the vertices
        name = f"{shape['name']}_{idx}"
        obj = self.out / "assets" / f"{name}.obj"
        lines = []
        tex = el["has_texture"] and d["texture_coords"].shape[0] == f.size
        if tex:  # uv given per face corner: unindex
            vv = v[f.reshape(-1)]
            uv = d["texture_coords"]
            lines += [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in vv]
            lines += [f"vt {a:.6f} {b:.6f}" for a, b in uv]
            lines += [f"f {3*i+1}/{3*i+1} {3*i+2}/{3*i+2} {3*i+3}/{3*i+3}" for i in range(len(f))]
            img = d["texture"]
            Image.fromarray(img[..., :3]).save(self.out / "assets" / f"{name}.png")
            self.assets.append(f'<texture name="{name}" type="2d" file="assets/{name}.png"/>')
        else:
            lines += [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in v]
            lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in f]
        obj.write_text("\n".join(lines) + "\n")
        c = el["colors"]
        rgba = f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1"
        spec = float(np.mean(c[3:6])) if len(c) >= 6 else 0.2
        if tex:
            # CoppeliaSim modulates the texture with the material's diffuse colour
            self.assets.append(f'<material name="{name}" texture="{name}" rgba="{rgba}" specular="0"/>')
        else:
            self.assets.append(f'<material name="{name}" rgba="{rgba}" specular="0"/>')
        self.assets.append(f'<mesh name="{name}" file="assets/{name}.obj" inertia="{inertia}"/>')
        return name

    def shapes(self):
        for s in self.scene["shapes"]:
            if s["name"] == "workspace":  # RLBench's workspace boundary marker; never seen by the cameras
                continue
            visible = s.get("renderable", False) and bool(s["visibility_layer"] & VISIBLE_LAYERS)
            collide = s["respondable"]
            if not (visible or collide):
                continue
            own = self.owner(s["name"])
            rel = np.linalg.inv(self.body_T(own)) @ T(s["matrix"])
            # Mass: RLBench's per-shape mass, split over the convex pieces by volume. MuJoCo then derives
            # COM and inertia from the solid convex geometry (CoppeliaSim's stored inertias are placeholders).
            shares = [0.0] * len(s["elements"])
            if s["dynamic"] and collide and s["mass"] > 0 and own is not None:
                vols = [trimesh.convex.convex_hull(np.load(self.src / "meshes" / el["file"])["vertices"]).volume
                        for el in s["elements"]]
                shares = [s["mass"] * v / sum(vols) for v in vols] if sum(vols) > 0 else shares
                if sum(shares) > 0:
                    self.massive_bodies.add(own)
            for i, el in enumerate(s["elements"]):
                m = self.mesh_asset(s, i, el, rel, inertia="convex" if shares[i] > 0 else "shell")
                # robot geoms never collide with each other (RLBench ignores self-collision);
                # environment geoms collide with the robot and with each other
                col = 'contype="2" conaffinity="1"' if self.root(s["name"]) == "Panda" else 'contype="1" conaffinity="3"'
                if visible and collide:
                    attrs = f'group="0" {col}'
                elif visible:
                    attrs = 'group="1" contype="0" conaffinity="0"'
                else:
                    attrs = f'group="3" rgba="0.5 0.5 0.5 0.3" {col}'
                mat = "" if not visible else f' material="{m}"'
                key = own if own is not None else ("static", self.root(s["name"]))
                self.add(key, f'<geom name="{m}" type="mesh" mesh="{m}"{mat} {attrs} mass="{shares[i]:.6f}"/>')

    def sites_and_cams(self):
        for d in self.scene["dummies"]:
            own = self.owner(d["name"])
            rel = np.linalg.inv(self.body_T(own)) @ T(d["matrix"])
            self.add(own, f'<site name="{d["name"]}" pos="{vec(rel[:3,3])}" quat="{quat_wxyz(rel[:3,:3])}" size="0.005" group="5"/>')
        # video camera of the GemBench recorder: a 640x360 VisionSensor (60 deg on the long side)
        for d in self.scene["dummies"]:
            if d["name"] == "cam_cinematic_placeholder":
                rel = T(d["matrix"])
                fovy = np.degrees(2 * np.arctan(np.tan(np.radians(30)) * 360 / 640))
                self.add(None, f'<camera name="cinematic" pos="{vec(rel[:3,3])}" quat="{quat_wxyz(rel[:3,:3] @ CAM_FLIP)}" fovy="{fovy:.4f}"/>')
        for cam, c in self.scene["cameras"].items():
            own = self.owner(c["name"])
            rel = np.linalg.inv(self.body_T(own)) @ T(c["matrix"])
            rot = rel[:3, :3] @ CAM_FLIP
            self.add(own, f'<camera name="{cam}" pos="{vec(rel[:3,3])}" quat="{quat_wxyz(rot)}" fovy="{c["perspective_angle_deg"]:.4f}"/>')

    def body_xml(self, jname, indent):
        j = self.joints[jname]
        parent = self.owner(jname)
        rel = np.linalg.inv(self.body_T(parent)) @ T(j["matrix"])
        lo, span = j["interval"]
        hi = lo + span
        lo, hi = min(lo, j["position"]), max(hi, j["position"])  # e.g. laptop lid starts 2 deg past its limit
        span = hi - lo
        is_robot = jname.startswith("Panda")
        attrs = ' gravcomp="1"' if is_robot else ""
        pad = "  " * indent
        out = [f'{pad}<body name="{jname}" pos="{vec(rel[:3,3])}" quat="{quat_wxyz(rel[:3,:3])}"{attrs}>']
        jt = "hinge" if j["joint_type"] == "REVOLUTE" else "slide"
        rng = "" if j["cyclic"] else f' range="{lo:.6f} {lo+span:.6f}"'
        damp = "5" if is_robot else "0.01"
        # CoppeliaSim idiom for joint friction: motor on, target velocity 0, no control loop, max torque F
        fric = ""
        if not is_robot and j.get("motor_enabled") and not j.get("control_loop_enabled") and abs(j.get("target_velocity", 0)) < 1e-6:
            fric = f' frictionloss="{j["max_force"]:.4f}"'
        out.append(f'{pad}  <joint name="{jname}" type="{jt}" axis="0 0 1" ref="{j["position"]:.8f}"{rng} damping="{damp}"{fric} armature="0.01"/>')
        if jname not in self.massive_bodies:  # nothing with mass attached: tiny placeholder
            out.append(f'{pad}  <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>')
        out += [pad + "  " + x for x in self.body_items.get(jname, [])]
        for child in self.joints:
            if self.owner(child) == jname:
                out += self.body_xml(child, indent + 1)
        out.append(f"{pad}</body>")
        return out

    def body_mass(self, jname):
        return sum(s["mass"] for s in self.scene["shapes"] if s["dynamic"] and self.owner(s["name"]) == jname)

    def excludes(self):
        """No contacts across a joint (CoppeliaSim: parts of one model don't collide with each other).
        Explicit excludes are needed because MuJoCo treats static bodies as the world."""
        out = []
        for jn in self.joints:
            parent = self.owner(jn)
            pbody = parent if parent is not None else f"static_{self.root(jn)}"
            out.append(f'<exclude body1="{pbody}" body2="{jn}"/>')
        return out

    def actuators(self):
        acts = []
        for n in self.joints:
            if n.startswith("Panda_joint"):
                acts.append(f'<position name="act_{n}" joint="{n}" kp="2000" kv="100" forcerange="-300 300"/>')
            elif n.startswith("Panda_gripper_joint"):
                acts.append(f'<position name="act_{n}" joint="{n}" kp="400" kv="20" forcerange="-40 40" ctrlrange="0 0.04"/>')
        return acts

    def build(self):
        self.shapes()
        self.sites_and_cams()
        world = ["    " + x for x in self.body_items.get(None, [])]
        models = sorted({k[1] for k in self.body_items if isinstance(k, tuple)} |
                        {self.root(j) for j in self.joints if self.owner(j) is None})
        for model in models:
            world.append(f'    <body name="static_{model}">')
            world += ["      " + x for x in self.body_items.get(("static", model), [])]
            for jn in self.joints:
                if self.owner(jn) is None and self.root(jn) == model:
                    world += self.body_xml(jn, 3)
            world.append("    </body>")
        lights = []
        for o in self.scene["others"]:
            if o["name"].startswith("DefaultLight"):
                p = T(o["matrix"])[:3, 3]
                lights.append(f'    <light name="{o["name"]}" pos="{vec(p)}" directional="false" castshadow="false" diffuse="1 1 1" specular="0 0 0" attenuation="1 0 0"/>')
        # the fingers are coupled in RLBench; keep them symmetric
        eq = '<joint joint1="Panda_gripper_joint1" joint2="Panda_gripper_joint2" polycoef="0 1 0 0 0"/>'
        xml = "\n".join([
            f'<mujoco model="{self.scene["taskvar"]}">',
            '  <compiler angle="radian" inertiafromgeom="auto" autolimits="true"/>',
            '  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>',
            '  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.1 0.1 0.1" specular="0 0 0"/>'
            '<global offwidth="1280" offheight="720"/><quality shadowsize="0"/></visual>',
            "  <default><geom condim=\"4\" friction=\"1 0.02 0.001\" solref=\"0.004 1\"/></default>",
            "  <asset>", *["    " + a for a in self.assets], "  </asset>",
            "  <worldbody>", *lights, *world, "  </worldbody>",
            "  <contact>", *["    " + x for x in self.excludes()], "  </contact>",
            "  <equality>", "    " + eq, "  </equality>",
            "  <actuator>", *["    " + a for a in self.actuators()], "  </actuator>",
            "</mujoco>"])
        (self.out / "scene.xml").write_text(xml)
        return self.out / "scene.xml"


if __name__ == "__main__":
    p = Builder(Path(sys.argv[1])).build()
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(p))
    print(p, "nbody", m.nbody, "njnt", m.njnt, "ngeom", m.ngeom, "ncam", m.ncam, "nu", m.nu)
