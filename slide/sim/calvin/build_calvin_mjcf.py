"""Convert a CALVIN play-table scene (PyBullet URDFs) into one MuJoCo MJCF file.

Mirrors how calvin_env loads the scene: table and blocks at globalScaling 0.8 (PyBullet
also scales prismatic joint values and limits, so joint positions stay in metres), the
Panda (panda_longer_finger.urdf) unscaled on a fixed base, CALVIN's static and gripper
cameras, and PyBullet's default of no collisions inside one multibody. Visual OBJ files
are split per material (MuJoCo meshes carry one material); the concave table base is
decomposed with CoACD and the *_vhacd2.obj collision files are split into their parts.

  CALVIN_PATH=<CALVIN checkout> <python with eval/calvin/requirements.txt> sim/calvin/build_calvin_mjcf.py [--scene D]
      -> assets/calvin_mujoco/calvin_scene_<scene>.xml (+ meshes/, textures/)
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import shutil
import xml.etree.ElementTree as ET

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CALVIN_DATA = pathlib.Path(os.environ.get("CALVIN_PATH", "")) / "calvin_env/data"   # CALVIN_PATH: a CALVIN checkout
SCALE = 0.8                       # calvin scene global_scaling (table, blocks)
ROBOT_BASE = (-0.34, -0.46, 0.24)
TIMESTEP = 1.0 / 240.0
DOOR_FRICTION = 4.0               # calvin Door: VELOCITY_CONTROL motor with force 4
# Collision groups (contype bit, conaffinity mask): PyBullet has no collisions inside a
# multibody unless requested, so robot-robot and table-table pairs are off.
GROUPS = {"plane": (1, 2 | 8), "robot": (2, 1 | 4 | 8), "table": (4, 2 | 8), "block": (8, 1 | 2 | 4 | 8)}
# CALVIN static camera (merged_config.yaml) and gripper camera.
STATIC_CAM = dict(fovy=10, look_from=(2.871459009488717, -2.166602199425597, 2.555159848480571),
                  look_at=(-0.026242351159453392, -0.0302329882979393, 0.3920000493526459),
                  up=(0.4041403970338857, 0.22629790978217404, 0.8862616969685161))
GRIPPER_CAM_FOVY = 75
BLOCKS = {"block_red": "block_red_middle", "block_blue": "block_blue_small", "block_pink": "block_pink_big"}


# ---------------------------------------------------------------- OBJ helpers
def parse_obj(path: pathlib.Path):
    """Vertices, texcoords, normals and face groups keyed by (object, material)."""
    v, vt, vn, groups, order = [], [], [], {}, []
    obj, mtl, mtllib = "default", None, None
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "v":
            v.append([float(x) for x in parts[1:4]])
        elif tag == "vt":
            vt.append([float(x) for x in parts[1:3]])
        elif tag == "vn":
            vn.append([float(x) for x in parts[1:4]])
        elif tag in ("o", "g"):
            obj = parts[1] if len(parts) > 1 else "default"
        elif tag == "usemtl":
            mtl = parts[1] if len(parts) > 1 else None
        elif tag == "mtllib":
            mtllib = parts[1]
        elif tag == "f":
            face = []
            for token in parts[1:]:
                idx = token.split("/")
                vi = int(idx[0])
                ti = int(idx[1]) if len(idx) > 1 and idx[1] else None
                ni = int(idx[2]) if len(idx) > 2 and idx[2] else None
                face.append((vi if vi > 0 else len(v) + vi + 1,
                             None if ti is None else (ti if ti > 0 else len(vt) + ti + 1),
                             None if ni is None else (ni if ni > 0 else len(vn) + ni + 1)))
            key = (obj, mtl)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(face)
    return np.array(v), np.array(vt), np.array(vn), [(k, groups[k]) for k in order], mtllib


def parse_mtl(path: pathlib.Path) -> dict:
    materials, current = {}, None
    if not path.exists():
        return materials
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "newmtl":
            current = parts[1]
            materials[current] = {}
        elif current and parts[0] == "Kd":
            materials[current]["Kd"] = [float(x) for x in parts[1:4]]
        elif current and parts[0] == "map_Kd":
            materials[current]["map_Kd"] = parts[-1]
    return materials


def write_obj(path: pathlib.Path, v, vt, vn, faces) -> None:
    """Write the faces with compact indices; drop texcoords/normals unless every corner has them."""
    use_t = all(c[1] is not None for f in faces for c in f) and len(vt)
    use_n = all(c[2] is not None for f in faces for c in f) and len(vn)
    vmap, tmap, nmap, lines = {}, {}, {}, []
    def idx(table, key, source, prefix):
        if key not in table:
            table[key] = len(table) + 1
            lines.append(f"{prefix} " + " ".join(f"{x:.6f}" for x in source[key - 1]))
        return table[key]
    face_lines = []
    for f in faces:
        tokens = []
        for vi, ti, ni in f:
            token = str(idx(vmap, vi, v, "v"))
            if use_t or use_n:
                token += "/" + (str(idx(tmap, ti, vt, "vt")) if use_t else "")
            if use_n:
                token += "/" + str(idx(nmap, ni, vn, "vn"))
            tokens.append(token)
        face_lines.append("f " + " ".join(tokens))
    path.write_text("\n".join(lines + face_lines) + "\n")


def mesh_from_trimesh_parts(parts, out_dir: pathlib.Path, stem: str) -> list[str]:
    names = []
    for i, (vertices, faces) in enumerate(parts):
        name = f"{stem}_c{i}.obj"
        lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
        (out_dir / name).write_text("\n".join(lines) + "\n")
        names.append(name)
    return names


# ---------------------------------------------------------------- math
def rpy_to_quat(rpy) -> list[float]:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), \
        math.cos(y / 2), math.sin(y / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def fmt(values) -> str:
    return " ".join(f"{float(x):.9g}" for x in values)


def camera_xyaxes(look_from, look_at, up) -> str:
    forward = np.subtract(look_at, look_from)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    return fmt([*right, *true_up])


# ---------------------------------------------------------------- converter
class Builder:
    def __init__(self, out: pathlib.Path):
        self.out = out
        self.mesh_dir = out / "meshes"
        self.tex_dir = out / "textures"
        for d in (self.mesh_dir, self.tex_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.asset = ET.Element("asset")
        self.meshes: set[str] = set()
        self.textures: dict[str, str] = {}
        self.materials: set[str] = set()

    def texture(self, png: pathlib.Path) -> str:
        key = str(png)
        if key not in self.textures:
            name = f"tex_{png.parent.parent.name}_{png.stem}"
            shutil.copy(png, self.tex_dir / png.name)
            ET.SubElement(self.asset, "texture", name=name, type="2d", file=f"textures/{png.name}")
            self.textures[key] = name
        return self.textures[key]

    def material(self, name: str, rgba, texture: str | None = None, **extra) -> str:
        if name not in self.materials:
            attrs = {"name": name, "rgba": fmt(rgba), "specular": "0.2", "shininess": "0.3", **extra}
            if texture:
                attrs["texture"] = texture
            ET.SubElement(self.asset, "material", **attrs)
            self.materials.add(name)
        return name

    def mesh(self, file: str, scale: float) -> str:
        name = pathlib.Path(file).stem
        if name not in self.meshes:
            ET.SubElement(self.asset, "mesh", name=name, file=f"meshes/{file}", scale=fmt([scale] * 3))
            self.meshes.add(name)
        return name

    # --- geometry of one URDF <visual>/<collision>
    def visual_geoms(self, body, geometry, origin, source: pathlib.Path, prefix: str, scale: float, rgba) -> None:
        pos, quat = origin
        mesh = geometry.find("mesh")
        box = geometry.find("box")
        common = dict(pos=fmt(np.multiply(pos, scale)), quat=fmt(quat), contype="0", conaffinity="0", group="2")
        if box is not None:
            size = np.array([float(x) for x in box.get("size").split()]) * scale / 2
            ET.SubElement(body, "geom", type="box", size=fmt(size),
                          material=self.material(f"{prefix}_rgba", rgba), **common)
            return
        path = (source.parent / mesh.get("filename").replace("package://", "")).resolve()
        if path.suffix.lower() == ".stl":
            dst = f"{prefix}_{path.stem}.stl"
            shutil.copy(path, self.mesh_dir / dst)
            ET.SubElement(body, "geom", type="mesh", mesh=self.mesh(dst, scale),
                          material=self.material(f"{prefix}_rgba", rgba), **common)
            return
        v, vt, vn, groups, mtllib = parse_obj(path)
        mtls = parse_mtl(path.parent / mtllib) if mtllib else {}
        for i, ((_, mtl), faces) in enumerate(groups):
            info = mtls.get(mtl, {})
            file = f"{prefix}_{path.stem}_v{i}.obj"
            write_obj(self.mesh_dir / file, v, vt, vn, faces)
            # PyBullet's default (no URDF_USE_MATERIAL_COLORS_FROM_MTL) ignores the MTL colors: the
            # URDF rgba tints the MTL texture, if any.
            texture = None
            if "map_Kd" in info and (path.parent / info["map_Kd"]).exists():
                texture = self.texture((path.parent / info["map_Kd"]).resolve())
            mat = self.material(f"{prefix}_{path.stem}_m{i}", list(rgba), texture)
            ET.SubElement(body, "geom", type="mesh", mesh=self.mesh(file, scale), material=mat, **common)

    def collision_geoms(self, body, geometry, origin, source: pathlib.Path, prefix: str, scale: float,
                        group: str, friction: float, decompose: bool) -> None:
        pos, quat = origin
        contype, conaffinity = GROUPS[group]
        common = dict(pos=fmt(np.multiply(pos, scale)), quat=fmt(quat), contype=str(contype),
                      conaffinity=str(conaffinity), group="3", friction=f"{friction} 0.005 0.0001", rgba="0.5 0.5 0.8 0.3")
        box = geometry.find("box")
        if box is not None:
            size = np.array([float(x) for x in box.get("size").split()]) * scale / 2
            ET.SubElement(body, "geom", type="box", size=fmt(size), **common)
            return
        path = (source.parent / geometry.find("mesh").get("filename").replace("package://", "")).resolve()
        stem = f"{prefix}_{path.stem}"
        if path.suffix.lower() == ".stl":
            shutil.copy(path, self.mesh_dir / f"{stem}.stl")
            files = [f"{stem}.stl"]
        elif decompose:
            import coacd
            import trimesh
            tm = trimesh.load(path, force="mesh", process=False)
            parts = coacd.run_coacd(coacd.Mesh(tm.vertices, tm.faces), threshold=0.02, max_convex_hull=64)
            files = mesh_from_trimesh_parts(parts, self.mesh_dir, stem)
        else:
            v, vt, vn, groups, _ = parse_obj(path)
            by_object: dict[str, list] = {}
            for (obj, _), faces in groups:
                by_object.setdefault(obj, []).extend(faces)
            files = []
            for i, faces in enumerate(by_object.values()):
                file = f"{stem}_c{i}.obj"
                write_obj(self.mesh_dir / file, v, [], [], [[(c[0], None, None) for c in f] for f in faces])
                files.append(file)
        for file in files:
            ET.SubElement(body, "geom", type="mesh", mesh=self.mesh(file, scale), **common)

    # --- URDF tree
    def urdf(self, parent, urdf_path: pathlib.Path, prefix: str, scale: float, base_pos, group: str,
             friction: float, decompose_links: set[str] = frozenset(), frictions: dict | None = None,
             joint_friction: dict | None = None):
        root = ET.parse(urdf_path).getroot()
        colors = {m.get("name"): [float(x) for x in m.find("color").get("rgba").split()]
                  for m in root.findall("material") if m.find("color") is not None}
        links = {link.get("name"): link for link in root.findall("link")}
        joints = root.findall("joint")
        children = {j.find("child").get("link") for j in joints}
        base = next(name for name in links if name not in children)
        bodies = {}

        def origin_of(element):
            o = element.find("origin") if element is not None else None
            xyz = [float(x) for x in o.get("xyz", "0 0 0").split()] if o is not None else [0, 0, 0]
            rpy = [float(x) for x in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
            return xyz, rpy_to_quat(rpy)

        def fill(body, name):
            link = links[name]
            inertial = link.find("inertial")
            if inertial is not None and float(inertial.find("mass").get("value")) > 0 and body.get("name") != f"{prefix}{base}":
                xyz, quat = origin_of(inertial)
                I = inertial.find("inertia")
                g = {k: float(I.get(k, 0)) * scale * scale for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
                tensor = np.array([[g["ixx"], g["ixy"], g["ixz"]], [g["ixy"], g["iyy"], g["iyz"]],
                                   [g["ixz"], g["iyz"], g["izz"]]])
                rot = quat_to_matrix(quat)       # fullinertia cannot be combined with an inertial quat
                tensor = rot @ tensor @ rot.T
                full = [tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]
                ET.SubElement(body, "inertial", pos=fmt(np.multiply(xyz, scale)),
                              mass=inertial.find("mass").get("value"), fullinertia=fmt(full))
            for vis in link.findall("visual"):
                mat = vis.find("material")
                rgba = [1, 1, 1, 1]
                if mat is not None:
                    color = mat.find("color")
                    rgba = [float(x) for x in color.get("rgba").split()] if color is not None else \
                        colors.get(mat.get("name"), rgba)
                self.visual_geoms(body, vis.find("geometry"), origin_of(vis), urdf_path, f"{prefix}{name}", scale, rgba)
            for col in link.findall("collision"):
                self.collision_geoms(body, col.find("geometry"), origin_of(col), urdf_path, f"{prefix}{name}", scale,
                                     group, (frictions or {}).get(name, friction), name in decompose_links)
            ET.SubElement(body, "site", name=f"{prefix}{name}", size="0.005", rgba="1 0 0 0", group="4")

        base_body = ET.SubElement(parent, "body", name=f"{prefix}{base}", pos=fmt(base_pos))
        bodies[base] = base_body
        fill(base_body, base)
        pending = list(joints)
        while pending:
            for joint in list(pending):
                p_name = joint.find("parent").get("link")
                if p_name not in bodies:
                    continue
                c_name = joint.find("child").get("link")
                xyz, quat = origin_of(joint)
                body = ET.SubElement(bodies[p_name], "body", name=f"{prefix}{c_name}", pos=fmt(np.multiply(xyz, scale)),
                                     quat=fmt(quat))
                bodies[c_name] = body
                kind = joint.get("type")
                if kind in ("revolute", "prismatic", "continuous"):
                    axis = joint.find("axis").get("xyz") if joint.find("axis") is not None else "1 0 0"
                    attrs = {"name": f"{prefix}{joint.get('name')}", "axis": axis,
                             "type": "hinge" if kind != "prismatic" else "slide"}
                    limit = joint.find("limit")
                    if limit is not None and kind != "continuous":
                        lo, hi = float(limit.get("lower", 0)), float(limit.get("upper", 0))
                        if kind == "prismatic":
                            lo, hi = lo * scale, hi * scale
                        attrs.update(range=fmt([lo, hi]), limited="true")
                    if joint_friction and joint.get("name") in joint_friction:
                        attrs["frictionloss"] = str(joint_friction[joint.get("name")])
                    ET.SubElement(body, "joint", **attrs)
                fill(body, c_name)
                pending.remove(joint)
        return bodies


def build(scene: str) -> pathlib.Path:
    out = ROOT / "assets/calvin_mujoco"
    if out.exists():
        shutil.rmtree(out / "meshes", ignore_errors=True)
        shutil.rmtree(out / "textures", ignore_errors=True)
    b = Builder(out)
    mj = ET.Element("mujoco", model=f"calvin_scene_{scene}")
    ET.SubElement(mj, "compiler", angle="radian", autolimits="true", meshdir=".", texturedir=".",
                  balanceinertia="true")
    ET.SubElement(mj, "option", timestep=f"{TIMESTEP:.9g}", gravity="0 0 -9.8", integrator="implicitfast",
                  cone="pyramidal")
    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    # Lighting fitted to CALVIN's PyBullet EGL renders (mean |RGB error| ~13/255 over 5 reset states).
    ET.SubElement(visual, "headlight", ambient="0.7 0.7 0.7", diffuse="0.2 0.2 0.2", specular="0.05 0.05 0.05")
    ET.SubElement(visual, "quality", shadowsize="4096")
    mj.append(b.asset)
    world = ET.SubElement(mj, "worldbody")
    ET.SubElement(world, "light", name="sun", directional="true", pos="0 0 3", dir="0 0 -1",
                  diffuse="0.6 0.6 0.6", specular="0.1 0.1 0.1", castshadow="false")
    # Floor: plane.urdf, 30 m checker quad with the texture repeated every 2 m.
    plane_tex = b.texture((CALVIN_DATA / "plane/checker_blue.png").resolve())
    b.material("floor", [0.588, 0.588, 0.588, 1], plane_tex, texrepeat="0.5 0.5", texuniform="true")
    ct, ca = GROUPS["plane"]
    ET.SubElement(world, "geom", name="floor", type="plane", size="15 15 0.1", material="floor",
                  contype=str(ct), conaffinity=str(ca), friction="1 0.005 0.0001")
    ET.SubElement(world, "camera", name="static", pos=fmt(STATIC_CAM["look_from"]), fovy=str(STATIC_CAM["fovy"]),
                  xyaxes=camera_xyaxes(STATIC_CAM["look_from"], STATIC_CAM["look_at"], STATIC_CAM["up"]))
    # Robot base cylinder (Robot.add_base_cylinder), visual only.
    ET.SubElement(world, "geom", name="robot_base_cylinder", type="cylinder", size=f"0.13 {ROBOT_BASE[2] / 2}",
                  pos=fmt([ROBOT_BASE[0] - 0.05, ROBOT_BASE[1], ROBOT_BASE[2] / 2]), rgba="1 1 1 1",
                  contype="0", conaffinity="0", group="2")

    b.urdf(world, CALVIN_DATA / f"calvin_table_{scene}/urdf/calvin_table_{scene}.urdf", "table_", SCALE, [0, 0, 0],
           "table", 0.5, decompose_links={"base_link"},
           joint_friction={"base__slide": DOOR_FRICTION, "base__drawer": DOOR_FRICTION})
    robot = b.urdf(world, CALVIN_DATA / "franka_panda/panda_longer_finger.urdf", "", 1.0, ROBOT_BASE, "robot", 0.5,
                   frictions={"panda_leftfinger": 1.0, "panda_rightfinger": 1.0,
                              "finger_left_tip": 1.0, "finger_right_tip": 1.0})
    ET.SubElement(robot["gripper_cam"], "camera", name="gripper", pos="0 0 0", fovy=str(GRIPPER_CAM_FOVY),
                  xyaxes="-1 0 0 0 0 -1")
    for name, file in BLOCKS.items():
        urdf = ET.parse(CALVIN_DATA / f"blocks/{file}.urdf").getroot()
        size = np.array([float(x) for x in urdf.find(".//collision//box").get("size").split()]) * SCALE / 2
        rgba = urdf.find(".//visual//color").get("rgba")
        friction = float(urdf.find(".//lateral_friction").get("value"))
        body = ET.SubElement(world, "body", name=name, pos="0 0 -1")
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia=fmt([SCALE * SCALE] * 3))
        ct, ca = GROUPS["block"]
        ET.SubElement(body, "geom", type="box", size=fmt(size), rgba=rgba, contype=str(ct), conaffinity=str(ca),
                      friction=f"{friction} 0.001 0.0001")

    # Arm and gripper: torque motors (a controller computes the torques; the evaluation, sim/calvin/actance_calvin_env.py,
    # replaces this Panda by the training robot).
    actuator = ET.SubElement(mj, "actuator")
    for i in range(1, 8):
        ET.SubElement(actuator, "motor", name=f"panda_joint{i}", joint=f"panda_joint{i}", ctrlrange="-200 200")
    for i in (1, 2):
        ET.SubElement(actuator, "motor", name=f"panda_finger_joint{i}", joint=f"panda_finger_joint{i}",
                      ctrlrange="-200 200")
    equality = ET.SubElement(mj, "equality")
    ET.SubElement(equality, "joint", joint1="panda_finger_joint2", joint2="panda_finger_joint1", polycoef="0 1 0 0 0")
    path = out / f"calvin_scene_{scene}.xml"
    ET.indent(mj)
    path.write_text(ET.tostring(mj, encoding="unicode") + "\n")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="D", choices=("A", "B", "C", "D"))
    args = p.parse_args()
    if not os.environ.get("CALVIN_PATH"):
        p.error("Set CALVIN_PATH to a CALVIN checkout (git clone --recurse-submodules https://github.com/mees/calvin)")
    path = build(args.scene)
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(path))
    print(f"{path}: nbody={model.nbody} njnt={model.njnt} ngeom={model.ngeom} nmesh={model.nmesh} nu={model.nu}")


if __name__ == "__main__":
    main()
