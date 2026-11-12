"""The training Panda + one GemBench hinged object (assets/gembench/objects) as a MuJoCo model, for the GemBench
evaluation (gembench_eval/), and the shared robot scene of both skills.

The robot unit is ../slide/scene/wooden_cabinet.xml with the cabinet removed (read-only), home posture from
scene/layout.json. The object's MJCF is attached under a world frame; its collision geoms get the robot-compatible
contype/conaffinity 1/1 before compiling (the compiler derives the per-body masks the broad phase filters with) and
its combined visual+collision geoms (group 0) move to group 2 so the viewer, which hides the robot's collision group
0, still draws them.

Hinge coordinate (right-handed, opening positive):
  theta = sigma * (q - q_closed) in [0, theta_max];  omega = sigma * joint axis (world)
  sigma = -1 where the RLBench joint closes with increasing q (laptop, grill).
The assets' masses / inertias (COM and inertia from the solid collision geometry) and damping are the nominal values.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _slide_dir() -> Path:
    """Directory holding the shared robot scene (scene/wooden_cabinet.xml): the repository's slide/ (or
    $ACTANCE_SLIDE_DIR)."""
    import os
    for path in (os.environ.get("ACTANCE_SLIDE_DIR"), ROOT.parent / "slide"):
        if path and (Path(path) / "scene/wooden_cabinet.xml").exists():
            return Path(path)
    raise FileNotFoundError("slide/scene not found; set ACTANCE_SLIDE_DIR")


SLIDE = _slide_dir()
UNIT_XML = SLIDE / "scene/wooden_cabinet.xml"
OBJECTS = ROOT / "assets/gembench/objects"

# instance -> source GemBench task (MJCF), hinge joint, handle collision geoms, sigma, realistic moving mass range,
# GemBench tasks that use the instance.
INSTANCES = {
    "microwave": dict(xml="open_microwave", joint="microwave_door_joint", handle=("microwave_door_resp_1",), sigma=1,
                      mass_range=(1.0, 2.0), tasks=("open_microwave", "close_microwave")),
    "microwave2": dict(xml="close_microwave2", joint="microwave_door_joint", handle=("microwave_door_resp_1",), sigma=1,
                       mass_range=(1.0, 2.0), tasks=("close_microwave2",)),
    "fridge": dict(xml="open_fridge", joint="top_joint", handle=("door_top_1",), sigma=1,
                   mass_range=(2.0, 5.0), tasks=("open_fridge", "close_fridge")),
    "fridge2": dict(xml="close_fridge2", joint="top_joint", handle=("door_top_0",), sigma=1,
                    mass_range=(2.0, 5.0), tasks=("close_fridge2",)),
    # Grill lid: the bar runs along the hinge axis on a domed lid; approach along the radius (axis -> handle).
    "grill": dict(xml="close_grill", joint="lid_joint", handle=("lid_2",), sigma=-1, normal="radial",
                  mass_range=(1.0, 3.0), tasks=("close_grill",)),
    # Doors: the lever handle's own joint is welded (RLBench's lever-before-door lock is not modelled);
    # the robot-side lever is the handle.
    "door": dict(xml="open_door", joint="door_frame_joint", handle=("open_door_handle_1",), sigma=1,
                 weld=("door_handle_joint",), mass_range=(3.0, 6.0), tasks=("open_door", "close_door")),
    # Laptops: no handle; the screen's top edge is gripped (fingers across the thin lid). The lid lies flat
    # on the base at q ~ 1.82 (1.80 for laptop2). Starts stay >= 10 deg open (fully closed there is no edge to
    # grip); targets may go down to fully closed (target_min_deg 0; GemBench close_laptop_lid needs < 2.4 deg).
    "laptop": dict(xml="close_laptop_lid", joint="joint", handle=("lid_0",), sigma=-1, q_closed=1.82,
                   handle_mode="edge", theta_min_deg=10.0, target_min_deg=0.0, mass_range=(0.3, 0.6), tasks=("open_laptop_lid", "close_laptop_lid")),
    "laptop2": dict(xml="close_laptop_lid2", joint="joint", handle=("lid_0",), sigma=-1, q_closed=1.80,
                    handle_mode="edge", theta_min_deg=10.0, target_min_deg=0.0, mass_range=(0.3, 0.6), tasks=("close_laptop_lid2",)),
    # Box lids and the toilet seat: no handle either; the lid's / seat's free edge is gripped as for laptops.
    # Start and target from 0 deg (they are opened from fully closed). close_box's MJCF uses another root frame.
    "box": dict(xml="open_box", joint="box_joint", handle=("box_lid_0",), sigma=1, handle_mode="edge",
                theta_min_deg=0.0, target_min_deg=0.0, mass_range=(0.2, 0.5), tasks=("open_box",)),
    "box2": dict(xml="open_box2", joint="box_joint", handle=("box_lid_0",), sigma=1, handle_mode="edge",
                 theta_min_deg=0.0, target_min_deg=0.0, mass_range=(0.2, 0.5), tasks=("open_box2",)),
    "toilet": dict(xml="toilet_seat_up", joint="toilet_seat_up_revolute_joint", handle=("toilet_seat_up_seat_0",), sigma=1,
                   handle_mode="edge", theta_min_deg=0.0, target_min_deg=0.0, mass_range=(0.5, 1.0), tasks=("toilet_seat_up",)),
    # door2's frame is ONE non-convex mesh (hinge post + header, an inverted L). MuJoCo collides a mesh by its convex
    # hull: a solid 12 cm triangular wedge in front of most of the panel that the robot ran into. The
    # mesh stays visual; the collision is the post and the header as boxes (body frame, from the mesh vertices).
    "door2": dict(xml="open_door2", joint="door_frame_joint", handle=("open_door_handle_3",), sigma=1,
                  weld=("door_handle_joint",), mass_range=(3.0, 6.0), tasks=("open_door2",),
                  collision_boxes={"door_frame_0": ("boundary_root", (((0.192, -0.198, 0.4635), (0.062, 0.015, 0.5035)),
                                                                       ((0.192, 0.055, 0.954), (0.062, 0.268, 0.013))))}),
}


def _absolute_assets(spec, xml: Path) -> None:
    import mujoco
    for asset in list(spec.meshes) + list(spec.textures):
        if asset.file and not Path(asset.file).is_absolute():
            sub = spec.meshdir if isinstance(asset, mujoco.MjsMesh) else spec.texturedir
            asset.file = str((xml.parent / (sub or "") / asset.file).resolve())


def object_spec(instance: str):
    """The object's MjSpec with welded joints removed (their bodies keep the modelled pose)."""
    import mujoco
    info = INSTANCES[instance]
    xml = OBJECTS / info["xml"] / f"{info['xml']}.xml"
    spec = mujoco.MjSpec.from_file(str(xml))
    _absolute_assets(spec, xml)
    for name in info.get("weld", ()):
        spec.delete(spec.joint(name))
    for gname, (body, boxes) in info.get("collision_boxes", {}).items():
        mesh = spec.geom(gname)
        for k, (pos, half) in enumerate(boxes):
            spec.body(body).add_geom(name=f"{gname}_box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half,
                                     contype=mesh.contype, conaffinity=mesh.conaffinity, condim=mesh.condim,
                                     friction=mesh.friction, solref=mesh.solref, solimp=mesh.solimp, group=3, mass=0.0)
        mesh.contype, mesh.conaffinity = 0, 0             # visual only (its convex hull is not the frame)
    return spec


def object_geometry(instance: str) -> dict:
    """Hinge-body-frame handle centre, bar axis, approach normal, joint anchor/axis, radius (numpy).

    Normal: the least-extent direction of the moving part's other collision geoms (a thin door panel),
    signed towards the handle; with normal="radial" the direction from the hinge axis to the handle.
    """
    import mujoco
    import numpy as np
    info = INSTANCES[instance]
    m = object_spec(instance).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, info["joint"])
    body = int(m.jnt_bodyid[j])
    bpos, bmat = d.xpos[body], d.xmat[body].reshape(3, 3)

    def points(g):
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - bpos) @ bmat

    handle_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in info["handle"]]
    handle = np.concatenate([points(g) for g in handle_ids])
    axis, anchor = m.jnt_axis[j].copy(), m.jnt_pos[j].copy()
    radial = lambda p: (p - anchor) - ((p - anchor) @ axis)[..., None] * axis  # noqa: E731
    centre = 0.5 * (handle.min(0) + handle.max(0))
    if info.get("handle_mode") == "edge":
        # A thin plate's free edge is the handle: the point on the plate's mid-line edge_inset_m in from the
        # edge farthest from the hinge axis; the bar runs along the edge (parallel to the axis).
        out = radial(centre) / np.linalg.norm(radial(centre))
        edge = float((radial(handle) @ out).max())
        centre = centre + (edge - info.get("edge_inset_m", 0.015) - float(radial(centre) @ out)) * out
        bar = axis.copy()
    else:
        _, _, vt = np.linalg.svd(handle - handle.mean(0))
        bar = vt[0] / np.linalg.norm(vt[0])
        bar = bar if bar[np.argmax(np.abs(bar))] > 0 else -bar     # fixed sign: pools store the grasp side against it
    r = radial(centre)
    radius = float(np.linalg.norm(r))
    if info.get("handle_mode") == "edge":
        # fingers slide in within the plate's plane, perpendicular to the edge (the axis need not lie in the plate)
        _, _, vp = np.linalg.svd(handle - handle.mean(0))
        normal = np.cross(vp[2], bar)
        normal = normal / np.linalg.norm(normal) * (1.0 if np.cross(vp[2], bar) @ r > 0 else -1.0)
    elif info.get("normal") == "radial":
        normal = r / radius
    else:
        panel_ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and g not in handle_ids
                     and (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        panel = np.concatenate([points(g) for g in panel_ids])
        _, _, vp = np.linalg.svd(panel - panel.mean(0))
        normal = vp[2] / np.linalg.norm(vp[2])
        if (centre - 0.5 * (panel.min(0) + panel.max(0))) @ normal < 0:
            normal = -normal
    lo, hi = m.jnt_range[j]
    sigma = info["sigma"]
    q_closed = float(info.get("q_closed", lo if sigma > 0 else hi))
    theta_max = float(hi - q_closed) if sigma > 0 else float(q_closed - lo)
    return {"handle": centre, "bar": bar, "normal": normal, "axis": axis, "anchor": anchor, "radius": radius,
            "q_closed": q_closed, "theta_max": theta_max, "sigma": sigma,
            "theta_min": math.radians(info.get("theta_min_deg", 0.0)),
            # lower bound of sampled TARGETS (closing may go to fully closed); defaults to the start bound
            "target_min": math.radians(info.get("target_min_deg", info.get("theta_min_deg", 0.0))),
            "handle_extent": handle.max(0) - handle.min(0)}


def hinge_unit_spec(instance: str, physics_only: bool = False):
    """Robot + object MjSpec, object root at the world origin of its frame (posed per world at reset)."""
    import mujoco
    info = INSTANCES[instance]
    unit = mujoco.MjSpec.from_file(str(UNIT_XML))
    _absolute_assets(unit, UNIT_XML)
    unit.delete(unit.body("wooden_cabinet_1_main"))
    for key in list(unit.keys):
        unit.delete(key)
    child = object_spec(instance)
    for geom in child.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 1, 1
        if geom.group == 0:
            geom.group = 2
    object_refs = [float(j.ref) for j in child.joints]
    frame = unit.worldbody.add_frame()
    unit.attach(child, frame=frame, prefix="obj/")
    home = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:9]
    unit.add_key(name="revolute_home", qpos=list(home) + object_refs)   # mjlab renames the first key
    if physics_only:
        for geom in list(unit.geoms):
            if geom.contype == 0 and geom.conaffinity == 0:
                unit.delete(geom)
    return unit
