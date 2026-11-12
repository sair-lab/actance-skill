"""Export a GemBench/RLBench task scene from CoppeliaSim for rebuilding it in MuJoCo.

Runs in the BridgeVLA GemBench env under xvfb (see export_scene.sh). For one taskvar/episode it resets
the task exactly like the GemBench client (reset_to_demo) and dumps:
  scene.json      object tree: shapes (pose, flags, mesh elements), joints (axis, range, position),
                  dummies (e.g. Panda_tip), the 4 policy cameras (pose, fov, resolution, clipping)
  meshes/*.npz    per shape element: vertices (shape frame), faces, rgb colour, texture + uv
  reference.npz   CoppeliaSim observation at reset: rgb/depth/point cloud for the 4 cameras,
                  gripper pose/open, arm + finger joint positions (ground truth for the MuJoCo port)
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from pyrep.backend import sim
from pyrep.const import ObjectType
from pyrep.objects.joint import Joint
from pyrep.objects.object import Object
from pyrep.objects.shape import Shape
from pyrep.objects.vision_sensor import VisionSensor
from rlbench.backend.utils import task_file_to_task_class

from genrobo3d.rlbench.environments import CAMERA_ATTR, RLBenchEnv

CAMERAS = ("left_shoulder", "right_shoulder", "wrist", "front")  # RLBenchEnv default order


def obj_record(h):
    name = sim.simGetObjectName(h)
    try:
        parent = sim.simGetObjectParent(h)  # raises for top-level objects
    except RuntimeError:
        parent = -1
    otype = sim.simGetObjectType(h)
    types = {ObjectType.SHAPE.value: "SHAPE", ObjectType.JOINT.value: "JOINT", ObjectType.DUMMY.value: "DUMMY",
             ObjectType.VISION_SENSOR.value: "VISION_SENSOR", ObjectType.LIGHT.value: "LIGHT"}
    m = np.array(sim.simGetObjectMatrix(h, -1)).reshape(3, 4)
    matrix = np.vstack([m, [0, 0, 0, 1]])
    rec = dict(handle=h, name=name, parent=sim.simGetObjectName(parent) if parent != -1 else None,
               type=types.get(otype, f"OTHER_{otype}"), matrix=matrix.tolist(),
               visibility_layer=int(sim.simGetObjectInt32Parameter(h, sim.sim_objintparam_visibility_layer)))
    if rec["type"] in ("SHAPE", "JOINT", "DUMMY"):
        rec["renderable"] = bool(Object.get_object(h).is_renderable())
    return rec


def mass_inertia_world(h):
    """CoppeliaSim's own mass properties of a shape: COM and inertia tensor (kg m^2) in the world frame.
    simGetShapeMassAndInertia returns the inertia divided by the mass; with a NULL transformation both
    the inertia and the COM are absolute (world) quantities."""
    from pyrep.backend._sim_cffi import ffi, lib
    mass, inertia, com = ffi.new("float *"), ffi.new("float[9]"), ffi.new("float[3]")
    if lib.simGetShapeMassAndInertia(h, mass, inertia, com, ffi.NULL) == -1:
        return None
    return dict(mass=float(mass[0]), com_world=[float(com[i]) for i in range(3)],
                inertia_world=(np.array([inertia[i] for i in range(9)]).reshape(3, 3) * mass[0]).tolist())


def export_shape(h, rec, mesh_dir):
    s = Shape(h)
    rec.update(respondable=bool(s.is_respondable()), dynamic=bool(s.is_dynamic()),
               mass=float(s.get_mass()), color=list(s.get_color()), elements=[])
    rec["mass_properties"] = mass_inertia_world(h)
    for i in range(64):
        try:
            viz = s.get_shape_viz(i)
        except Exception:
            break
        if len(viz.vertices) == 0:
            break
        fname = f"{h}_{i}.npz"
        np.savez_compressed(mesh_dir / fname, vertices=viz.vertices, faces=viz.indices.astype(np.int32),
                            normals=viz.normals, colors=viz.colors, texture=viz.texture,
                            texture_coords=viz.texture_coords)
        rec["elements"].append(dict(file=fname, colors=viz.colors.tolist(),
                                    has_texture=bool(viz.texture.size > 0 and len(viz.texture_coords) > 0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--taskvar", default="open_box+0")
    p.add_argument("--episode", type=int, default=4)
    p.add_argument("--microstep_data_dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)

    task_str, var = a.taskvar.split("+")
    env = RLBenchEnv(data_path=a.microstep_data_dir, apply_rgb=True, apply_depth=True, apply_pc=True,
                     headless=True, image_size=[256, 256], cam_rand_factor=0)
    env.env.launch()
    task = env.env.get_task(task_file_to_task_class(task_str))
    task.set_variation(int(var))
    demo = env.get_demo(task_str, int(var), a.episode, load_images=False)
    instructions, obs = task.reset_to_demo(demo)

    handles = sim.simGetObjectsInTree(sim.sim_handle_scene, sim.sim_handle_all, 0)
    scene = dict(taskvar=a.taskvar, episode=a.episode, instructions=instructions,
                 shapes=[], joints=[], dummies=[], cameras={}, others=[])
    for h in handles:
        rec = obj_record(h)
        t = rec["type"]
        if t == "SHAPE":
            export_shape(h, rec, out / "meshes")
            scene["shapes"].append(rec)
        elif t == "JOINT":
            j = Joint(h)
            cyclic, interval = j.get_joint_interval()
            rec.update(joint_type=j.get_joint_type().name, position=float(j.get_joint_position()),
                       cyclic=bool(cyclic), interval=list(interval),
                       mode=j.get_joint_mode().name, motor_enabled=bool(j.is_motor_enabled()),
                       control_loop_enabled=bool(j.is_control_loop_enabled()),
                       locked_at_zero_velocity=bool(j.is_motor_locked_at_zero_velocity()),
                       target_velocity=float(j.get_joint_target_velocity()),
                       max_force=float(sim.simGetJointMaxForce(h)))
            scene["joints"].append(rec)
        elif t == "DUMMY":
            scene["dummies"].append(rec)
        else:
            scene["others"].append(rec)

    for cam in CAMERAS:
        vs: VisionSensor = getattr(task._scene, CAMERA_ATTR[cam])
        scene["cameras"][cam] = dict(
            name=vs.get_name(), matrix=vs.get_matrix().tolist(), resolution=list(vs.get_resolution()),
            perspective_angle_deg=float(vs.get_perspective_angle()),
            near=float(vs.get_near_clipping_plane()), far=float(vs.get_far_clipping_plane()),
            intrinsic=vs.get_intrinsic_matrix().tolist())

    robot = task._scene.robot
    ref = dict(
        arm_joints=np.array(robot.arm.get_joint_positions()),
        arm_joint_names=np.array([j.get_name() for j in robot.arm.joints]),
        gripper_joints=np.array(robot.gripper.get_joint_positions()),
        gripper_pose=obs.gripper_pose, gripper_open=np.array(obs.gripper_open),
        tip_name=np.array(robot.arm.get_tip().get_name()))
    for cam in CAMERAS:
        ref[f"{cam}_rgb"] = getattr(obs, f"{cam}_rgb")
        ref[f"{cam}_depth"] = getattr(obs, f"{cam}_depth")
        ref[f"{cam}_point_cloud"] = getattr(obs, f"{cam}_point_cloud")
    np.savez_compressed(out / "reference.npz", **ref)

    # task model root and its pose in every test episode (GemBench randomises position + yaw)
    base = task._task.get_base()
    scene["task_root"] = base.get_name()
    broot = task._task.boundary_root()  # object RLBench actually places randomly (proxy root for appliances)
    scene["boundary_root"] = broot.get_name()
    scene["base_rotation_bounds"] = [list(map(float, b)) for b in task._task.base_rotation_bounds()]
    obj_joints = [j["name"] for j in scene["joints"] if not j["name"].startswith("Panda")]
    eps_dir = Path(a.microstep_data_dir) / task_str / f"variation{var}" / "episodes"
    n_eps = len(list(eps_dir.iterdir())) if eps_dir.exists() else 0
    poses = []
    for e in range(n_eps):
        try:
            task.reset_to_demo(env.get_demo(task_str, int(var), e, load_images=False))
        except Exception as ex:  # noqa: BLE001
            poses.append(dict(episode=e, error=str(ex)))
            continue
        poses.append(dict(episode=e, root_matrix=base.get_matrix().tolist(),
                          boundary_root_matrix=broot.get_matrix().tolist(),
                          joints={n: float(Joint(n).get_joint_position()) for n in obj_joints}))
    scene["episode_poses"] = poses
    (out / "scene.json").write_text(json.dumps(scene, indent=1))
    print(f"exported {len(scene['shapes'])} shapes, {len(scene['joints'])} joints, "
          f"{len(scene['dummies'])} dummies -> {out}")
    env.env.shutdown()


if __name__ == "__main__":
    main()
