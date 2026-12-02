"""Standalone MJCF + metadata for the articulated object of one exported GemBench task.

Keeps only the task model subtree (e.g. `open_box` -> box_base, box_joint, box_lid, waypoints) and expresses
everything in the task-root frame, so the object can be dropped into any MuJoCo scene (e.g. with another
Panda). Writes objects/<task>/<task>.xml (+ assets/) and objects/<task>/<task>.json:
joint axes/anchors/ranges in the root frame, initial joint values, the RLBench success condition, visual
bounding box, waypoint sites, and the root pose in world and in the RLBench robot-base frame for every
GemBench test episode.
  python build_object_mjcf.py <export_dir> <task>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from build_mjcf import VISIBLE_LAYERS, Builder, T

HERE = Path(__file__).resolve().parent
# success = |joint - initial| > threshold, as the RLBench JointCondition of each task
TASK_SUCCESS = {
    "open_box": ("box_joint", np.pi / 2),
    "close_box": ("box_joint", 2.6),
    "open_box2": ("box_joint", np.pi / 2),
    "open_microwave": ("microwave_door_joint", np.deg2rad(80)),
    "close_microwave": ("microwave_door_joint", np.deg2rad(40)),
    "open_fridge": ("top_joint", np.deg2rad(70)),
    "close_fridge": ("top_joint", np.deg2rad(30)),
    "open_laptop_lid": ("joint", np.deg2rad(60)),
    "close_laptop_lid": ("joint", 1.79),
    "close_grill": ("lid_joint", np.deg2rad(50)),
    "toilet_seat_up": ("toilet_seat_up_revolute_joint", 1.40),
    "open_door": ("door_frame_joint", np.deg2rad(25)),  # door stays locked until door_handle_joint turns 25 deg
    "close_door": ("door_frame_joint", np.deg2rad(25)),
    "open_door2": ("door_frame_joint", np.deg2rad(20)),  # same handle lock as open_door
    "close_fridge2": ("top_joint", np.deg2rad(30)),
    "close_microwave2": ("microwave_door_joint", np.deg2rad(40)),
    "close_laptop_lid2": ("joint", 1.79),
}


def pose_dict(m):
    return dict(pos=np.round(m[:3, 3], 4).tolist(),
                yaw_deg=round(float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))), 2),
                quat_wxyz=np.round(np.roll(R.from_matrix(m[:3, :3]).as_quat(), 1), 5).tolist())


class ObjectBuilder(Builder):
    def __init__(self, export_dir, task):
        super().__init__(Path(export_dir))
        self.task = task
        self.out = HERE.parent / "assets" / "gembench" / "objects" / task   # read by hinge/gembench_eval
        (self.out / "assets").mkdir(parents=True, exist_ok=True)
        s = self.scene
        # RLBench's reset_to_demo does not place some objects deterministically (fresh exports resample up to 9 of
        # the 20 test episodes of 7 tasks), so the test-episode poses come from the frozen reference set.
        frozen = json.loads((HERE / "episode_poses_seed300.json").read_text())["tasks"].get(task)
        if frozen is not None:
            changed = [e["episode"] for e, f in zip(s["episode_poses"], frozen) if e != f]
            if changed or len(s["episode_poses"]) != len(frozen):
                print(f"{task}: this export's poses differ from episode_poses_seed300.json at episodes {changed}; "
                      "using the frozen poses")
            s["episode_poses"] = frozen
        # Appliances (fridge, microwave, grill, door) are placed via a proxy boundary root that carries the
        # object; use it as the object frame when it is an ancestor of the articulated parts.
        self.root_name = s["task_root"]
        br = s.get("boundary_root")
        if br and br != s["task_root"] and any(self._is_ancestor(br, j["name"]) for j in s["joints"]):
            self.root_name = br
        self.world_T = {n: T(r["matrix"]) for n, r in self.objs.items()}
        inv = np.linalg.inv(self.world_T[self.root_name])

        def in_subtree(name):
            while name is not None:
                if name == self.root_name:
                    return True
                name = self.objs.get(name, {}).get("parent")
            return False

        for k in ("shapes", "joints", "dummies", "others"):
            kept = []
            for r in s[k]:
                if in_subtree(r["name"]):
                    r = dict(r, matrix=(inv @ T(r["matrix"])).tolist())
                    if r["name"] == self.root_name:
                        r["parent"] = None
                    kept.append(r)
            s[k] = kept
        s["cameras"] = {}
        self.objs = {r["name"]: r for k in ("shapes", "joints", "dummies", "others") for r in s[k]}
        self.joints = {r["name"]: r for r in s["joints"]}

    def _is_ancestor(self, anc, name):
        while name is not None:
            if name == anc:
                return True
            name = self.objs.get(name, {}).get("parent")
        return False

    def build_object(self):
        self.shapes()
        self.sites_and_cams()
        body = [f'    <body name="{self.root_name}">']
        body += ["      " + x for x in self.body_items.get(("static", self.root_name), [])]
        body += ["      " + x for x in self.body_items.get(None, [])]  # sites of the root
        for jn in self.joints:
            if self.owner(jn) is None:
                body += self.body_xml(jn, 3)
        body.append("    </body>")
        xml = "\n".join([
            f'<mujoco model="{self.task}">',
            '  <compiler angle="radian" inertiafromgeom="auto" autolimits="true"/>',
            "  <asset>", *["    " + a for a in self.assets], "  </asset>",
            "  <worldbody>", *body, "  </worldbody>",
            "  <contact>", *["    " + x for x in self.excludes()], "  </contact>",
            "</mujoco>"])
        path = self.out / f"{self.task}.xml"
        path.write_text(xml)
        return path

    def excludes(self):
        return [f'<exclude body1="{self.owner(jn) or self.root_name}" body2="{jn}"/>' for jn in self.joints]

    def visual_bbox(self):
        pts = []
        for s in self.scene["shapes"]:
            if not (s.get("renderable") and s["visibility_layer"] & VISIBLE_LAYERS):
                continue
            m = T(s["matrix"])
            for el in s["elements"]:
                v = np.load(self.src / "meshes" / el["file"])["vertices"]
                pts.append(v @ m[:3, :3].T + m[:3, 3])
        pts = np.concatenate(pts)
        return dict(min=np.round(pts.min(0), 4).tolist(), max=np.round(pts.max(0), 4).tolist(),
                    size=np.round(pts.max(0) - pts.min(0), 4).tolist())

    def metadata(self, xml_path):
        s = self.scene
        # Franka link0 frame: joint1 frame (at q1=0) moved down its z axis by d1 = 0.333 m
        robot_base = self.world_T["Panda_joint1"].copy()
        robot_base[:3, 3] -= 0.333 * robot_base[:3, 2]
        joints = []
        for jn, j in self.joints.items():
            m = T(j["matrix"])
            lo, span = j["interval"]
            eps = [e["joints"][jn] for e in s["episode_poses"] if "joints" in e]
            joints.append(dict(
                name=jn, type=j["joint_type"].lower(), anchor_in_root=np.round(m[:3, 3], 4).tolist(),
                axis_in_root=np.round(m[:3, 2], 4).tolist(),
                range=None if j["cyclic"] else [round(lo, 4), round(lo + span, 4)],
                initial_episode0=round(j["position"], 4),
                initial_over_episodes=[round(min(eps), 4), round(max(eps), 4)] if eps else None))
        sj, thr = TASK_SUCCESS[self.task]
        episodes = []
        for e in s["episode_poses"]:
            if "root_matrix" not in e:
                continue
            use_br = self.root_name != s["task_root"] and "boundary_root_matrix" in e
            w = T(e["boundary_root_matrix"] if use_br else e["root_matrix"])
            episodes.append(dict(episode=e["episode"], world=pose_dict(w),
                                 in_robot_base=pose_dict(np.linalg.inv(robot_base) @ w), joints=e["joints"]))
        wp = np.array([e["world"]["pos"] for e in episodes])
        yaw = np.array([e["world"]["yaw_deg"] for e in episodes])
        sites = {d["name"]: np.round(T(d["matrix"])[:3, 3], 4).tolist() for d in s["dummies"]}
        return dict(
            task=self.task, taskvar=s["taskvar"], instructions=s["instructions"],
            mjcf=Path(xml_path).name, task_root_body=self.root_name,
            frame_note="*_in_root: task-root frame (= MJCF body origin). world: RLBench/GemBench world, table top "
                       "z=0.752, workspace rectangle x in [-0.075, 0.575], y in [-0.455, 0.455]. in_robot_base: Franka "
                       "link0 frame (world-aligned, robot faces +x).",
            joints=joints,
            success=dict(joint=sj, condition="|q - q_initial| > threshold", threshold_rad=round(thr, 4),
                         threshold_deg=round(float(np.degrees(thr)), 1)),
            visual_bbox_in_root=self.visual_bbox(),
            sites_in_root=sites,
            default_pose_episode0=episodes[0] if episodes else None,
            randomisation=dict(
                rlbench_base_rotation_bounds_rad=s["base_rotation_bounds"],
                observed_world_pos_min=np.round(wp.min(0), 4).tolist() if len(wp) else None,
                observed_world_pos_max=np.round(wp.max(0), 4).tolist() if len(wp) else None,
                observed_yaw_deg=[round(float(yaw.min()), 1), round(float(yaw.max()), 1)] if len(yaw) else None,
                n_episodes=len(episodes)),
            robot_base_link0_world=pose_dict(robot_base),
            episodes=episodes)


if __name__ == "__main__":
    b = ObjectBuilder(sys.argv[1], sys.argv[2])
    xml = b.build_object()
    meta = b.metadata(xml)
    (b.out / f"{b.task}.json").write_text(json.dumps(meta, indent=1))
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    print(xml, "nbody", m.nbody, "njnt", m.njnt, "ngeom", m.ngeom)
