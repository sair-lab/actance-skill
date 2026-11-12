"""Procedural hinged-prop configurations for generic revolute pretraining (sim/prop_batch.py, rev_rl/prop_env.py).

A configuration = prop geometry + pose + start / target angle + the teacher's grasp choice, all random:
  mode       handle (bar) with probability 1 - EDGE_PROB, else edge (grasp the panel's free edge, like the lids)
  geometry   handle radius (hinge axis to the bar centre) 0.12-0.50 m, bar angle to the hinge axis 0-180 deg,
             bar length 0.08-0.30 m (shortened to fit the panel), bar radius 6-16 mm, standoff 3-6 cm; panel
             width = radius + the bar's radial half-extent + 3-12 cm, height fits the bar + 6-40 cm, thickness
             1-5 cm (edge: 0.4-5 cm, width = radius 0.15-0.50 m); cabinet depth 5-50 cm; theta_max 30-160 deg
  physics    hinge damping 0.005-0.5 N m s/rad and armature 0.002-0.05 kg m^2 (log-uniform), panel inertia x
             0.5-2 of the uniform box, its centre of mass at 35-65 % of the width, handle mass 20-300 g (panel
             mass 0.1-6 kg and hinge friction 1-6 N per episode); zero gravity
  pose       root orientation R = Rz(yaw) Ry(pitch) Rx(roll) R0 in the robot-base frame, yaw and pitch uniform
             in +-90 deg, roll (about the viewing axis: hinge left / right / top / bottom) in +-180 deg; R0 turns
             the panel's outer face towards the robot (door frame y -> base -x) with the hinge axis vertical. The
             grasp point at the start angle is placed uniformly in the box x 0.25-0.85, y +-0.60, z -0.05-0.85 m
             (base frame) and the root follows. Most orientations / places are beyond the arm: planned = False.
  angles     start, target uniform in [0, theta_max], at least MIN_MOVE_DEG apart
  grasp      the point along the bar (edge) is random (+-35 % of the bar length / within the edge); ONE wrist
             side per configuration (no 180-deg flip alternatives): the side whose gripper orientation is nearer
             the start arm pose's. Approach tilt (a about the gripper's closing axis = pitch along the bar, b about
             the bar): --approach best (default) = the MOST CONVENIENT one, a deterministic function of the
             observable geometry: among a in {-30..30} x b in {-45..45} (15 deg steps) the candidate whose standoff
             joint goal is nearest the start arm pose (smallest max joint change) and that tracks in to the grasp
             and along the arc; --approach random = uniform in +-TILT_DEG (not observable: DAgger could not learn it)
The IK teacher's standoff joint goal is solved per configuration with that single grasp (seeds: the start pose,
the LIBERO home, 2 random), then checked in to the grasp and along the arc (rev_rl/hinge_teacher conventions).

  CUDA_VISIBLE_DEVICES=0 python -m rev_rl.prop_pool --count 131072 --out pool_prop.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EDGE_PROB = 0.25
MIN_MOVE_DEG = 15.0
TILT_DEG = 30.0
GRASP_BOX = ((0.25, 0.85), (-0.60, 0.60), (-0.05, 0.85))       # grasp point at the start angle, base frame (m)
R0 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))      # door y (outer normal) -> base -x, axis z up


def _u(n, lo, hi, g, dev):
    return lo + (hi - lo) * torch.rand(n, generator=g, device=dev)


def _rot(axis: str, angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    o, i = torch.zeros_like(c), torch.ones_like(c)
    rows = {"x": (i, o, o, o, c, -s, o, s, c), "y": (c, o, s, o, i, o, -s, o, c), "z": (c, -s, o, s, c, o, o, o, i)}[axis]
    return torch.stack(rows, -1).reshape(-1, 3, 3)


@torch.no_grad()
def sample_props(count: int, seed: int, device="cuda:0", tilt_deg: float = TILT_DEG, handle_shapes: bool = False,
                 obstacles: bool = False, near_panel: bool = False, grasp_x=None, edge_flush: float = 0.0,
                 tight_clearance: float = 0.0) -> dict:
    """Random configurations (see the module docstring); every tensor has length count."""
    from rev_rl.common import quat_from_matrix
    g = torch.Generator(device=device).manual_seed(seed)
    dev, n = device, count
    rad = math.radians
    mode = (torch.rand(n, generator=g, device=dev) < EDGE_PROB).long()
    edge = mode == 1
    hx = _u(n, 0.12, 0.50, g, dev)
    alpha = _u(n, 0.0, math.pi, g, dev)
    L = _u(n, 0.08, 0.30, g, dev)
    ex = (L / 2) * alpha.sin().abs()
    L = torch.where(hx - ex < 0.04, 2 * (hx - 0.04).clamp_min(0.02) / alpha.sin().abs().clamp_min(1e-3), L).clamp(0.06, 0.30)
    ex, ez = (L / 2) * alpha.sin().abs(), (L / 2) * alpha.cos().abs()
    rb, d = _u(n, 0.006, 0.016, g, dev), _u(n, 0.03, 0.06, g, dev)
    hz = _u(n, -0.15, 0.15, g, dev)
    W = hx + ex + _u(n, 0.03, 0.12, g, dev)
    H = (2 * (hz.abs() + ez) + _u(n, 0.06, 0.40, g, dev)).clamp(max=1.2)
    t = _u(n, 0.01, 0.05, g, dev)
    s = _u(n, -0.35, 0.35, g, dev) * L
    # edge props: the panel's free edge is the "bar"; radius = width
    W_e, H_e, t_e = _u(n, 0.15, 0.50, g, dev), _u(n, 0.15, 0.80, g, dev), _u(n, 0.004, 0.05, g, dev)
    s_e = _u(n, -1.0, 1.0, g, dev) * (H_e / 2 - 0.05).clamp_min(0.0)
    W, H, t, s = torch.where(edge, W_e, W), torch.where(edge, H_e, H), torch.where(edge, t_e, t), torch.where(edge, s_e, s)
    alpha = torch.where(edge, torch.zeros_like(alpha), alpha)
    D = _u(n, 0.05, 0.50, g, dev)
    theta_max = torch.deg2rad(_u(n, 30.0, 160.0, g, dev))
    # start / target at least MIN_MOVE_DEG apart (resample the few that are not)
    start, target = _u(n, 0, 1, g, dev) * theta_max, _u(n, 0, 1, g, dev) * theta_max
    for _ in range(50):
        bad = (target - start).abs() < rad(MIN_MOVE_DEG)
        if not bool(bad.any()):
            break
        k = int(bad.sum())
        start[bad] = _u(k, 0, 1, g, dev) * theta_max[bad]
        target[bad] = _u(k, 0, 1, g, dev) * theta_max[bad]
    # orientation and position (grasp point at the start angle in the box)
    yaw, pitch = torch.deg2rad(_u(n, -90, 90, g, dev)), torch.deg2rad(_u(n, -90, 90, g, dev))
    roll = torch.deg2rad(_u(n, -180, 180, g, dev))
    r0 = torch.tensor(R0, device=dev).expand(n, 3, 3)
    rot = _rot("z", yaw) @ _rot("y", pitch) @ _rot("x", roll) @ r0
    log_u = lambda lo, hi: torch.exp(_u(n, math.log(lo), math.log(hi), g, dev))  # noqa: E731
    geo = {"mode": mode, "W": W, "H": H, "t": t, "D": D, "theta_max": theta_max, "hx": hx, "hz": hz, "alpha": alpha,
           "L": L, "rb": rb, "d": d, "s": s, "damping": log_u(0.005, 0.5), "armature": log_u(0.002, 0.05),
           "inertia_scale": _u(n, 0.5, 2.0, g, dev), "com_frac": _u(n, 0.35, 0.65, g, dev),
           "handle_mass": _u(n, 0.02, 0.30, g, dev)}
    local = door_frame(geo)
    grasp_at_start = torch.bmm(rot @ _rot("z", start), local["handle"].unsqueeze(-1)).squeeze(-1)
    ranges = ((tuple(grasp_x),) + GRASP_BOX[1:]) if grasp_x else GRASP_BOX       # optional x range override
    box = torch.stack([_u(n, lo, hi, g, dev) for lo, hi in ranges], -1)
    position = box - grasp_at_start
    tilt = torch.stack((_u(n, -1, 1, g, dev), _u(n, -1, 1, g, dev)), -1) * tilt_deg     # same draws for any tilt_deg
    if handle_shapes:
        # handle-shape randomisation (drawn after everything else: the rest of a seed's configurations stays as
        # before): square / round (octagonal) / flat sections, 8-30 mm thick, 30 % short grips (4-8 cm), 30 %
        # one-post levers with a base plate (GemBench door handles: 18 mm round grips, 7 cm long)
        geo["hshape"] = (_u(n, 0, 3, g, dev)).long().clamp(max=2)
        flat = _u(n, 0, 1, g, dev) < 0.5
        geo["aspect"] = torch.where(flat, _u(n, 0.45, 0.8, g, dev), _u(n, 1.25, 2.0, g, dev))
        geo["rb"] = _u(n, 0.004, 0.015, g, dev)
        short = _u(n, 0, 1, g, dev) < 0.3
        L_short = _u(n, 0.04, 0.08, g, dev)
        geo["L"] = torch.where(short & ~edge, torch.minimum(L_short, geo["L"]), geo["L"])
        geo["s"] = torch.where(short & ~edge, geo["s"] * geo["L"] / L.clamp_min(1e-6), geo["s"])
        geo["lever"] = ((_u(n, 0, 1, g, dev) < 0.3) & ~edge).long()
        geo["rose"] = _u(n, 0.012, 0.03, g, dev)
        if near_panel:
            # half of the handles close to the panel: 8-30 mm between the grip and the panel (GemBench door: 15 mm;
            # the fingers have little room behind the grip), the grasp point moved back into the box
            near = (_u(n, 0, 1, g, dev) < 0.5) & ~edge
            half_y = geo["rb"] * torch.maximum(geo["aspect"], 1.0 / geo["aspect"])
            geo["d"] = torch.where(near, half_y + _u(n, 0.008, 0.03, g, dev), geo["d"])
            local = door_frame(geo)
            grasp_at_start = torch.bmm(rot @ _rot("z", start), local["handle"].unsqueeze(-1)).squeeze(-1)
            position = box - grasp_at_start
    if edge_flush > 0 or tight_clearance > 0:
        # coverage of handles at the very edge of the panel (microwave / fridge doors: the grip IS the free edge, the
        # panel ends ~5 mm beyond it) and of grips close to the panel (~12 mm behind the grip): with probability
        # edge_flush the panel's free edge 0-3 cm beyond the bar's radial extent (else 3-12 cm), independently with
        # probability tight_clearance 8-30 mm between the grip and the panel (else the bar centre 3-6 cm out);
        # drawn after everything else, the grasp point moved back into the box
        hm = geo["mode"] == 0
        flush = (_u(n, 0, 1, g, dev) < edge_flush) & hm
        geo["W"] = torch.where(flush, geo["hx"] + (geo["L"] / 2) * geo["alpha"].sin().abs() + _u(n, 0.0, 0.03, g, dev), geo["W"])
        tight = (_u(n, 0, 1, g, dev) < tight_clearance) & hm
        half_y = geo["rb"] * (torch.maximum(geo["aspect"], 1.0 / geo["aspect"]) if "aspect" in geo else 1.0)
        geo["d"] = torch.where(tight, half_y + _u(n, 0.008, 0.03, g, dev), geo["d"])
        local = door_frame(geo)
        grasp_at_start = torch.bmm(rot @ _rot("z", start), local["handle"].unsqueeze(-1)).squeeze(-1)
        position = box - grasp_at_start
    if obstacles:
        # static boxes next to the door, outside its swept volume (root frame: panel x 0..W, outer face y = t,
        # z +-H/2; the cabinet behind, depth D): each with probability 0.35; gap from the panel 2-15 cm, thickness
        # 2-15 cm, front face 0-25 cm in front of the closed panel
        Wd, Hd, Dd = geo["W"], geo["H"], geo["D"]
        obst = torch.zeros((n, 4, 6), device=dev)
        for i in range(4):
            on = _u(n, 0, 1, g, dev) < 0.35
            gap, thick, front = _u(n, 0.02, 0.15, g, dev), _u(n, 0.02, 0.15, g, dev), _u(n, 0.0, 0.25, g, dev)
            extra = _u(n, 0.0, 0.4, g, dev)
            cy, hy = (front - Dd) / 2, (front + Dd) / 2
            if i == 0:                                      # beside the free edge (not for edge props: the grasp)
                on &= ~edge
                c = torch.stack((Wd + 0.03 + gap + thick / 2, cy, torch.zeros_like(Wd)), -1)   # + the handle's sweep
                h = torch.stack((thick / 2, hy, (Hd + extra) / 2), -1)
            elif i == 1:                                    # beside the hinge edge (door never past 85 deg)
                on &= theta_max <= math.radians(85.0)
                c = torch.stack((-geo["t"] - gap - thick / 2, cy, torch.zeros_like(Wd)), -1)    # + the panel's corner sweep
                h = torch.stack((thick / 2, hy, (Hd + extra) / 2), -1)
            else:                                           # above / below
                sgn = 1.0 if i == 2 else -1.0
                c = torch.stack((Wd / 2, cy, sgn * (Hd / 2 + gap + thick / 2)), -1)
                h = torch.stack(((Wd + extra) / 2, hy, thick / 2), -1)
            obst[:, i] = torch.where(on[:, None], torch.cat((c, h), -1), torch.zeros(6, device=dev))
        geo["obst"] = obst
    return {**geo, "poses": torch.cat((position, quat_from_matrix(rot)), -1), "start": start, "target": target,
            "tilt": tilt, "roll_pitch_yaw_deg": torch.rad2deg(torch.stack((roll, pitch, yaw), -1))}


def door_frame(geo: dict) -> dict:
    """Door-frame grasp point, bar, approach normal, anchor, radius (the formulas of PropBatch.set_geometry)."""
    from sim.prop_batch import EDGE_INSET_M
    n = len(geo["W"])
    dev = geo["W"].device
    zero = torch.zeros(n, device=dev)
    edge = (geo["mode"] == 1)[:, None]
    bar = torch.stack((geo["alpha"].sin(), zero, geo["alpha"].cos()), -1)
    handle = torch.stack((geo["hx"], geo["t"] + geo["d"], geo["hz"]), -1) + geo["s"][:, None] * bar
    handle = torch.where(edge, torch.stack((geo["W"] - EDGE_INSET_M, geo["t"] / 2, geo["s"]), -1), handle)
    bar = torch.where(edge, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3), bar)
    normal = torch.where(edge, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3),
                         torch.tensor([0.0, 1.0, 0.0], device=dev).expand(n, 3))
    anchor = torch.stack((zero, zero, handle[:, 2]), -1)
    return {"handle": handle, "bar": bar, "normal": normal, "anchor": anchor,
            "radius": torch.linalg.vector_norm(handle[:, :2], dim=-1)}


def base_frames(cfg: dict) -> dict:
    """Grasp frames at the start angle in the robot-base frame (hinge_teacher.hinge_frames' keys, no simulation)."""
    from rev_rl.common import quat_to_matrix
    local = door_frame(cfg)
    rot = quat_to_matrix(cfg["poses"][:, 3:7])
    door = rot @ _rot("z", cfg["start"])
    pos = cfg["poses"][:, :3]
    mv = lambda r, x: torch.bmm(r, x.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    return {"handle": pos + mv(door, local["handle"]), "normal": mv(door, local["normal"]), "bar": mv(door, local["bar"]),
            "omega": rot[:, :, 2], "anchor": pos + mv(rot, local["anchor"]), "radius": local["radius"]}


SHOULDER = (0.0, 0.0, 0.333)          # Panda link1 (joint 2 axis) in the robot-base frame


@torch.no_grad()
def toward_tilt(frames: dict, limit_a_deg: float = 30.0, limit_b_deg: float = 45.0, chunk: int = 16384) -> torch.Tensor:
    """--approach toward: the approach tilt (a, b in deg, 1-deg grid within the limits) whose gripper approach axis
    (from the gripper into the handle) is best aligned with the direction from the robot's shoulder to the grasp
    point. A smooth, deterministic function of observable geometry (the grasp point, the approach normal and the
    bar, all in the observation): a door facing the robot is approached straight, one turned sideways from the
    robot's side (up to the limits)."""
    from rev_rl.common import grasp_defaults
    dev = frames["handle"].device
    base_rotation, _ = grasp_defaults(dev)
    a = torch.deg2rad(torch.arange(-limit_a_deg, limit_a_deg + 0.5, 1.0, device=dev))
    b = torch.deg2rad(torch.arange(-limit_b_deg, limit_b_deg + 0.5, 1.0, device=dev))
    A, B = torch.meshgrid(a, b, indexing="ij")
    A, B = A.flatten(), B.flatten()
    ez = torch.tensor([0.0, 0.0, 1.0], device=dev)
    v = (base_rotation @ _rot("y", B) @ _rot("x", A) @ ez).reshape(-1, 3)          # approach axis in the handle frame
    shoulder = torch.tensor(SHOULDER, device=dev)
    out = torch.zeros((len(frames["handle"]), 2), device=dev)
    for first in range(0, len(out), chunk):
        sl = slice(first, first + chunk)
        n, bar = frames["normal"][sl], frames["bar"][sl]
        frame = torch.stack((n, torch.linalg.cross(bar, n), bar), -1)
        u = frames["handle"][sl] - shoulder
        u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-6)
        w = torch.bmm(frame.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1)           # u in the handle frame
        k = (w @ v.T).argmax(-1)
        out[sl] = torch.rad2deg(torch.stack((A[k], B[k]), -1))
    return out


BEST_A_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
BEST_B_DEG = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)


def _grasp_setup(kin, dev):
    from rev_rl.common import PAD_IN_EEF, grasp_defaults
    base_rotation, base_offset = grasp_defaults(dev)
    pad_in_eef = torch.tensor(PAD_IN_EEF, device=dev)
    return base_rotation, pad_in_eef, base_offset + base_rotation @ pad_in_eef


@torch.no_grad()
def plan_prop_goals_best(kin, init_q, configs: dict, frames: dict, standoff_m: float, seeds: int = 3, seed: int = 0,
                         chunk: int = 32768, solve_iterations: int = 200, track_iterations: int = 60,
                         tilt_cost: float = 1.0) -> dict:
    """The most convenient approach per configuration: the standoff IK of every tilt candidate, ranked by the max
    joint change from the start arm pose + tilt_cost x the tilt's norm (rad; prefers a straight approach, the
    fingers square to the handle); the first candidate (in that order) that also tracks in to the grasp and
    along the arc wins. Returns q, flip, ok, variant (the candidate index), tilt (a, b in deg)."""
    from rev_rl.common import axis_angle, so3_log
    from rev_rl.hinge_teacher import ANGLE_TOL_DEG, HALF_TURN, PATH_STEP_M, POSITION_TOL_M
    dev = kin.device
    base_rotation, pad_in_eef, pad_point = _grasp_setup(kin, dev)
    half = torch.diag(torch.tensor(HALF_TURN, device=dev))
    angle_tol = math.radians(ANGLE_TOL_DEG)
    gen = torch.Generator(device=dev).manual_seed(seed)
    fixed = torch.cat((init_q[None], kin.home[None], kin.low + (kin.high - kin.low) * torch.rand((max(seeds - 2, 0), 7), generator=gen, device=dev)))[:seeds]
    _, start_rot, _ = kin.fk(init_q[None])
    cands = torch.tensor([(a, b) for a in BEST_A_DEG for b in BEST_B_DEG], device=dev)          # (K, 2)
    K = len(cands)
    rel = []
    for a, b in cands.tolist():
        r = base_rotation @ _rot("y", torch.tensor([math.radians(b)], device=dev))[0] @ _rot("x", torch.tensor([math.radians(a)], device=dev))[0]
        rel.append((r, pad_point - r @ pad_in_eef))
    count = len(configs["start"])
    out = {"q": kin.home.expand(count, -1).clone(), "flip": torch.zeros(count, dtype=torch.bool, device=dev),
           "ok": torch.zeros(count, dtype=torch.bool, device=dev), "variant": torch.zeros(count, dtype=torch.long, device=dev),
           "tilt": torch.zeros((count, 2), device=dev)}
    for first in range(0, count, chunk):
        sl = slice(first, min(first + chunk, count))
        fr = {k: v[sl].to(dev) for k, v in frames.items()}
        n = len(fr["handle"])
        frame = torch.stack((fr["normal"], torch.linalg.cross(fr["bar"], fr["normal"]), fr["bar"]), -1)
        near = [torch.linalg.vector_norm(so3_log((f @ base_rotation) @ start_rot.transpose(1, 2)), dim=-1) for f in (frame, frame @ half)]
        flip = near[1] < near[0]
        frame = torch.where(flip[:, None, None], frame @ half, frame)
        q_pre = torch.zeros((n, K, 7), device=dev)
        cost = torch.full((n, K), float("inf"), device=dev)
        for k, (r, offset) in enumerate(rel):                                  # standoff IK of every candidate
            rotation = frame @ r
            pre = fr["handle"] + frame @ offset + fr["normal"] * standoff_m
            ok = torch.zeros(n, dtype=torch.bool, device=dev)
            qk = kin.home.expand(n, -1).clone()
            for j in range(len(fixed)):
                todo = (~ok).nonzero().flatten()
                if len(todo) == 0:
                    break
                q, dp, da = kin.solve(fixed[j].expand(len(todo), -1).clone(), pre[todo], rotation[todo], solve_iterations)
                solved = (dp < POSITION_TOL_M) & (da < angle_tol)
                ok[todo[solved]] = True
                qk[todo[solved]] = q[solved]
            q_pre[:, k] = qk
            penalty = tilt_cost * math.radians(math.hypot(*cands[k].tolist()))
            cost[:, k] = torch.where(ok, (qk - init_q).abs().amax(-1) + penalty, torch.full_like(cost[:, k], float("inf")))
        order = cost.argsort(-1)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        move = (configs["target"][sl] - configs["start"][sl]).to(dev)
        arc = move.abs() * fr["radius"]
        for rank in range(K):                                                  # most convenient first
            k = order[:, rank]
            live0 = (~done & torch.isfinite(cost.gather(1, k[:, None]).squeeze(1))).nonzero().flatten()
            if len(live0) == 0:
                break
            rot_k = torch.stack([rel[i][0] for i in range(K)])[k[live0]]
            off_k = torch.stack([rel[i][1] for i in range(K)])[k[live0]]
            f = frame[live0]
            rotation = f @ rot_k
            grasp = fr["handle"][live0] + torch.bmm(f, off_k.unsqueeze(-1)).squeeze(-1)
            normal = fr["normal"][live0]
            q = q_pre[live0, k[live0]]
            ok = torch.ones(len(live0), dtype=torch.bool, device=dev)
            for step in range(1, int(math.ceil(standoff_m / PATH_STEP_M)) + 1):
                live = ok.nonzero().flatten()
                if len(live) == 0:
                    break
                gap = max(standoff_m - step * PATH_STEP_M, 0.0)
                qn, dp, da = kin.solve(q[live], (grasp + normal * gap)[live], rotation[live], track_iterations)
                q[live] = qn
                ok[live] = (dp < POSITION_TOL_M) & (da < angle_tol)
            a_live, m_live = arc[live0], move[live0]
            omega, anchor = fr["omega"][live0], fr["anchor"][live0]
            for step in range(1, int(math.ceil(float(a_live.max()) / PATH_STEP_M)) + 1):
                live = (ok & (a_live > (step - 1) * PATH_STEP_M)).nonzero().flatten()
                if len(live) == 0:
                    break
                frac = torch.clamp(step * PATH_STEP_M / a_live[live].clamp_min(1e-6), max=1.0)
                turn = axis_angle(omega[live], frac * m_live[live])
                position = anchor[live] + (turn @ (grasp[live] - anchor[live]).unsqueeze(-1)).squeeze(-1)
                qn, dp, da = kin.solve(q[live], position, turn @ rotation[live], track_iterations)
                q[live] = qn
                ok[live] = (dp < POSITION_TOL_M) & (da < angle_tol)
            won = live0[ok]
            idx = sl.start + won
            out["q"][idx] = q_pre[won, k[won]]
            out["ok"][idx] = True
            out["variant"][idx] = k[won]
            out["tilt"][idx] = cands[k[won]]
            done[won] = True
        out["flip"][sl] = flip
        print(f"[prop_pool] planned {sl.stop}/{count}: ok {out['ok'][:sl.stop].float().mean():.3f}", flush=True)
    return out


@torch.no_grad()
def plan_prop_goals(kin, init_q, configs: dict, frames: dict, standoff_m: float, seeds: int = 4, seed: int = 0,
                    chunk: int = 16384, solve_iterations: int = 200, track_iterations: int = 60) -> dict:
    """Standoff joint goal of the single grasp (random point / tilt, one wrist side) per configuration, checked in
    to the grasp and along the arc to the target. Returns q, flip, ok, variant (0), tilt."""
    from rev_rl.common import PAD_IN_EEF, axis_angle, grasp_defaults, so3_log
    from rev_rl.hinge_teacher import ANGLE_TOL_DEG, HALF_TURN, PATH_STEP_M, POSITION_TOL_M
    dev = kin.device
    base_rotation, base_offset = grasp_defaults(dev)
    pad_in_eef = torch.tensor(PAD_IN_EEF, device=dev)
    pad_point = base_offset + base_rotation @ pad_in_eef
    half = torch.diag(torch.tensor(HALF_TURN, device=dev))
    angle_tol = math.radians(ANGLE_TOL_DEG)
    gen = torch.Generator(device=dev).manual_seed(seed)
    fixed = torch.cat((init_q[None], kin.home[None], kin.low + (kin.high - kin.low) * torch.rand((max(seeds - 2, 0), 7), generator=gen, device=dev)))[:seeds]
    _, start_rot, _ = kin.fk(init_q[None])
    count = len(configs["start"])
    out = {"q": kin.home.expand(count, -1).clone(), "flip": torch.zeros(count, dtype=torch.bool, device=dev),
           "ok": torch.zeros(count, dtype=torch.bool, device=dev), "variant": torch.zeros(count, dtype=torch.long, device=dev),
           "tilt": configs["tilt"].to(dev).float().clone()}
    for first in range(0, count, chunk):
        sl = slice(first, min(first + chunk, count))
        fr = {k: v[sl].to(dev) for k, v in frames.items()}
        n = len(fr["handle"])
        a, b = torch.deg2rad(out["tilt"][sl, 0]), torch.deg2rad(out["tilt"][sl, 1])
        variant = _rot("y", b) @ _rot("x", a)
        r_rel = base_rotation @ variant                                          # (n, 3, 3)
        offset = pad_point - torch.bmm(r_rel, pad_in_eef.expand(n, -1).unsqueeze(-1)).squeeze(-1)
        frame = torch.stack((fr["normal"], torch.linalg.cross(fr["bar"], fr["normal"]), fr["bar"]), -1)
        # one wrist side: the untilted grasp orientation nearer the start pose's gripper orientation
        near = []
        for f in (frame, frame @ half):
            rel = (f @ base_rotation) @ start_rot.transpose(1, 2)
            near.append(torch.linalg.vector_norm(so3_log(rel), dim=-1))
        flip = near[1] < near[0]
        frame = torch.where(flip[:, None, None], frame @ half, frame)
        rotation = frame @ r_rel
        grasp = fr["handle"] + torch.bmm(frame, offset.unsqueeze(-1)).squeeze(-1)
        pre = grasp + fr["normal"] * standoff_m
        ok = torch.zeros(n, dtype=torch.bool, device=dev)
        q_pre = kin.home.expand(n, -1).clone()
        for k in range(len(fixed)):
            todo = (~ok).nonzero().flatten()
            if len(todo) == 0:
                break
            q, dp, da = kin.solve(fixed[k].expand(len(todo), -1).clone(), pre[todo], rotation[todo], solve_iterations)
            solved = (dp < POSITION_TOL_M) & (da < angle_tol)
            ok[todo[solved]] = True
            q_pre[todo[solved]] = q[solved]
        q = q_pre.clone()
        for step in range(1, int(math.ceil(standoff_m / PATH_STEP_M)) + 1):
            live = ok.nonzero().flatten()
            if len(live) == 0:
                break
            gap = max(standoff_m - step * PATH_STEP_M, 0.0)
            qn, dp, da = kin.solve(q[live], (grasp + fr["normal"] * gap)[live], rotation[live], track_iterations)
            q[live] = qn
            ok[live] = (dp < POSITION_TOL_M) & (da < angle_tol)
        move = (configs["target"][sl] - configs["start"][sl]).to(dev)
        arc = move.abs() * fr["radius"]
        for step in range(1, int(math.ceil(float(arc.max()) / PATH_STEP_M)) + 1):
            live = (ok & (arc > (step - 1) * PATH_STEP_M)).nonzero().flatten()
            if len(live) == 0:
                break
            frac = torch.clamp(step * PATH_STEP_M / arc[live].clamp_min(1e-6), max=1.0)
            turn = axis_angle(fr["omega"][live], frac * move[live])
            position = fr["anchor"][live] + (turn @ (grasp[live] - fr["anchor"][live]).unsqueeze(-1)).squeeze(-1)
            qn, dp, da = kin.solve(q[live], position, turn @ rotation[live], track_iterations)
            q[live] = qn
            ok[live] = (dp < POSITION_TOL_M) & (da < angle_tol)
        out["q"][sl], out["flip"][sl], out["ok"][sl] = torch.where(ok[:, None], q_pre, kin.home.expand(n, -1)), flip, ok
    return out


@torch.no_grad()
def approach_command(cfg: dict, goals: dict) -> torch.Tensor:
    """Door-frame approach command per configuration: the direction the gripper comes from (minus its approach
    axis) for the teacher's grasp (wrist side + tilt); the door normal for a straight approach."""
    from rev_rl.common import grasp_defaults
    from rev_rl.hinge_teacher import HALF_TURN
    local = door_frame(cfg)
    dev = local["normal"].device
    base_rotation, _ = grasp_defaults(dev)
    n, c = local["normal"], local["bar"]
    frame = torch.stack((n, torch.linalg.cross(c, n), c), -1)
    half = torch.diag(torch.tensor(HALF_TURN, device=dev))
    frame = torch.where(goals["flip"].to(dev)[:, None, None], frame @ half, frame)
    tilt = torch.deg2rad(goals["tilt"].to(dev).float())
    r = base_rotation @ _rot("y", tilt[:, 1]) @ _rot("x", tilt[:, 0])
    axis = (frame @ r)[:, :, 2]                                    # the gripper's approach axis (into the handle)
    return -axis


def build_prop_pool(count: int, seed: int, init_q, env_worlds: int = 8192, tilt_deg: float = TILT_DEG,
                    approach: str = "best", tilt_cost: float = 1.0, handle_shapes: bool = False, obstacles: bool = False,
                    near_panel: bool = False, grasp_x=None, edge_flush: float = 0.0, tight_clearance: float = 0.0) -> dict:
    """Sample, plan and label start overlap (robot at init_q touching the prop) -> the pool dict."""
    from rev_rl.common import PandaKinematics
    from rev_rl.hinge_teacher import TEACHER_STANDOFF_M
    from rev_rl.prop_env import PropHingeEnv, prop_pool_view
    cfg = sample_props(count, seed, tilt_deg=tilt_deg, handle_shapes=handle_shapes, obstacles=obstacles,
                       near_panel=near_panel, grasp_x=grasp_x, edge_flush=edge_flush, tight_clearance=tight_clearance)
    t0 = time.time()
    # kinematics from the prop model (robot chain only)
    probe = {"configs": {k: v[:1].cpu() for k, v in cfg.items()}, "teacher_goals": {"q": torch.zeros(1, 7), "flip": torch.zeros(1, dtype=torch.bool),
             "ok": torch.zeros(1, dtype=torch.bool), "variant": torch.zeros(1, dtype=torch.long), "tilt": torch.zeros(1, 2)},
             "feasible": torch.zeros(1, dtype=torch.bool), "overlap": torch.zeros(1, dtype=torch.bool)}
    env = PropHingeEnv(prop_pool_view(probe, 0, 0), min(env_worlds, count), seed=1, init_q=init_q, check_ids=False)
    b = env.batch
    kin = PandaKinematics(b.model, b.base_id, b.eef_id, env._arm_low, env._arm_high, b.home[:7], env.device)
    init = b.init_qpos[:7].clone()
    frames = base_frames(cfg)
    if approach == "best":
        goals = plan_prop_goals_best(kin, init, cfg, frames, TEACHER_STANDOFF_M, tilt_cost=tilt_cost)
        cfg["tilt"] = goals["tilt"].clone()
    elif approach == "toward":
        cfg["tilt"] = toward_tilt(frames)
        goals = plan_prop_goals(kin, init, cfg, frames, TEACHER_STANDOFF_M)
    else:
        goals = plan_prop_goals(kin, init, cfg, frames, TEACHER_STANDOFF_M)
    t1 = time.time()
    env.close()
    del env
    cfg["approach_cmd"] = approach_command(cfg, goals)
    pool = {"configs": {k: v.cpu() for k, v in cfg.items()}, "teacher_goals": {k: v.cpu() for k, v in goals.items()},
            "instance": "prop", "init_q": [float(x) for x in init.cpu()], "approach": approach}
    pool["overlap"] = start_overlap(pool, init_q, env_worlds)
    pool["feasible"] = pool["teacher_goals"]["ok"] & ~pool["overlap"]
    print(f"[prop_pool] {count} configs: planning {t1 - t0:.0f}s, overlap {time.time() - t1:.0f}s; planned "
          f"{pool['teacher_goals']['ok'].float().mean():.3f}, start overlap {pool['overlap'].float().mean():.3f}, "
          f"feasible {pool['feasible'].float().mean():.3f}", flush=True)
    return pool


@torch.no_grad()
def start_overlap(pool: dict, init_q, worlds: int) -> torch.Tensor:
    """Robot at the start pose touching the prop at the start angle, per configuration (chunks of `worlds`)."""
    from rev_rl.prop_env import PropHingeEnv, prop_pool_view
    count = len(pool["configs"]["start"])
    view = prop_pool_view({**pool, "feasible": torch.ones(count, dtype=torch.bool), "overlap": torch.zeros(count, dtype=torch.bool)}, 0, 0)
    n = min(worlds, count)
    env = PropHingeEnv(view, n, seed=2, init_q=init_q, check_ids=False)
    out = torch.zeros(count, dtype=torch.bool)
    for first in range(0, count, n):
        ids = torch.arange(first, min(first + n, count))
        fill = ids[torch.arange(n) % len(ids)]
        env.reset_to({"prop": fill})
        out[ids] = env.overlap().cpu()[:len(ids)]
    env.close()
    return out


# Handle-shape fields of a pool built without --handle-shapes: the plain square bar (sim/prop_batch.py defaults).
SQUARE_BAR = {"hshape": 0, "aspect": 1.0, "lever": 0, "rose": 0.02}


def merge_pools(names, out: str) -> dict:
    """Concatenate prop pools (same start arm pose / approach rule; e.g. built in parallel with different seeds, or a
    plain square-bar pool with a --handle-shapes pool: the missing handle-shape fields are filled with SQUARE_BAR)."""
    pools = [torch.load(ROOT / "artifacts/hinge" / n, weights_only=False, map_location="cpu") for n in names]
    if len({tuple(p["init_q"]) for p in pools}) != 1 or len({p.get("approach") for p in pools}) != 1:
        raise ValueError("pools differ in start pose or approach rule")
    keys = list(dict.fromkeys(k for p in pools for k in p["configs"]))
    for p in pools:
        n = len(p["feasible"])
        for k in keys:
            if k not in p["configs"]:
                if k not in SQUARE_BAR:
                    raise ValueError(f"configuration field {k} missing in one pool and has no default")
                ref = next(q["configs"][k] for q in pools if k in q["configs"])
                p["configs"][k] = torch.full((n,), SQUARE_BAR[k], dtype=ref.dtype)
    merged = {**pools[0], "configs": {k: torch.cat([p["configs"][k] for p in pools]) for k in keys},
              "teacher_goals": {k: torch.cat([p["teacher_goals"][k] for p in pools]) for k in pools[0]["teacher_goals"]},
              "overlap": torch.cat([p["overlap"] for p in pools]), "feasible": torch.cat([p["feasible"] for p in pools]),
              "merged_from": list(names)}
    torch.save(merged, ROOT / "artifacts/hinge" / out)
    return merged


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=131072)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-q", default="gembench")
    p.add_argument("--out", default="pool_prop.pt")
    p.add_argument("--merge", help="Comma-separated pool files to concatenate into --out (no sampling)")
    p.add_argument("--tilt-deg", type=float, default=TILT_DEG, help="--approach random: tilt range (+-, deg); 0 = straight in")
    p.add_argument("--approach", choices=("toward", "best", "random"), default="toward")
    p.add_argument("--tilt-cost", type=float, default=1.0, help="--approach best: cost per rad of tilt (vs max joint change, rad)")
    p.add_argument("--obstacles", action="store_true", help="Static boxes next to the door (frames, lintel, shelf)")
    p.add_argument("--handle-shapes", action="store_true", help="Randomise the handle shape (round / flat sections, "
                   "short grips, one-post levers; sim/prop_batch.py)")
    p.add_argument("--grasp-x", default="", help="Override the grasp point's base-frame x range at the start angle, "
                   "'lo,hi' in m (default 0.25,0.85); e.g. 0.05,0.25 for props close to the robot")
    p.add_argument("--edge-flush", type=float, default=0.0, help="Probability of a handle at the panel's free edge (0-3 cm)")
    p.add_argument("--tight-clearance", type=float, default=0.0, help="Probability of 8-30 mm between the grip and the panel")
    p.add_argument("--near-panel", action="store_true", help="With --handle-shapes: half of the grips 8-30 mm from the panel")
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES externally")
    from rev_rl.prop_env import parse_init_q
    if args.merge:
        pool = merge_pools(args.merge.split(","), args.out)
        c, ok = pool["configs"], pool["teacher_goals"]["ok"]
        print(json.dumps({"pool": args.out, "count": len(ok), "planned": float(ok.float().mean()),
                          "feasible": float(pool["feasible"].float().mean()), "overlap": float(pool["overlap"].float().mean())}), flush=True)
        (ROOT / "artifacts/hinge" / args.out).with_suffix(".json").write_text(json.dumps(
            {"pool": args.out, "count": len(ok), "merged_from": pool["merged_from"], "planned": float(ok.float().mean()),
             "feasible": float(pool["feasible"].float().mean()), "approach": pool.get("approach")}, indent=1) + "\n")
        return
    pool = build_prop_pool(args.count, args.seed, parse_init_q(args.init_q), tilt_deg=args.tilt_deg, approach=args.approach,
                           tilt_cost=args.tilt_cost, handle_shapes=args.handle_shapes, obstacles=args.obstacles,
                           near_panel=args.near_panel,
                           grasp_x=tuple(float(v) for v in args.grasp_x.split(",")) if args.grasp_x else None,
                           edge_flush=args.edge_flush, tight_clearance=args.tight_clearance)
    out = ROOT / "artifacts/hinge" / args.out
    torch.save(pool, out)
    c, ok = pool["configs"], pool["teacher_goals"]["ok"]
    summary = {"pool": out.name, "count": args.count, "seed": args.seed, "planned": float(ok.float().mean()),
               "overlap": float(pool["overlap"].float().mean()), "feasible": float(pool["feasible"].float().mean()),
               "planned_handle": float(ok[c["mode"] == 0].float().mean()), "planned_edge": float(ok[c["mode"] == 1].float().mean()),
               "approach": args.approach, "tilt_cost": args.tilt_cost}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
