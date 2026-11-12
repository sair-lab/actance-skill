"""Actor and training helpers of the hinge skill (the same as the sliding skill's ../slide/slide_rl/actor.py, copied
so each skill's code stands alone).

Masked MLP actor (rsl_rl MLPModel, ELU, with a frozen observation normalizer). End-effector actions (the hinge
skill): the MLP output is the action. Joint-target actions: residual, the MLP predicts the move from the current
posture, mean[:7] = act(q) + MLP(obs)[:7] in the environment's action units (0 = home, +-1 = joint limits minus
0.035 rad). The previous-action inputs (PREV_ACTION) are masked during imitation; PPO unmasks them with zero
first-layer weights (unchanged start policy).
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import torch
import torch.nn.functional as F
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = (256, 256, 128)
JOINT_MARGIN_RAD = 0.035          # the env's joint_limit_margin_rad


def _joint_limits_and_home():
    from sim.hinge_batch import UNIT_XML
    model = mujoco.MjModel.from_xml_path(str(UNIT_XML))
    home = json.loads((ROOT / "scene/layout.json").read_text())["wooden_cabinet"]["home_qpos"][:7]
    low = torch.tensor(model.jnt_range[:7, 0], dtype=torch.float32) + JOINT_MARGIN_RAD
    high = torch.tensor(model.jnt_range[:7, 1], dtype=torch.float32) - JOINT_MARGIN_RAD
    return torch.tensor(home, dtype=torch.float32), low, high


class ResidualActor(MLPModel):
    """Residual actor; `masked` zeroes the previous-action inputs after normalization."""

    mask_range = (47, 55)
    masked = True
    residual = True          # False (end-effector velocity actions): no posture term, the MLP output is the action
    q_limit_units = False    # True: the observed joint positions are in limit units (-1 low, +1 high), not radians

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        home, low, high = _joint_limits_and_home()
        self.register_buffer("_res_home", home, persistent=False)
        self.register_buffer("_res_low", low, persistent=False)
        self.register_buffer("_res_high", high, persistent=False)

    def get_latent(self, obs, masks=None, hidden_state=None):
        latent = super().get_latent(obs, masks, hidden_state)
        if not self.masked:
            return latent
        a, b = self.mask_range
        return torch.cat((latent[..., :a], torch.zeros_like(latent[..., a:b]), latent[..., b:]), dim=-1)

    def _posture_action(self, latent: torch.Tensor) -> torch.Tensor:
        norm = self.obs_normalizer
        q = latent[..., :7] * (norm._std[..., :7] + norm.eps) + norm._mean[..., :7]
        if self.q_limit_units:
            q = self._res_low + (q + 1.0) * 0.5 * (self._res_high - self._res_low)
        return torch.where(q >= self._res_home, (q - self._res_home) / (self._res_high - self._res_home),
                           (q - self._res_home) / (self._res_home - self._res_low))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
        latent = self.get_latent(obs, masks, hidden_state)
        out = self.mlp(latent)
        if self.residual:
            out = torch.cat((out[..., :7] + self._posture_action(latent), out[..., 7:]), dim=-1)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out


def create_actor(masked: bool, observation_dim: int, mask_range: tuple[int, int], hidden=HIDDEN,
                 residual: bool = True) -> ResidualActor:
    dummy = TensorDict({"actor": torch.zeros(1, observation_dim)}, batch_size=[1])
    actor = ResidualActor(dummy, {"actor": ["actor"]}, "actor", 8, hidden_dims=tuple(hidden), activation="elu",
                          obs_normalization=True,
                          distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.25, "std_type": "scalar"})
    actor.masked, actor.mask_range, actor.residual = masked, tuple(mask_range), bool(residual)
    return actor


def policy(actor, x):
    return actor(TensorDict({"actor": x}, batch_size=[len(x)]))


def atomic_save(value, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def metrics(output: torch.Tensor, target: torch.Tensor, arm_loss_weight: float = 20.0) -> dict[str, torch.Tensor]:
    """Arm MSE + gripper sign (the gripper consumes the sign only) + a range penalty."""
    arm = F.mse_loss(output[:, :7], target[:, :7])
    close = (target[:, 7] > 0).float()
    gripper = F.smooth_l1_loss(output[:, 7], 2.0 * close - 1.0)
    range_penalty = F.relu(output.abs() - 1.0).square().mean()
    accuracy = ((output[:, 7] > 0) == (close > 0.5)).float().mean()
    return {"loss": arm_loss_weight * arm + gripper + 0.1 * range_penalty, "arm_mse": arm, "gripper_loss": gripper,
            "range_penalty": range_penalty, "gripper_accuracy": accuracy}


def colored_noise(beta: float, shape: tuple[int, ...], length: int, generator: torch.Generator, device) -> torch.Tensor:
    """Noise of shape (*shape, length), zero mean and unit variance per series; 1/f^beta spectrum (1 = pink)."""
    if beta == 0:
        return torch.randn((*shape, length), generator=generator, device=device)
    freqs = torch.fft.rfftfreq(length, device=device)
    freqs[0] = freqs[1]
    scale = freqs.pow(-beta / 2.0)
    real = torch.randn((*shape, len(freqs)), generator=generator, device=device)
    imag = torch.randn((*shape, len(freqs)), generator=generator, device=device)
    series = torch.fft.irfft(torch.complex(real * scale, imag * scale), n=length)
    series = series - series.mean(-1, keepdim=True)
    return series / series.std(-1, keepdim=True).clamp_min(1e-8)


def compute_gae(rewards, values, dones, final_value, gamma=.995, lam=.95):
    """Finite-horizon task: success and the 20 s timeout both end the return."""
    advantages = torch.empty_like(rewards)
    tail = torch.zeros_like(final_value)
    for step in range(len(rewards) - 1, -1, -1):
        next_value = final_value if step == len(rewards) - 1 else values[step + 1]
        live = (~dones[step]).float()
        delta = rewards[step] + gamma * live * next_value - values[step]
        tail = delta + gamma * lam * live * tail
        advantages[step] = tail
    return advantages, advantages + values


def critic_net(input_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(input_dim, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                         nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
