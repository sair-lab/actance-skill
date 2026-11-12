"""Policy network and training helpers of the sliding skill.

Actor: rsl_rl MLPModel (256-256-128 by default, ELU, Gaussian output with a scalar std) with a frozen observation
normalizer. During imitation the previous-action inputs (mask_range, observations 47-54) are masked after
normalization; PPO unmasks them with zero first-layer weights, so the policy is unchanged at the switch.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from rsl_rl.models import MLPModel
from tensordict import TensorDict

HIDDEN_DIMS = (256, 256, 128)
DISTRIBUTION = {"class_name": "GaussianDistribution", "init_std": 0.25, "std_type": "scalar"}
LAYOUT = "slide57"


class MaskedPreviousActionMLPModel(MLPModel):
    """MLP actor whose previous-action inputs (mask_range, set by create_actor) are zeroed after normalization, so
    imitation cannot learn the shortcut of repeating the previous action."""

    mask_range = (47, 55)

    def get_latent(self, obs, masks=None, hidden_state=None):
        latent = super().get_latent(obs, masks, hidden_state)
        a, b = self.mask_range
        return torch.cat((latent[..., :a], torch.zeros_like(latent[..., a:b]), latent[..., b:]), dim=-1)


def create_actor(mask_previous_action: bool, observation_dim: int, mask_range: tuple[int, int] | None = None,
                 hidden_dims: tuple[int, ...] | None = None) -> MLPModel:
    dummy = TensorDict({"actor": torch.zeros(1, observation_dim)}, batch_size=[1])
    actor_class = MaskedPreviousActionMLPModel if mask_previous_action else MLPModel
    actor = actor_class(dummy, {"actor": ["actor"]}, "actor", 8,
                        hidden_dims=tuple(hidden_dims) if hidden_dims else HIDDEN_DIMS, activation="elu",
                        obs_normalization=True, distribution_cfg=dict(DISTRIBUTION))
    if mask_range is not None:
        actor.mask_range = tuple(mask_range)
    return actor


def load_actor(path, device) -> MLPModel:
    """A slide57 actor checkpoint (DAgger or PPO) as an evaluation-mode actor on device."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("observation_layout") != LAYOUT or saved.get("residual_action"):
        raise ValueError(f"{path}: expected a {LAYOUT} actor, got layout {saved.get('observation_layout')}")
    actor = create_actor(bool(saved["mask_previous_action"]), saved["observation_dim"], mask_range=tuple(saved["mask_range"]),
                         hidden_dims=tuple(saved.get("hidden_dims") or HIDDEN_DIMS)).to(device).eval()
    actor.load_state_dict(saved["actor_state_dict"])
    return actor


def policy(actor, x):
    return actor(TensorDict({"actor": x}, batch_size=[len(x)]))


def atomic_save(value, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def metrics(output: torch.Tensor, target: torch.Tensor,
            arm_loss_weight: float = 20.0) -> dict[str, torch.Tensor]:
    """Imitation loss: arm (twist / null-space) MSE + gripper sign (the gripper consumes the sign only) + a range
    penalty."""
    arm = F.mse_loss(output[:, :7], target[:, :7])
    close = (target[:, 7] > 0).float()
    gripper = F.smooth_l1_loss(output[:, 7], 2.0 * close - 1.0)
    range_penalty = F.relu(output.abs() - 1.0).square().mean()
    prediction = output[:, 7] > 0
    accuracy = (prediction == (close > 0.5)).float().mean()
    true_close = ((prediction) & (close > 0.5)).float().sum()
    precision = true_close / prediction.float().sum().clamp_min(1)
    recall = true_close / close.sum().clamp_min(1)
    return {"loss": arm_loss_weight * arm + gripper + 0.1 * range_penalty,
            "arm_mse": arm, "gripper_loss": gripper, "range_penalty": range_penalty,
            "gripper_accuracy": accuracy, "close_precision": precision,
            "close_recall": recall}


class StageSampler:
    """Equal share per group (teacher phase x push-to-the-end flag), shuffled queues cycled so rare groups repeat."""

    def __init__(self, groups: torch.Tensor, ids: torch.Tensor):
        self.groups = [ids[groups[ids] == g] for g in torch.unique(groups[ids]).tolist()]
        self.queues = [g[torch.randperm(len(g))] for g in self.groups]
        self.pos = [0] * len(self.groups)

    def sample(self, count: int) -> torch.Tensor:
        out = []
        for k, group in enumerate(self.groups):
            need = count // len(self.groups) + int(k < count % len(self.groups))
            while need:
                take = min(need, len(group) - self.pos[k])
                out.append(self.queues[k][self.pos[k]:self.pos[k] + take])
                self.pos[k] += take
                need -= take
                if self.pos[k] == len(group):
                    self.queues[k], self.pos[k] = group[torch.randperm(len(group))], 0
        ids = torch.cat(out)
        return ids[torch.randperm(len(ids))]


def colored_noise(beta: float, shape: tuple[int, ...], length: int, generator: torch.Generator,
                  device) -> torch.Tensor:
    """Noise of shape (*shape, length), zero mean and unit variance per series; 1/f^beta spectrum (1 = pink)."""
    if beta == 0:
        return torch.randn((*shape, length), generator=generator, device=device)
    freqs = torch.fft.rfftfreq(length, device=device)
    freqs[0] = freqs[1]
    scale = freqs.pow(-beta / 2.0)
    real = torch.randn((*shape, len(freqs)), generator=generator, device=device)
    imag = torch.randn((*shape, len(freqs)), generator=generator, device=device)
    spectrum = torch.complex(real * scale, imag * scale)
    series = torch.fft.irfft(spectrum, n=length)
    series = series - series.mean(-1, keepdim=True)
    return series / series.std(-1, keepdim=True).clamp_min(1e-8)


def compute_gae(rewards, values, dones, final_value, gamma=.995, lam=.95):
    """Finite-horizon task: success AND 20-second timeout end the return."""
    advantages = torch.empty_like(rewards)
    tail = torch.zeros_like(final_value)
    for step in range(len(rewards)-1, -1, -1):
        next_value = final_value if step == len(rewards)-1 else values[step+1]
        live = (~dones[step]).float()
        delta = rewards[step] + gamma * live * next_value - values[step]
        tail = delta + gamma * lam * live * tail
        advantages[step] = tail
    return advantages, advantages + values
