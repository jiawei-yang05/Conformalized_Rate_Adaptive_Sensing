from __future__ import annotations

import numpy as np
import torch

from physics import build_sampling_mask, simulate_undersampling


VALID_CONDITION_MODES = {"none", "mask", "mask_theta"}


def expected_in_channels(condition_mode: str) -> int:
    if condition_mode == "none":
        return 1
    if condition_mode == "mask":
        return 2
    if condition_mode == "mask_theta":
        return 3
    raise ValueError(f"Unknown condition_mode: {condition_mode}")


def validate_condition_mode(condition_mode: str) -> None:
    if condition_mode not in VALID_CONDITION_MODES:
        raise ValueError(f"Unknown condition_mode: {condition_mode}")


def build_conditioned_input(
    degraded_img: torch.Tensor,
    sampling_mask: torch.Tensor,
    theta: float,
    condition_mode: str = "none",
) -> torch.Tensor:
    validate_condition_mode(condition_mode)

    channels = [torch.clamp(degraded_img, 0.0, 1.0)]
    if condition_mode in {"mask", "mask_theta"}:
        channels.append(sampling_mask.to(dtype=degraded_img.dtype, device=degraded_img.device))
    if condition_mode == "mask_theta":
        theta_channel = torch.full_like(degraded_img, fill_value=float(theta))
        channels.append(theta_channel)
    return torch.cat(channels, dim=0)


def build_conditioned_observation(
    clean_img: torch.Tensor,
    trajectory: torch.Tensor,
    theta: float,
    condition_mode: str = "none",
    physics_mode: str = "mri",
    physics_kwargs: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    physics_kwargs = physics_kwargs or {}
    degraded_img = simulate_undersampling(clean_img, trajectory, theta, mode=physics_mode, **physics_kwargs)
    sampling_mask = build_sampling_mask(clean_img, trajectory, theta, mode=physics_mode, **physics_kwargs)
    conditioned_input = build_conditioned_input(
        degraded_img=degraded_img,
        sampling_mask=sampling_mask,
        theta=theta,
        condition_mode=condition_mode,
    )
    return conditioned_input, torch.clamp(degraded_img, 0.0, 1.0), sampling_mask


def build_conditioned_stack(
    clean_img: torch.Tensor,
    trajectory: torch.Tensor,
    theta_grid: np.ndarray,
    condition_mode: str = "none",
    physics_mode: str = "mri",
    physics_kwargs: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = []
    degraded = []
    masks = []
    for theta in theta_grid:
        conditioned_input, degraded_img, sampling_mask = build_conditioned_observation(
            clean_img=clean_img,
            trajectory=trajectory,
            theta=float(theta),
            condition_mode=condition_mode,
            physics_mode=physics_mode,
            physics_kwargs=physics_kwargs,
        )
        inputs.append(conditioned_input)
        degraded.append(degraded_img)
        masks.append(sampling_mask)
    return torch.stack(inputs, dim=0), torch.stack(degraded, dim=0), torch.stack(masks, dim=0)
