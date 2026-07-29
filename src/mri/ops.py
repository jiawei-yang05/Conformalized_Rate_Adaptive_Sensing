from __future__ import annotations

import numpy as np
import torch


def _to_complex_tensor(array: np.ndarray | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(array, torch.Tensor):
        tensor = array
        if device is not None:
            tensor = tensor.to(device)
        if not torch.is_complex(tensor):
            tensor = tensor.to(torch.complex64)
        return tensor

    tensor = torch.from_numpy(np.asarray(array))
    if device is not None:
        tensor = tensor.to(device)
    if not torch.is_complex(tensor):
        tensor = tensor.to(torch.complex64)
    return tensor


def centered_ifft2(kspace: torch.Tensor) -> torch.Tensor:
    shifted = torch.fft.ifftshift(kspace, dim=(-2, -1))
    image = torch.fft.ifft2(shifted, norm="ortho")
    return torch.fft.fftshift(image, dim=(-2, -1))


def centered_fft2(image: torch.Tensor) -> torch.Tensor:
    shifted = torch.fft.ifftshift(image, dim=(-2, -1))
    kspace = torch.fft.fft2(shifted, norm="ortho")
    return torch.fft.fftshift(kspace, dim=(-2, -1))


def rss_combine(coil_images: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Root-sum-of-squares combine complex coil images over the first axis."""
    if coil_images.ndim < 3:
        raise ValueError(f"coil_images must have at least 3 dimensions, got {coil_images.shape}.")
    rss = torch.sqrt(torch.sum(torch.abs(coil_images) ** 2, dim=0) + float(eps))
    return rss.float()


def zero_filled_reconstruction(
    kspace: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Apply a Cartesian column mask and return an RSS magnitude image.

    `kspace` is expected to have shape `(coils, height, width)`. `mask` may be a
    1D column mask with shape `(width,)` or a 2D mask with shape `(height, width)`.
    """
    kspace_tensor = _to_complex_tensor(kspace, device=device)
    if kspace_tensor.ndim != 3:
        raise ValueError(f"kspace must have shape (coils, height, width), got {kspace_tensor.shape}.")

    mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=kspace_tensor.device)
    if mask_tensor.ndim == 1:
        if mask_tensor.shape[0] != kspace_tensor.shape[-1]:
            raise ValueError(
                f"1D mask length must match kspace width, got {mask_tensor.shape[0]} and {kspace_tensor.shape[-1]}."
            )
        mask_tensor = mask_tensor.view(1, 1, -1)
    elif mask_tensor.ndim == 2:
        if tuple(mask_tensor.shape) != tuple(kspace_tensor.shape[-2:]):
            raise ValueError(
                f"2D mask shape must match kspace image shape, got {mask_tensor.shape} and {kspace_tensor.shape[-2:]}."
            )
        mask_tensor = mask_tensor.unsqueeze(0)
    else:
        raise ValueError(f"mask must be 1D or 2D, got shape {mask_tensor.shape}.")

    coil_images = centered_ifft2(kspace_tensor * mask_tensor)
    return rss_combine(coil_images)


def full_rss_reconstruction(
    kspace: np.ndarray | torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    kspace_tensor = _to_complex_tensor(kspace, device=device)
    return rss_combine(centered_ifft2(kspace_tensor))


def robust_normalize_image(
    image: np.ndarray | torch.Tensor,
    *,
    percentile: float = 99.5,
    eps: float = 1e-8,
) -> torch.Tensor:
    tensor = torch.as_tensor(image, dtype=torch.float32)
    scale = torch.quantile(tensor.flatten(), float(percentile) / 100.0)
    scale = torch.clamp(scale, min=float(eps))
    return torch.clamp(tensor / scale, 0.0, 1.0)


def center_crop_2d(image: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    target_h, target_w = int(shape[0]), int(shape[1])
    if image.shape[-2] < target_h or image.shape[-1] < target_w:
        raise ValueError(f"Cannot crop image shape {tuple(image.shape)} to {shape}.")
    top = (image.shape[-2] - target_h) // 2
    left = (image.shape[-1] - target_w) // 2
    return image[..., top : top + target_h, left : left + target_w]
