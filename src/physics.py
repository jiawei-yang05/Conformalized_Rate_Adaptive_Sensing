import torch
import numpy as np
import math

def get_dct_matrix(N):
    """Build an N-by-N orthonormal DCT-II matrix."""
    # C_ij = cos(pi * (i + 0.5) * k / N)
    n = torch.arange(N).float()
    k = torch.arange(N).float()
    n, k = torch.meshgrid(n, k, indexing='ij')

    matrix = torch.cos(math.pi * (n + 0.5) * k / N)

    # The k=0 coefficient is 1/sqrt(N); all others use sqrt(2/N).
    matrix[:, 0] *= (1.0 / math.sqrt(N))
    matrix[:, 1:] *= (math.sqrt(2.0 / N))

    return matrix

class TrajectoryGenerator:
    def __init__(self, height, width, mode='mri', **kwargs):
        """
        Generate a sampling trajectory.
        :param mode: 'mri', 'dct', 'residual'
        :param kwargs: mode-specific parameters
        """
        self.h = height
        self.w = width
        self.mode = mode
        self.kwargs = kwargs

        self.center_fraction = kwargs.get('center_fraction', 0.125)
        self.mri_order = kwargs.get('mri_order', 'random_outer')

        self.block_size = kwargs.get('block_size', 4)

    def generate(self):
        if self.mode == 'mri':
            return self._generate_mri()
        elif self.mode == 'dct':
            return self._generate_dct()
        elif self.mode == 'residual':
            return self._generate_residual()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _generate_mri_low_to_high(self, num_cols):
        center = num_cols // 2
        columns = sorted(
            range(num_cols),
            key=lambda col: (abs(col - center), 0 if col < center else 1),
        )
        return torch.tensor(columns, dtype=torch.long)

    def _generate_mri(self):
        """MRI column acquisition order."""
        num_cols = self.w
        if self.mri_order == 'low_to_high':
            return self._generate_mri_low_to_high(num_cols)
        if self.mri_order != 'random_outer':
            raise ValueError(f"Unknown mri_order: {self.mri_order}")

        num_low_freqs = int(round(num_cols * self.center_fraction))
        pad = (num_cols - num_low_freqs + 1) // 2

        center_cols = torch.arange(pad, pad + num_low_freqs)
        left = torch.arange(0, pad)
        right = torch.arange(pad + num_low_freqs, num_cols)
        outer_cols = torch.cat([left, right])

        perm = torch.randperm(len(outer_cols))
        outer_cols_permuted = outer_cols[perm]

        full_trajectory = torch.cat([center_cols, outer_cols_permuted])
        return full_trajectory

    def _generate_dct(self):
        """Generate a fixed zig-zag scan order."""
        h, w = self.h, self.w
        indices = []
        for s in range(h + w - 1):
            u_min = max(0, s - (w - 1))
            u_max = min(h - 1, s)
            current_diag = []
            for u in range(u_min, u_max + 1):
                v = s - u
                current_diag.append(u * w + v)

            if s % 2 == 0:
                current_diag.reverse()
            indices.extend(current_diag)

        return torch.tensor(indices, dtype=torch.long)

    def _generate_residual(self):
        """Generate a random spatial-block order."""
        bh = bw = self.block_size
        rows = self.h // bh
        cols = self.w // bw
        num_blocks = rows * cols

        perm = torch.randperm(num_blocks)
        return perm

def build_sampling_mask(clean_img, trajectory, theta, mode='mri', **kwargs):
    """
    Build the binary mask for the selected degradation operator.

    The returned float tensor has shape (1, H, W), suitable as a network input
    channel.
    """
    if mode == 'mri':
        return _build_mri_mask(clean_img, trajectory, theta)
    elif mode == 'dct':
        return _build_dct_mask(clean_img, trajectory, theta)
    elif mode == 'residual':
        block_size = kwargs.get('block_size', 4)
        return _build_residual_mask(clean_img, trajectory, theta, block_size)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def simulate_undersampling(clean_img, trajectory, theta, mode='mri', **kwargs):
    """
    Apply the selected undersampling operator.

    :param mode: 'mri', 'dct', 'residual'
    """
    if mode == 'mri':
        return _simulate_mri(clean_img, trajectory, theta)
    elif mode == 'dct':
        return _simulate_dct(clean_img, trajectory, theta)
    elif mode == 'residual':
        block_size = kwargs.get('block_size', 4)
        base_down_factor = kwargs.get('base_down_factor', 4)
        return _simulate_residual(clean_img, trajectory, theta, block_size, base_down_factor)
    else:
        raise ValueError(f"Unknown mode: {mode}")

def _compute_num_keep(total_count, theta, minimum=1):
    num_keep = int(round(total_count * theta))
    if num_keep < minimum:
        num_keep = minimum
    if num_keep > total_count:
        num_keep = total_count
    return num_keep


def _build_mri_mask(clean_img, trajectory, theta):
    original_device = clean_img.device
    compute_device = torch.device('cpu') if original_device.type == 'mps' else original_device

    img_compute = clean_img.to(compute_device)
    traj_compute = trajectory.to(compute_device)
    _, h, w = img_compute.shape

    num_keep = _compute_num_keep(w, theta, minimum=1)
    active_indices = traj_compute[:num_keep]

    mask = torch.zeros((1, h, w), device=compute_device)
    mask[:, :, active_indices] = 1.0
    return mask.to(original_device)


def _build_dct_mask(clean_img, trajectory, theta):
    device = clean_img.device
    _, h, w = clean_img.shape
    total_coeffs = h * w
    num_keep = _compute_num_keep(total_coeffs, theta, minimum=1)

    active_indices = trajectory[:num_keep].to(device)
    mask_flat = torch.zeros(total_coeffs, device=device)
    mask_flat[active_indices] = 1.0
    return mask_flat.view(1, h, w)


def _build_residual_mask(clean_img, trajectory, theta, block_size=4):
    device = clean_img.device
    _, h, w = clean_img.shape
    rows = h // block_size
    cols = w // block_size
    num_blocks = rows * cols
    num_keep = _compute_num_keep(num_blocks, theta, minimum=0)

    active_block_indices = trajectory[:num_keep].to(device)
    mask_blocks = torch.zeros(num_blocks, device=device)
    if num_keep > 0:
        mask_blocks[active_block_indices] = 1.0

    block_mask = mask_blocks.view(rows, cols, 1, 1).expand(rows, cols, block_size, block_size)
    spatial_mask = block_mask.permute(0, 2, 1, 3).contiguous().view(1, h, w)
    return spatial_mask

def _simulate_mri(clean_img, trajectory, theta):
    """Apply FFT column undersampling, falling back to CPU for MPS."""
    original_device = clean_img.device
    if original_device.type == 'mps':
        compute_device = torch.device('cpu')
    else:
        compute_device = original_device

    img_compute = clean_img.to(compute_device)
    traj_compute = trajectory.to(compute_device)
    _, h, w = img_compute.shape

    num_keep = _compute_num_keep(w, theta, minimum=1)

    active_indices = traj_compute[:num_keep]
    mask = torch.zeros((h, w), device=compute_device)
    mask[:, active_indices] = 1

    k_space = torch.fft.fft2(img_compute, norm='ortho')
    k_space_shifted = torch.fft.fftshift(k_space, dim=(-2, -1))

    k_undersampled = k_space_shifted * mask

    k_inverse_shifted = torch.fft.ifftshift(k_undersampled, dim=(-2, -1))
    img_reconstructed = torch.fft.ifft2(k_inverse_shifted, norm='ortho')
    img_bad_compute = torch.abs(img_reconstructed).float()

    return img_bad_compute.to(original_device)

def _simulate_dct(clean_img, trajectory, theta):
    """Apply DCT coefficient undersampling."""
    device = clean_img.device
    C, H, W = clean_img.shape
    dct_mat = get_dct_matrix(H).to(device)

    # Forward DCT: Y = A^T X A.
    freq_coeffs = torch.matmul(torch.matmul(dct_mat.T, clean_img), dct_mat)

    total_coeffs = H * W
    num_keep = _compute_num_keep(total_coeffs, theta, minimum=1)

    active_indices = trajectory[:num_keep].to(device)

    mask_flat = torch.zeros(total_coeffs, device=device)
    mask_flat[active_indices] = 1.0
    mask = mask_flat.view(H, W)

    freq_undersampled = freq_coeffs * mask

    # Inverse DCT: X = A Y A^T.
    img_reconstructed = torch.matmul(torch.matmul(dct_mat, freq_undersampled), dct_mat.T)

    return img_reconstructed

def _simulate_residual(clean_img, trajectory, theta, block_size=4, down_factor=4):
    """Apply spatial residual-block undersampling."""
    # Construct the low-resolution base layer.
    base = torch.nn.functional.avg_pool2d(clean_img, kernel_size=down_factor, stride=down_factor)

    # interpolate expects (N, C, H, W).
    base_unsqueezed = base.unsqueeze(0)

    base_up = torch.nn.functional.interpolate(base_unsqueezed, size=clean_img.shape[-2:], mode='nearest')

    base = base_up.squeeze(0)

    residual = clean_img - base

    C, H, W = clean_img.shape
    patches = residual.unfold(1, block_size, block_size).unfold(2, block_size, block_size)

    rows = H // block_size
    cols = W // block_size
    num_blocks = rows * cols

    patches_flat = patches.contiguous().view(C, num_blocks, -1)

    num_keep = _compute_num_keep(num_blocks, theta, minimum=0)

    active_block_indices = trajectory[:num_keep].to(clean_img.device)

    mask = torch.zeros(num_blocks, device=clean_img.device)
    mask[active_block_indices] = 1.0
    mask = mask.view(1, num_blocks, 1)

    patches_sampled = patches_flat * mask

    # Reassemble the sampled blocks.
    patches_sampled = patches_sampled.view(C, rows, cols, block_size, block_size)
    res_reconstructed = patches_sampled.permute(0, 1, 3, 2, 4).contiguous().view(C, H, W)

    return base + res_reconstructed
