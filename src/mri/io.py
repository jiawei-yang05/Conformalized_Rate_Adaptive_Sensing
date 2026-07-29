from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


@dataclass(frozen=True)
class M4RawMetadata:
    path: Path
    kspace_shape: tuple[int, ...]
    kspace_dtype: str
    reconstruction_shape: tuple[int, ...] | None
    reconstruction_dtype: str | None
    attrs: dict[str, Any]

    @property
    def num_slices(self) -> int:
        return int(self.kspace_shape[0])

    @property
    def num_coils(self) -> int:
        return int(self.kspace_shape[1])

    @property
    def image_shape(self) -> tuple[int, int]:
        return int(self.kspace_shape[-2]), int(self.kspace_shape[-1])


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def inspect_m4raw_file(path: str | Path) -> M4RawMetadata:
    """Read lightweight schema metadata from an M4Raw H5 file."""
    h5_path = Path(path)
    with h5py.File(h5_path, "r") as handle:
        if "kspace" not in handle:
            raise KeyError(f"Missing required dataset 'kspace' in {h5_path}.")

        kspace = handle["kspace"]
        reconstruction = handle.get("reconstruction_rss")
        attrs = {key: _decode_attr(value) for key, value in handle.attrs.items()}
        return M4RawMetadata(
            path=h5_path,
            kspace_shape=tuple(int(dim) for dim in kspace.shape),
            kspace_dtype=str(kspace.dtype),
            reconstruction_shape=(
                tuple(int(dim) for dim in reconstruction.shape)
                if reconstruction is not None
                else None
            ),
            reconstruction_dtype=str(reconstruction.dtype) if reconstruction is not None else None,
            attrs=attrs,
        )


def read_m4raw_slice(
    path: str | Path,
    slice_index: int,
    *,
    read_reconstruction: bool = True,
) -> dict[str, Any]:
    """
    Read one 2D multi-coil slice from an M4Raw H5 file.

    Returns k-space as a NumPy complex64 array with shape `(coils, height, width)`.
    If available, `reconstruction_rss` is returned as a float32 array with shape
    `(height, width)`.
    """
    h5_path = Path(path)
    with h5py.File(h5_path, "r") as handle:
        if "kspace" not in handle:
            raise KeyError(f"Missing required dataset 'kspace' in {h5_path}.")

        kspace_ds = handle["kspace"]
        num_slices = int(kspace_ds.shape[0])
        resolved_index = int(slice_index)
        if resolved_index < 0:
            resolved_index += num_slices
        if resolved_index < 0 or resolved_index >= num_slices:
            raise IndexError(
                f"slice_index must lie in [0, {num_slices - 1}], got {slice_index}."
            )

        kspace = np.asarray(kspace_ds[resolved_index], dtype=np.complex64)
        result: dict[str, Any] = {
            "path": h5_path,
            "slice_index": resolved_index,
            "kspace": kspace,
            "attrs": {key: _decode_attr(value) for key, value in handle.attrs.items()},
        }

        if read_reconstruction and "reconstruction_rss" in handle:
            reconstruction = np.asarray(
                handle["reconstruction_rss"][resolved_index],
                dtype=np.float32,
            )
            result["reconstruction_rss"] = reconstruction

        return result
