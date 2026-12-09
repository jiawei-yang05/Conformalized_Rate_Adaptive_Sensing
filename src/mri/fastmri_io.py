from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .ismrmrd import ISMRMRDEncodingMetadata, parse_ismrmrd_header


@dataclass(frozen=True)
class FastMRIMetadata:
    path: Path
    kspace_shape: tuple[int, ...]
    kspace_dtype: str
    reconstruction_key: str | None
    reconstruction_shape: tuple[int, ...] | None
    reconstruction_dtype: str | None
    attrs: dict[str, Any]
    encoding: ISMRMRDEncodingMetadata
    file_size_bytes: int

    @property
    def num_slices(self) -> int:
        return int(self.kspace_shape[0])

    @property
    def num_coils(self) -> int:
        if len(self.kspace_shape) < 4:
            return 1
        return int(self.kspace_shape[1])

    @property
    def image_shape(self) -> tuple[int, int]:
        return int(self.kspace_shape[-2]), int(self.kspace_shape[-1])

    @property
    def acquisition(self) -> str:
        value = self.attrs.get("acquisition", "")
        return "" if value is None else str(value)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _select_reconstruction_key(handle: h5py.File) -> str | None:
    for key in ("reconstruction_rss", "reconstruction_esc", "reconstruction"):
        if key in handle:
            return key
    return None


def _read_header(handle: h5py.File, attrs: dict[str, Any]) -> str | bytes | None:
    if "ismrmrd_header" in handle:
        return handle["ismrmrd_header"][()]
    return attrs.get("ismrmrd_header")


def inspect_fastmri_file(path: str | Path) -> FastMRIMetadata:
    h5_path = Path(path)
    with h5py.File(h5_path, "r") as handle:
        if "kspace" not in handle:
            raise KeyError(f"Missing required dataset 'kspace' in {h5_path}.")

        kspace = handle["kspace"]
        reconstruction_key = _select_reconstruction_key(handle)
        reconstruction = handle[reconstruction_key] if reconstruction_key is not None else None
        attrs = {key: _decode_attr(value) for key, value in handle.attrs.items()}
        header = _read_header(handle, attrs)
        return FastMRIMetadata(
            path=h5_path,
            kspace_shape=tuple(int(dim) for dim in kspace.shape),
            kspace_dtype=str(kspace.dtype),
            reconstruction_key=reconstruction_key,
            reconstruction_shape=(
                tuple(int(dim) for dim in reconstruction.shape)
                if reconstruction is not None
                else None
            ),
            reconstruction_dtype=str(reconstruction.dtype) if reconstruction is not None else None,
            attrs=attrs,
            encoding=parse_ismrmrd_header(header),
            file_size_bytes=int(h5_path.stat().st_size),
        )


def read_fastmri_slice(
    path: str | Path,
    slice_index: int,
    *,
    read_reconstruction: bool = True,
    reconstruction_key: str | None = None,
) -> dict[str, Any]:
    """
    Read one fastMRI 2D slice.

    Multicoil raw files return k-space with shape `(coils, height, width)`.
    Single-coil files return k-space with a leading singleton coil dimension so
    downstream reconstruction code can use the same RSS path.
    Specify `reconstruction_key` to select a particular stored target.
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
        if kspace.ndim == 2:
            kspace = kspace[np.newaxis, ...]

        attrs = {key: _decode_attr(value) for key, value in handle.attrs.items()}
        result: dict[str, Any] = {
            "path": h5_path,
            "slice_index": resolved_index,
            "kspace": kspace,
            "attrs": attrs,
            "encoding": parse_ismrmrd_header(_read_header(handle, attrs)),
        }

        if read_reconstruction:
            if reconstruction_key is None:
                reconstruction_key = _select_reconstruction_key(handle)
            if reconstruction_key is not None:
                result[reconstruction_key] = np.asarray(
                    handle[reconstruction_key][resolved_index],
                    dtype=np.float32,
                )
                result["reconstruction_key"] = reconstruction_key

        return result
