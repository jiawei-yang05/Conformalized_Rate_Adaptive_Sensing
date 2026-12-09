from __future__ import annotations

from dataclasses import dataclass
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class ISMRMRDSize:
    x: int
    y: int
    z: int


@dataclass(frozen=True)
class ISMRMRDEncodingMetadata:
    encoded_matrix: ISMRMRDSize | None
    recon_matrix: ISMRMRDSize | None
    padding_left: int | None
    padding_right: int | None
    phase_encoding_center: int | None = None
    field_strength: str | None = None


def _strip_xml_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(parent: ET.Element, name: str) -> ET.Element | None:
    for child in parent:
        if _strip_xml_namespace(child.tag) == name:
            return child
    return None


def _find_descendant(parent: ET.Element, path: tuple[str, ...]) -> ET.Element | None:
    current: ET.Element | None = parent
    for name in path:
        if current is None:
            return None
        current = _find_child(current, name)
    return current


def _read_int(parent: ET.Element, path: tuple[str, ...]) -> int | None:
    element = _find_descendant(parent, path)
    if element is None or element.text is None:
        return None
    try:
        return int(element.text)
    except ValueError:
        return None


def _read_size(parent: ET.Element, path: tuple[str, ...]) -> ISMRMRDSize | None:
    element = _find_descendant(parent, path)
    if element is None:
        return None
    x = _read_int(element, ("x",))
    y = _read_int(element, ("y",))
    z = _read_int(element, ("z",))
    if x is None or y is None or z is None:
        return None
    return ISMRMRDSize(x=x, y=y, z=z)


def empty_encoding_metadata() -> ISMRMRDEncodingMetadata:
    return ISMRMRDEncodingMetadata(
        encoded_matrix=None,
        recon_matrix=None,
        padding_left=None,
        padding_right=None,
    )


def parse_ismrmrd_header(header: str | bytes | None) -> ISMRMRDEncodingMetadata:
    if header is None:
        return empty_encoding_metadata()
    if isinstance(header, bytes):
        header_text = header.decode("utf-8", errors="replace")
    else:
        header_text = str(header)
    try:
        root = ET.fromstring(header_text)
    except ET.ParseError:
        return empty_encoding_metadata()

    encoding = _find_child(root, "encoding")
    if encoding is None:
        return empty_encoding_metadata()

    field_strength = _find_descendant(root, ("acquisitionSystemInformation", "systemFieldStrength_T"))
    return ISMRMRDEncodingMetadata(
        encoded_matrix=_read_size(encoding, ("encodedSpace", "matrixSize")),
        recon_matrix=_read_size(encoding, ("reconSpace", "matrixSize")),
        padding_left=_read_int(encoding, ("encodingLimits", "kspace_encoding_step_1", "minimum")),
        padding_right=_read_int(encoding, ("encodingLimits", "kspace_encoding_step_1", "maximum")),
        phase_encoding_center=_read_int(encoding, ("encodingLimits", "kspace_encoding_step_1", "center")),
        field_strength=field_strength.text if field_strength is not None else None,
    )
