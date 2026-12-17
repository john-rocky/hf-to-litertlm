# SPDX-License-Identifier: Apache-2.0
"""Estimate the memory-bandwidth ceiling for LiteRT decode."""

import argparse
import json
import mmap
import struct
from dataclasses import asdict, dataclass
from math import inf
from pathlib import Path
from typing import Optional, Union


@dataclass(frozen=True)
class Device:
    gbps: float
    basis: str
    source: str


DEVICES = {
    "s26": Device(
        84.8,
        "vendor memory speed; bus width assumed",
        "Qualcomm Snapdragon 8 Elite Gen 5 product brief (SM8850-5-AC): LP-DDR5x up to 5300 MHz; "
        "the brief gives no bus width, 64 bit is assumed; "
        "5300 MHz DDR = 10.6 Gbps x 64 bit / 8",
    ),
    "pixel8a": Device(
        68.26,
        "estimate from the memory standard's top speed",
        "no vendor figure; third-party listings (nanoreview, 91mobiles) for Tensor G3: LPDDR5X "
        "4266 MHz, 4x16 bit, max 68.2 GB/s; JEDEC JESD209-5B LPDDR5X top speed 8533 Mbps x 64 bit / 8",
    ),
    "pixel11pro": Device(
        68.26,
        "estimate from the memory standard's top speed",
        "no vendor figure; third-party listings (nanoreview, fsl-specs) for Tensor G6: LPDDR5X "
        "4266 MHz, 4x16 bit, max 68.2 GB/s; JEDEC JESD209-5B LPDDR5X top speed 8533 Mbps x 64 bit / 8",
    ),
}

# TFLite builtin operator code to lookup-table input slot.
_GATHER_TABLE_SLOT = {36: 0, 7: 1}  # GATHER, EMBEDDING_LOOKUP
_HEADER_END_OFFSET = 24
_HEADER_START = 32
_TFLITE_SECTION_TYPE = 3


class _Table:
    """Read FlatBuffers fields by vtable offset (4 + 2 * schema slot)."""

    def __init__(self, buffer, position):
        self.buffer = buffer
        self.position = position

    def _field(self, field):
        vtable = self.position - struct.unpack_from("<i", self.buffer, self.position)[0]
        if field < struct.unpack_from("<H", self.buffer, vtable)[0]:
            return struct.unpack_from("<H", self.buffer, vtable + field)[0]
        return 0

    def number(self, field, fmt):
        offset = self._field(field)
        if offset:
            return struct.unpack_from("<" + fmt, self.buffer, self.position + offset)[0]
        return 0

    def _target(self, field):
        offset = self._field(field)
        if offset:
            position = self.position + offset
            return position + struct.unpack_from("<I", self.buffer, position)[0]
        return None

    def length(self, field):
        target = self._target(field)
        return 0 if target is None else struct.unpack_from("<I", self.buffer, target)[0]

    def table(self, field, index=None):
        target = self._target(field)
        if target is None:
            raise ValueError("Missing FlatBuffers table or vector")
        if index is not None:
            length = struct.unpack_from("<I", self.buffer, target)[0]
            if not 0 <= index < length:
                raise ValueError("FlatBuffers table index is out of range")
            entry = target + 4 + 4 * index
            target = entry + struct.unpack_from("<I", self.buffer, entry)[0]
        return _Table(self.buffer, target)

    def ints(self, field):
        target = self._target(field)
        if target is None:
            return ()
        length = struct.unpack_from("<I", self.buffer, target)[0]
        return struct.unpack_from(f"<{length}i", self.buffer, target + 4)

    def text(self, field):
        target = self._target(field)
        if target is None:
            return b""
        length = struct.unpack_from("<I", self.buffer, target)[0]
        return bytes(self.buffer[target + 4:target + 4 + length])


def _walk_tables(buffer):
    """Return streamed weight bytes, or None if there is no decode signature."""
    model = _Table(buffer, struct.unpack_from("<I", buffer, 0)[0])
    # Model: operator_codes 6, subgraphs 8, buffers 12, signature_defs 18,
    # external_buffers 22.
    signatures = {}
    for index in range(model.length(18)):
        signature = model.table(18, index)
        # SignatureDef: signature_key 8, subgraph_index 12.
        signatures[signature.text(8)] = signature.number(12, "I")
    if b"decode" not in signatures:
        return None

    external = {}
    for index in range(model.length(22)):
        entry = model.table(22, index)
        # ExternalBuffer: id 4, group 6, offset 8, length 10.
        external[entry.number(4, "I")] = (
            entry.number(6, "I"), entry.number(8, "Q"), entry.number(10, "Q")
        )

    codes = []
    for index in range(model.length(6)):
        entry = model.table(6, index)
        # OperatorCode: deprecated_builtin_code 4, builtin_code 10.
        codes.append(max(entry.number(10, "i"), entry.number(4, "b")))

    # SubGraph: tensors 4, operators 10.
    subgraph = model.table(8, signatures[b"decode"])
    gather_only = {}
    for index in range(subgraph.length(10)):
        operator = subgraph.table(10, index)
        # Operator: opcode_index 4, inputs 6. Negative inputs are absent.
        code = codes[operator.number(4, "I")]
        table_slot = _GATHER_TABLE_SLOT.get(code)
        for slot, tensor_index in enumerate(operator.ints(6)):
            if tensor_index >= 0:
                gather_only[tensor_index] = slot == table_slot and gather_only.get(tensor_index, True)

    sizes, buffer_gather_only = {}, {}
    buffer_count = model.length(12)
    for tensor_index, only_gathered in gather_only.items():
        tensor = subgraph.table(4, tensor_index)
        # Tensor: buffer 8, external_buffer 24.
        buffer_index = tensor.number(8, "I")
        key = ("buffer", buffer_index)
        size = 0
        if 0 < buffer_index < buffer_count:
            entry = model.table(12, buffer_index)
            # Buffer: use the inline data vector length or the stored size.
            size = entry.length(4) or entry.number(8, "Q")
        external_id = tensor.number(24, "I")
        if not size and external_id in external:
            group, offset, size = external[external_id]
            key = ("external", group, offset)
        if size:
            sizes[key] = max(sizes.get(key, 0), size)
            buffer_gather_only[key] = buffer_gather_only.get(key, True) and only_gathered

    return sum(size for key, size in sizes.items() if not buffer_gather_only[key])


def _count_container(buffer):
    if buffer[:8] != b"LITERTLM":
        raise ValueError("Missing LiteRT-LM file identifier")
    header_end = struct.unpack_from("<Q", buffer, _HEADER_END_OFFSET)[0]
    if not _HEADER_START < header_end <= len(buffer):
        raise ValueError("Invalid LiteRT-LM header bounds")

    found = []
    with buffer[_HEADER_START:header_end] as header:
        metadata = _Table(header, struct.unpack_from("<I", header, 0)[0])
        sections = metadata.table(6)  # LiteRTLMMetaData.section_metadata
        for index in range(sections.length(4)):
            section = sections.table(4, index)  # SectionMetadata.objects
            # SectionObject: begin_offset 6, end_offset 8, data_type 10.
            if section.number(10, "B") != _TFLITE_SECTION_TYPE:
                continue
            start, end = section.number(6, "Q"), section.number(8, "Q")
            if not header_end <= start < end <= len(buffer):
                raise ValueError("Invalid LiteRT-LM model section bounds")
            with buffer[start:end] as model:
                weight_bytes = _walk_tables(model)
            if weight_bytes is not None:
                found.append(weight_bytes)

    if len(found) != 1:
        raise ValueError(f"Expected one TFLite section with a decode signature, found {len(found)}")
    return found[0]


def count_decode_bytes(path: Union[str, Path]) -> int:
    """Count streamed constant bytes per token from the model's decode signature."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".tflite", ".litertlm"}:
        raise ValueError("Expected a .tflite or .litertlm file")

    try:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
            with memoryview(mapping) as buffer:
                if suffix == ".litertlm":
                    return _count_container(buffer)
                weight_bytes = _walk_tables(buffer)
    except (struct.error, IndexError) as exc:
        raise ValueError("Invalid FlatBuffers tables") from exc
    if weight_bytes is None:
        raise ValueError("No decode signature in TFLite model")
    return weight_bytes


def decode_ceiling(bandwidth_gb_per_s: float, weight_bytes: int) -> float:
    """Return tokens per second using decimal gigabytes."""
    if not 0 < bandwidth_gb_per_s < inf:
        raise ValueError("Bandwidth must be positive and finite")
    if weight_bytes <= 0:
        raise ValueError("A decode ceiling requires positive weight bytes")
    ceiling = bandwidth_gb_per_s * 1e9 / weight_bytes
    if not 0 < ceiling < inf:
        raise ValueError("Decode ceiling must be positive and finite")
    return ceiling


def share(measured_tok_s: float, ceiling_tok_s: float) -> float:
    """Return measured throughput as a percentage of the ceiling."""
    if not 0 <= measured_tok_s < inf:
        raise ValueError("Measured decode throughput must be nonnegative and finite")
    if not 0 < ceiling_tok_s < inf:
        raise ValueError("Decode ceiling must be positive and finite")
    percent = measured_tok_s / ceiling_tok_s * 100.0
    if not 0 <= percent < inf:
        raise ValueError("Share must be nonnegative and finite")
    return percent


@dataclass(frozen=True)
class Roofline:
    weight_bytes: int
    ceiling_tok_s: float
    share_pct: Optional[float] = None

    @classmethod
    def from_model(
        cls,
        path: Union[str, Path],
        bandwidth_gb_per_s: float,
        measured_tok_s: Optional[float] = None,
    ) -> "Roofline":
        """Estimate a model's decode ceiling and, if supplied, throughput share."""
        weight_bytes = count_decode_bytes(path)
        ceiling = decode_ceiling(bandwidth_gb_per_s, weight_bytes)
        percentage = None if measured_tok_s is None else share(measured_tok_s, ceiling)
        return cls(weight_bytes, ceiling, percentage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="a .litertlm or .tflite model")
    parser.add_argument("--device", required=True, choices=DEVICES)
    parser.add_argument("--decode-tok-s", type=float, help="measured decode throughput")
    parser.add_argument("--bandwidth-gbps", type=float, help="override bandwidth in GB/s")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)

    bandwidth = args.bandwidth_gbps
    if bandwidth is None:
        bandwidth = DEVICES[args.device].gbps
    try:
        result = Roofline.from_model(args.model, bandwidth, args.decode_tok_s)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(asdict(result)))
    else:
        percentage = "n/a" if result.share_pct is None else f"{result.share_pct:.1f}%"
        print(f"Weight bytes per token: {result.weight_bytes}")
        print(f"Decode ceiling: {result.ceiling_tok_s:.1f} tok/s")
        print(f"Share: {percentage}")


if __name__ == "__main__":
    main()
