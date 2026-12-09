"""GGUF v3 reader, KV metadata parser, and bounded LogicalSource adapter."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
import os
from pathlib import Path
import struct

import numpy as np
import torch

from tools.artifact.file_io import READ_FLAGS, discard_cached_pages, pread
from .logical import LogicalSource

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGML tensor type IDs supported by this reader (from ggml.h).
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

_GGML_TYPE_NAMES = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
}

_Q8_0_BLOCK_ELEMENTS = 32
_Q8_0_BLOCK_BYTES = 34
_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (_Q8_0_BLOCK_ELEMENTS,))])

# GGUF KV scalar metadata types.
_KV_SCALARS: dict[int, tuple[str, int, str | None]] = {
    0: ("<B", 1, "<u1"),
    1: ("<b", 1, "<i1"),
    2: ("<H", 2, "<u2"),
    3: ("<h", 2, "<i2"),
    4: ("<I", 4, "<u4"),
    5: ("<i", 4, "<i4"),
    6: ("<f", 4, "<f4"),
    7: ("<?", 1, "?"),
    10: ("<Q", 8, "<u8"),
    11: ("<q", 8, "<i8"),
    12: ("<d", 8, "<f8"),
}
_KV_STRING = 8
_KV_ARRAY = 9


@dataclass(frozen=True, slots=True)
class GgufTensorInfo:
    name: str
    shape: tuple[int, ...]  # Row-major logical shape (reversed from GGUF ne0, ne1, ...)
    ggml_type: int
    dtype_name: str
    offset: int  # Absolute byte offset in file
    bytes: int


def is_gguf_file(path: str | Path) -> bool:
    """Return True if path is a regular file starting with the GGUF magic header."""
    target = Path(path)
    if not target.is_file():
        return False
    with target.open("rb") as stream:
        return stream.read(4) == GGUF_MAGIC


def _read_exact(stream, count: int, label: str) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"{label}: unexpected EOF while reading {count} bytes")
    return data


def _read_str(stream, label: str) -> str:
    length = struct.unpack("<Q", _read_exact(stream, 8, label))[0]
    raw = _read_exact(stream, length, label)
    return raw.decode("utf-8")


def _read_kv_value(stream, value_type: int, label: str):
    if value_type == _KV_STRING:
        return _read_str(stream, label)
    if value_type == _KV_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12, label))
        if elem_type == _KV_STRING:
            return [_read_str(stream, label) for _ in range(count)]
        if elem_type in _KV_SCALARS:
            _, size, np_dt = _KV_SCALARS[elem_type]
            raw = _read_exact(stream, count * size, label)
            return np.frombuffer(raw, dtype=np_dt, count=count).tolist()
        return [_read_kv_value(stream, elem_type, label) for _ in range(count)]
    if value_type in _KV_SCALARS:
        fmt, size, _ = _KV_SCALARS[value_type]
        return struct.unpack(fmt, _read_exact(stream, size, label))[0]
    raise ValueError(f"{label}: unsupported GGUF KV value type {value_type}")


def _tensor_byte_size(ggml_type: int, elements: int, name: str) -> int:
    if ggml_type == GGML_TYPE_F32:
        return elements * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return elements * 2
    if ggml_type == GGML_TYPE_Q8_0:
        if elements % _Q8_0_BLOCK_ELEMENTS != 0:
            raise ValueError(
                f"{name}: Q8_0 element count {elements} is not divisible by {_Q8_0_BLOCK_ELEMENTS}"
            )
        return (elements // _Q8_0_BLOCK_ELEMENTS) * _Q8_0_BLOCK_BYTES
    raise ValueError(f"{name}: unsupported GGUF tensor type {ggml_type}")


def dequantize_q8_0(raw_bytes: bytes | memoryview, num_blocks: int) -> np.ndarray:
    """Dequantize Q8_0 blocks into a contiguous 1-D float32 numpy array."""
    expected = num_blocks * _Q8_0_BLOCK_BYTES
    if len(raw_bytes) != expected:
        raise ValueError(
            f"Q8_0 buffer length {len(raw_bytes)} does not match {num_blocks} blocks ({expected} bytes)"
        )
    blocks = np.frombuffer(raw_bytes, dtype=_Q8_0_DTYPE, count=num_blocks)
    scales = blocks["d"].astype(np.float32)[:, None]
    qs = blocks["qs"].astype(np.float32)
    return (scales * qs).reshape(num_blocks * _Q8_0_BLOCK_ELEMENTS)


class GgufSource:
    """Bounded reader for GGUF v3 metadata and tensors (Q8_0, F16, BF16, F32)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.kv: dict[str, object] = {}
        self.tensors: dict[str, GgufTensorInfo] = {}
        self.bytes_read = 0
        self._fd: int | None = None
        self._parse_header()

    def _parse_header(self) -> None:
        label = str(self.path)
        file_bytes = self.path.stat().st_size
        with self.path.open("rb") as stream:
            magic = _read_exact(stream, 4, label)
            if magic != GGUF_MAGIC:
                raise ValueError(f"{label}: expected GGUF magic, got {magic!r}")
            version, tensor_count, kv_count = struct.unpack(
                "<IQQ", _read_exact(stream, 20, label)
            )
            if version != GGUF_VERSION:
                raise ValueError(
                    f"{label}: expected GGUF v{GGUF_VERSION}, got v{version}"
                )
            for _ in range(kv_count):
                key = _read_str(stream, label)
                value_type = struct.unpack("<I", _read_exact(stream, 4, label))[0]
                self.kv[key] = _read_kv_value(stream, value_type, f"{label}/{key}")

            alignment = int(self.kv.get("general.alignment", 32))
            if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                raise ValueError(f"{label}: invalid general.alignment {alignment}")

            raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(tensor_count):
                name = _read_str(stream, label)
                n_dims = struct.unpack("<I", _read_exact(stream, 4, label))[0]
                if n_dims == 0 or n_dims > 8:
                    raise ValueError(f"{label}/{name}: invalid tensor rank {n_dims}")
                dims = struct.unpack(
                    f"<{n_dims}Q", _read_exact(stream, 8 * n_dims, label)
                )
                ggml_type, rel_offset = struct.unpack(
                    "<IQ", _read_exact(stream, 12, label)
                )
                raw_infos.append((name, tuple(reversed(dims)), ggml_type, rel_offset))

            header_end = stream.tell()
            data_start = ((header_end + alignment - 1) // alignment) * alignment

        for name, shape, ggml_type, rel_offset in raw_infos:
            if name in self.tensors:
                raise ValueError(f"{label}: duplicate tensor {name!r}")
            elements = prod(shape)
            n_bytes = _tensor_byte_size(ggml_type, elements, f"{label}/{name}")
            abs_offset = data_start + rel_offset
            if abs_offset + n_bytes > file_bytes:
                raise ValueError(
                    f"{label}/{name}: tensor range [{abs_offset},{abs_offset + n_bytes}) exceeds file size {file_bytes}"
                )
            self.tensors[name] = GgufTensorInfo(
                name=name,
                shape=shape,
                ggml_type=ggml_type,
                dtype_name=_GGML_TYPE_NAMES[ggml_type],
                offset=abs_offset,
                bytes=n_bytes,
            )

    def _file(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, READ_FLAGS)
        return self._fd

    def has(self, name: str) -> bool:
        return name in self.tensors

    def describe(self, name: str) -> GgufTensorInfo:
        try:
            return self.tensors[name]
        except KeyError as error:
            raise ValueError(f"{self.path}: missing GGUF tensor {name!r}") from error

    def read_flat(
        self,
        name: str,
        begin: int = 0,
        end: int | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        info = self.describe(name)
        elements = prod(info.shape)
        end = elements if end is None else end
        if not 0 <= begin <= end <= elements:
            raise ValueError(
                f"{name}: element range [{begin},{end}) exceeds {info.shape}"
            )
        out_dtype = dtype
        if begin == end:
            default_dt = (
                torch.bfloat16
                if info.ggml_type == GGML_TYPE_BF16
                else torch.float16 if info.ggml_type == GGML_TYPE_F16 else torch.float32
            )
            return torch.empty(0, dtype=default_dt if out_dtype is None else out_dtype)

        fd = self._file()
        if info.ggml_type == GGML_TYPE_F32:
            byte_offset = info.offset + begin * 4
            byte_count = (end - begin) * 4
            raw = pread(fd, byte_count, byte_offset)
            if len(raw) != byte_count:
                raise ValueError(f"{name}: short GGUF read")
            self.bytes_read += byte_count
            discard_cached_pages(fd, byte_offset, byte_count)
            values = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        elif info.ggml_type == GGML_TYPE_BF16:
            byte_offset = info.offset + begin * 2
            byte_count = (end - begin) * 2
            raw = pread(fd, byte_count, byte_offset)
            if len(raw) != byte_count:
                raise ValueError(f"{name}: short GGUF read")
            self.bytes_read += byte_count
            discard_cached_pages(fd, byte_offset, byte_count)
            values = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
        elif info.ggml_type == GGML_TYPE_F16:
            byte_offset = info.offset + begin * 2
            byte_count = (end - begin) * 2
            raw = pread(fd, byte_count, byte_offset)
            if len(raw) != byte_count:
                raise ValueError(f"{name}: short GGUF read")
            self.bytes_read += byte_count
            discard_cached_pages(fd, byte_offset, byte_count)
            values = torch.frombuffer(bytearray(raw), dtype=torch.float16).to(
                torch.float32
            )
        elif info.ggml_type == GGML_TYPE_Q8_0:
            first_block = begin // _Q8_0_BLOCK_ELEMENTS
            last_block = (end + _Q8_0_BLOCK_ELEMENTS - 1) // _Q8_0_BLOCK_ELEMENTS
            num_blocks = last_block - first_block
            byte_offset = info.offset + first_block * _Q8_0_BLOCK_BYTES
            byte_count = num_blocks * _Q8_0_BLOCK_BYTES
            raw = pread(fd, byte_count, byte_offset)
            if len(raw) != byte_count:
                raise ValueError(f"{name}: short GGUF read")
            self.bytes_read += byte_count
            discard_cached_pages(fd, byte_offset, byte_count)
            dequant = dequantize_q8_0(raw, num_blocks)
            local_begin = begin - first_block * _Q8_0_BLOCK_ELEMENTS
            local_end = end - first_block * _Q8_0_BLOCK_ELEMENTS
            values = torch.from_numpy(
                np.ascontiguousarray(dequant[local_begin:local_end])
            )
        else:
            raise ValueError(f"{name}: unsupported GGUF type {info.ggml_type}")

        return values if out_dtype is None or values.dtype == out_dtype else values.to(out_dtype)

    def close(self) -> None:
        if self._fd is not None:
            discard_cached_pages(self._fd)
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> GgufSource:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def gguf_tensor_source(
    store: GgufSource,
    name: str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype | None = None,
) -> LogicalSource:
    """Wrap a GGUF tensor as a bounded LogicalSource."""
    info = store.describe(name)
    if info.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {info.shape}")

    def read(begin: int, end: int) -> torch.Tensor:
        return store.read_flat(name, begin, end, dtype=dtype)

    return LogicalSource(shape, f"{store.path.name}:{name}", read)
