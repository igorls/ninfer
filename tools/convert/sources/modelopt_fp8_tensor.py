"""ModelOpt per-tensor FP8 import into the row-scaled FP8 format.

ModelOpt stores an FP8 matrix as E4M3FN codes with one FP32 multiplier for the whole tensor.
``fp8_e4m3fn_row_bf16`` stores one BF16 multiplier per row. The codes are preserved and every
row receives the tensor multiplier rounded to the nearest BF16 word, so a multiplier that is not
a BF16 value changes the whole matrix by one common factor within 2^-8 of one. Decoded values use
the stored BF16 multiplier.
"""

from __future__ import annotations

from math import prod
import struct

import torch

from tools.artifact.codecs.fp8_row import validate_fp8_row_words
from tools.artifact.formats import valid_positive_fp32_word
from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource

FORMAT = "fp8_e4m3fn_row_bf16"


def has_tensor_multiplier(store: SafetensorsSource, prefix: str) -> bool:
    """True for E4M3FN codes accompanied by a single FP32 multiplier."""
    if not store.has(prefix + ".weight") or not store.has(prefix + ".weight_scale"):
        return False
    scale = store.describe(prefix + ".weight_scale")
    return (
        store.describe(prefix + ".weight").dtype == "F8_E4M3"
        and scale.dtype == "F32"
        and prod(scale.shape) == 1
    )


def stored_multiplier(store: SafetensorsSource, prefix: str) -> torch.Tensor:
    """The tensor's FP32 multiplier as the BF16 word every row stores."""
    name = prefix + ".weight_scale"
    raw = store.read_flat(name).view(torch.uint8).numpy().tobytes()
    if not valid_positive_fp32_word(struct.unpack("<I", raw)[0]):
        raise ValueError(f"{name}: multiplier must be positive finite")
    stored = torch.frombuffer(bytearray(raw), dtype=torch.float32).to(torch.bfloat16)
    if not bool(torch.isfinite(stored).all()) or float(stored) <= 0:
        raise ValueError(f"{name}: multiplier is not a positive finite BF16 value")
    return stored


def modelopt_fp8_tensor_source(
    store: SafetensorsSource, prefix: str, shape: tuple[int, int]
) -> LogicalSource:
    n, k = shape
    info = store.describe(prefix + ".weight")
    if not has_tensor_multiplier(store, prefix) or info.shape != shape:
        raise ValueError(f"{prefix}: expected F8_E4M3{shape} with one FP32 multiplier")

    def encoded(first: int, last: int) -> EncodedRows:
        if not 0 <= first < last <= n:
            raise ValueError(f"{prefix}: invalid encoded rows [{first},{last})")
        codes = (
            store.read_flat(prefix + ".weight", first * k, last * k)
            .view(torch.uint8)
            .reshape(last - first, k)
        )
        scales = stored_multiplier(store, prefix).repeat(last - first)
        validate_fp8_row_words(codes, scales)
        return EncodedRows(FORMAT, codes, scales)

    def values(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, (end + k - 1) // k
        words = encoded(first, last)
        decoded = words.codes.view(torch.float8_e4m3fn).float() * words.scales.float()[:, None]
        return decoded.reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource(
        shape,
        f"{store.path}:{prefix} (modelopt per-tensor fp8)",
        values,
        encoded,
        encoded_format=FORMAT,
    )
