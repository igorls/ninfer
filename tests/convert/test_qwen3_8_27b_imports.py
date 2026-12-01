"""Qwen3.8-27B imports of NVIDIA's ModelOpt checkpoint and of an all-NVFP4 QAT checkpoint."""

from __future__ import annotations

from dataclasses import replace
import struct
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from tools.convert.methods import cast_direct, fp8_row_maxabs, import_encoded
from tools.convert.model import Model
from tools.convert.official_recipes import (
    FP8,
    qwen3_8_27b_nvidia_nvfp4,
    qwen3_8_27b_quasar_nvfp4,
)
from tools.convert.qwen3_5 import _Builder
from tools.convert.recipe import Recipe
from tools.convert.sources.compressed_tensors import matrix_source
from tools.convert.sources.logical import EncodedRows, LogicalSource, select_rows
from tools.convert.sources.safetensors import SafetensorsSource

LAYER_TYPES = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)]


def _bf16_rne(value: float) -> float:
    """Independent round-to-nearest-even of a positive FP32 value to BF16."""
    word = struct.unpack("<I", struct.pack("<f", value))[0]
    high, low = word >> 16, word & 0xFFFF
    if low > 0x8000 or (low == 0x8000 and high & 1):
        high += 1
    return struct.unpack("<f", struct.pack("<I", high << 16))[0]


def test_modelopt_tensor_fp8_preserves_codes_and_rounds_the_multiplier(tmp_path):
    codes = torch.tensor([[0x38, 0xB8, 0x40], [0x30, 0xB0, 0x80]], dtype=torch.uint8)
    multiplier = 0.0009722028626129031  # not a BF16 value
    save_file(
        {
            "proj.weight": codes.view(torch.float8_e4m3fn),
            "proj.weight_scale": torch.tensor(multiplier, dtype=torch.float32),
            "proj.input_scale": torch.tensor(0.25, dtype=torch.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    stored = _bf16_rne(multiplier)
    assert stored != struct.unpack("<f", struct.pack("<f", multiplier))[0]
    assert abs(stored / multiplier - 1) <= 2**-8
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "proj.weight", (2, 3))
        assert source.encoding() == FP8
        words = source.read_encoded(0, 2)
        assert torch.equal(words.codes, codes)
        assert words.scales.dtype == torch.bfloat16
        assert words.scales.float().tolist() == [stored, stored]
        expected = torch.tensor([[1.0, -1.0, 2.0], [0.5, -0.5, -0.0]]) * stored
        assert torch.equal(source.values().reshape(2, 3), expected)
        reordered = select_rows(source, ((1, 2), (0, 1))).read_encoded(0, 2)
        assert torch.equal(reordered.codes, codes.flip(0))
        with pytest.raises(ValueError, match="ModelOpt source is fp8_e4m3fn_row_bf16"):
            matrix_source(store, "proj.weight", (2, 3), "nvfp4").encoding()


def test_matrix_source_resolves_modelopt_nvfp4(tmp_path):
    codes = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
    save_file(
        {
            "proj.weight": codes,
            "proj.weight_scale": torch.tensor([[0x40]], dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            "proj.weight_scale_2": torch.tensor(0.375),
            "proj.input_scale": torch.tensor(0.125),
        },
        str(tmp_path / "model.safetensors"),
    )
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "proj.weight", (1, 16), "nvfp4")
        assert source.encoding() == "nvfp4"
        words = source.read_encoded(0, 1)
        assert torch.equal(words.codes, codes)
        assert words.weight_scale == source.weight_scale() == struct.pack("<f", 1 / 0.375)
        assert source.activation_scale() == struct.pack("<f", 8.0)
        with pytest.raises(ValueError, match="ModelOpt source is nvfp4"):
            matrix_source(store, "proj.weight", (1, 16), FP8).encoding()


def _logical_model():
    config = dict(
        num_hidden_layers=64,
        hidden_size=5120,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        layer_types=LAYER_TYPES,
    )
    model = Model({"text": {"config": config}})
    store = SimpleNamespace(path="synthetic", config={})
    builder = _Builder(model)
    for i in range(64):
        prefix = f"text/layers/{i}/"
        mixer = builder.attention if LAYER_TYPES[i] == "full_attention" else builder.gdn
        mixer(prefix, f"layers.{i}.", store, config)
        builder.dense(prefix, f"layers.{i}.", store, 5120, 17408)
    for name in ("text/token_embedding", "text/output_head"):
        builder.add(name, store, name, (248320, 5120), inputs=("vocab",))
    return model, store


def _synthetic_sources(recipe):
    """Bounded zero reads at model shapes in each selection's format."""
    for name, selections in recipe.selections.items():

        def source_for(selection):
            shape = selection.source.shape
            k = shape[-1] if shape else 1
            imported = selection.method is import_encoded
            format = selection.format if imported else None

            def encoded(begin, end):
                if format == "nvfp4":
                    return EncodedRows(
                        format,
                        torch.zeros((end - begin, k // 2), dtype=torch.uint8),
                        torch.zeros((end - begin, k // 16), dtype=torch.uint8),
                        struct.pack("<f", 2.0),
                    )
                return EncodedRows(
                    format,
                    torch.zeros((end - begin, k), dtype=torch.uint8),
                    torch.ones(end - begin, dtype=torch.bfloat16),
                )

            scale = (lambda: struct.pack("<f", 2.0)) if format == "nvfp4" else None
            return LogicalSource(
                shape,
                name,
                lambda a, b: torch.zeros(b - a),
                encoded if imported else None,
                scale,
                (lambda: struct.pack("<f", 3.0)) if format == "nvfp4" else None,
                encoded_format=format,
            )

        recipe.selections[name] = [
            replace(selection, source=source_for(selection)) for selection in selections
        ]


def _imported(prepared, format):
    return [
        job
        for job in prepared.weights
        if job.method_name == "import_encoded" and job.spec.format == format
    ]


def test_nvidia_recipe_allocation_and_packing():
    model, store = _logical_model()
    recipe = Recipe(model)
    qwen3_8_27b_nvidia_nvfp4(model, recipe, {"quantized": store})
    for name in ("text/token_embedding", "text/output_head"):
        chosen = recipe.selections[name][0]
        assert (chosen.format, chosen.method) == (FP8, fp8_row_maxabs)
    assert recipe.selections["text/layers/63/mlp/down"][0].format == "nvfp4"
    assert recipe.selections["text/layers/63/attention/query"][0].format == FP8
    assert recipe.selections["text/layers/5/gdn/a_projection"][0].method is cast_direct

    _synthetic_sources(recipe)
    prepared = recipe.prepare(device="cpu")
    nvfp4, fp8 = _imported(prepared, "nvfp4"), _imported(prepared, FP8)
    assert {job.spec.shape for job in nvfp4} == {(34816, 5120), (5120, 17408)}
    assert len(nvfp4) == 128
    assert {job.spec.shape for job in fp8} == {(14336, 5120), (16384, 5120), (5120, 6144)}
    assert len(fp8) == 128
    policies = {use["parameter"]: use["activation_policy"] for use in prepared.uses}
    assert policies["text/layers/60/mlp/gate"] == "AllowA4"
    assert policies["text/layers/60/gdn/output"] == "AllowA8"
    assert policies["text/output_head"] == "AllowA8"
    assert policies["text/layers/60/gdn/a_projection"] == "A16Only"


def test_quasar_recipe_allocation_and_packing():
    model, store = _logical_model()
    recipe = Recipe(model)
    qwen3_8_27b_quasar_nvfp4(model, recipe, {"base": store})
    assert recipe.selections["text/output_head"][0].method is fp8_row_maxabs
    assert recipe.selections["text/layers/3/attention/query"][0].format == "nvfp4"
    assert recipe.selections["text/layers/4/gdn/output"][0].format == "nvfp4"
    control = recipe.selections["text/layers/5/gdn/a_projection"][0]
    assert (control.format, control.method) == ("bf16", cast_direct)

    _synthetic_sources(recipe)
    prepared = recipe.prepare(device="cpu")
    nvfp4 = _imported(prepared, "nvfp4")
    assert {job.spec.shape for job in nvfp4} == {
        (14336, 5120),
        (16384, 5120),
        (34816, 5120),
        (5120, 6144),
        (5120, 17408),
    }
    assert len(nvfp4) == 256
    projections = {
        name
        for name, selections in recipe.selections.items()
        if selections[0].format == "nvfp4"
    }
    assert all(
        use["activation_policy"] == "AllowA4" and "auxiliaries" in use
        for use in prepared.uses
        if use["parameter"] in projections
    )


@pytest.mark.parametrize("recipe", (qwen3_8_27b_nvidia_nvfp4, qwen3_8_27b_quasar_nvfp4))
def test_recipes_reject_other_models(recipe):
    model = Model({"text": {"config": {"num_hidden_layers": 24}}})
    with pytest.raises(ValueError, match="64-layer Qwen3.8-27B Dense"):
        recipe(model, Recipe(model), {})
