"""Unit tests for standalone Qwen4 Causal DFlash2 converter module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.reader import Artifact
from tools.convert.dflash2_qwen4 import (
    convert_dflash2_companion,
    expected_source_tensors,
    parse_dflash2_config,
)


def _make_target_config(hidden: int = 128, vocab: int = 64, layers: int = 40) -> dict:
    return {
        "text_config": {
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_hidden_layers": layers,
        }
    }


def _make_dflash2_checkpoint(
    root: Path,
    *,
    hidden: int = 128,
    vocab: int = 64,
    inter: int = 256,
    hq: int = 16,
    hkv: int = 2,
    head_dim: int = 16,
    num_layers: int = 5,
    taps: list[int] | None = None,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    taps = taps if taps is not None else [19, 23, 27, 31, 35]
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "intermediate_size": inter,
        "num_attention_heads": hq,
        "num_key_value_heads": hkv,
        "head_dim": head_dim,
        "num_hidden_layers": num_layers,
        "max_position_embeddings": 262144,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": True,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
        "layer_types": ["sliding_attention"] * num_layers,
        "sliding_window": 2048,
        "num_target_layers": None,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": taps,
            "mask_token_id": vocab - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    target_cfg = _make_target_config(hidden=hidden, vocab=vocab, layers=40)
    normalized = parse_dflash2_config(cfg, target_cfg)
    tensor_shapes = expected_source_tensors(normalized, target_cfg)
    torch.manual_seed(42)
    tensors = {
        name: torch.randn(shape, dtype=torch.bfloat16)
        for name, shape in tensor_shapes.items()
    }
    save_file(tensors, root / "model.safetensors")
    return cfg


def test_radixark_qwen4_exact_spec_tensor_count():
    target_cfg = _make_target_config(hidden=2048, vocab=248320, layers=40)
    raw_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 2048,
        "vocab_size": 248320,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "max_position_embeddings": 262144,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": True,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2048,
        "num_target_layers": None,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    parsed = parse_dflash2_config(raw_cfg, target_cfg)
    assert parsed["is_causal"] is True
    assert parsed["sliding_window"] == 2048
    assert parsed["dflash_config"]["block_size"] == 8
    assert parsed["dflash_config"]["target_layer_ids"] == [19, 23, 27, 31, 35]

    shapes = expected_source_tensors(parsed, target_cfg)
    # 6 top-level + 5 * 15 per-layer = 81 safetensors keys
    assert len(shapes) == 81
    assert shapes["fc.weight"] == (2048, 10240)
    assert shapes["layers.0.self_attn.q_proj.weight"] == (2048, 2048)
    assert shapes["layers.0.self_attn.k_proj.weight"] == (256, 2048)
    assert shapes["layers.0.self_attn.v_proj.weight"] == (256, 2048)
    assert shapes["layers.0.mlp.gate_proj.weight"] == (6144, 2048)
    assert shapes["layers.0.attention_conv.base_kernel"] == (2, 2, 2048)
    assert shapes["layers.0.attention_conv.kernel_projection.weight"] == (512, 2048)
    assert shapes["candidate_selector.hidden_projection.weight"] == (256, 2048)
    assert shapes["candidate_selector.predecessor_codebook"] == (248320, 256)
    assert shapes["candidate_selector.successor_codebook"] == (248320, 256)


@pytest.mark.parametrize("quant_mode", ["q8", "fp8", "bf16"])
def test_convert_companion_roundtrip(tmp_path: Path, quant_mode: str):
    d2_dir = tmp_path / "dflash2"
    _make_dflash2_checkpoint(d2_dir)
    target_path = tmp_path / "target_config.json"
    target_path.write_text(json.dumps(_make_target_config()), encoding="utf-8")

    out_path = tmp_path / f"companion_{quant_mode}.ninfer"
    convert_dflash2_companion(
        d2_dir,
        target_path,
        out_path,
        quant_mode=quant_mode,
        q8_method="absmax",
        device="cpu",
    )

    with Artifact(out_path) as artifact:
        directory = artifact.directory
        assert "dflash2" in directory.components
        d2_cfg = directory.components["dflash2"]["config"]
        assert d2_cfg["is_causal"] is True
        assert d2_cfg["sliding_window"] == 2048
        assert d2_cfg["dflash_config"]["target_layer_ids"] == [19, 23, 27, 31, 35]

        # Context K/V share backing with query-block K/V for all 5 layers
        for layer in range(5):
            prefix = f"dflash2/layers/{layer}/attention/"
            assert directory.bindings[prefix + "context_key"] == directory.bindings[prefix + "key"]
            assert (
                directory.bindings[prefix + "context_value"]
                == directory.bindings[prefix + "value"]
            )

        objects = {obj.id: obj for obj in directory.objects}
        expected_proj_fmt = {
            "q8": "q8_g32_fp16",
            "fp8": "fp8_e4m3fn_row_bf16",
            "bf16": "bf16",
        }[quant_mode]
        expected_cb_fmt = "q8_g32_fp16" if quant_mode in ("q8", "fp8") else "bf16"

        def obj_format(param_name: str) -> str:
            binding = directory.bindings[param_name]
            obj_id = binding["object"] if "object" in binding else binding["parts"][0]["object"]
            return objects[obj_id].format

        for proj_name in (
            "dflash2/feature_projection",
            "dflash2/layers/0/attention/query",
            "dflash2/layers/0/attention/output",
            "dflash2/layers/0/mlp/gate",
            "dflash2/layers/0/mlp/down",
        ):
            assert obj_format(proj_name) == expected_proj_fmt, proj_name

        for cb_name in (
            "dflash2/candidate_selector/predecessor_codebook",
            "dflash2/candidate_selector/successor_codebook",
        ):
            assert obj_format(cb_name) == expected_cb_fmt, cb_name

        for bf16_name in (
            "dflash2/layers/0/attention_conv/kernel_projection",
            "dflash2/layers/0/mlp_conv/kernel_projection",
            "dflash2/candidate_selector/hidden_projection",
            "dflash2/context_norm",
            "dflash2/final_norm",
        ):
            assert obj_format(bf16_name) == "bf16", bf16_name


def test_parse_rejects_out_of_range_target_layer():
    target_cfg = _make_target_config(hidden=128, vocab=64, layers=40)
    raw = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 128,
        "vocab_size": 64,
        "intermediate_size": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 5,
        "max_position_embeddings": 2048,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": True,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000_000},
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2048,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 39],  # layer 39 has no layer 40 boundary!
            "mask_token_id": 63,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    with pytest.raises(ValueError, match="target_layer_ids"):
        parse_dflash2_config(raw, target_cfg)
