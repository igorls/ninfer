"""Tests for qwen4_35b_a3b_pro6000_turbo_nvfp4, W4A4 calibration, and optional DFlash2."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import qwen4_exp
from tools.convert.official_recipes import FP8, FP8_FP32, NF4, Q4, Q5, Q6, Q8, RECIPES
from tools.convert.pipeline import convert
from tools.convert.qwen4_calibrate import (
    build_calibration_document,
    divisor,
    expert_site_name,
    load_qwen4_expert_divisors,
    qwen4_expert_calibration_sites,
)
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

from tests.convert.test_qwen4_exp_convert import (
    _checkpoint_compat,
    _official_tensors,
    _qwen4_moe_source_config,
)


def _dflash2_companion(path: Path, text_cfg: dict, seed: int = 19) -> Path:
    path.mkdir()
    h = text_cfg["hidden_size"]
    v = text_cfg["vocab_size"]
    d = 32
    n_q = 4
    n_kv = 2
    inter = 64
    taps = [0, 1]
    k_conv = 2
    g_conv = 16
    rank = 8
    top_k = 4
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": False,
        "hidden_size": h,
        "vocab_size": v,
        "num_target_layers": text_cfg["num_hidden_layers"],
        "intermediate_size": inter,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": d,
        "num_hidden_layers": 1,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000_000,
        "use_sliding_window": True,
        "max_window_layers": 0,
        "sliding_window": 64,
        "sample_from_anchor": False,
        "input_embedding_scale": 1.0,
        "output_multiplier": 1.0,
        "dflash_config": {
            "target_layer_ids": taps,
            "mask_token_id": 1,
            "block_size": 8,
            "conv_kernel_size": k_conv,
            "conv_group_size": g_conv,
            "selector_rank": rank,
            "selector_top_k": top_k,
            "sample_from_anchor": False,
            "input_embedding_scale": 1.0,
            "output_multiplier": 1.0,
        },
    }
    (path / "config.json").write_text(json.dumps(cfg))
    gen = torch.Generator().manual_seed(seed)

    def r(*shape):
        return (torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16)

    q, kv = n_q * d, n_kv * d
    conv_groups = h // g_conv
    conv_out = 2 * k_conv * conv_groups
    tensors = {
        "fc.weight": r(h, len(taps) * h),
        "hidden_norm.weight": r(h),
        "norm.weight": r(h),
        "layers.0.input_layernorm.weight": r(h),
        "layers.0.post_attention_layernorm.weight": r(h),
        "layers.0.self_attn.q_proj.weight": r(q, h),
        "layers.0.self_attn.k_proj.weight": r(kv, h),
        "layers.0.self_attn.v_proj.weight": r(kv, h),
        "layers.0.self_attn.o_proj.weight": r(h, q),
        "layers.0.self_attn.q_norm.weight": r(d),
        "layers.0.self_attn.k_norm.weight": r(d),
        "layers.0.mlp.gate_proj.weight": r(inter, h),
        "layers.0.mlp.up_proj.weight": r(inter, h),
        "layers.0.mlp.down_proj.weight": r(h, inter),
        "layers.0.attention_conv.base_kernel": r(2, k_conv, h),
        "layers.0.attention_conv.kernel_projection.weight": r(conv_out, h),
        "layers.0.mlp_conv.base_kernel": r(2, k_conv, h),
        "layers.0.mlp_conv.kernel_projection.weight": r(conv_out, h),
        "candidate_selector.hidden_projection.weight": r(rank, h),
        "candidate_selector.predecessor_codebook": r(v, rank),
        "candidate_selector.successor_codebook": r(v, rank),
    }
    save_file(tensors, path / "model.safetensors")
    return path


def test_qwen4_calibration_document_roundtrip_and_validation(tmp_path):
    sites = qwen4_expert_calibration_sites(2, include_mtp=True)
    assert sites == [
        "text/layers/0/moe/experts/gate_up/input_scale_divisor",
        "text/layers/0/moe/experts/down/input_scale_divisor",
        "text/layers/1/moe/experts/gate_up/input_scale_divisor",
        "text/layers/1/moe/experts/down/input_scale_divisor",
        "mtp/layers/0/moe/experts/gate_up/input_scale_divisor",
        "mtp/layers/0/moe/experts/down/input_scale_divisor",
    ]
    maxima = {site: float(idx + 2) * 3.5 for idx, site in enumerate(sites)}
    doc = build_calibration_document(
        maxima, sites, model_id="Qwen/Qwen4-35B-A3B", corpus="cometkim-v1", tokens=1024, provenance={}
    )
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps(doc), encoding="utf-8")

    text_bytes, mtp_bytes, meta = load_qwen4_expert_divisors(cal_path, 2, include_mtp=True)
    assert meta["corpus_tokens"] == 1024
    text_vals = struct.unpack("<4f", text_bytes)
    mtp_vals = struct.unpack("<2f", mtp_bytes)
    for i, expected_amax in enumerate(maxima[s] for s in sites[:4]):
        assert text_vals[i] == divisor(expected_amax)
    for i, expected_amax in enumerate(maxima[s] for s in sites[4:]):
        assert mtp_vals[i] == divisor(expected_amax)

    # Missing site is rejected.
    bad = dict(doc)
    bad["measured_sites"] = {k: v for k, v in doc["measured_sites"].items() if k != sites[0]}
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_qwen4_expert_divisors(bad_path, 2)

    # Non-positive divisor is rejected.
    bad2 = dict(doc)
    bad2["measured_sites"] = dict(doc["measured_sites"])
    bad2["measured_sites"][sites[1]] = {"amax": 0.0, "input_scale_divisor": 0.0}
    bad2_path = tmp_path / "bad2.json"
    bad2_path.write_text(json.dumps(bad2), encoding="utf-8")
    with pytest.raises(ValueError, match="positive"):
        load_qwen4_expert_divisors(bad2_path, 2)


@pytest.mark.parametrize("with_calibration", [True, False])
def test_qwen4_35b_a3b_pro6000_turbo_nvfp4_recipe_with_dflash2(tmp_path, with_calibration):
    config = _qwen4_moe_source_config(nested=True)
    cfg = config["text_config"]
    tensors = _official_tensors(cfg, nested=True, seed=31)
    source, _ = _checkpoint_compat(tmp_path / "source", config, tensors)
    dflash_dir = _dflash2_companion(tmp_path / "dflash2", cfg)

    sources_dict: dict = {}
    expected_divs: list[float] = []
    if with_calibration:
        sites = qwen4_expert_calibration_sites(cfg["num_hidden_layers"], include_mtp=True)
        maxima = {site: 4.0 + 1.5 * idx for idx, site in enumerate(sites)}
        expected_divs = [divisor(maxima[s]) for s in sites]
        doc = build_calibration_document(
            maxima, sites, model_id="synthetic-qwen4", corpus="cometkim-v1", tokens=512, provenance={}
        )
        cal_path = tmp_path / "qwen4_cal.json"
        cal_path.write_text(json.dumps(doc), encoding="utf-8")
        sources_dict["calibration"] = cal_path

    output = tmp_path / f"turbo_{with_calibration}.ninfer"
    with SafetensorsSource(source) as base, SafetensorsSource(dflash_dir) as df_src:
        sources_dict["base"] = base
        model = qwen4_exp.build_model(
            base,
            components=("text", "vision", "mtp", "dflash2"),
            companions={"dflash2": df_src},
        )
        recipe = Recipe(model)
        RECIPES["qwen4_35b_a3b_pro6000_turbo_nvfp4"](model, recipe, sources_dict)
        report = convert(model, recipe, output, device="cpu", rows_per_chunk=16)

    assert report["formats"][NF4] == 2
    assert report["formats"]["nvfp4"] == 6

    with Artifact(output) as artifact:
        def fmt_of(param: str) -> str:
            parts = binding_parts(artifact.directory.bindings[param], artifact.by_id, param)
            return artifact.object(parts[0][0]).format

        # Vocabulary is row-scaled FP8 and shared by MTP + DFlash2.
        assert fmt_of("text/token_embedding") == FP8
        assert fmt_of("text/output_head") == FP8
        assert artifact.directory.bindings["mtp/output_head"] == artifact.directory.bindings["text/output_head"]
        assert artifact.directory.bindings["dflash2/output_head"] == artifact.directory.bindings["text/output_head"]
        assert artifact.directory.bindings["dflash2/token_embedding"] == artifact.directory.bindings["text/token_embedding"]

        # HC down/up are row-scaled FP8 while inject & norm stay precision-critical BF16.
        for hc_root in ("text/layers/0/attention_hc/", "text/layers/1/moe_hc/", "text/final_hc/"):
            assert fmt_of(hc_root + "down") == FP8
            assert fmt_of(hc_root + "up") == FP8
            assert fmt_of(hc_root + "norm") == "bf16"
            if hc_root + "inject" in artifact.directory.bindings:
                assert fmt_of(hc_root + "inject") == "bf16"

        # Shared experts are FP8; router and shared_score remain precision-critical BF16.
        assert fmt_of("text/layers/0/moe/shared/gate") == FP8
        assert fmt_of("text/layers/0/moe/shared/up") == FP8
        assert fmt_of("text/layers/0/moe/shared/down") == FP8
        assert fmt_of("text/layers/0/moe/router") == "bf16"
        assert fmt_of("text/layers/0/moe/shared_score") == "bf16"

        # Mixers including QSA index_q/k are FP8; GDN a/b projections remain BF16.
        assert fmt_of("text/layers/0/gdn/query") == FP8_FP32
        assert fmt_of("text/layers/0/gdn/output") == FP8_FP32
        assert fmt_of("text/layers/0/gdn/a_projection") == "bf16"
        assert fmt_of("text/layers/0/gdn/b_projection") == "bf16"
        assert fmt_of("text/layers/1/attention/query") == FP8_FP32
        assert fmt_of("text/layers/1/attention/index_query") == FP8_FP32
        assert fmt_of("text/layers/1/attention/index_key") == FP8_FP32

        # MTP dense projections are FP8.
        assert fmt_of("mtp/fc_embedding") == FP8
        assert fmt_of("mtp/fc_hidden") == FP8

        # Vision projections use upstream Q4/Q5/Q6/Q8 quantization; norms/biases/pos stay BF16.
        assert fmt_of("vision/patch_embedding") == Q6
        assert fmt_of("vision/layers/0/attention/query") == Q4
        assert fmt_of("vision/layers/0/attention/key") == Q4
        assert fmt_of("vision/layers/0/attention/value") == Q4
        qkv_ids = {
            binding_parts(artifact.directory.bindings[f"vision/layers/0/attention/{r}"],
                          artifact.by_id, f"vision/layers/0/attention/{r}")[0][0]
            for r in ("query", "key", "value")
        }
        assert len(qkv_ids) == 1
        assert fmt_of("vision/layers/0/attention/output") == Q5
        assert fmt_of("vision/layers/0/mlp/fc1") == Q4
        assert fmt_of("vision/layers/0/mlp/fc2") == Q5
        assert fmt_of("vision/merger/fc1") == Q8
        assert fmt_of("vision/merger/fc2") == Q8
        assert fmt_of("vision/position_embedding") == "bf16"
        assert fmt_of("vision/layers/0/norm1_weight") == "bf16"
        assert fmt_of("vision/merger/norm_weight") == "bf16"

        # DFlash2 projections/codebooks are Q8; conv kernel projections stay BF16.
        assert fmt_of("dflash2/layers/0/attention/query") == Q8
        assert fmt_of("dflash2/candidate_selector/predecessor_codebook") == Q8
        assert fmt_of("dflash2/layers/0/attention_conv/kernel_projection") == "bf16"
        assert (
            artifact.directory.bindings["dflash2/layers/0/attention/context_key"]
            == artifact.directory.bindings["dflash2/layers/0/attention/key"]
        )

        # Verify calibrated vs uncalibrated activation_input_divisor on NVFP4 experts.
        uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}
        for layer in range(cfg["num_hidden_layers"]):
            for role, inp in (
                ("gate", f"text/layers/{layer}/moe_input"),
                ("up", f"text/layers/{layer}/moe_input"),
                ("down", f"text/layers/{layer}/moe/experts/product"),
            ):
                use = uses[(f"text/layers/{layer}/moe/experts/{role}", inp)]
                assert use["activation_policy"] == "AllowA4"
                ref = use["auxiliaries"]["activation_input_divisor"]
                (oid, begin, end), = binding_parts(ref, artifact.by_id)
                assert end - begin == 1
                got_div = struct.unpack_from("<f", artifact.read_object(oid), begin * 4)[0]
                if with_calibration:
                    assert got_div == expected_divs[2 * layer + int(role == "down")]
                else:
                    assert got_div == 1.0
