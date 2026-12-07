"""Unit tests for Qwen4Exp MTP-only v3 `.ninfer` grafting."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter
from tools.convert.graft_mtp import graft_mtp
from tools.convert.methods import (
    AuxiliaryValue,
    MethodInput,
    PrepareRequest,
    cast_direct,
    fp8_row_maxabs,
    nvfp4_batched_maxabs,
)
from tools.convert.qwen4_exp import Builder, text_config
from tools.convert.sources.safetensors import SafetensorsSource


def _tiny_qwen4_config() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 128,
            "vocab_size": 256,
            "num_hidden_layers": 4,
            "max_position_embeddings": 4096,
            "hc_count": 4,
            "hc_lowrank": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_compress_ratio": 4,
            "indexer_budget": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "ple_embed_dim": 64,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": 2,
            "ple_conv_kernel_size": 3,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "ple_layer_ids": [2],
            "eos_token_id": 2,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            "mtp": {
                "num_hidden_layers": 1,
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "rope_theta": 10000000,
            },
            "mtp_use_dedicated_embeddings": False,
        },
    }


def _make_mtp_checkpoint(root: Path, seed: int) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    cfg = _tiny_qwen4_config()
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tcfg = cfg["text_config"]
    h = tcfg["hidden_size"]
    c = tcfg["hc_count"]
    r = tcfg["hc_lowrank"]
    hq = tcfg["num_attention_heads"] * tcfg["head_dim"]
    hkv = tcfg["num_key_value_heads"] * tcfg["head_dim"]
    iq = tcfg["indexer_n_heads"] * tcfg["indexer_head_dim"]
    ik = tcfg["indexer_kv_heads"] * tcfg["indexer_head_dim"]
    e = tcfg["num_experts"]
    inter = tcfg["moe_intermediate_size"]
    sinter = tcfg["shared_expert_intermediate_size"]

    g = torch.Generator().manual_seed(seed)

    def rand(shape):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)

    tensors = {
        "mtp.hyper_connection_mixer.hc_norm.weight": rand((c * h,)),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": rand((r, c * h)),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": rand((c * h, r)),
        "mtp.pre_fc_norm_embedding.weight": rand((h,)),
        "mtp.pre_fc_norm_hidden.weight": rand((c * h,)),
        "mtp.fc_embedding.weight": rand((h, h)),
        "mtp.fc_hidden.weight": rand((h, h)),
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": rand((c * h,)),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": rand((r, c * h)),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": rand((c * h, r)),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": rand((c, c * h)),
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": rand((c * h,)),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": rand((r, c * h)),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": rand((c * h, r)),
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": rand((c, c * h)),
        "mtp.layers.0.self_attn.q_proj.weight": rand((2 * hq, h)),
        "mtp.layers.0.self_attn.k_proj.weight": rand((hkv, h)),
        "mtp.layers.0.self_attn.v_proj.weight": rand((hkv, h)),
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": rand((iq + ik, h)),
        "mtp.layers.0.self_attn.o_proj.weight": rand((h, hq)),
        "mtp.layers.0.self_attn.q_norm.weight": rand((tcfg["head_dim"],)),
        "mtp.layers.0.self_attn.k_norm.weight": rand((tcfg["head_dim"],)),
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight": rand((tcfg["indexer_head_dim"],)),
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight": rand((tcfg["indexer_head_dim"],)),
        "mtp.layers.0.mlp.gate.weight": rand((e, h)),
        "mtp.layers.0.mlp.shared_expert_gate.weight": rand((1, h)),
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": rand((sinter, h)),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": rand((sinter, h)),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": rand((h, sinter)),
        "mtp.layers.0.mlp.experts.gate_up_proj": rand((e, 2 * inter, h)),
        "mtp.layers.0.mlp.experts.down_proj": rand((e, h, inter)),
    }
    save_file(tensors, root / "model.safetensors")
    return cfg


def _build_synthetic_artifact(path: Path, ckpt_dir: Path) -> bytes:
    """Create a minimal valid Qwen4Exp v3 artifact with text + MTP packed objects."""
    store = SafetensorsSource(ckpt_dir)
    tcfg = text_config(store.config)
    h = tcfg["hidden_size"]
    e = tcfg["num_experts"]
    inter = tcfg["moe_intermediate_size"]
    sinter = tcfg["shared_expert_intermediate_size"]
    hq = tcfg["num_attention_heads"] * tcfg["head_dim"]
    hkv = tcfg["num_key_value_heads"] * tcfg["head_dim"]
    iq = tcfg["indexer_n_heads"] * tcfg["indexer_head_dim"]
    ik = tcfg["indexer_kv_heads"] * tcfg["indexer_head_dim"]

    from tools.convert.model import Model

    model = Model({"text": {"config": tcfg}, "mtp": {"config": {"num_hidden_layers": 1}, "target": "text"}})
    b = Builder(model, store, tcfg)
    b.hc("mtp/final_hc/", "mtp.hyper_connection_mixer.", False)
    b.add("mtp/pre_fc_embedding_norm", "mtp.pre_fc_norm_embedding.weight", (h,))
    b.add("mtp/pre_fc_hidden_norm", "mtp.pre_fc_norm_hidden.weight", (4 * h,))
    b.add("mtp/fc_embedding", "mtp.fc_embedding.weight", (h, h), inputs=("mtp/normalized_embedding",))
    b.add("mtp/fc_hidden", "mtp.fc_hidden.weight", (h, h), inputs=("mtp/normalized_hidden_streams",))
    b.hc("mtp/layers/0/attention_hc/", "mtp.layers.0.attn_hyper_connection.")
    b.hc("mtp/layers/0/moe_hc/", "mtp.layers.0.mlp_hyper_connection.")
    b.qsa("mtp/layers/0/", "mtp.layers.0.", True)
    b.moe("mtp/layers/0/", "mtp.layers.0.")

    # Minimal specs exercising BF16 packed, FP8 row-FP32 packed, FP8 row-BF16, NVFP4 batched, + shared text obj
    specs = [
        TensorSpec("weight/text_shared_head", (tcfg["vocab_size"], h), "bf16", "contiguous_le_v1"),
        TensorSpec("auxiliary/unit_div", (), "fp32", "contiguous_le_v1"),
        TensorSpec("weight/mtp_qkv", (2 * hq + 2 * hkv, h), "fp8_e4m3fn_row_fp32", "row_scale_fp32_v1"),
        TensorSpec("weight/mtp_iqk", (iq + ik, h), "fp8_e4m3fn_row_fp32", "row_scale_fp32_v1"),
        TensorSpec("weight/mtp_router", (e + 1, h), "bf16", "contiguous_le_v1"),
        TensorSpec("weight/mtp_shared_gu", (2 * sinter, h), "fp8_e4m3fn_row_bf16", "row_scale_v1"),
        TensorSpec("weight/mtp_shared_down", (h, sinter), "fp8_e4m3fn_row_bf16", "row_scale_v1"),
        TensorSpec("weight/mtp_fc_emb", (h, h), "fp8_e4m3fn_row_bf16", "row_scale_v1"),
        TensorSpec("weight/mtp_exp_gu", (e, 2 * inter, h), "nvfp4", "batched_block_scale_k16_m128x4_v1"),
        TensorSpec("weight/mtp_exp_down", (e, h, inter), "nvfp4", "batched_block_scale_k16_m128x4_v1"),
    ]

    w_q = hq * h
    w_kv = hkv * h
    stride_exp = inter * h
    bindings = {
        "text/output_head": {"object": "weight/text_shared_head"},
        "mtp/output_head": {"object": "weight/text_shared_head"},
        "mtp/layers/0/attention/query": {"parts": [{"object": "weight/mtp_qkv", "range": [0, w_q]}]},
        "mtp/layers/0/attention/output_gate": {"parts": [{"object": "weight/mtp_qkv", "range": [w_q, 2 * w_q]}]},
        "mtp/layers/0/attention/key": {"parts": [{"object": "weight/mtp_qkv", "range": [2 * w_q, 2 * w_q + w_kv]}]},
        "mtp/layers/0/attention/value": {"parts": [{"object": "weight/mtp_qkv", "range": [2 * w_q + w_kv, 2 * w_q + 2 * w_kv]}]},
        "mtp/layers/0/attention/index_query": {"parts": [{"object": "weight/mtp_iqk", "range": [0, iq * h]}]},
        "mtp/layers/0/attention/index_key": {"parts": [{"object": "weight/mtp_iqk", "range": [iq * h, (iq + ik) * h]}]},
        "mtp/layers/0/moe/router": {"parts": [{"object": "weight/mtp_router", "range": [0, e * h]}]},
        "mtp/layers/0/moe/shared_score": {"parts": [{"object": "weight/mtp_router", "range": [e * h, (e + 1) * h]}]},
        "mtp/layers/0/moe/shared/gate": {"parts": [{"object": "weight/mtp_shared_gu", "range": [0, sinter * h]}]},
        "mtp/layers/0/moe/shared/up": {"parts": [{"object": "weight/mtp_shared_gu", "range": [sinter * h, 2 * sinter * h]}]},
        "mtp/layers/0/moe/shared/down": {"object": "weight/mtp_shared_down"},
        "mtp/fc_embedding": {"object": "weight/mtp_fc_emb"},
        "mtp/layers/0/moe/experts/gate": {
            "parts": [
                {"object": "weight/mtp_exp_gu", "range": [(2 * i) * stride_exp, (2 * i + 1) * stride_exp]}
                for i in range(e)
            ]
        },
        "mtp/layers/0/moe/experts/up": {
            "parts": [
                {"object": "weight/mtp_exp_gu", "range": [(2 * i + 1) * stride_exp, (2 * i + 2) * stride_exp]}
                for i in range(e)
            ]
        },
        "mtp/layers/0/moe/experts/down": {"object": "weight/mtp_exp_down"},
    }
    uses = [
        {
            "parameter": "mtp/layers/0/moe/experts/gate",
            "input": "mtp/layers/0/moe_input",
            "activation_policy": "AllowA4",
            "auxiliaries": {"activation_input_divisor": {"object": "auxiliary/unit_div"}},
        },
        {
            "parameter": "mtp/layers/0/moe/experts/up",
            "input": "mtp/layers/0/moe_input",
            "activation_policy": "AllowA4",
            "auxiliaries": {"activation_input_divisor": {"object": "auxiliary/unit_div"}},
        },
        {
            "parameter": "mtp/layers/0/moe/experts/down",
            "input": "mtp/layers/0/moe/experts/product",
            "activation_policy": "AllowA4",
            "auxiliaries": {"activation_input_divisor": {"object": "auxiliary/unit_div"}},
        },
    ]

    unit_val = AuxiliaryValue.activation_scale(1.0)
    policies = {(u["parameter"], u["input"]): u["activation_policy"] for u in uses}
    aux_ovr = {(u["parameter"], u["input"], "activation_input_divisor"): unit_val for u in uses}
    artifact_id = bytes(range(16))

    with ArtifactWriter(
        path,
        specs,
        components={
            "text": {"config": tcfg},
            "mtp": {"config": {"architectures": ["Qwen4ExpMTP"], "num_hidden_layers": 1}, "target": "text"},
        },
        bindings=bindings,
        uses=uses,
        artifact_id=artifact_id,
    ) as writer:
        # Shared text head: deterministic sentinel pattern that must NEVER be touched by graft.
        sentinel = torch.arange(tcfg["vocab_size"] * h, dtype=torch.int32).to(torch.bfloat16)
        TensorOutput(writer, "weight/text_shared_head").write_values(0, sentinel)
        writer.write_object("auxiliary/unit_div", struct.pack("<f", 1.0))

        def emit(obj_id: str, params: list[str], method):
            spec = next(s for s in specs if s.id == obj_id)
            inputs = [
                MethodInput(
                    pname,
                    model.parameters[pname].source,
                    tuple((u["parameter"], u["input"]) for u in uses if u["parameter"] == pname),
                )
                for pname in params
            ]
            req = PrepareRequest(spec, tuple(inputs), policies, {}, device="cpu", auxiliary_overrides=aux_ovr)
            method(req).produce(TensorOutput(writer, obj_id))

        emit("weight/mtp_qkv", ["mtp/layers/0/attention/query", "mtp/layers/0/attention/output_gate", "mtp/layers/0/attention/key", "mtp/layers/0/attention/value"], fp8_row_maxabs)
        emit("weight/mtp_iqk", ["mtp/layers/0/attention/index_query", "mtp/layers/0/attention/index_key"], fp8_row_maxabs)
        emit("weight/mtp_router", ["mtp/layers/0/moe/router", "mtp/layers/0/moe/shared_score"], cast_direct)
        emit("weight/mtp_shared_gu", ["mtp/layers/0/moe/shared/gate", "mtp/layers/0/moe/shared/up"], fp8_row_maxabs)
        emit("weight/mtp_shared_down", ["mtp/layers/0/moe/shared/down"], fp8_row_maxabs)
        emit("weight/mtp_fc_emb", ["mtp/fc_embedding"], fp8_row_maxabs)
        emit("weight/mtp_exp_down", ["mtp/layers/0/moe/experts/down"], nvfp4_batched_maxabs)

        # Interleaved per-expert gate/up for weight/mtp_exp_gu
        from tools.convert.graft_mtp import _slice_source
        exp_inputs = []
        for idx in range(e):
            for pname in ("mtp/layers/0/moe/experts/gate", "mtp/layers/0/moe/experts/up"):
                exp_inputs.append(
                    MethodInput(
                        pname,
                        _slice_source(model.parameters[pname].source, idx * stride_exp, (idx + 1) * stride_exp),
                        tuple((u["parameter"], u["input"]) for u in uses if u["parameter"] == pname),
                    )
                )
        spec_gu = next(s for s in specs if s.id == "weight/mtp_exp_gu")
        req_gu = PrepareRequest(spec_gu, tuple(exp_inputs), policies, {}, device="cpu", auxiliary_overrides=aux_ovr)
        nvfp4_batched_maxabs(req_gu).produce(TensorOutput(writer, "weight/mtp_exp_gu"))

    return artifact_id


def test_graft_mtp_verify_copy_and_inplace(tmp_path: Path):
    ckpt_old = tmp_path / "ckpt_old"
    ckpt_new = tmp_path / "ckpt_new"
    _make_mtp_checkpoint(ckpt_old, seed=101)
    _make_mtp_checkpoint(ckpt_new, seed=202)

    old_art = tmp_path / "base.ninfer"
    expected_id = _build_synthetic_artifact(old_art, ckpt_old)

    # 1. Bit-exact self-verification against the same checkpoint must report 0 changed objects.
    ver = graft_mtp(old_art, ckpt_old, verify_against_existing=True, device="cpu")
    assert ver["artifact_id"] == expected_id.hex()
    assert ver["mtp_objects"] == 8
    assert ver["identical_objects"] == 8
    assert ver["changed_objects"] == 0

    # 2. Copy + patch mode preserves artifact_id and shared text weights, updates all 8 MTP objects.
    out_art = tmp_path / "grafted.ninfer"
    res = graft_mtp(old_art, ckpt_new, output_path=out_art, device="cpu")
    assert res["artifact_id"] == expected_id.hex()
    assert res["changed_objects"] == 8
    assert res["identical_objects"] == 0

    with Artifact(old_art) as a_old, Artifact(out_art) as a_new:
        assert a_new.artifact_id == expected_id
        # Shared text object must remain 100% byte-identical.
        assert a_new.read_object("weight/text_shared_head") == a_old.read_object("weight/text_shared_head")
        assert a_new.read_object("auxiliary/unit_div") == a_old.read_object("auxiliary/unit_div")
        # Every exclusive MTP object must have updated.
        for oid in (
            "weight/mtp_qkv",
            "weight/mtp_iqk",
            "weight/mtp_router",
            "weight/mtp_shared_gu",
            "weight/mtp_shared_down",
            "weight/mtp_fc_emb",
            "weight/mtp_exp_gu",
            "weight/mtp_exp_down",
        ):
            assert a_new.read_object(oid) != a_old.read_object(oid)

    # 3. Verifying the grafted artifact against ckpt_new must now be 100% bit-exact.
    ver_new = graft_mtp(out_art, ckpt_new, verify_against_existing=True, device="cpu")
    assert ver_new["identical_objects"] == 8
    assert ver_new["changed_objects"] == 0

    # 4. In-place patch mode on old_art yields byte-identical file to out_art.
    res_ip = graft_mtp(old_art, ckpt_new, in_place=True, device="cpu")
    assert res_ip["changed_objects"] == 8
    assert old_art.read_bytes() == out_art.read_bytes()
