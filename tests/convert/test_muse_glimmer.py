"""Muse Glimmer source contracts, independent of checkpoint access."""

import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.row_split import dequantize_row_split
from tools.artifact.inspect import artifact_summary
from tools.artifact.layouts import encoded_size
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.dflash import add_draft
from tools.convert.model import Model, Parameter
from tools.convert.muse_glimmer import (
    ARCHITECTURE,
    _pad_vocab,
    configure,
    configure_arc_b70,
    text_config,
)
from tools.convert.official_recipes import RECIPES
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import EncodedPlanes, LogicalSource
from tools.convert.sources.modelopt import ModelOptSource
from tools.convert.sources.safetensors import SafetensorsSource, tensor_source


def test_muse_text_layout_and_nope():
    text = dict(
        model_type="muse_glimmer_text",
        hidden_size=6656,
        num_hidden_layers=52,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        sliding_window=2048,
        hidden_activation="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        vocab_size=202048,
        bos_token_id=200000,
        eos_token_id=200001,
        pad_token_id=200018,
        rope_parameters={"rope_type": "default", "rope_theta": 500000},
        layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 13,
        layer_rope_theta=[500000, 500000, 500000, 0] * 13,
        qk_scale_factor=1.0,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        output_multiplier=0.196116,
        max_position_embeddings=1048576,
    )
    source = dict(
        architectures=["MuseGlimmerForConditionalGeneration"],
        model_type="muse_glimmer",
        text_config=text,
    )
    cfg = text_config(source)
    assert cfg["vocab_size"] == 202112 and cfg["unpadded_vocab_size"] == 202048
    assert cfg["max_position_embeddings"] == 1048576
    text["layer_rope_theta"][3] = 500000
    with pytest.raises(ValueError, match="NoPE"):
        text_config(source)


def test_nvfp4_multiplier_and_partial_last_tile(tmp_path):
    file = tmp_path / "model.safetensors"
    save_file(
        {
            "embed.weight": torch.full((64, 16), 0xD2, dtype=torch.uint8),
            "embed.weight_scale": torch.tensor(
                [[2, 4]] * 64, dtype=torch.float8_e4m3fn
            ),
            "embed.weight_scale_2": torch.tensor([0.125]),
            "embed.input_scale": torch.tensor(0.0625),
        },
        file,
    )
    with SafetensorsSource(file) as store:
        source = _pad_vocab(ModelOptSource(store).matrix("embed", (64, 32)), 128)
        words = source.read_encoded(63, 128)
        assert words.weight_scale == struct.pack("<f", 0.125)
        assert source.activation_scale() == struct.pack("<f", 0.0625)
        assert words.codes[0].tolist() == [0xD2] * 16
        assert words.scales[0].tolist() == [0x40, 0x48]
        assert not words.codes[1:].any() and not words.scales[1:].any()
        # Little-nibble first. E2M1 0x2=1 and 0xd=-3, times E4M3 [2,4] and 1/8.
        assert source.values(63 * 32, 64 * 32 + 1).tolist() == (
            [0.25, -0.75] * 8 + [0.5, -1.5] * 8 + [0]
        )
        assert not source.read_encoded(64, 128).codes.any()
        assert not source.values(64 * 32).any()
        with pytest.raises(ValueError, match="padding"):
            _pad_vocab(source, 256)


def test_mxfp8_inverse_named_plane_is_e8m0(tmp_path):
    file = tmp_path / "vision.safetensors"
    tensors = {
        "q.weight": torch.full((2, 64), 1.5, dtype=torch.float8_e4m3fn),
        "q.weight_scale_inv": torch.tensor([[126, 127], [128, 129]], dtype=torch.uint8),
    }
    save_file(tensors, file)
    with SafetensorsSource(file) as store:
        source = ModelOptSource(store).matrix("q", (2, 64))
        assert source.encoding() == "mxfp8"
        assert source.read_encoded(1, 2).scales.tolist() == [[128, 129]]
        assert source.values(31, 97).tolist() == [0.75] + [1.5] * 32 + [3.0] * 32 + [
            6.0
        ]
    tensors["q.weight_scale"] = tensors["q.weight_scale_inv"].clone()
    save_file(tensors, file)
    with SafetensorsSource(file) as store, pytest.raises(ValueError, match="ambiguous"):
        ModelOptSource(store).matrix("q", (2, 64))


@pytest.mark.parametrize(
    "field,value",
    [
        ("weight_scale_2", [1.0, 1.0]),
        ("input_scale", [1.0]),
        ("weight_scale_2", [float("inf")]),
        ("weight_scale_2", [0.0]),
    ],
)
def test_invalid_modelopt_scalar(tmp_path, field, value):
    file = tmp_path / "invalid.safetensors"
    save_file({"m." + field: torch.tensor(value)}, file)
    with (
        SafetensorsSource(file) as store,
        pytest.raises(ValueError, match="multiplier"),
    ):
        ModelOptSource(store).scalar("m." + field)


def _tiny_configs(*, quantized=False):
    if quantized:
        # nvfp4_mul BlockScale layout requires parent N % 128 == 0 and K % 64 == 0.
        h, m, q, kv = 128, 128, 64, 64
        unpadded_v, padded_v = 64, 128
        vh, vf, vpatch = 128, 128, 120
        d_q, d_kv, d_m, rank = 64, 32, 128, 32
    else:
        h, m, q, kv = 64, 16, 16, 8
        unpadded_v, padded_v = 12, 128
        vh, vf, vpatch = 32, 16, 60
        d_q, d_kv, d_m, rank = 16, 8, 16, 16
    text = dict(
        architectures=[ARCHITECTURE],
        model_type="muse_glimmer_text",
        hidden_size=h,
        intermediate_size=m,
        num_hidden_layers=1,
        num_attention_heads=q // 8,
        num_key_value_heads=kv // 8,
        head_dim=8,
        sliding_window=64,
        hidden_activation="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        vocab_size=padded_v,
        unpadded_vocab_size=unpadded_v,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        layer_types=["sliding_attention"],
        layer_rope_theta=[500000],
        qk_scale_factor=1.0,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        final_logit_softcapping=20.0,
        output_multiplier=0.25,
        max_position_embeddings=512,
    )
    vision = dict(
        model_type="muse_glimmer_vision",
        hidden_act="gelu",
        hidden_size=vh,
        intermediate_size=vf,
        layer_norm_eps=1e-5,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=16,
        merge_size=2,
        patch_size=14,
        patch_temporal=2,
        pos_emb_height=4,
        pos_emb_width=4,
        use_ij_pos_encoding=True,
        video_compression_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        layer_types=["full_attention"],
        projector_hidden_size=vh,
        projector_hidden_act="gelu",
        image_token_id=3,
        video_token_id=4,
        _test_patch_width=vpatch,
    )
    draft = dict(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=h,
        intermediate_size=d_m,
        num_hidden_layers=1,
        num_attention_heads=d_q // 8,
        num_key_value_heads=d_kv // 8,
        head_dim=8,
        sliding_window=64,
        layer_types=["sliding_attention"],
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 500000.0},
        dflash_config=dict(
            block_size=16,
            mask_token_id=5,
            target_layer_ids=[0],
            conv_group_size=16,
            conv_kernel_size=2,
            selector_rank=rank,
            selector_top_k=8,
        ),
    )
    return text, vision, draft


def _rand_bf16(gen, shape, scale=0.25):
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
        torch.bfloat16
    )


def _add_modelopt_nvfp4(tensors, prefix, shape, gen, *, a4=False, active_rows=4):
    n, k = shape
    codes = torch.zeros((n, k // 2), dtype=torch.uint8)
    rows = min(n, active_rows)
    codes[:rows] = torch.randint(0, 256, (rows, k // 2), generator=gen, dtype=torch.uint8)
    tensors[prefix + ".weight"] = codes
    # Positive finite E4M3FN scales (avoid 0x7F NaN and negative sign bit).
    scale_words = torch.full((n, k // 16), 0x38, dtype=torch.uint8)  # 1.0 in E4M3FN
    scale_words[:rows] = torch.randint(
        1, 120, (rows, k // 16), generator=gen, dtype=torch.uint8
    )
    tensors[prefix + ".weight_scale"] = scale_words.view(torch.float8_e4m3fn)
    tensors[prefix + ".weight_scale_2"] = torch.tensor([0.0625], dtype=torch.float32)
    if a4:
        tensors[prefix + ".input_scale"] = torch.tensor(0.125, dtype=torch.float32)


def _add_modelopt_mxfp8(tensors, prefix, shape, gen, *, active_rows=4):
    n, k = shape
    codes = torch.zeros(shape, dtype=torch.float32)
    rows = min(n, active_rows)
    codes[:rows] = torch.randn((rows, k), generator=gen, dtype=torch.float32).clamp(-6.0, 6.0)
    tensors[prefix + ".weight"] = codes.to(torch.float8_e4m3fn)
    scales = torch.full((n, k // 32), 127, dtype=torch.uint8)
    scales[:rows] = torch.randint(124, 130, (rows, k // 32), generator=gen, dtype=torch.uint8)
    tensors[prefix + ".weight_scale_inv"] = scales


def _build_tiny_muse_checkpoint(tmp_path, *, quantized=False, csf_embed=False):
    """Create tiny synthetic Muse Glimmer safetensors (BF16 or ModelOpt NVFP4/MXFP8) and Model."""
    text_cfg, vision_cfg, draft_cfg = _tiny_configs(quantized=quantized)
    gen = torch.Generator().manual_seed(20261222)
    h, m = text_cfg["hidden_size"], text_cfg["intermediate_size"]
    q = text_cfg["num_attention_heads"] * text_cfg["head_dim"]
    kv = text_cfg["num_key_value_heads"] * text_cfg["head_dim"]
    unpadded_v, padded_v = text_cfg["unpadded_vocab_size"], text_cfg["vocab_size"]
    vh = vision_cfg["hidden_size"]
    vf = vision_cfg["intermediate_size"]
    vpatch = vision_cfg.pop("_test_patch_width")
    # Note: vpatch (60 or 120) is deliberately not divisible by 32/128 (like real 1176).

    base_tensors = {}
    root = "model.language_model."
    if quantized:
        _add_modelopt_nvfp4(base_tensors, root + "embed_tokens", (unpadded_v, h), gen)
        _add_modelopt_nvfp4(base_tensors, "lm_head", (unpadded_v, h), gen)
    else:
        base_tensors[root + "embed_tokens.weight"] = _rand_bf16(gen, (unpadded_v, h))
        base_tensors["lm_head.weight"] = _rand_bf16(gen, (unpadded_v, h))
    base_tensors[root + "norm.weight"] = _rand_bf16(gen, (h,))
    for i in range(text_cfg["num_hidden_layers"]):
        lp = f"{root}layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            base_tensors[lp + norm + ".weight"] = _rand_bf16(gen, (h,))
        for role, rows in (("q", q), ("k", kv), ("v", kv), ("gate", q)):
            prefix = lp + "self_attn." + role + "_proj"
            if quantized:
                _add_modelopt_nvfp4(base_tensors, prefix, (rows, h), gen)
            else:
                base_tensors[prefix + ".weight"] = _rand_bf16(gen, (rows, h))
        if quantized:
            _add_modelopt_nvfp4(base_tensors, lp + "self_attn.o_proj", (h, q), gen)
            for role in ("gate", "up"):
                _add_modelopt_nvfp4(
                    base_tensors, lp + "mlp." + role + "_proj", (m, h), gen, a4=True
                )
            _add_modelopt_nvfp4(
                base_tensors, lp + "mlp.down_proj", (h, m), gen, a4=True
            )
        else:
            base_tensors[lp + "self_attn.o_proj.weight"] = _rand_bf16(gen, (h, q))
            for role in ("gate", "up"):
                base_tensors[lp + "mlp." + role + "_proj.weight"] = _rand_bf16(
                    gen, (m, h)
                )
            base_tensors[lp + "mlp.down_proj.weight"] = _rand_bf16(gen, (h, m))

    vroot = "model.vision_tower."
    base_tensors[vroot + "patch_embedder.patch_embedding.weight"] = _rand_bf16(
        gen, (vh, vpatch)
    )
    base_tensors[vroot + "patch_embedder.position_embedding_table.weight"] = _rand_bf16(
        gen, (16, vh)
    )
    for norm in ("ln_pre", "ln_post"):
        for suffix in ("weight", "bias"):
            base_tensors[f"{vroot}{norm}.{suffix}"] = _rand_bf16(gen, (vh,))
    for i in range(vision_cfg["num_hidden_layers"]):
        vp = f"{vroot}layers.{i}."
        for norm in ("norm1", "norm2"):
            for suffix in ("weight", "bias"):
                base_tensors[f"{vp}{norm}.{suffix}"] = _rand_bf16(gen, (vh,))
        for role in ("q", "k", "v"):
            prefix = f"{vp}attn.{role}_proj"
            if quantized:
                _add_modelopt_mxfp8(base_tensors, prefix, (vh, vh), gen)
            else:
                base_tensors[prefix + ".weight"] = _rand_bf16(gen, (vh, vh))
            base_tensors[prefix + ".bias"] = _rand_bf16(gen, (vh,))
        for key, shape, is_fc1 in (
            ("attn.proj", (vh, vh), False),
            ("mlp.fc1", (vf, vh), True),
            ("mlp.fc2", (vh, vf), False),
        ):
            if quantized and is_fc1:
                _add_modelopt_nvfp4(base_tensors, vp + key, shape, gen)
            elif quantized:
                _add_modelopt_mxfp8(base_tensors, vp + key, shape, gen)
            else:
                base_tensors[vp + key + ".weight"] = _rand_bf16(gen, shape)
            base_tensors[vp + key + ".bias"] = _rand_bf16(gen, (shape[0],))
    base_tensors["model.vision_adapter.fc1.weight"] = _rand_bf16(gen, (vh, 4 * vh))
    base_tensors["model.vision_adapter.fc2.weight"] = _rand_bf16(gen, (vh, vh))
    base_tensors["model.vision_projection.weight"] = _rand_bf16(gen, (h, vh))

    draft_tensors = {}
    taps = len(draft_cfg["dflash_config"]["target_layer_ids"])
    if quantized:
        _add_modelopt_nvfp4(draft_tensors, "fc", (h, taps * h), gen)
    else:
        draft_tensors["fc.weight"] = _rand_bf16(gen, (h, taps * h))
    draft_tensors["hidden_norm.weight"] = _rand_bf16(gen, (h,))
    draft_tensors["norm.weight"] = _rand_bf16(gen, (h,))
    d_q = draft_cfg["num_attention_heads"] * draft_cfg["head_dim"]
    d_kv = draft_cfg["num_key_value_heads"] * draft_cfg["head_dim"]
    d_m = draft_cfg["intermediate_size"]
    conv_rows = 2 * draft_cfg["dflash_config"]["conv_kernel_size"] * (
        h // draft_cfg["dflash_config"]["conv_group_size"]
    )
    for i in range(draft_cfg["num_hidden_layers"]):
        dp = f"layers.{i}."
        draft_tensors[dp + "input_layernorm.weight"] = _rand_bf16(gen, (h,))
        draft_tensors[dp + "post_attention_layernorm.weight"] = _rand_bf16(gen, (h,))
        draft_tensors[dp + "self_attn.q_norm.weight"] = _rand_bf16(
            gen, (draft_cfg["head_dim"],)
        )
        draft_tensors[dp + "self_attn.k_norm.weight"] = _rand_bf16(
            gen, (draft_cfg["head_dim"],)
        )
        for field, shape in (
            ("self_attn.q_proj", (d_q, h)),
            ("self_attn.k_proj", (d_kv, h)),
            ("self_attn.v_proj", (d_kv, h)),
            ("self_attn.o_proj", (h, d_q)),
            ("mlp.gate_proj", (d_m, h)),
            ("mlp.up_proj", (d_m, h)),
            ("mlp.down_proj", (h, d_m)),
        ):
            if quantized:
                _add_modelopt_nvfp4(draft_tensors, dp + field, shape, gen)
            else:
                draft_tensors[dp + field + ".weight"] = _rand_bf16(gen, shape)
        for branch in ("attention_conv", "mlp_conv"):
            draft_tensors[f"{dp}{branch}.base_kernel"] = _rand_bf16(gen, (2, 2, h))
            draft_tensors[f"{dp}{branch}.kernel_projection.weight"] = _rand_bf16(
                gen, (conv_rows, h)
            )
    rank = draft_cfg["dflash_config"]["selector_rank"]
    draft_tensors["candidate_selector.hidden_projection.weight"] = _rand_bf16(
        gen, (rank, h)
    )
    draft_tensors["candidate_selector.predecessor_codebook"] = _rand_bf16(
        gen, (unpadded_v, rank)
    )
    draft_tensors["candidate_selector.successor_codebook"] = _rand_bf16(
        gen, (unpadded_v, rank)
    )

    base_file = tmp_path / ("base_q.safetensors" if quantized else "base_bf16.safetensors")
    draft_file = tmp_path / ("draft_q.safetensors" if quantized else "draft_bf16.safetensors")
    save_file(base_tensors, base_file)
    save_file(draft_tensors, draft_file)

    base_store = SafetensorsSource(base_file)
    draft_store = SafetensorsSource(draft_file)

    records = {
        "text": {"config": text_cfg},
        "vision": {"config": vision_cfg, "target": "text"},
        "dflash2": {"config": draft_cfg, "target": "text"},
    }
    model = Model(records, token_count=unpadded_v)
    base_opt = ModelOptSource(base_store)
    draft_opt = ModelOptSource(draft_store)

    def add_mat(store, opt, name, prefix, shape, site=None, *, pad=None):
        info = store.describe(prefix + ".weight")
        if info.dtype == "BF16" and info.shape == shape:
            src = tensor_source(store, prefix + ".weight", shape)
        else:
            src = opt.matrix(prefix, shape)
        if pad is not None:
            src = _pad_vocab(src, pad)
        if csf_embed and name == "text/token_embedding":
            src = LogicalSource(
                src.shape,
                src.label,
                src.read_values,
                encoded_format="nvfp4_mul",
                native_planes=EncodedPlanes("csf_32x2_v1", {}, lambda *_: torch.empty(0), 0),
            )
        model.add(
            Parameter(
                name,
                src.shape,
                src,
                inputs=(site,) if site else (),
                residency=name.split("/")[0],
            )
        )
        return name

    def add_dir(store, name, key, shape, site=None):
        src = tensor_source(store, key, shape)
        model.add(
            Parameter(
                name,
                shape,
                src,
                inputs=(site,) if site else (),
                residency=name.split("/")[0],
            )
        )
        return name

    # Text
    add_mat(base_store, base_opt, "text/token_embedding", root + "embed_tokens", (unpadded_v, h), pad=padded_v)
    add_mat(base_store, base_opt, "text/output_head", "lm_head", (unpadded_v, h), "text/normalized", pad=padded_v)
    add_dir(base_store, "text/norm", root + "norm.weight", (h,))
    for i in range(text_cfg["num_hidden_layers"]):
        p, kp = f"text/layers/{i}/", f"{root}layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            add_dir(base_store, p + norm, kp + norm + ".weight", (h,))
        model.packing_groups.append(
            tuple(
                add_mat(
                    base_store,
                    base_opt,
                    p + "attention/" + role,
                    kp + "self_attn." + role + "_proj",
                    (rows, h),
                    p + "attention_input",
                )
                for role, rows in (("q", q), ("k", kv), ("v", kv), ("gate", q))
            )
        )
        add_mat(base_store, base_opt, p + "attention/o", kp + "self_attn.o_proj", (h, q), p + "gated")
        model.packing_groups.append(
            tuple(
                add_mat(
                    base_store,
                    base_opt,
                    p + "mlp/" + role,
                    kp + "mlp." + role + "_proj",
                    (m, h),
                    p + "mlp_input",
                )
                for role in ("gate", "up")
            )
        )
        add_mat(base_store, base_opt, p + "mlp/down", kp + "mlp.down_proj", (h, m), p + "swiglu")

    # Vision
    add_mat(base_store, base_opt, "vision/patch", vroot + "patch_embedder.patch_embedding", (vh, vpatch), "vision/pixels")
    add_dir(base_store, "vision/position", vroot + "patch_embedder.position_embedding_table.weight", (16, vh))
    for norm in ("ln_pre", "ln_post"):
        for suffix in ("weight", "bias"):
            add_dir(base_store, f"vision/{norm}_{suffix}", f"{vroot}{norm}.{suffix}", (vh,))
    for i in range(vision_cfg["num_hidden_layers"]):
        p, kp = f"vision/layers/{i}/", f"{vroot}layers.{i}."
        for norm in ("norm1", "norm2"):
            for suffix in ("weight", "bias"):
                add_dir(base_store, p + norm + "_" + suffix, kp + norm + "." + suffix, (vh,))
        qkv = []
        for role in ("q", "k", "v"):
            name, key = p + "attention/" + role, kp + "attn." + role + "_proj"
            qkv.append(add_mat(base_store, base_opt, name, key, (vh, vh), p + "attention_input"))
            add_dir(base_store, name + "_bias", key + ".bias", (vh,))
        model.packing_groups.append(tuple(qkv))
        for role, key, shape, site in (
            ("attention/o", "attn.proj", (vh, vh), "attended"),
            ("mlp/fc1", "mlp.fc1", (vf, vh), "mlp_input"),
            ("mlp/fc2", "mlp.fc2", (vh, vf), "activated"),
        ):
            add_mat(base_store, base_opt, p + role, kp + key, shape, p + site)
            add_dir(base_store, p + role + "_bias", kp + key + ".bias", (shape[0],))
    add_mat(base_store, base_opt, "vision/adapter/fc1", "model.vision_adapter.fc1", (vh, 4 * vh), "vision/shuffled")
    add_mat(base_store, base_opt, "vision/adapter/fc2", "model.vision_adapter.fc2", (vh, vh), "vision/adapter/activated")
    add_mat(base_store, base_opt, "vision/projection", "model.vision_projection", (h, vh), "vision/adapter/output")

    # DFlash2 via real add_draft()
    target_for_draft = dict(text_cfg, vocab_size=unpadded_v)

    def add_draft_param(name, store, key, shape, *, inputs=()):
        site = inputs[0] if inputs else None
        if key.endswith(".weight") and len(shape) == 2:
            return add_mat(store, draft_opt, name, key.removesuffix(".weight"), shape, site)
        return add_dir(store, name, key, shape, site)

    add_draft(model, add_draft_param, draft_store, draft_cfg, target_for_draft, "dflash2")
    return model, base_store, draft_store


def test_muse_arc_b70_recipe_registration_and_architecture_check():
    assert RECIPES["muse_glimmer_1_5_30b"] is configure
    assert RECIPES["muse_glimmer_1_5_30b_arc_b70"] is configure_arc_b70
    wrong = Model({"text": {"config": {"architectures": ["Qwen3_5ForCausalLM"]}}})
    with pytest.raises(ValueError, match="Muse Glimmer architectures"):
        configure_arc_b70(wrong, Recipe(wrong), {})


def test_muse_arc_b70_synthetic_bf16_roundtrip(tmp_path):
    model, base_store, draft_store = _build_tiny_muse_checkpoint(tmp_path, quantized=False)
    try:
        recipe = Recipe(model)
        configure_arc_b70(model, recipe, {"base": base_store, "dflash2": draft_store})
        out_path = tmp_path / "muse_arc_b70_bf16.ninfer"
        report = convert(
            model,
            recipe,
            out_path,
            name="muse-glimmer-arc-b70-test",
            device="cpu",
        )
        assert report["formats"]["q4_g64_fp16"] == 4  # 1 layer * (qkvg, o, gate_up, down)
        assert (
            report["formats"]["q8_g32_fp16"]
            == 1 + 4 + 1 + 4  # output_head + 1 vision layer + fc + 1 dflash2 layer
        )
        conv_report = json.loads((tmp_path / "muse_arc_b70_bf16.ninfer.conversion.json").read_text())
        assert conv_report["provenance"]["recipe_details"]["mapping"] == "muse_glimmer_arc_b70_v1"

        with Artifact(out_path) as artifact:
            summary = artifact_summary(artifact)
            assert summary["version"] == 3
            assert summary["name"] == "muse-glimmer-arc-b70-test"
            assert summary["formats"]["q4_g64_fp16"] == 4
            assert summary["formats"]["q8_g32_fp16"] == 10
            assert summary["layouts"] == {
                "contiguous_le_v1": summary["formats"]["bf16"],
                "row_split_k128_v1": 14,
            }
            uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}
            assert all("auxiliaries" not in u for u in artifact.directory.uses)

            def obj_of(name):
                parts = binding_parts(artifact.directory.bindings[name], artifact.by_id)
                assert len(parts) == 1
                return artifact.object(parts[0][0]), parts[0]

            # Text token embedding & output head
            emb_obj, _ = obj_of("text/token_embedding")
            assert emb_obj.format == "bf16" and emb_obj.layout == "contiguous_le_v1"
            assert emb_obj.shape == (128, 64)
            assert not any(p == "text/token_embedding" for p, _ in uses)

            head_obj, _ = obj_of("text/output_head")
            assert head_obj.format == "q8_g32_fp16" and head_obj.layout == "row_split_k128_v1"
            assert head_obj.shape == (128, 64)
            assert uses[("text/output_head", "text/normalized")]["activation_policy"] == "AllowA8"
            decoded_head = dequantize_row_split(
                artifact.read_object(head_obj.id), "q8_g32_fp16", head_obj.shape, dtype=torch.float32
            )
            # Padded rows 12..128 must decode to exact zero; real rows match closely.
            assert torch.equal(decoded_head[12:], torch.zeros((116, 64)))
            expected_head = model.parameters["text/output_head"].source.values().reshape(128, 64).float()
            rel_head = (decoded_head[:12] - expected_head[:12]).norm() / expected_head[:12].norm()
            assert rel_head < 0.01

            # Text layer: Q4_G64_FP16, AllowA8, packed q/k/v/gate and gate/up
            p = "text/layers/0/"
            qkvg_objs = [obj_of(p + "attention/" + r) for r in ("q", "k", "v", "gate")]
            assert len({o.id for o, _ in qkvg_objs}) == 1
            assert qkvg_objs[0][0].format == "q4_g64_fp16"
            assert qkvg_objs[0][0].layout == "row_split_k128_v1"
            assert qkvg_objs[0][0].shape == (48, 64)
            # Contiguous exact row ranges for q, k, v, gate
            assert [part[1:] for _, part in qkvg_objs] == [
                (0, 16 * 64),
                (16 * 64, 24 * 64),
                (24 * 64, 32 * 64),
                (32 * 64, 48 * 64),
            ]
            for r in ("q", "k", "v", "gate"):
                assert uses[(p + "attention/" + r, p + "attention_input")]["activation_policy"] == "AllowA8"
            decoded_qkvg = dequantize_row_split(
                artifact.read_object(qkvg_objs[0][0].id),
                "q4_g64_fp16",
                qkvg_objs[0][0].shape,
                dtype=torch.float32,
            )
            expected_q = model.parameters[p + "attention/q"].source.values().reshape(16, 64).float()
            rel_q = (decoded_qkvg[:16] - expected_q).norm() / expected_q.norm()
            assert rel_q < 0.12

            o_obj, _ = obj_of(p + "attention/o")
            assert o_obj.format == "q4_g64_fp16"
            assert uses[(p + "attention/o", p + "gated")]["activation_policy"] == "AllowA8"

            gu_objs = [obj_of(p + "mlp/" + r) for r in ("gate", "up")]
            assert gu_objs[0][0].id == gu_objs[1][0].id
            assert gu_objs[0][0].format == "q4_g64_fp16"
            assert gu_objs[0][0].shape == (32, 64)
            for r in ("gate", "up"):
                assert uses[(p + "mlp/" + r, p + "mlp_input")]["activation_policy"] == "AllowA8"
            down_obj, _ = obj_of(p + "mlp/down")
            assert down_obj.format == "q4_g64_fp16"
            assert uses[(p + "mlp/down", p + "swiglu")]["activation_policy"] == "AllowA8"

            # Vision: patch/adapter/projection BF16 (A16Only), block projections Q8 (AllowA8)
            for name, site in (
                ("vision/patch", "vision/pixels"),
                ("vision/adapter/fc1", "vision/shuffled"),
                ("vision/adapter/fc2", "vision/adapter/activated"),
                ("vision/projection", "vision/adapter/output"),
            ):
                v_obj, _ = obj_of(name)
                assert v_obj.format == "bf16" and v_obj.layout == "contiguous_le_v1"
                assert uses[(name, site)]["activation_policy"] == "A16Only"
            vp = "vision/layers/0/"
            vqkv = [obj_of(vp + "attention/" + r) for r in ("q", "k", "v")]
            assert len({o.id for o, _ in vqkv}) == 1
            assert vqkv[0][0].format == "q8_g32_fp16"
            assert vqkv[0][0].shape == (96, 32)
            for r in ("q", "k", "v"):
                assert uses[(vp + "attention/" + r, vp + "attention_input")]["activation_policy"] == "AllowA8"
            for role, site in (
                ("attention/o", "attended"),
                ("mlp/fc1", "mlp_input"),
                ("mlp/fc2", "activated"),
            ):
                v_obj, _ = obj_of(vp + role)
                assert v_obj.format == "q8_g32_fp16"
                assert uses[(vp + role, vp + site)]["activation_policy"] == "AllowA8"

            # DFlash2: Q8 projections (AllowA8), shared contiguous context_kv (AllowA8),
            # BF16 conv kernel_projections, BF16 selector hidden_projection & codebooks
            fc_obj, _ = obj_of("dflash2/feature_projection")
            assert fc_obj.format == "q8_g32_fp16"
            assert uses[("dflash2/feature_projection", "dflash2/target_features")]["activation_policy"] == "AllowA8"
            for name in (
                "dflash2/candidate_selector/hidden_projection",
                "dflash2/candidate_selector/predecessor_codebook",
                "dflash2/candidate_selector/successor_codebook",
            ):
                d_obj, _ = obj_of(name)
                assert d_obj.format == "bf16" and d_obj.layout == "contiguous_le_v1"
            assert (
                uses[("dflash2/candidate_selector/hidden_projection", "dflash2/final_hidden")][
                    "activation_policy"
                ]
                == "A16Only"
            )
            dp = "dflash2/layers/0/"
            dqkv = [obj_of(dp + "attention/" + r) for r in ("query", "key", "value")]
            assert len({o.id for o, _ in dqkv}) == 1
            assert dqkv[0][0].format == "q8_g32_fp16"
            assert dqkv[0][0].shape == (32, 64)
            ctx_k = obj_of(dp + "attention/context_key")
            ctx_v = obj_of(dp + "attention/context_value")
            # Shared exact contiguous [key, value] slice inside the QKV parent!
            assert ctx_k == dqkv[1] and ctx_v == dqkv[2]
            assert ctx_k[1][2] == ctx_v[1][1]
            assert uses[(dp + "attention/context_key", "dflash2/context_input")]["activation_policy"] == "AllowA8"
            assert uses[(dp + "attention/context_value", "dflash2/context_input")]["activation_policy"] == "AllowA8"
            for role, site in (
                ("attention/output", "attention_output"),
                ("mlp/down", "mlp_product"),
            ):
                d_obj, _ = obj_of(dp + role)
                assert d_obj.format == "q8_g32_fp16"
                assert uses[(dp + role, dp + site)]["activation_policy"] == "AllowA8"
            dgu = [obj_of(dp + "mlp/" + r) for r in ("gate", "up")]
            assert dgu[0][0].id == dgu[1][0].id
            assert dgu[0][0].format == "q8_g32_fp16"
            for branch in ("attention_conv", "mlp_conv"):
                kproj, _ = obj_of(dp + branch + "/kernel_projection")
                assert kproj.format == "bf16" and kproj.layout == "contiguous_le_v1"
                assert uses[(dp + branch + "/kernel_projection", dp + branch + "_input")]["activation_policy"] == "A16Only"

            # Component placement order: text objects appear before vision, vision before dflash2
            text_idx = [i for i, o in enumerate(artifact.directory.objects) if o.id == obj_of("text/layers/0/mlp/down")[0].id][0]
            vis_idx = [i for i, o in enumerate(artifact.directory.objects) if o.id == obj_of("vision/layers/0/mlp/fc1")[0].id][0]
            df_idx = [i for i, o in enumerate(artifact.directory.objects) if o.id == obj_of("dflash2/layers/0/mlp/down")[0].id][0]
            assert text_idx < vis_idx < df_idx
    finally:
        base_store.close()
        draft_store.close()


def test_muse_arc_b70_modelopt_source_fallback_and_existing_recipe_unchanged(tmp_path):
    # 1) ModelOpt NVFP4/MXFP8 source (plus CSF32 native_planes on token_embedding) -> configure_arc_b70
    model_b70, base_store, draft_store = _build_tiny_muse_checkpoint(
        tmp_path, quantized=True, csf_embed=True
    )
    try:
        recipe_b70 = Recipe(model_b70)
        configure_arc_b70(model_b70, recipe_b70, {"base": base_store, "dflash2": draft_store})
        out_b70 = tmp_path / "muse_from_modelopt_arc_b70.ninfer"
        convert(model_b70, recipe_b70, out_b70, device="cpu")
        with Artifact(out_b70) as artifact:
            uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}
            assert all("auxiliaries" not in u for u in artifact.directory.uses)

            def obj_of(name):
                oid = binding_parts(artifact.directory.bindings[name], artifact.by_id)[0][0]
                return artifact.object(oid)

            assert obj_of("text/token_embedding").format == "bf16"
            assert obj_of("text/token_embedding").layout == "contiguous_le_v1"
            assert obj_of("text/output_head").format == "q8_g32_fp16"
            assert obj_of("text/layers/0/mlp/gate").format == "q4_g64_fp16"
            assert obj_of("text/layers/0/mlp/down").format == "q4_g64_fp16"
            assert obj_of("vision/layers/0/attention/q").format == "q8_g32_fp16"
            assert obj_of("vision/layers/0/mlp/fc1").format == "q8_g32_fp16"
            assert obj_of("dflash2/feature_projection").format == "q8_g32_fp16"
            assert uses[("text/layers/0/mlp/down", "text/layers/0/swiglu")]["activation_policy"] == "AllowA8"
            assert uses[("dflash2/layers/0/attention/context_key", "dflash2/context_input")]["activation_policy"] == "AllowA8"

            # Verify decoded Q8 Vision layer closely matches ModelOpt MXFP8 decoded values
            vqkv = obj_of("vision/layers/0/attention/q")
            decoded_vqkv = dequantize_row_split(
                artifact.read_object(vqkv.id), "q8_g32_fp16", vqkv.shape, dtype=torch.float32
            )
            expected_vq = model_b70.parameters["vision/layers/0/attention/q"].source.values().reshape(128, 128).float()
            assert (decoded_vqkv[:128] - expected_vq).norm() / expected_vq.norm() < 0.01
    finally:
        base_store.close()
        draft_store.close()

    # 2) Existing configure (muse_glimmer_1_5_30b) on ModelOpt NVFP4/MXFP8 remains 100% unchanged!
    nvfp4_dir = tmp_path / "nvfp4_check"
    nvfp4_dir.mkdir()
    model_nvfp4, base_store2, draft_store2 = _build_tiny_muse_checkpoint(
        nvfp4_dir, quantized=True
    )
    try:
        recipe_nvfp4 = Recipe(model_nvfp4)
        configure(model_nvfp4, recipe_nvfp4, {"base": base_store2, "dflash2": draft_store2})
        out_nvfp4 = tmp_path / "muse_existing_nvfp4.ninfer"
        convert(model_nvfp4, recipe_nvfp4, out_nvfp4, device="cpu")
        with Artifact(out_nvfp4) as artifact:
            uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}

            def obj_of(name):
                oid = binding_parts(artifact.directory.bindings[name], artifact.by_id)[0][0]
                return artifact.object(oid)

            assert obj_of("text/token_embedding").format == "nvfp4_mul"
            assert obj_of("text/output_head").format == "nvfp4_mul"
            assert obj_of("text/layers/0/mlp/gate").format == "nvfp4_mul"
            assert obj_of("vision/layers/0/attention/q").format == "mxfp8"
            assert obj_of("vision/layers/0/mlp/fc1").format == "nvfp4_mul"
            assert obj_of("dflash2/feature_projection").format == "nvfp4_mul"
            mlp_use = uses[("text/layers/0/mlp/down", "text/layers/0/swiglu")]
            assert mlp_use["activation_policy"] == "AllowA4"
            assert "activation_input_multiplier" in mlp_use["auxiliaries"]
            assert uses[("text/layers/0/attention/o", "text/layers/0/gated")]["activation_policy"] == "A16Only"
            assert (
                artifact.directory.bindings["dflash2/layers/0/attention/context_key"]
                == artifact.directory.bindings["dflash2/layers/0/attention/key"]
            )
    finally:
        base_store2.close()
        draft_store2.close()


def _lazy_source(shape, label):
    return LogicalSource(
        shape,
        label,
        lambda begin, end: torch.zeros(end - begin, dtype=torch.bfloat16),
    )


def _build_full_30b_lazy_model(components=("text", "vision", "dflash2")):
    h, m, q, kv, padded_v, unpadded_v = 6656, 19968, 4096, 256, 202112, 202048
    records = {
        "text": {
            "config": dict(
                architectures=[ARCHITECTURE],
                hidden_size=h,
                intermediate_size=m,
                num_hidden_layers=52,
                vocab_size=padded_v,
                unpadded_vocab_size=unpadded_v,
            )
        }
    }
    if "vision" in components:
        records["vision"] = {"config": {"num_hidden_layers": 50}, "target": "text"}
    if "dflash2" in components:
        records["dflash2"] = {"config": {"num_hidden_layers": 5}, "target": "text"}
    model = Model(records, token_count=unpadded_v)

    def add(name, shape, site=None):
        model.add(
            Parameter(
                name,
                shape,
                _lazy_source(shape, name),
                inputs=(site,) if site else (),
                residency=name.split("/")[0],
            )
        )
        return name

    add("text/token_embedding", (padded_v, h))
    add("text/output_head", (padded_v, h), "text/normalized")
    add("text/norm", (h,))
    for i in range(52):
        p = f"text/layers/{i}/"
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            add(p + norm, (h,))
        model.packing_groups.append(
            tuple(
                add(p + "attention/" + r, (w, h), p + "attention_input")
                for r, w in (("q", q), ("k", kv), ("v", kv), ("gate", q))
            )
        )
        add(p + "attention/o", (h, q), p + "gated")
        model.packing_groups.append(
            tuple(add(p + "mlp/" + r, (m, h), p + "mlp_input") for r in ("gate", "up"))
        )
        add(p + "mlp/down", (h, m), p + "swiglu")

    if "vision" in components:
        vh, vf = 1536, 8960
        add("vision/patch", (vh, 1176), "vision/pixels")
        add("vision/position", (1024, vh))
        for norm in ("ln_pre", "ln_post"):
            for s in ("weight", "bias"):
                add(f"vision/{norm}_{s}", (vh,))
        for i in range(50):
            vp = f"vision/layers/{i}/"
            for norm in ("norm1", "norm2"):
                for s in ("weight", "bias"):
                    add(f"{vp}{norm}_{s}", (vh,))
            model.packing_groups.append(
                tuple(add(vp + "attention/" + r, (vh, vh), vp + "attention_input") for r in ("q", "k", "v"))
            )
            for r in ("q", "k", "v"):
                add(vp + "attention/" + r + "_bias", (vh,))
            for role, shape, site in (
                ("attention/o", (vh, vh), "attended"),
                ("mlp/fc1", (vf, vh), "mlp_input"),
                ("mlp/fc2", (vh, vf), "activated"),
            ):
                add(vp + role, shape, vp + site)
                add(vp + role + "_bias", (shape[0],))
        add("vision/adapter/fc1", (4096, 6144), "vision/shuffled")
        add("vision/adapter/fc2", (4096, 4096), "vision/adapter/activated")
        add("vision/projection", (h, 4096), "vision/adapter/output")

    if "dflash2" in components:
        add("dflash2/feature_projection", (h, 5 * h), "dflash2/target_features")
        add("dflash2/context_norm", (h,))
        add("dflash2/final_norm", (h,))
        for i in range(5):
            dp = f"dflash2/layers/{i}/"
            add(dp + "input_norm", (h,))
            add(dp + "post_attention_norm", (h,))
            model.packing_groups.append(
                tuple(
                    add(dp + "attention/" + r, (w, h), dp + "query_projection_input")
                    for r, w in (("query", 4096), ("key", 1024), ("value", 1024))
                )
            )
            add(dp + "attention/context_key", (1024, h), "dflash2/context_input")
            add(dp + "attention/context_value", (1024, h), "dflash2/context_input")
            add(dp + "attention/query_norm", (128,))
            add(dp + "attention/key_norm", (128,))
            add(dp + "attention/output", (h, 4096), dp + "attention_output")
            model.packing_groups.append(
                tuple(add(dp + "mlp/" + r, (m, h), dp + "mlp_input") for r in ("gate", "up"))
            )
            add(dp + "mlp/down", (h, m), dp + "mlp_product")
            for branch in ("attention_conv", "mlp_conv"):
                add(dp + branch + "/base_kernel", (2, 2, h))
                add(dp + branch + "/kernel_projection", (1664, h), dp + branch + "_input")
        add("dflash2/candidate_selector/hidden_projection", (256, h), "dflash2/final_hidden")
        add("dflash2/candidate_selector/predecessor_codebook", (unpadded_v, 256))
        add("dflash2/candidate_selector/successor_codebook", (unpadded_v, 256))
    return model


@pytest.mark.parametrize(
    "components",
    [("text",), ("text", "vision"), ("text", "dflash2"), ("text", "vision", "dflash2")],
)
def test_muse_arc_b70_full_30b_geometry_plan(components):
    model = _build_full_30b_lazy_model(components)
    recipe = Recipe(model)
    configure_arc_b70(model, recipe, {})
    prepared = recipe.prepare(device="cpu")
    specs = {job.spec.id: job.spec for job in prepared.weights}

    # Check exact parent shapes for every projection format in the 30B model.
    q4_shapes = {job.spec.shape for job in prepared.weights if job.spec.format == "q4_g64_fp16"}
    assert q4_shapes == {(8704, 6656), (6656, 4096), (39936, 6656), (6656, 19968)}

    q8_shapes = {job.spec.shape for job in prepared.weights if job.spec.format == "q8_g32_fp16"}
    expected_q8 = {(202112, 6656)}
    if "vision" in components:
        expected_q8 |= {(4608, 1536), (1536, 1536), (8960, 1536), (1536, 8960)}
    if "dflash2" in components:
        expected_q8 |= {(6656, 33280), (6144, 6656), (6656, 4096), (39936, 6656), (6656, 19968)}
    assert q8_shapes == expected_q8

    if "dflash2" in components:
        # Verify context_key/context_value are exact contiguous row slices [4096..6144] of [6144, 6656]
        for i in range(5):
            dp = f"dflash2/layers/{i}/attention/"
            k_part = prepared.bindings[dp + "context_key"]["parts"][0]
            v_part = prepared.bindings[dp + "context_value"]["parts"][0]
            assert k_part["object"] == v_part["object"]
            assert specs[k_part["object"]].shape == (6144, 6656)
            assert k_part["range"] == [4096 * 6656, 5120 * 6656]
            assert v_part["range"] == [5120 * 6656, 6144 * 6656]

    # Verify total payload fits comfortably inside 32 GiB Arc Pro B70 VRAM.
    by_component = {}
    for job in prepared.weights:
        comp = job.parameters[0].split("/")[0]
        by_component[comp] = by_component.get(comp, 0) + encoded_size(
            job.spec.layout, job.spec.format, job.spec.shape
        )
    gib = 1024**3
    assert 16.0 * gib < by_component["text"] < 16.6 * gib
    if "vision" in components:
        assert 1.8 * gib < by_component["vision"] < 2.1 * gib
    if "dflash2" in components:
        assert 2.8 * gib < by_component["dflash2"] < 3.1 * gib
    assert sum(by_component.values()) < 22.0 * gib
