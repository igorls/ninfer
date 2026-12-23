"""Muse Glimmer conditional generation. Keep ModelOpt words in their multiplier domain."""

from __future__ import annotations

from dataclasses import replace

import torch

from .config import positive_float, positive_integer
from .dflash import add_draft, draft_config
from .methods import cast_direct, grouped_mse, import_encoded
from .model import Model, Parameter
from .recipe import default_layout
from .resources import TEXT_RESOURCES, load_resources
from .sources.logical import EncodedRows, LogicalSource
from .sources.modelopt import ModelOptSource
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "MuseGlimmerForConditionalGeneration"


def _expect(raw, **expected):
    for name, value in expected.items():
        if raw.get(name) != value or type(raw[name]) is not type(value):
            raise ValueError(
                f"Muse Glimmer {name}: expected {value!r}, got {raw.get(name)!r}"
            )


def text_config(source: dict) -> dict:
    _expect(source, architectures=[ARCHITECTURE], model_type="muse_glimmer")
    raw = source["text_config"]
    _expect(
        raw,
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
    )
    layers = (["sliding_attention"] * 3 + ["full_attention"]) * 13
    theta = raw["rope_parameters"]
    _expect(theta, rope_type="default")
    if (
        theta.get("rope_theta") != 500000
        or raw.get("layer_types") != layers
        or raw.get("layer_rope_theta") != [500000, 500000, 500000, 0] * 13
    ):
        raise ValueError(
            "Muse Glimmer requires three RoPE windows followed by a global NoPE layer"
        )
    cfg = {
        key: raw[key]
        for key in (
            "model_type",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "sliding_window",
            "hidden_activation",
            "attention_bias",
            "tie_word_embeddings",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "layer_types",
            "layer_rope_theta",
        )
    }
    for key in (
        "qk_scale_factor",
        "rms_norm_eps",
        "post_norm_eps",
        "final_logit_softcapping",
        "output_multiplier",
    ):
        cfg[key] = positive_float(raw.get(key), key)
    length = positive_integer(
        raw.get("max_position_embeddings"), "max_position_embeddings"
    )
    if length > 1048576:
        raise ValueError("Muse Glimmer context exceeds 1M tokens")
    return dict(
        cfg,
        architectures=[ARCHITECTURE],
        max_position_embeddings=length,
        vocab_size=(raw["vocab_size"] + 127) // 128 * 128,
        unpadded_vocab_size=raw["vocab_size"],
    )


def _pad_vocab(source: LogicalSource, padded: int) -> LogicalSource:
    """Complete only the final M128 tile, without decoding any of the real rows."""
    n, k = source.shape
    if padded == n:
        return source
    if padded < n or padded % 128 or padded - n >= 128:
        raise ValueError("invalid vocabulary padding")

    def values(begin, end):
        real = source.values(min(begin, n * k), min(end, n * k))
        return torch.nn.functional.pad(real, (0, end - begin - real.numel()))

    def encoded(first, last):
        if not 0 <= first < last <= padded:
            raise ValueError("vocabulary row range exceeds padded table")
        count = max(0, min(n, last) - first)
        words = source.read_encoded(first, first + count) if count else None
        if count == last - first:
            return words
        codes = torch.zeros((last - first, k // 2), dtype=torch.uint8)
        scales = torch.zeros((last - first, k // 16), dtype=torch.uint8)
        if words:
            codes[:count] = words.codes
            scales[:count] = words.scales
        return EncodedRows("nvfp4_mul", codes, scales, source.weight_scale())

    return replace(
        source,
        shape=(padded, k),
        read_values=values,
        read_encoded=encoded if source.read_encoded else None,
    )


def vision_config(source: dict) -> dict:
    _expect(
        source,
        projector_hidden_size=4096,
        projector_hidden_act="gelu",
        out_hidden_size=6144,
        image_token_id=200092,
        video_token_id=200091,
    )
    raw = source["vision_config"]
    _expect(
        raw,
        model_type="muse_glimmer_vision",
        hidden_act="gelu",
        hidden_size=1536,
        intermediate_size=8960,
        layer_norm_eps=1e-5,
        num_hidden_layers=50,
        num_attention_heads=16,
        max_position_embeddings=1024,
        merge_size=2,
        patch_size=14,
        patch_temporal=2,
        pos_emb_height=32,
        pos_emb_width=32,
        use_ij_pos_encoding=True,
        video_compression_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        layer_types=[
            "full_attention" if i % 4 == 3 or i == 49 else "window_attention"
            for i in range(50)
        ],
    )
    return dict(
        raw,
        projector_hidden_size=source["projector_hidden_size"],
        projector_hidden_act=source["projector_hidden_act"],
        image_token_id=source["image_token_id"],
        video_token_id=source["video_token_id"],
    )


class Builder:
    def __init__(self, model, store):
        self.model = model
        self.store = store
        self.opt = ModelOptSource(store)
        self.consumed = set()

    def direct(self, name, key, shape, site=None):
        info = self.store.describe(key)
        if info.shape != shape or info.dtype != "BF16":
            raise ValueError(f"{key}: expected BF16 {shape}")
        self.consumed.add(key)
        self.model.add(
            Parameter(
                name,
                shape,
                tensor_source(self.store, key, shape),
                inputs=(site,) if site else (),
                residency=name.split("/")[0],
            )
        )
        return name

    def matrix(self, name, prefix, shape, site=None, *, pad=None, a4=False):
        info = self.store.describe(prefix + ".weight")
        if info.dtype == "BF16" and info.shape == shape:
            source = tensor_source(self.store, prefix + ".weight", shape)
            self.consumed.add(prefix + ".weight")
        else:
            source = self.opt.matrix(prefix, shape)
            expected = (
                "mxfp8"
                if name.startswith("vision/") and not name.endswith("/fc1")
                else "nvfp4_mul"
            )
            if source.encoding() != expected or bool(source.activation_scale) != a4:
                raise ValueError(f"{prefix}: unexpected quantization or input_scale")
            self.consumed.update(self.opt.names(prefix))
        if pad is not None:
            source = _pad_vocab(source, pad)
        self.model.add(
            Parameter(
                name,
                source.shape,
                source,
                inputs=(site,) if site else (),
                residency=name.split("/")[0],
            )
        )
        return name

    def fuse(self, names):
        sources = [self.model.parameters[name].source for name in names]
        if len({s.encoding() for s in sources}) != 1:
            raise ValueError(f"{names}: fused representations must match")
        for field in ("weight_scale", "activation_scale"):
            scales = [getattr(s, field) for s in sources]
            if len({scale() if scale else None for scale in scales}) != 1:
                raise ValueError(f"{names}: fused {field} values differ")
        self.model.packing_groups.append(tuple(names))

    def text(self):
        cfg = self.model.config
        h, m = cfg["hidden_size"], cfg["intermediate_size"]
        q = cfg["num_attention_heads"] * cfg["head_dim"]
        kv = cfg["num_key_value_heads"] * cfg["head_dim"]
        vocab = (cfg["unpadded_vocab_size"], h)
        root = "model.language_model."
        self.matrix(
            "text/token_embedding", root + "embed_tokens", vocab, pad=cfg["vocab_size"]
        )
        self.matrix(
            "text/output_head",
            "lm_head",
            vocab,
            "text/normalized",
            pad=cfg["vocab_size"],
        )
        self.direct("text/norm", root + "norm.weight", (h,))
        for i in range(cfg["num_hidden_layers"]):
            name, key = f"text/layers/{i}/", f"{root}layers.{i}."
            for norm in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                self.direct(name + norm, key + norm + ".weight", (h,))
            self.fuse(
                [
                    self.matrix(
                        name + "attention/" + role,
                        key + "self_attn." + role + "_proj",
                        (width, h),
                        name + "attention_input",
                    )
                    for role, width in (("q", q), ("k", kv), ("v", kv), ("gate", q))
                ]
            )
            self.matrix(
                name + "attention/o", key + "self_attn.o_proj", (h, q), name + "gated"
            )
            self.fuse(
                [
                    self.matrix(
                        name + "mlp/" + role,
                        key + "mlp." + role + "_proj",
                        (m, h),
                        name + "mlp_input",
                        a4=True,
                    )
                    for role in ("gate", "up")
                ]
            )
            self.matrix(
                name + "mlp/down",
                key + "mlp.down_proj",
                (h, m),
                name + "swiglu",
                a4=True,
            )

    def vision(self):
        root = "model.vision_tower."
        h, f = 1536, 8960
        self.matrix(
            "vision/patch",
            root + "patch_embedder.patch_embedding",
            (h, 1176),
            "vision/pixels",
        )
        self.direct(
            "vision/position",
            root + "patch_embedder.position_embedding_table.weight",
            (1024, h),
        )
        for norm in ("ln_pre", "ln_post"):
            for suffix in ("weight", "bias"):
                self.direct(f"vision/{norm}_{suffix}", f"{root}{norm}.{suffix}", (h,))
        for i in range(50):
            p, k = f"vision/layers/{i}/", f"{root}layers.{i}."
            for norm in ("norm1", "norm2"):
                for suffix in ("weight", "bias"):
                    self.direct(p + norm + "_" + suffix, k + norm + "." + suffix, (h,))
            qkv = []
            for role in ("q", "k", "v"):
                name, key = p + "attention/" + role, k + "attn." + role + "_proj"
                qkv.append(self.matrix(name, key, (h, h), p + "attention_input"))
                self.direct(name + "_bias", key + ".bias", (h,))
            self.fuse(qkv)
            for name, key, shape, site in (
                ("attention/o", "attn.proj", (h, h), "attended"),
                ("mlp/fc1", "mlp.fc1", (f, h), "mlp_input"),
                ("mlp/fc2", "mlp.fc2", (h, f), "activated"),
            ):
                self.matrix(p + name, k + key, shape, p + site)
                self.direct(p + name + "_bias", k + key + ".bias", (shape[0],))
        self.matrix(
            "vision/adapter/fc1",
            "model.vision_adapter.fc1",
            (4096, 6144),
            "vision/shuffled",
        )
        self.matrix(
            "vision/adapter/fc2",
            "model.vision_adapter.fc2",
            (4096, 4096),
            "vision/adapter/activated",
        )
        self.matrix(
            "vision/projection",
            "model.vision_projection",
            (6656, 4096),
            "vision/adapter/output",
        )

    def check(self, expected):
        if self.consumed != expected:
            raise ValueError(
                f"Muse Glimmer source coverage differs: {sorted(expected ^ self.consumed)}"
            )


def build_model(
    base: SafetensorsSource,
    *,
    components=("text",),
    companions=None,
    resource_overrides=None,
) -> Model:
    selected = set(components)
    if "text" not in selected or selected - {"text", "vision", "dflash2"}:
        raise ValueError(
            "Muse Glimmer requires text and supports optional vision and dflash2"
        )
    cfg = text_config(base.config)
    records = {"text": {"config": cfg}}
    roles = {"text": TEXT_RESOURCES}
    if "vision" in selected:
        records["vision"] = {"config": vision_config(base.config), "target": "text"}
        roles["vision"] = ("processor_config.json",)
    target = dict(cfg, vocab_size=cfg["unpadded_vocab_size"])
    if "dflash2" in selected:
        if not companions or "dflash2" not in companions:
            raise ValueError("Muse Glimmer dflash2 requires the assistant checkpoint")
        draft = draft_config(companions["dflash2"].config, target, "dflash2")
        _expect(
            draft,
            num_hidden_layers=5,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=19968,
            sliding_window=2048,
            layer_types=["sliding_attention"] * 5,
        )
        _expect(
            draft["dflash_config"],
            block_size=16,
            mask_token_id=201818,
            target_layer_ids=[1, 13, 25, 37, 49],
            conv_group_size=16,
            conv_kernel_size=2,
            selector_rank=256,
            selector_top_k=16,
        )
        records["dflash2"] = {"config": draft, "target": "text"}
    refs, payloads, count, special = load_resources(
        base.root,
        vocab_size=cfg["unpadded_vocab_size"],
        roles=roles,
        overrides=resource_overrides,
    )
    if count != cfg["unpadded_vocab_size"]:
        raise ValueError("Muse Glimmer public vocabulary differs from the tokenizer")
    for component, resources in refs.items():
        records[component]["resources"] = resources
    model = Model(
        records, resources=payloads, token_count=count, special_token_ids=special
    )
    builder = Builder(model, base)
    builder.text()
    if "vision" in selected:
        builder.vision()
        builder.check(set(base.weight_map))
    else:
        builder.check(
            {name for name in base.weight_map if not name.startswith("model.vision_")}
        )
    if "dflash2" in selected:
        assistant = Builder(model, companions["dflash2"])

        def add(name, store, key, shape, *, inputs=()):
            site = inputs[0] if inputs else None
            if key.endswith(".weight") and len(shape) == 2:
                return assistant.matrix(name, key.removesuffix(".weight"), shape, site)
            return assistant.direct(name, key, shape, site)

        first_group = len(model.packing_groups)
        add_draft(model, add, assistant.store, draft, target, "dflash2")
        assistant.check(set(assistant.store.weight_map))
        groups = model.packing_groups[first_group:]
        del model.packing_groups[first_group:]
        for group in groups:
            assistant.fuse(group)
    return model


def configure(model, recipe, sources):
    """Honor the source's NVFP4 W4A16/W4A4 assignments or import an unquantized BF16 model."""
    _expect(model.config, architectures=[ARCHITECTURE])
    recipe.provenance.update(
        mapping="muse_glimmer",
        vocab_padding="zero_to_128",
        matrix_scales="preserve_modelopt_multipliers",
    )
    for index, component in enumerate(model.components):
        recipe.place(component + "/*", (index,))
    for name, parameter in model.parameters.items():
        fmt = parameter.source.encoding()
        if fmt is not None:
            policy = "AllowA4" if parameter.source.activation_scale else "A16Only"
            recipe.assign(
                name, format=fmt, method=import_encoded, activation_policy=policy
            )
    if "dflash2" in model.components:
        for i in range(model.components["dflash2"]["config"]["num_hidden_layers"]):
            prefix = f"dflash2/layers/{i}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


_Q4 = "q4_g64_fp16"
_Q8 = "q8_g32_fp16"
_VISION_BF16 = frozenset(
    (
        "vision/patch",
        "vision/adapter/fc1",
        "vision/adapter/fc2",
        "vision/projection",
    )
)
_DFLASH2_BF16_SUFFIXES = (
    "/attention_conv/kernel_projection",
    "/mlp_conv/kernel_projection",
    "/candidate_selector/hidden_projection",
)


def configure_arc_b70(model, recipe, sources):
    """Intel Arc Pro B70 (Xe2) native integer recipe: Q4_G64 text, Q8_G32 head/Vision/DFlash2.

    Works on the official BF16 Muse Glimmer 1.5 30B checkpoint (recommended) and also accepts
    pre-quantized ModelOpt NVFP4/MXFP8 checkpoints via decoded floating-point values.
    """
    _expect(model.config, architectures=[ARCHITECTURE])
    recipe.provenance.update(
        mapping="muse_glimmer_arc_b70_v1",
        vocab_padding="zero_to_128",
        text_projections=_Q4,
        output_head=_Q8,
    )
    if "vision" in model.components:
        recipe.provenance["vision_layers"] = _Q8
    if "dflash2" in model.components:
        recipe.provenance["dflash2_projections"] = _Q8
    for index, component in enumerate(model.components):
        recipe.place(component + "/*", (index,))

    def assign(name, fmt, *, policy=None):
        parameter = model.parameters[name]
        layout = (
            default_layout(fmt, len(parameter.shape))
            if parameter.source.native_planes is not None
            else None
        )
        method = grouped_mse if fmt in (_Q4, _Q8) else cast_direct
        recipe.assign(
            name,
            format=fmt,
            layout=layout,
            method=method,
            activation_policy=policy,
        )

    for name, parameter in model.parameters.items():
        if name == "text/token_embedding":
            assign(name, "bf16")
            continue
        if name == "text/output_head":
            assign(name, _Q8, policy="AllowA8")
            continue
        if not parameter.projection:
            continue
        if name.startswith("text/layers/"):
            assign(name, _Q4, policy="AllowA8")
        elif name.startswith("vision/"):
            if name in _VISION_BF16:
                assign(name, "bf16", policy="A16Only")
            else:
                assign(name, _Q8, policy="AllowA8")
        elif name.startswith("dflash2/"):
            if name.endswith(("/attention/context_key", "/attention/context_value")):
                continue
            if name.endswith(_DFLASH2_BF16_SUFFIXES):
                assign(name, "bf16", policy="A16Only")
            else:
                assign(name, _Q8, policy="AllowA8")

    if "dflash2" in model.components:
        for i in range(model.components["dflash2"]["config"]["num_hidden_layers"]):
            prefix = f"dflash2/layers/{i}/attention/"
            for role in ("key", "value"):
                context_name = prefix + "context_" + role
                recipe.share(context_name, prefix + role)
                recipe.use(
                    context_name,
                    "dflash2/context_input",
                    activation_policy="AllowA8",
                )
