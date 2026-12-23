"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from fnmatch import fnmatchcase
from math import prod
import json

from .methods import (
    AuxiliaryValue,
    cast_direct,
    fp8_row_maxabs,
    fp8_block_maxabs,
    grouped_absmax,
    grouped_mse,
    import_encoded,
    nvfp4_maxabs,
    nvfp4_batched_maxabs,
    nvfp4_batched_mse,
    stored_scale_mse,
    u4z8_maxabs,
)
from .proposal import add_official_proposal
from .recipe import AuxiliaryReference
from .qwen4_calibrate import load_qwen4_expert_divisors
from .sources.fp8_block import fp8_block_source
from .sources.modelopt_nvfp4 import ModelOptNvfp4
from .muse_glimmer import (
    configure as muse_glimmer,
    configure_arc_b70 as muse_glimmer_arc_b70,
)
from .sources.safetensors import tensor_source
from .sources.logical import LogicalSource, select_rows

FP8_FP32 = "fp8_e4m3fn_row_fp32"
FP8_BLOCK128 = "fp8_e4m3fn_block128x128_bf16"
U4Z8 = "u4z8_g16_fp16"
NF4 = "nf4_g16_e4m3fn"
_QWEN4_ROLES = {
    "mixer": ("text/layers/*/attention/query", "text/layers/*/attention/key", "text/layers/*/attention/output_gate", "text/layers/*/attention/value", "text/layers/*/attention/output", "text/layers/*/gdn/query", "text/layers/*/gdn/key", "text/layers/*/gdn/value", "text/layers/*/gdn/z", "text/layers/*/gdn/output"),
    "experts": ("text/layers/*/moe/experts/gate", "text/layers/*/moe/experts/up", "text/layers/*/moe/experts/down"),
    "mtp_mixer": ("mtp/layers/0/attention/*",),
    "mtp_experts": ("mtp/layers/0/moe/experts/gate", "mtp/layers/0/moe/experts/up", "mtp/layers/0/moe/experts/down"),
    "ple": ("text/layers/*/ple/table",),
}

Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"


def _assign(recipe, name, format, *, source=None, grouped=grouped_mse):
    method = grouped if format in (Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _optional(model, recipe, grouped=grouped_mse, *, drafts=True):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format, grouped=grouped)
        elif drafts and name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8, grouped=grouped)
    for backend in ("dflash", "dflash2"):
        if not drafts or backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", vocabulary)
    _assign(recipe, "text/output_head", vocabulary)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
                "/mlp/gate",
                "/mlp/up",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)


def lightonocr_3_0_8b(model, recipe, sources):
    """Keep the dense Qwen3.5 OCR checkpoint in native precision, including Vision."""
    if "vision" not in model.components or not model.config.get("tie_word_embeddings"):
        raise ValueError("LightOnOCR requires Vision and tied vocabulary weights")
    if "num_experts" in model.config or model.config["hidden_size"] != 1024:
        raise ValueError("LightOnOCR-3-0.8B requires the 1024-wide dense decoder")
    recipe.share("text/output_head", "text/token_embedding")


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_flash_next(model, recipe, sources):
    """Qwen4Exp: NVIDIA NVFP4/FP8 expert banks, Q8 projections and paged NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        nvidia_mtp="preserve_e4m3fn_codes_bf16_block128x128_scales",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    expected = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_hidden_layers": 48,
        "num_experts": 512,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_shard_shape": [2500012, 160],
        "ple_embed_dim": 2560,
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(48)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen3_8_flash_next requires {key}={value!r}")
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/output",
            )
        ):
            _assign(recipe, name, Q8)

    h, intermediate, experts = 2560, 640, 512
    width = h * intermediate
    nvidia = ModelOptNvfp4(sources["nvidia"])
    controls = []
    covered = set()
    for layer in range(48):
        p = f"text/layers/{layer}/moe/experts/"
        layer_inputs = None
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            refs = {}
            scalars = {}
            for role in ("gate", "up", "down"):
                source = prefix + role + "_proj"
                refs[role] = nvidia.matrix(
                    source, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(source)
                covered.update(
                    source + "." + field
                    for field in (
                        "weight",
                        "weight_scale",
                        "weight_scale_2",
                        "input_scale",
                    )
                )
            if scalars["gate"] != scalars["up"]:
                raise ValueError(f"{prefix}: gate/up multiplier words differ")
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(
                    f"{prefix}: activation multipliers differ within the layer"
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    expected_experts = {
        key
        for key in nvidia.store.weight_map
        if key.startswith("model.language_model.layers.") and ".mlp.experts." in key
    }
    if covered != expected_experts:
        raise ValueError("NVIDIA source must contain the complete main expert tensors")
    recipe.auxiliary_tensor(
        "expert_activation_divisors",
        AuxiliaryValue("fp32", (48, 2), b"".join(controls)),
    )
    for layer in range(48):
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/moe/experts/{role}"
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA4",
                auxiliaries={
                    "activation_input_divisor": AuxiliaryReference(
                        "expert_activation_divisors",
                        2 * layer + int(role == "down"),
                        2 * layer + int(role == "down") + 1,
                    )
                },
            )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.source_factory is not None:
                recipe.assign(name, source=model.source(name, nvidia.store))
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = fp8_block_source(
                    nvidia.store,
                    f"mtp.layers.0.mlp.experts.{expert}.{role}_proj",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=import_encoded,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA8",
            )

    rows, k = cfg["ple_shard_shape"]
    for shard in range(cfg["split_ngram_parts"]):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    "text/layers/1/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=stored_scale_mse,
            order=(4, shard),
        )


def qwen3_8_27b_orcarouter_nvfp4(model, recipe, sources):
    """OrcaRouter's compressed-tensors checkpoint is the base: its NVFP4/FP8 matrix codes are
    imported as published, and its BF16 token embedding and full output head stay BF16."""
    if "num_experts" in model.config:
        raise ValueError("this recipe requires Qwen3.5 Dense mathematics")
    # Fork recipe: grouped_absmax keeps re-conversion identical to the published artifact.
    _optional(model, recipe, grouped=grouped_absmax)
    base = sources["base"]
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            continue
        # The same allocation as the official Qwen3.8-27B NVFP4 checkpoint; a source matrix
        # stored in another encoding fails the import.
        layer = int(name.split("/")[2])
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, base, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def _nvfp4full_allocation(layer: int, family: str, role: str) -> str | None:
    """"bf16", "imported" or "local" for one Text projection of the nvfp4full profile."""
    if family == "gdn" and role in ("a_projection", "b_projection"):
        return "bf16"
    # The nine BF16 exception parents of the Qwen3.6-27B NVFP4 profile.
    if (
        (family == "attention" and role != "output" and layer < 24)
        or (family == "attention" and role == "output" and layer in (3, 7))
        or (family == "gdn" and role == "output" and layer == 4)
    ):
        return "bf16"
    if family == "mlp" and layer < 56:
        return "imported"
    return "local"


def _nvfp4full_site(layer: int, family: str, role: str) -> str:
    if family == "mlp":
        parent = "down_projection" if role == "down" else "gate_up_projection"
    else:
        parent = "output_projection" if role == "output" else "input_projection"
    return f"text/layers/{layer}/{family}/{parent}/input_scale_divisor"


def nvfp4full_local_sites(layer_types) -> set[str]:
    """Activation-divisor sites of locally encoded nvfp4full parents."""
    sites = set()
    for layer, kind in enumerate(layer_types):
        mixer = "attention" if kind == "full_attention" else "gdn"
        for family, role in ((mixer, "query"), (mixer, "output"), ("mlp", "gate"), ("mlp", "down")):
            if _nvfp4full_allocation(layer, family, role) == "local":
                sites.add(_nvfp4full_site(layer, family, role))
    return sites


def qwen3_8_27b_nvfp4full(model, recipe, sources):
    """Fuller NVFP4 on the official BF16 checkpoint, adapted from cometkim/ninfer (Apache-2.0).

    Layers 0-55 MLP words are imported bit-exactly from the Unsloth NVFP4 checkpoint (source
    ``quantized``); every other Text projection except the nine BF16 exception parents of the
    Qwen3.6-27B NVFP4 profile and the GDN a/b controls is encoded locally from BF16 with
    NVFP4_MAXABS_DIVISOR_RNE_V1. Locally encoded sites take their activation divisors from the
    calibration document (source ``calibration``, written by tools.convert.calibrate_nvfp4). The
    vocabulary endpoints are W8G32; MTP, Vision and DFlash2 keep the official formats.
    """
    if "num_experts" in model.config or model.config.get("num_hidden_layers") != 64:
        raise ValueError("nvfp4full requires the 64-layer Qwen3.8-27B Dense model")
    # Fork recipe: grouped_absmax keeps re-conversion identical to the published artifact and
    # the bit-exact vocabulary check in tools/convert/verify_nvfp4full.py.
    _optional(model, recipe, grouped=grouped_absmax)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8, grouped=grouped_absmax)
    _assign(recipe, "text/output_head", Q8, grouped=grouped_absmax)
    local = {}
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        _, _, layer, family, role = name.split("/")
        allocation = _nvfp4full_allocation(int(layer), family, role)
        if allocation == "bf16":
            continue
        if allocation == "imported":
            recipe.assign(
                name,
                format="nvfp4",
                method=import_encoded,
                source=model.source(name, quantized, "nvfp4"),
                activation_policy="AllowA4",
            )
            continue
        recipe.assign(name, format="nvfp4", method=nvfp4_maxabs, activation_policy="AllowA4")
        local[name] = _nvfp4full_site(int(layer), family, role)
    document = json.loads(sources.path("calibration").read_text(encoding="utf-8"))
    measured = document.get("measured_sites", {})
    if set(measured) != set(local.values()):
        raise ValueError("calibration site set differs from the nvfp4full local sites")
    for name, site in local.items():
        divisor = AuxiliaryValue.activation_scale(
            float(measured[site]["input_scale_divisor"])
        )
        for input_name in model.parameters[name].inputs:
            recipe.use(name, input_name, auxiliaries={"activation_input_divisor": divisor})


def _require_qwen4(model, *, moe: bool | None = None):
    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("this recipe requires the qwen4_exp architecture")
    if moe is not None and ("num_experts" in model.config) != moe:
        kind = "MoE" if moe else "dense"
        raise ValueError(f"this recipe requires {kind} qwen4_exp feed-forward blocks")


def qwen4_allocation(model, recipe, **formats):
    """Assign formats to Qwen4 parameter roles; a recipe for a new checkpoint is one call.

    ``mixer`` selects Text projections, ``experts`` and ``mtp_experts`` select batched
    NVFP4 or block-128x128 FP8 banks, and ``ple`` selects U4Z8 or paged NF4 tables. NVFP4
    Uses store an explicit unit global activation divisor; their K16 UE4M3 scales remain
    dynamic.
    """
    _require_qwen4(model)
    for role, format in formats.items():
        if role not in _QWEN4_ROLES:
            raise ValueError(f"unknown qwen4 role {role!r}")
        names = [
            name
            for name in model.parameters
            if any(fnmatchcase(name, pattern) for pattern in _QWEN4_ROLES[role])
            and (role == "ple" or model.parameters[name].projection)
        ]
        if format is None or not names:
            continue
        if role == "ple":
            if format == U4Z8:
                ple_method = u4z8_maxabs
            elif format == NF4:
                ple_method = stored_scale_mse
            else:
                raise ValueError(
                    f"PLE tables use {U4Z8!r} or {NF4!r}, got {format!r}"
                )
            shape = tuple(model.config["ple_shard_shape"])
            size = prod(shape)
            for name in names:
                source = model.parameters[name].source
                for shard in range(model.config["split_ngram_parts"]):
                    origin = shard * size
                    fragment = LogicalSource(shape, source.label + f"/shard/{shard}",
                        lambda a, b, parent=source, origin=origin:
                            parent.values(origin + a, origin + b))
                    recipe.parent([(name, origin, origin + size, fragment)], shape=shape,
                                  format=format, method=ple_method, order=(4, shard))
        elif role.endswith("experts"):
            if format not in ("nvfp4", FP8_BLOCK128):
                raise ValueError(
                    f"expert banks use 'nvfp4' or {FP8_BLOCK128!r}, got {format!r}"
                )
            roots = sorted({name.rsplit("/", 1)[0] + "/" for name in names})
            e, h, i = (model.config[key] for key in
                       ("num_experts", "hidden_size", "moe_intermediate_size"))
            width = i * h
            for root in roots:
                gate_up, down = [], []
                for expert in range(e):
                    first, last = expert * width, (expert + 1) * width
                    for part in ("gate", "up", "down"):
                        name = root + part
                        source = model.parameters[name].source
                        shape = (h, i) if part == "down" else (i, h)
                        fragment = LogicalSource(shape, source.label + f"/expert/{expert}",
                            lambda a, b, parent=source, origin=first:
                                parent.values(origin + a, origin + b))
                        (down if part == "down" else gate_up).append(
                            (name, first, last, fragment))
                for parts, shape in ((gate_up, (e, 2 * i, h)), (down, (e, h, i))):
                    if format == "nvfp4":
                        recipe.parent(parts, shape=shape, format="nvfp4",
                                      method=nvfp4_batched_maxabs,
                                      layout="batched_block_scale_k16_m128x4_v1")
                    else:
                        recipe.parent(parts, shape=shape, format=FP8_BLOCK128,
                                      method=fp8_block_maxabs)
                for part in ("gate", "up", "down"):
                    name = root + part
                    for input_name in model.parameters[name].inputs:
                        if format == "nvfp4":
                            recipe.use(name, input_name, activation_policy="AllowA4",
                                auxiliaries={"activation_input_divisor":
                                             AuxiliaryValue.activation_scale(1.0)})
                        else:
                            recipe.use(name, input_name, activation_policy="AllowA8")
        elif format in (FP8, FP8_FP32):
            recipe.assign(names, format=format, method=fp8_row_maxabs, activation_policy="AllowA8")
            if role == "mixer":
                # Keep the fork's Q,G,K,V parent and separate BF16 index parent.
                # This is a native layout supported by the public split Op.
                for name in names:
                    if not name.endswith("/attention/query"):
                        continue
                    root = name.removesuffix("query")
                    for roles, stored, method in (
                        (("query", "output_gate", "key", "value"), format, fp8_row_maxabs),
                        (("index_query", "index_key"), "bf16", cast_direct),
                    ):
                        parameters = [model.parameters[root + part] for part in roles]
                        recipe.parent([(p.name, 0, prod(p.shape), p.source) for p in parameters],
                            shape=(sum(p.shape[0] for p in parameters), parameters[0].shape[1]),
                            format=stored, method=method)
        else:
            # NVFP4 matrices need calibrated activation divisors; assign them in a custom recipe.
            raise ValueError(f"{role}: unsupported qwen4 allocation format {format!r}")


def qwen3_8_flash_next_mixed(model, recipe, sources):
    """Qwen3.8-Flash-Next from the official BF16 checkpoint in the qualified v3 allocation.

    The 48 Text and the MTP expert banks are NVFP4 with one divisor per expert, the Text
    attention and GDN projections FP8 with FP32 row multipliers, the PLE table U4Z8 G16;
    everything else, including the MTP attention, Vision and both vocabulary weights, is BF16.
    The production artifact imported its FP8, NVFP4 and U4Z8 words from third-party
    quantizations; this recipe encodes them from the official BF16 weights.
    """
    _require_qwen4(model, moe=True)
    qwen4_allocation(
        model,
        recipe,
        mixer=FP8_FP32,
        experts="nvfp4",
        mtp_experts="nvfp4",
        ple=U4Z8,
    )
    if "mtp" in model.components:
        recipe.share("mtp/token_embedding", "text/token_embedding")
        recipe.share("mtp/output_head", "text/output_head")


def _qwen4_35b_a3b(model, recipe, *, experts: str, ple: str):
    _require_qwen4(model, moe=True)
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    qwen4_allocation(
        model,
        recipe,
        mixer=FP8_FP32,
        experts=experts,
        mtp_experts=experts,
        ple=ple,
    )
    if "mtp" in model.components:
        recipe.share("mtp/token_embedding", "text/token_embedding")
        recipe.share("mtp/output_head", "text/output_head")


def qwen4_35b_a3b_pro6000_fp8(model, recipe, sources):
    """Qwen4-35B-A3B for 96 GB RTX PRO 6000: block-128x128 FP8 experts, FP8 mixers, paged NF4 PLE."""
    _qwen4_35b_a3b(model, recipe, experts=FP8_BLOCK128, ple=NF4)


def qwen4_35b_a3b_pro6000_nvfp4(model, recipe, sources):
    """Qwen4-35B-A3B for RTX PRO 6000 / RTX 5090: NVFP4 experts, FP8 mixers, paged NF4 PLE."""
    _qwen4_35b_a3b(model, recipe, experts="nvfp4", ple=NF4)


def qwen4_35b_a3b_rtx5090_nvfp4(model, recipe, sources):
    """Qwen4-35B-A3B for 32 GB RTX 5090: NVFP4 experts, FP8 mixers, U4Z8 G16 disk PLE."""
    _qwen4_35b_a3b(model, recipe, experts="nvfp4", ple=U4Z8)


def _qwen4_dflash2(model, recipe):
    """Configure optional DFlash2 companion for Qwen4-35B-A3B with shared FP8 vocabulary."""
    if "dflash2" not in model.components:
        return
    recipe.place("dflash2/*", (2, 3))
    for name, parameter in model.parameters.items():
        if not name.startswith("dflash2/"):
            continue
        if name in (
            "dflash2/candidate_selector/predecessor_codebook",
            "dflash2/candidate_selector/successor_codebook",
        ):
            _assign(recipe, name, Q8)
            continue
        if not parameter.projection:
            continue
        if name in ("dflash2/token_embedding", "dflash2/output_head") or name.endswith(
            (
                "/attention/context_key",
                "/attention/context_value",
                "/attention_conv/kernel_projection",
                "/mlp_conv/kernel_projection",
                "/candidate_selector/hidden_projection",
            )
        ):
            continue
        _assign(recipe, name, Q8)
    for role in ("token_embedding", "output_head"):
        recipe.share("dflash2/" + role, "text/" + role)
    layers = model.components["dflash2"]["config"]["num_hidden_layers"]
    for layer in range(layers):
        prefix = f"dflash2/layers/{layer}/attention/"
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


def qwen4_35b_a3b_pro6000_turbo_nvfp4(model, recipe, sources):
    """Qwen4-35B-A3B PRO 6000 Turbo FP8 + Calibrated W4A4 NVFP4 recipe.

    Eliminates BF16 decode bandwidth bottlenecks on 96 GB RTX PRO 6000 (188 SMs):
      - Calibrated W4A4 NVFP4 routed experts (AllowA4; offline divisors from --source
        calibration=PATH when supplied, or explicit unit 1.0 fallback when omitted).
      - Row-scaled FP8 (fp8_e4m3fn_row_bf16) for lm_head, token_embedding, all 81 HC
        down/up mixers, 40L shared experts (gate/up/down), and MTP dense projections.
      - Row-scaled FP8 (fp8_e4m3fn_row_fp32) for GDN/QSA mixers including QSA index_q/k.
      - Quantized 27-layer Vision encoder (Q6 patch_embedding, Q4 QKV/fc1, Q5 attn
        output/fc2, Q8 merger; ~0.26 GiB vs ~0.83 GiB BF16, matching upstream).
      - Precision-critical BF16/FP32 retained for all RMSNorms, Vision norms/biases/
        position_embedding, HC inject weights, MoE router/shared_score, GDN a/b
        projections & conv1d/a_log/dt_bias, and PLE projections & conv1d.
      - Paged NF4 PLE (Device resident on 96 GB PRO 6000; Host RAM on 32 GB RTX 5090).
      - Optional MTP and DFlash2 companions sharing the FP8 token_embedding & lm_head.
    """
    _require_qwen4(model, moe=True)
    cfg = model.config
    num_layers = cfg["num_hidden_layers"]
    e, h, i = (
        cfg["num_experts"],
        cfg["hidden_size"],
        cfg["moe_intermediate_size"],
    )

    recipe.provenance.update(
        mapping="qwen4_pro6000_turbo_v1",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        nvfp4_matrix_divisor="per-expert RN_FP32(2688 / amax), 1 for a zero matrix",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )

    _optional(model, recipe, drafts=False)
    recipe.place("text/*", (0,))
    for component, order in (("vision", (1, 0)), ("mtp", (2, 0))):
        if component in model.components:
            recipe.place(component + "/*", order)
    _qwen4_dflash2(model, recipe)

    # 1. Row-scaled FP8 vocabulary (cuts lm_head DRAM 1,017 MB -> 509 MB).
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    recipe.assign(
        "text/output_head",
        format=FP8,
        method=fp8_row_maxabs,
        activation_policy="AllowA8",
    )

    # 2. Row-scaled FP8 (BF16 row scale) for 81 HC down/up, 40L shared experts, and MTP dense.
    #    Keep HC inject, MoE router, and MoE shared_score in precision-critical BF16.
    for name, parameter in model.parameters.items():
        if not name.startswith(("text/", "mtp/")) or not parameter.projection:
            continue
        if name.endswith(("_hc/down", "_hc/up")):
            recipe.assign(
                name, format=FP8, method=fp8_row_maxabs, activation_policy="AllowA8"
            )
            if name.endswith("_hc/down"):
                recipe.separate(name)
        elif name.endswith("_hc/inject"):
            recipe.separate(name)
        elif "/moe/shared/" in name:
            recipe.assign(
                name, format=FP8, method=fp8_row_maxabs, activation_policy="AllowA8"
            )
        elif name.endswith(("/fc_embedding", "/fc_hidden")):
            recipe.assign(
                name, format=FP8, method=fp8_row_maxabs, activation_policy="AllowA8"
            )

    # Pack MoE BF16 (router, shared_score) and FP8 (shared/gate, shared/up) cleanly per layer.
    moe_prefixes = [f"text/layers/{l}/moe/" for l in range(num_layers)]
    if "mtp" in model.components:
        moe_prefixes.append("mtp/layers/0/moe/")
    for prefix in moe_prefixes:
        if prefix + "router" in model.parameters and prefix + "shared_score" in model.parameters:
            recipe.group((prefix + "router", prefix + "shared_score"))
        if prefix + "shared/gate" in model.parameters and prefix + "shared/up" in model.parameters:
            recipe.group((prefix + "shared/gate", prefix + "shared/up"))

    # 3. Row-scaled FP8 (FP32 row scale) for GDN & QSA mixers, INCLUDING QSA index_q/k.
    #    GDN a_projection & b_projection remain precision-critical BF16.
    mixer_roles = (
        "/gdn/query",
        "/gdn/key",
        "/gdn/value",
        "/gdn/z",
        "/gdn/output",
        "/attention/query",
        "/attention/output_gate",
        "/attention/key",
        "/attention/value",
        "/attention/index_query",
        "/attention/index_key",
        "/attention/output",
    )
    mixer_names = [
        name
        for name, parameter in model.parameters.items()
        if name.startswith(("text/layers/", "mtp/layers/"))
        and parameter.projection
        and name.endswith(mixer_roles)
    ]
    if mixer_names:
        recipe.assign(
            mixer_names,
            format=FP8_FP32,
            method=fp8_row_maxabs,
            activation_policy="AllowA8",
        )
    for name in mixer_names:
        if not name.endswith("/attention/query"):
            continue
        root = name.removesuffix("query")
        if root.startswith(("text/", "mtp/")):
            # Pack QSA (query, output_gate, key, value) and FP8 (index_query, index_key).
            for roles in (
                ("query", "output_gate", "key", "value"),
                ("index_query", "index_key"),
            ):
                params = [model.parameters[root + part] for part in roles]
                recipe.parent(
                    [(p.name, 0, prod(p.shape), p.source) for p in params],
                    shape=(sum(p.shape[0] for p in params), params[0].shape[1]),
                    format=FP8_FP32,
                    method=fp8_row_maxabs,
                )

    # 4. Batched NVFP4 routed experts (AllowA4) with offline W4A4 activation calibration.
    cal_path = None
    if sources is not None:
        if hasattr(sources, "path") and "calibration" in sources:
            cal_path = sources.path("calibration")
        elif isinstance(sources, dict) and "calibration" in sources:
            cal_path = sources["calibration"]

    has_mtp = "mtp" in model.components
    text_div_bytes = None
    mtp_div_bytes = None
    if cal_path is not None:
        text_div_bytes, mtp_div_bytes, cal_meta = load_qwen4_expert_divisors(
            cal_path, num_layers, include_mtp=has_mtp
        )
        recipe.auxiliary_tensor(
            "expert_activation_divisors",
            AuxiliaryValue("fp32", (num_layers, 2), text_div_bytes),
        )
        if mtp_div_bytes is not None:
            recipe.auxiliary_tensor(
                "mtp_expert_activation_divisors",
                AuxiliaryValue("fp32", (1, 2), mtp_div_bytes),
            )
        recipe.provenance["expert_activation_calibration"] = cal_meta
    else:
        recipe.provenance["expert_activation_calibration"] = "uncalibrated_unit_divisor"

    width = i * h
    expert_roots = [f"text/layers/{l}/moe/experts/" for l in range(num_layers)]
    if has_mtp:
        expert_roots.append("mtp/layers/0/moe/experts/")

    for root in expert_roots:
        gate_up, down = [], []
        for expert in range(e):
            first, last = expert * width, (expert + 1) * width
            for part in ("gate", "up", "down"):
                name = root + part
                source = model.parameters[name].source
                shape = (h, i) if part == "down" else (i, h)
                fragment = LogicalSource(
                    shape,
                    source.label + f"/expert/{expert}",
                    lambda a, b, parent=source, origin=first: parent.values(
                        origin + a, origin + b
                    ),
                )
                (down if part == "down" else gate_up).append((name, first, last, fragment))
        is_text = root.startswith("text/")
        layer_idx = int(root.split("/")[2]) if is_text else 0
        for order_idx, (parts, shape) in enumerate(((gate_up, (e, 2 * i, h)), (down, (e, h, i)))):
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4",
                method=nvfp4_batched_maxabs,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer_idx, order_idx) if is_text else (2, 1, order_idx),
            )
        for part in ("gate", "up", "down"):
            name = root + part
            role_idx = int(part == "down")
            if is_text and text_div_bytes is not None:
                aux = AuxiliaryReference(
                    "expert_activation_divisors",
                    2 * layer_idx + role_idx,
                    2 * layer_idx + role_idx + 1,
                )
            elif not is_text and mtp_div_bytes is not None:
                aux = AuxiliaryReference(
                    "mtp_expert_activation_divisors", role_idx, role_idx + 1
                )
            else:
                aux = AuxiliaryValue.activation_scale(1.0)
            for input_name in model.parameters[name].inputs:
                recipe.use(
                    name,
                    input_name,
                    activation_policy="AllowA4",
                    auxiliaries={"activation_input_divisor": aux},
                )

    # 5. Resident Device Paged NF4 PLE for 96 GB RTX PRO 6000.
    qwen4_allocation(model, recipe, ple=NF4)

    # 6. Share FP8 vocabulary with MTP when present.
    if has_mtp:
        recipe.share("mtp/token_embedding", "text/token_embedding")
        recipe.share("mtp/output_head", "text/output_head")


# GSQ-RCO sensitivity partitions for Qwen4-35B-A3B (40 layers: 30 GDN, 10 QSA at l % 4 == 3).
_QWEN4_RCO_BALANCED_FP8_MOE_LAYERS = frozenset(
    {15, 16, 19, 20, 21, 24, 25, 27, 29, 30, 32, 33, 35, 36, 38, 39}
)
_QWEN4_RCO_BALANCED_NVFP4_A16_LAYERS = frozenset({7, 10, 17, 23, 26, 31, 34, 37})
_QWEN4_RCO_BALANCED_QSA_QGKV_BF16_LAYERS = frozenset({11, 15, 19, 23})
_QWEN4_RCO_BALANCED_QSA_OUT_BF16_LAYERS = frozenset({3, 7, 11, 15, 19, 23})
_QWEN4_RCO_BALANCED_GDN_IN_Q8_LAYERS = frozenset(
    {5, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 28}
)
_QWEN4_RCO_BALANCED_GDN_OUT_BF16_LAYERS = frozenset({9, 12, 14, 16, 17, 22, 24, 25, 37})
_QWEN4_RCO_BALANCED_GDN_OUT_Q8_LAYERS = frozenset(
    {0, 5, 6, 13, 18, 20, 21, 26, 29, 36, 38}
)

_QWEN4_RCO_QUALITY_FP8_MOE_LAYERS = frozenset(
    {
        7, 10, 15, 16, 17, 19, 20, 21, 23, 24, 25, 26,
        27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    }
)

_QWEN4_RCO_ASYM_Q4_Q6_MOE_LAYERS = frozenset(
    {8, 10, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26, 29, 30, 31, 32, 33, 35, 39}
)
_QWEN4_RCO_ASYM_QSA_QGKV_BF16_LAYERS = frozenset({15, 19, 23})
_QWEN4_RCO_ASYM_QSA_OUT_BF16_LAYERS = frozenset({3, 11, 15, 19, 23})
_QWEN4_RCO_ASYM_GDN_IN_Q8_LAYERS = frozenset({12, 14, 16, 17, 18, 21, 22, 24, 25})
_QWEN4_RCO_ASYM_GDN_OUT_BF16_LAYERS = frozenset({9, 14, 16, 22, 24, 25})


def _qwen4_35b_a3b_rco(
    model,
    recipe,
    sources,
    *,
    mapping: str,
    moe_mode_for_layer,
    mtp_moe_mode: str,
    qsa_qgkv_bf16_layers,
    qsa_out_bf16_layers,
    gdn_in_q8_layers,
    gdn_out_bf16_layers,
    gdn_out_q8_layers,
    mtp_bf16_dense: bool,
):
    """Shared builder for GSQ-RCO-guided Blackwell mixed-precision Qwen4-35B-A3B recipes."""
    _require_qwen4(model, moe=True)
    cfg = model.config
    num_layers = cfg["num_hidden_layers"]
    layer_types = cfg["layer_types"]
    e, h, i = (
        cfg["num_experts"],
        cfg["hidden_size"],
        cfg["moe_intermediate_size"],
    )
    has_mtp = "mtp" in model.components

    recipe.provenance.update(
        mapping=mapping,
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        nvfp4_matrix_divisor="per-expert RN_FP32(2688 / amax), 1 for a zero matrix",
        nvfp4_batched_method="nvfp4_batched_mse",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )

    _optional(model, recipe, drafts=False)
    recipe.place("text/*", (0,))
    for component, order in (("vision", (1, 0)), ("mtp", (2, 0))):
        if component in model.components:
            recipe.place(component + "/*", order)
    _qwen4_dflash2(model, recipe)

    # 1. Precision spine: BF16 token_embedding (exact input, zero decode BW cost) and
    #    FP8_E4M3FN_ROW_BF16 output_head (preserves DFlash2 ProposalHead::Optimized shortlist
    #    and MTP linear_topk while halving lm_head decode bandwidth).
    recipe.assign(
        "text/output_head",
        format=FP8,
        method=fp8_row_maxabs,
        activation_policy="AllowA8",
    )

    # 2. Hyper-Connections: keep text/final_hc and mtp/final_hc in BF16 (exact final combine);
    #    quantize the 80 text layer HCs (and optionally MTP layer HCs/fc) to FP8_E4M3FN_ROW_BF16
    #    so fused hc_combine_norm_mix stays active while HC inject weights remain BF16.
    hc_layer_prefixes = [f"text/layers/{layer}/" for layer in range(num_layers)]
    if has_mtp and not mtp_bf16_dense:
        hc_layer_prefixes.append("mtp/layers/0/")
        for dense_name in ("mtp/fc_embedding", "mtp/fc_hidden"):
            if dense_name in model.parameters:
                recipe.assign(
                    dense_name,
                    format=FP8,
                    method=fp8_row_maxabs,
                    activation_policy="AllowA8",
                )
    for prefix in hc_layer_prefixes:
        for block in ("attention_hc/", "moe_hc/"):
            root = prefix + block
            recipe.assign(
                (root + "down", root + "up"),
                format=FP8,
                method=fp8_row_maxabs,
                activation_policy="AllowA8",
            )
            recipe.separate((root + "down", root + "inject"))

    # 3. Per-layer dense mixers (GDN & QSA).
    #    GDN input (12288x2048) supports Q8_G32_FP16 or FP8_E4M3FN_ROW_FP32 (no BF16 kernel).
    #    Main QSA always uses PackedQsaProjectionProfile: (query, output_gate, key, value)
    #    [9216x2048] + separate (index_query, index_key) [640x2048] in BF16.
    def _pack_qsa_layer(root: str, *, qgkv_bf16: bool, out_bf16: bool):
        qgkv_fmt = "bf16" if qgkv_bf16 else FP8_FP32
        qgkv_method = cast_direct if qgkv_bf16 else fp8_row_maxabs
        qgkv_policy = "A16Only" if qgkv_bf16 else "AllowA8"
        for roles, stored, method, policy in (
            (("query", "output_gate", "key", "value"), qgkv_fmt, qgkv_method, qgkv_policy),
            (("index_query", "index_key"), "bf16", cast_direct, "A16Only"),
        ):
            params = [model.parameters[root + part] for part in roles]
            recipe.parent(
                [(p.name, 0, prod(p.shape), p.source) for p in params],
                shape=(sum(p.shape[0] for p in params), params[0].shape[1]),
                format=stored,
                method=method,
            )
            for p in params:
                for inp in p.inputs:
                    recipe.use(p.name, inp, activation_policy=policy)
        out_name = root + "output"
        if not out_bf16:
            recipe.assign(
                out_name,
                format=FP8_FP32,
                method=fp8_row_maxabs,
                activation_policy="AllowA8",
            )

    for layer, kind in enumerate(layer_types):
        prefix = f"text/layers/{layer}/"
        if kind == "linear_attention":
            gdn_in = tuple(prefix + "gdn/" + r for r in ("query", "key", "value", "z"))
            if layer in gdn_in_q8_layers:
                recipe.assign(gdn_in, format=Q8, method=grouped_mse, activation_policy="A16Only")
            else:
                recipe.assign(
                    gdn_in,
                    format=FP8_FP32,
                    method=fp8_row_maxabs,
                    activation_policy="AllowA8",
                )
            gdn_out = prefix + "gdn/output"
            if layer in gdn_out_bf16_layers:
                pass
            elif layer in gdn_out_q8_layers:
                recipe.assign(gdn_out, format=Q8, method=grouped_mse, activation_policy="A16Only")
            else:
                recipe.assign(
                    gdn_out,
                    format=FP8_FP32,
                    method=fp8_row_maxabs,
                    activation_policy="AllowA8",
                )
        else:
            _pack_qsa_layer(
                prefix + "attention/",
                qgkv_bf16=layer in qsa_qgkv_bf16_layers,
                out_bf16=layer in qsa_out_bf16_layers,
            )

    if has_mtp and not mtp_bf16_dense:
        _pack_qsa_layer("mtp/layers/0/attention/", qgkv_bf16=False, out_bf16=False)

    # 4. Per-layer MoE routed + coupled shared experts.
    #    - fp8_block128: FP8_E4M3FN_BLOCK128X128_BF16 (AllowA8) + mandatory BF16 shared.
    #    - nvfp4_a16:    NVFP4 nvfp4_batched_mse (A16Only) + BF16 shared.
    #    - nvfp4_a4:     NVFP4 nvfp4_batched_mse (AllowA4) + BF16 shared.
    #    - q4_q6:        Q4_G64_FP16 gate/up + Q6_G64_FP16 down (grouped_mse, A16Only)
    #                    + mandatory Q8_G32_FP16 shared.
    layer_modes = [moe_mode_for_layer(layer) for layer in range(num_layers)]
    any_text_a4 = any(mode == "nvfp4_a4" for mode in layer_modes)
    any_mtp_a4 = has_mtp and mtp_moe_mode == "nvfp4_a4"

    cal_path = None
    if (any_text_a4 or any_mtp_a4) and sources is not None:
        if hasattr(sources, "path") and "calibration" in sources:
            cal_path = sources.path("calibration")
        elif isinstance(sources, dict) and "calibration" in sources:
            cal_path = sources["calibration"]

    text_div_bytes = None
    mtp_div_bytes = None
    if cal_path is not None:
        text_div_bytes, mtp_div_bytes, cal_meta = load_qwen4_expert_divisors(
            cal_path, num_layers, include_mtp=has_mtp
        )
        if any_text_a4:
            recipe.auxiliary_tensor(
                "expert_activation_divisors",
                AuxiliaryValue("fp32", (num_layers, 2), text_div_bytes),
            )
        if any_mtp_a4 and mtp_div_bytes is not None:
            recipe.auxiliary_tensor(
                "mtp_expert_activation_divisors",
                AuxiliaryValue("fp32", (1, 2), mtp_div_bytes),
            )
        recipe.provenance["expert_activation_calibration"] = cal_meta
    elif any_text_a4 or any_mtp_a4:
        recipe.provenance["expert_activation_calibration"] = "uncalibrated_unit_divisor"
    else:
        recipe.provenance["expert_activation_calibration"] = "not_required_a16_fp8"

    width = i * h
    moe_entries = [
        (f"text/layers/{layer}/moe/", True, layer, layer_modes[layer])
        for layer in range(num_layers)
    ]
    if has_mtp:
        moe_entries.append(("mtp/layers/0/moe/", False, 0, mtp_moe_mode))

    for moe_prefix, is_text, layer_idx, mode in moe_entries:
        if mode not in ("fp8_block128", "nvfp4_a16", "nvfp4_a4", "q4_q6"):
            raise ValueError(f"{moe_prefix}: unsupported RCO MoE mode {mode!r}")

        # Always keep BF16 (router, shared_score) and (shared/gate, shared/up) cleanly packed.
        if moe_prefix + "router" in model.parameters and moe_prefix + "shared_score" in model.parameters:
            recipe.group((moe_prefix + "router", moe_prefix + "shared_score"))
        if mode == "q4_q6":
            for role in ("shared/gate", "shared/up", "shared/down"):
                recipe.assign(
                    moe_prefix + role,
                    format=Q8,
                    method=grouped_mse,
                    activation_policy="A16Only",
                )
        if moe_prefix + "shared/gate" in model.parameters and moe_prefix + "shared/up" in model.parameters:
            recipe.group((moe_prefix + "shared/gate", moe_prefix + "shared/up"))

        root = moe_prefix + "experts/"
        gate_up, down = [], []
        for expert in range(e):
            first, last = expert * width, (expert + 1) * width
            for part in ("gate", "up", "down"):
                name = root + part
                source = model.parameters[name].source
                shape = (h, i) if part == "down" else (i, h)
                fragment = LogicalSource(
                    shape,
                    source.label + f"/expert/{expert}",
                    lambda a, b, parent=source, origin=first: parent.values(
                        origin + a, origin + b
                    ),
                )
                (down if part == "down" else gate_up).append((name, first, last, fragment))

        order_prefix = (3, layer_idx) if is_text else (2, 1)
        if mode == "fp8_block128":
            for order_idx, (parts, shape) in enumerate(
                ((gate_up, (e, 2 * i, h)), (down, (e, h, i)))
            ):
                recipe.parent(
                    parts,
                    shape=shape,
                    format=FP8_BLOCK128,
                    method=fp8_block_maxabs,
                    order=(*order_prefix, order_idx),
                )
            for part in ("gate", "up", "down"):
                name = root + part
                for inp in model.parameters[name].inputs:
                    recipe.use(name, inp, activation_policy="AllowA8")
        elif mode in ("nvfp4_a16", "nvfp4_a4"):
            for order_idx, (parts, shape) in enumerate(
                ((gate_up, (e, 2 * i, h)), (down, (e, h, i)))
            ):
                recipe.parent(
                    parts,
                    shape=shape,
                    format="nvfp4",
                    method=nvfp4_batched_mse,
                    layout="batched_block_scale_k16_m128x4_v1",
                    order=(*order_prefix, order_idx),
                )
            policy = "AllowA4" if mode == "nvfp4_a4" else "A16Only"
            for part in ("gate", "up", "down"):
                name = root + part
                aux_dict = None
                if mode == "nvfp4_a4":
                    role_idx = int(part == "down")
                    if is_text and text_div_bytes is not None:
                        aux = AuxiliaryReference(
                            "expert_activation_divisors",
                            2 * layer_idx + role_idx,
                            2 * layer_idx + role_idx + 1,
                        )
                    elif not is_text and mtp_div_bytes is not None:
                        aux = AuxiliaryReference(
                            "mtp_expert_activation_divisors", role_idx, role_idx + 1
                        )
                    else:
                        aux = AuxiliaryValue.activation_scale(1.0)
                    aux_dict = {"activation_input_divisor": aux}
                for inp in model.parameters[name].inputs:
                    recipe.use(name, inp, activation_policy=policy, auxiliaries=aux_dict)
        else:
            # Asymmetric Q4_G64 gate/up + Q6_G64 down (RowSplit rank-2 banks via grouped_mse).
            for order_idx, (parts, shape, fmt) in enumerate(
                ((gate_up, (e * 2 * i, h), Q4), (down, (e * h, i), Q6))
            ):
                recipe.parent(
                    parts,
                    shape=shape,
                    format=fmt,
                    method=grouped_mse,
                    layout="row_split_k128_v1",
                    order=(*order_prefix, order_idx),
                )
            for part in ("gate", "up", "down"):
                name = root + part
                for inp in model.parameters[name].inputs:
                    recipe.use(name, inp, activation_policy="A16Only")

    # 5. Paged NF4 PLE (Device resident on 96 GB PRO 6000; Host RAM / Disk on 32 GB RTX 5090).
    qwen4_allocation(model, recipe, ple=NF4)

    # 6. Share vocabulary with MTP when present.
    if has_mtp:
        recipe.share("mtp/token_embedding", "text/token_embedding")
        recipe.share("mtp/output_head", "text/output_head")


def qwen4_35b_a3b_pro6000_rco_balanced(model, recipe, sources):
    """Qwen4-35B-A3B PRO 6000 RCO-Balanced mixed precision (~37.3 GiB incl. Device NF4 PLE).

    GSQ-RCO sensitivity-guided speed/quality sweet spot for 96 GB RTX PRO 6000:
      - Routed MoE: Top-16 hottest layers in FP8_E4M3FN_BLOCK128X128_BF16 (AllowA8),
        next-8 warm layers in NVFP4 MSE (A16Only), bottom-16 cool layers in NVFP4 MSE
        (AllowA4; optional --source calibration=PATH, else unit 1.0 divisor).
      - Shared experts: BF16 on all 40 layers (required on FP8 layers, exact spine on NVFP4).
      - Dense mixers: all 10 QSA indexers BF16; Top-4 QSA qgkv & Top-6 QSA out BF16;
        Top-14 GDN in Q8_G32_FP16; Top-9 GDN out BF16 & next-11 Q8_G32_FP16; rest FP8_ROW_FP32.
      - Spine: BF16 token_embedding & final_hc; FP8_E4M3FN_ROW_BF16 output_head (preserves
        DFlash2 ProposalHead::Optimized shortlist) and 80 layer HCs (retains fused HC mix).
      - Quantized Vision (Q4/Q5/Q6/Q8), paged NF4 PLE, optional MTP & DFlash2.
    """
    def _moe_mode(layer: int) -> str:
        if layer in _QWEN4_RCO_BALANCED_FP8_MOE_LAYERS:
            return "fp8_block128"
        if layer in _QWEN4_RCO_BALANCED_NVFP4_A16_LAYERS:
            return "nvfp4_a16"
        return "nvfp4_a4"

    _qwen4_35b_a3b_rco(
        model,
        recipe,
        sources,
        mapping="qwen4_pro6000_rco_balanced_v1",
        moe_mode_for_layer=_moe_mode,
        mtp_moe_mode="nvfp4_a4",
        qsa_qgkv_bf16_layers=_QWEN4_RCO_BALANCED_QSA_QGKV_BF16_LAYERS,
        qsa_out_bf16_layers=_QWEN4_RCO_BALANCED_QSA_OUT_BF16_LAYERS,
        gdn_in_q8_layers=_QWEN4_RCO_BALANCED_GDN_IN_Q8_LAYERS,
        gdn_out_bf16_layers=_QWEN4_RCO_BALANCED_GDN_OUT_BF16_LAYERS,
        gdn_out_q8_layers=_QWEN4_RCO_BALANCED_GDN_OUT_Q8_LAYERS,
        mtp_bf16_dense=False,
    )


def qwen4_35b_a3b_pro6000_rco_quality(model, recipe, sources):
    """Qwen4-35B-A3B PRO 6000 RCO-Quality mixed precision (~40.6 GiB incl. Device NF4 PLE).

    Maximum quality on 96 GB RTX PRO 6000 with zero W4A4 activation quantization:
      - Routed MoE: Top-24 RCO-sensitive layers (Tier 1 + Tier 2) + MTP in
        FP8_E4M3FN_BLOCK128X128_BF16 (AllowA8); bottom-16 cool layers (Tier 3) in NVFP4 MSE
        (A16Only, exact FP32/BF16 intermediates, no activation calibration required).
      - Shared experts: BF16 on all 40 layers + MTP.
      - Dense mixers: all 30 GDN in Q8_G32_FP16; all 30 GDN out and all 10 QSA qgkv/index/out
        in BF16.
      - Spine: BF16 token_embedding & final_hc; FP8_E4M3FN_ROW_BF16 output_head & 80 layer HCs
        (trade-off: retains DFlash2 ProposalHead::Optimized shortlist and MTP linear_topk while
        saving ~0.85 GB/tok decode traffic vs BF16 head/HCs; RCO itself quantizes lm_head to Q6_K).
      - Quantized Vision (Q4/Q5/Q6/Q8), paged NF4 PLE, optional MTP & DFlash2.
    """
    all_layers = frozenset(range(model.config["num_hidden_layers"]))

    def _moe_mode(layer: int) -> str:
        return "fp8_block128" if layer in _QWEN4_RCO_QUALITY_FP8_MOE_LAYERS else "nvfp4_a16"

    _qwen4_35b_a3b_rco(
        model,
        recipe,
        sources,
        mapping="qwen4_pro6000_rco_quality_v1",
        moe_mode_for_layer=_moe_mode,
        mtp_moe_mode="fp8_block128",
        qsa_qgkv_bf16_layers=all_layers,
        qsa_out_bf16_layers=all_layers,
        gdn_in_q8_layers=all_layers,
        gdn_out_bf16_layers=all_layers,
        gdn_out_q8_layers=frozenset(),
        mtp_bf16_dense=True,
    )


def qwen4_35b_a3b_rtx5090_rco_asym(model, recipe, sources):
    """Qwen4-35B-A3B RTX 5090 RCO-Asymmetric mixed precision (~21.8 GiB non-PLE; Host/Disk PLE).

    Best quality-per-GiB for 32 GB RTX 5090 / RTX PRO 4500 using native asymmetric Q4/Q6 MoE:
      - Routed MoE: Top-20 down-sensitive layers in Q4_G64_FP16 gate/up + Q6_G64_FP16 down
        (grouped_mse, A16Only) with mandatory Q8_G32_FP16 shared experts; remaining 20 layers
        + MTP in NVFP4 MSE (AllowA4; optional --source calibration=PATH, else unit 1.0 divisor)
        with BF16 shared experts. Preserves CPU expert offload across all 40 layers.
      - Dense mixers: all 10 QSA indexers BF16; Top-3 QSA qgkv & Top-5 QSA out BF16;
        Top-9 GDN in Q8_G32_FP16; Top-6 GDN out BF16; rest FP8_ROW_FP32.
      - Spine: BF16 token_embedding & final_hc; FP8_E4M3FN_ROW_BF16 output_head (preserves
        DFlash2 ProposalHead::Optimized shortlist) and 80 layer HCs.
      - Quantized Vision (Q4/Q5/Q6/Q8), paged NF4 PLE (Host RAM or Disk -> 0 GiB PLE VRAM),
        optional MTP & DFlash2.
    """
    def _moe_mode(layer: int) -> str:
        return "q4_q6" if layer in _QWEN4_RCO_ASYM_Q4_Q6_MOE_LAYERS else "nvfp4_a4"

    _qwen4_35b_a3b_rco(
        model,
        recipe,
        sources,
        mapping="qwen4_rtx5090_rco_asym_v1",
        moe_mode_for_layer=_moe_mode,
        mtp_moe_mode="nvfp4_a4",
        qsa_qgkv_bf16_layers=_QWEN4_RCO_ASYM_QSA_QGKV_BF16_LAYERS,
        qsa_out_bf16_layers=_QWEN4_RCO_ASYM_QSA_OUT_BF16_LAYERS,
        gdn_in_q8_layers=_QWEN4_RCO_ASYM_GDN_IN_Q8_LAYERS,
        gdn_out_bf16_layers=_QWEN4_RCO_ASYM_GDN_OUT_BF16_LAYERS,
        gdn_out_q8_layers=frozenset(),
        mtp_bf16_dense=False,
    )


def _glm_dflash2(model, recipe):
    if "dflash2" not in model.components:
        return
    for role in ("token_embedding", "output_head"):
        recipe.share("dflash2/" + role, "text/" + role)
    recipe.place("dflash2/*", (2, 2))
    config = model.components["dflash2"]["config"]
    for layer in range(config["num_hidden_layers"]):
        prefix = f"dflash2/layers/{layer}/attention/"
        recipe.group(tuple(prefix + role for role in ("key", "value", "query")))
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


def glm5next(model, recipe, sources):
    """NVIDIA Main NVFP4, Q8 projections/shared FFN and block-FP8 MTP experts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next requires GLM5Next mathematics")
    cfg = model.config
    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    recipe.provenance.update(
        mapping="glm5next",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        convolution_order="tap_then_qkv_channels",
        mla_prepare_order="latent_index_key_pool_gate_query_a_index_weight",
        mla_factor_order="head_channel_latent",
    )
    for name, parameter in model.parameters.items():
        if name.startswith("text/") and "/mlp/" in name and parameter.projection:
            recipe.assign(
                name, format="nvfp4", method=import_encoded, activation_policy="AllowA4"
            )
        elif name.startswith(("text/", "mtp/")) and (
            name.endswith(
                (
                    "/kda/query",
                    "/kda/key",
                    "/kda/value",
                    "/kda/output",
                    "/attention/output",
                )
            )
            or "/moe/shared/" in name
        ):
            _assign(recipe, name, Q8)
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    nvidia = ModelOptNvfp4(sources["base"])
    for layer, kind in enumerate(cfg["mlp_layer_types"]):
        if kind != "dense":
            continue
        prefix = f"model.language_model.layers.{layer}.mlp."
        if nvidia.scales(prefix + "gate_proj") != nvidia.scales(prefix + "up_proj"):
            raise ValueError(f"layer {layer}: dense gate/up multipliers differ")
    controls = []
    layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    width = h * intermediate
    for ordinal, layer in enumerate(layers):
        p = f"text/layers/{layer}/moe/experts/"
        gate_up_parts, down_parts = [], []
        layer_inputs = None
        for expert in range(experts):
            refs, scalars = {}, {}
            for role in ("gate", "up", "down"):
                prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                refs[role] = nvidia.matrix(
                    prefix, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(prefix)
            if scalars["gate"] != scalars["up"]:
                raise ValueError(
                    f"layer {layer} expert {expert}: gate/up multipliers differ"
                )
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(f"layer {layer}: expert activation multipliers differ")
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    if layers:
        recipe.auxiliary_tensor(
            "expert_activation_divisors",
            AuxiliaryValue("fp32", (len(layers), 2), b"".join(controls)),
        )
        for ordinal, layer in enumerate(layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_divisor": AuxiliaryReference(
                            "expert_activation_divisors",
                            2 * ordinal + int(role == "down"),
                            2 * ordinal + int(role == "down") + 1,
                        )
                    },
                )
    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts, down_parts = [], []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = tensor_source(
                    sources["base"],
                    f"model.language_model.layers.{cfg['num_hidden_layers']}.mlp.experts.{expert}.{role}_proj.weight",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=fp8_block_maxabs,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name, model.parameters[name].inputs[0], activation_policy="AllowA8"
            )


def glm5next_fp4_local(model, recipe, sources):
    """Preserve native FP4-Local encodings and their calibrated activation contracts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next_fp4_local requires GLM5Next mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="glm5next",
        source_representation="modelopt_native",
        convolution_order="tap_then_qkv_channels",
    )
    for name, parameter in model.parameters.items():
        format = parameter.source.encoding()
        if format is None:
            continue
        if format not in ("nvfp4_mul", "mxfp8", "fp8_e4m3fn_block128x128_fp32"):
            raise ValueError(f"{name}: expected a native FP4-Local source")
        policy = "AllowA8" if format == "mxfp8" else "A16Only"
        if format == "nvfp4_mul" and name.startswith("text/"):
            policy = "AllowA4"
        recipe.assign(
            name, format=format, method=import_encoded, activation_policy=policy
        )
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component, order in (("vision", 1), ("mtp", 2)):
        if component in model.components:
            recipe.place(component + "/*", (order, 0))

    for layer, kind in enumerate(cfg["layer_types"]):
        if kind != "deepseek_sparse_attention":
            continue
        p = f"text/layers/{layer}/attention/"
        recipe.group(tuple(p + role for role in ("latent", "query_a")))
        recipe.group(
            tuple(p + role for role in ("index_key", "pool_gate", "index_weight"))
        )
        recipe.separate((p + "query_b", p + "index_query"))
    if "mtp" in model.components:
        p = "mtp/layers/0/attention/"
        recipe.group(
            tuple(
                p + role for role in ("latent", "index_key", "query_a", "index_weight")
            )
        )
        recipe.separate(p + "pool_gate")
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)

    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    main_layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    layers = [
        (f"text/layers/{layer}/moe/experts/", (3, layer), True) for layer in main_layers
    ]
    if "mtp" in model.components:
        layers.append(("mtp/layers/0/moe/experts/", (2, 1), False))
    controls = []
    for p, placement, calibrated in layers:
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(
                f"{p}: native expert bank must retain individual matrix sources"
            )
        gu, down, inputs = [], [], [[], []]
        for expert in range(experts):
            first, last = expert * intermediate * h, (expert + 1) * intermediate * h
            gate, up = matrices["gate"][expert], matrices["up"][expert]
            if gate.weight_scale() != up.weight_scale():
                raise ValueError(f"{p}{expert}: gate/up weight multipliers differ")
            for role in ("gate", "up"):
                gu.append((p + role, first, last, matrices[role][expert]))
            down.append((p + "down", first, last, matrices["down"][expert]))
            if calibrated:
                value = matrices["down"][expert]
                if any(source.activation_scale is None for source in (gate, up, value)):
                    raise ValueError(
                        f"{p}{expert}: missing native activation multiplier"
                    )
                if gate.activation_scale() != up.activation_scale():
                    raise ValueError(
                        f"{p}{expert}: gate/up activation multipliers differ"
                    )
                inputs[0].append(gate.activation_scale())
                inputs[1].append(value.activation_scale())
        if calibrated:
            controls.extend(inputs[0] + inputs[1])
        for parts, shape, order in (
            (gu, (experts, 2 * intermediate, h), 0),
            (down, (experts, h, intermediate), 1),
        ):
            native = parts[0][3].native_planes
            layout = (
                native.layout
                if native is not None
                else "batched_block_scale_k16_m128x4_v1"
            )
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4_mul",
                method=import_encoded,
                layout=layout,
                order=(*placement, order),
            )
    if main_layers:
        recipe.auxiliary_tensor(
            "expert_activation_multipliers",
            AuxiliaryValue("fp32", (len(main_layers), 2, experts), b"".join(controls)),
        )
        for ordinal, layer in enumerate(main_layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                begin = (2 * ordinal + int(role == "down")) * experts
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_multiplier": AuxiliaryReference(
                            "expert_activation_multipliers", begin, begin + experts
                        )
                    },
                )


def inkling2(model, recipe, sources):
    """Preserve native Inkling-2 BF16/NVFP4_MUL/MXFP8 representations and layouts."""
    if model.config["architectures"] != ["Inkling2ForCausalLM"]:
        raise ValueError("inkling2 requires Inkling2 mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="inkling2_v1",
        moe_w13_order="deinterleaved_gate_then_up",
        vocab_padding="truncated_64_aligned_zero_padded",
        dspark_fold="offline_fp64_unembed_hidden_out",
    )
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1, 0))
    if "dspark" in model.components:
        for role in ("token_embedding", "embed_norm", "output_head"):
            recipe.share("dspark/" + role, "text/" + role)
        recipe.place("dspark/*", (2, 0))

    h = cfg["hidden_size"]
    intermediate = cfg["intermediate_size"]
    experts = cfg["n_routed_experts"]
    width = h * intermediate
    for layer in range(cfg["num_hidden_layers"]):
        p = f"text/layers/{layer}/moe/experts/"
        gate_param = model.parameters[p + "gate"]
        fmt = gate_param.direct_format
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(f"{p}: expert bank must retain individual matrix sources")
        gu_parts, down_parts = [], []
        for expert in range(experts):
            first, last = expert * width, (expert + 1) * width
            for role in ("gate", "up"):
                gu_parts.append((p + role, first, last, matrices[role][expert]))
            down_parts.append((p + "down", first, last, matrices["down"][expert]))
        if fmt == "nvfp4_mul":
            method, layout, policy = (
                import_encoded,
                "batched_block_scale_k16_m128x4_v1",
                "A16Only",
            )
        elif fmt == "mxfp8":
            method, layout, policy = import_encoded, "row_group_scale_v1", "AllowA8"
        elif fmt == "bf16":
            method, layout, policy = cast_direct, "contiguous_le_v1", "A16Only"
        else:
            raise ValueError(f"{p}: unsupported expert format {fmt!r}")
        for parts, shape, order in (
            (gu_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format=fmt,
                method=method,
                layout=layout,
                order=(3, layer, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            for input_name in model.parameters[name].inputs:
                recipe.use(name, input_name, activation_policy=policy)


def _qwen4_35b_a3b_upstream(model, recipe, expert_policy):
    """Upstream 1-parent QSA + FP8_E4M3FN_ROW_BF16 mixers + NVFP4 experts + Q4 proposal."""
    cfg = model.config
    if cfg.get("architectures") not in (
        ["Qwen4MoeForCausalLM"],
        ["Qwen4ExpForCausalLM"],
    ):
        raise ValueError("qwen4_35b_a3b requires Qwen4MoE mathematics")
    recipe.provenance.update(
        mapping="qwen4_moe_v1",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        nvfp4_matrix_divisor="per-expert RN_FP32(2688 / amax), 1 for a zero matrix",
        qsa_input_order="key_value_index_key_query_output_gate_index_query",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    _optional(model, recipe, drafts=False)
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1,))
    if "mtp" in model.components:
        recipe.place("mtp/*", (2, 0))
    _qwen4_dflash2(model, recipe)
    for name, parameter in model.parameters.items():
        if name in ("text/token_embedding", "text/output_head"):
            recipe.assign(name, format=FP8, method=fp8_row_maxabs)
        elif name.endswith("_hc/inject"):
            recipe.separate(name)
        elif (
            name.startswith(("text/", "mtp/"))
            and parameter.projection
            and (
                name.endswith(("_hc/down", "_hc/up", "/fc_embedding", "/fc_hidden"))
                or any(
                    part in name for part in ("/attention/", "/gdn/", "/moe/shared/")
                )
            )
            and not name.endswith(("/gdn/a_projection", "/gdn/b_projection"))
        ):
            recipe.assign(
                name, format=FP8, method=fp8_row_maxabs, activation_policy="AllowA8"
            )
            if name.endswith("_hc/down"):
                recipe.separate(name)
    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)

    for component in ("text", "mtp"):
        if component not in model.components:
            continue
        layers = model.components[component]["config"]["num_hidden_layers"]
        for layer in range(layers):
            moe_prefix = f"{component}/layers/{layer}/moe/"
            if (
                moe_prefix + "router" in model.parameters
                and moe_prefix + "shared_score" in model.parameters
            ):
                recipe.group((moe_prefix + "router", moe_prefix + "shared_score"))
            if (
                moe_prefix + "shared/gate" in model.parameters
                and moe_prefix + "shared/up" in model.parameters
            ):
                recipe.group((moe_prefix + "shared/gate", moe_prefix + "shared/up"))
            qsa_prefix = f"{component}/layers/{layer}/attention/"
            if qsa_prefix + "query" in model.parameters:
                recipe.group(
                    tuple(
                        qsa_prefix + role
                        for role in (
                            "key",
                            "value",
                            "index_key",
                            "query",
                            "output_gate",
                            "index_query",
                        )
                    )
                )

    h, e, i = (
        cfg[key] for key in ("hidden_size", "num_experts", "moe_intermediate_size")
    )
    bank = dict(
        format="nvfp4",
        method=nvfp4_batched_mse,
        layout="batched_block_scale_k16_m128x4_v1",
    )
    for component in ("text", "mtp"):
        if component not in model.components:
            continue
        layers = model.components[component]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{component}/layers/{layer}/moe/experts/"
            gate, up, down = (prefix + role for role in ("gate", "up", "down"))
            sources = {
                name: model.parameters[name].source.reshape((e * i, h))
                for name in (gate, up)
            }
            gate_up_parts = []
            for expert in range(e):
                begin, end = expert * i, (expert + 1) * i
                for name in (gate, up):
                    source = select_rows(sources[name], ((begin, end),))
                    gate_up_parts.append((name, begin * h, end * h, source))
            order = (3, layer) if component == "text" else (2, 1, layer)
            recipe.parent(gate_up_parts, shape=(e, 2 * i, h), order=(*order, 0), **bank)
            recipe.parent(
                [(down, 0, e * h * i, model.parameters[down].source)],
                shape=(e, h, i),
                order=(*order, 1),
                **bank,
            )
            recipe.assign((gate, up, down), activation_policy=expert_policy)

    rows, width = cfg["ple_shard_shape"]
    for layer in cfg["ple_layer_ids"]:
        name = f"text/layers/{layer}/ple/table"
        source = model.parameters[name].source
        for shard in range(cfg["split_ngram_parts"]):
            begin, end = shard * rows, (shard + 1) * rows
            recipe.parent(
                [
                    (
                        name,
                        begin * width,
                        end * width,
                        select_rows(source, ((begin, end),)),
                    )
                ],
                shape=(rows, width),
                format=NF4,
                method=stored_scale_mse,
                layout="row_paged_g16_4k_v1",
                order=(4, layer, shard),
            )
    if "mtp" in model.components or "dflash2" in model.components:
        add_official_proposal(recipe)
        recipe.place("proposal/*", (2, 2))


def qwen4_35b_a3b(model, recipe, sources):
    """Qwen4-35B-A3B with calibrated A4 routed experts and 1-parent FP8 ROW_BF16 mixers."""
    _qwen4_35b_a3b_upstream(model, recipe, "AllowA4")


def qwen4_35b_a3b_a16(model, recipe, sources):
    """Qwen4-35B-A3B with uncalibrated A16 routed experts and 1-parent FP8 ROW_BF16 mixers."""
    _qwen4_35b_a3b_upstream(model, recipe, "A16Only")


RECIPES = {
    "muse_glimmer_1_5_30b": muse_glimmer,
    "muse_glimmer_1_5_30b_arc_b70": muse_glimmer_arc_b70,
    "lightonocr_3_0_8b": lightonocr_3_0_8b,
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b_orcarouter_nvfp4": qwen3_8_27b_orcarouter_nvfp4,
    "qwen3_8_27b_nvfp4full": qwen3_8_27b_nvfp4full,
    "qwen3_8_flash_next_mixed": qwen3_8_flash_next_mixed,
    "qwen4_35b_a3b": qwen4_35b_a3b,
    "qwen4_35b_a3b_a16": qwen4_35b_a3b_a16,
    "qwen4_35b_a3b_pro6000_fp8": qwen4_35b_a3b_pro6000_fp8,
    "qwen4_35b_a3b_pro6000_nvfp4": qwen4_35b_a3b_pro6000_nvfp4,
    "qwen4_35b_a3b_pro6000_turbo_nvfp4": qwen4_35b_a3b_pro6000_turbo_nvfp4,
    "qwen4_35b_a3b_pro6000_rco_balanced": qwen4_35b_a3b_pro6000_rco_balanced,
    "qwen4_35b_a3b_pro6000_rco_quality": qwen4_35b_a3b_pro6000_rco_quality,
    "qwen4_35b_a3b_rtx5090_nvfp4": qwen4_35b_a3b_rtx5090_nvfp4,
    "qwen4_35b_a3b_rtx5090_rco_asym": qwen4_35b_a3b_rtx5090_rco_asym,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen3_8_flash_next": qwen3_8_flash_next,
    "inkling2": inkling2,
}
