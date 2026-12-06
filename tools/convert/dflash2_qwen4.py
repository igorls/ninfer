"""Standalone converter & recipe helper for RadixArk/Qwen4-35B-A3B-Dflash2.

Supports both:
  1. Attaching a Causal DFlash2 companion into a combined Qwen4-35B-A3B v3 `.ninfer`
     Model + Recipe (Phase-3 integration into official_recipes.py / qwen4_exp.py).
  2. Emitting a standalone v3 `.ninfer` companion artifact directly from a
     RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint + target Qwen4 config.json:

       python -m tools.convert.dflash2_qwen4 \
           --dflash2-model /path/to/RadixArk-Qwen4-35B-A3B-Dflash2 \
           --target-config /path/to/Qwen4-35B-A3B/config.json \
           --quant q8 \
           --out qwen4_dflash2_companion.ninfer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from . import dflash
from .config import expect_value, positive_float, positive_integer, rope_parameters
from .methods import fp8_row_maxabs, grouped_absmax, grouped_mse
from .model import Model, Parameter
from .pipeline import convert
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource, tensor_source

Q8_FORMAT = "q8_g32_fp16"
FP8_FORMAT = "fp8_e4m3fn_row_bf16"
BF16_FORMAT = "bf16"

VALID_QUANT_MODES = ("q8", "fp8", "bf16")


def extract_target_text_config(raw_target: dict) -> dict:
    """Accept either a full Qwen4 config.json (with text_config) or a flat text config."""
    cfg = raw_target.get("text_config", raw_target)
    for required in ("hidden_size", "vocab_size", "num_hidden_layers"):
        if required not in cfg:
            raise ValueError(f"target config missing required field {required!r}")
    return cfg


def parse_dflash2_config(raw: dict, target: dict) -> dict:
    """Validate and normalize a Causal DFlash2 config.json against Qwen4 target geometry.

    Unlike legacy non-causal DFlash2 (dflash.py), RadixArk/Qwen4-35B-A3B-Dflash2 sets
    `is_causal = True` and may set `num_target_layers = None`.
    """
    target = extract_target_text_config(target)
    expect_value(raw, "architectures", ["DFlash2DraftModel"], "dflash2")
    expect_value(raw, "model_type", "qwen3", "dflash2")
    expect_value(raw, "hidden_act", "silu", "dflash2")
    expect_value(raw, "attention_bias", False, "dflash2")

    is_causal = raw.get("is_causal", False)
    if type(is_causal) is not bool:
        raise ValueError(f"dflash2.is_causal: expected boolean, got {is_causal!r}")

    expect_value(raw, "hidden_size", target["hidden_size"], "dflash2")
    expect_value(raw, "vocab_size", target["vocab_size"], "dflash2")
    if raw.get("num_target_layers") is not None:
        expect_value(raw, "num_target_layers", target["num_hidden_layers"], "dflash2")

    result: dict = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3"}
    if is_causal:
        result["is_causal"] = True

    for key in (
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_hidden_layers",
        "max_position_embeddings",
    ):
        result[key] = positive_integer(raw.get(key), f"dflash2.{key}")

    if (
        result["num_attention_heads"] % result["num_key_value_heads"]
        or result["head_dim"] % 2
    ):
        raise ValueError("dflash2: invalid attention geometry")

    result["rms_norm_eps"] = positive_float(
        raw.get("rms_norm_eps", 1e-6), "dflash2.rms_norm_eps"
    )
    rope = rope_parameters(raw, "dflash2")
    result["rope_parameters"] = {
        "rope_theta": positive_float(
            rope.get("rope_theta", raw.get("rope_theta", 10_000_000)),
            "dflash2.rope_theta",
        )
    }

    layers = raw.get("layer_types")
    if layers is None:
        enabled = raw.get("use_sliding_window", False)
        if type(enabled) is not bool:
            raise ValueError("dflash2.use_sliding_window must be boolean")
        threshold = raw.get("max_window_layers", 0)
        if type(threshold) is not int or threshold < 0:
            raise ValueError("dflash2.max_window_layers must be nonnegative")
        layers = [
            "sliding_attention" if enabled and i >= threshold else "full_attention"
            for i in range(result["num_hidden_layers"])
        ]
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(kind != "sliding_attention" for kind in layers)
    ):
        raise ValueError("dflash2: Qwen4 DFlash2 requires all layers to use sliding_attention")
    result["layer_types"] = list(layers)
    result["sliding_window"] = positive_integer(
        raw.get("sliding_window"), "dflash2.sliding_window"
    )

    draft = raw.get("dflash_config", {})
    taps = draft.get("target_layer_ids")
    if (
        not isinstance(taps, list)
        or not taps
        or any(
            type(i) is not int or not 0 <= i < target["num_hidden_layers"] - 1
            for i in taps
        )
        or len(set(taps)) != len(taps)
    ):
        raise ValueError(
            "dflash2: target_layer_ids must be unique indices with a following target layer"
        )

    mask = draft.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < target["vocab_size"]:
        raise ValueError("dflash2: mask_token_id outside target vocabulary")

    out_draft: dict = {
        "target_layer_ids": list(taps),
        "mask_token_id": mask,
    }
    if "block_size" in draft:
        out_draft["block_size"] = positive_integer(
            draft["block_size"], "dflash2.block_size"
        )

    for key in (
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
    ):
        val = draft.get(key, raw.get(key))
        out_draft[key] = positive_integer(val, f"dflash2.{key}")

    if target["hidden_size"] % out_draft["conv_group_size"]:
        raise ValueError("dflash2: hidden_size must be divisible by conv_group_size")
    if out_draft["conv_kernel_size"] != 2 or out_draft["conv_group_size"] != 16:
        raise ValueError("dflash2: Qwen4 native ops require conv_kernel_size=2, conv_group_size=16")
    if out_draft["selector_rank"] != 256 or out_draft["selector_top_k"] != 16:
        raise ValueError("dflash2: Qwen4 native ops require selector_rank=256, selector_top_k=16")

    for scope in (raw, draft):
        for key, expected in (
            ("sample_from_anchor", False),
            ("input_embedding_scale", 1.0),
            ("output_multiplier", 1.0),
        ):
            expect_value(scope, key, expected, "dflash2")
        if scope.get("final_logit_softcapping") not in (None, 0, 0.0):
            raise ValueError("dflash2: final_logit_softcapping must be disabled")

    result["dflash_config"] = out_draft
    return result


def expected_source_tensors(draft_cfg: dict, target_cfg: dict) -> dict[str, tuple[int, ...]]:
    """Return the complete map of expected safetensors names -> BF16 shapes."""
    target_cfg = extract_target_text_config(target_cfg)
    h = target_cfg["hidden_size"]
    v = target_cfg["vocab_size"]
    d = draft_cfg["head_dim"]
    q = draft_cfg["num_attention_heads"] * d
    kv = draft_cfg["num_key_value_heads"] * d
    inter = draft_cfg["intermediate_size"]
    dc = draft_cfg["dflash_config"]
    taps = dc["conv_kernel_size"]
    groups = h // dc["conv_group_size"]
    rank = dc["selector_rank"]

    expected: dict[str, tuple[int, ...]] = {
        "fc.weight": (h, len(dc["target_layer_ids"]) * h),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (rank, h),
        "candidate_selector.predecessor_codebook": (v, rank),
        "candidate_selector.successor_codebook": (v, rank),
    }
    for i in range(draft_cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        expected.update(
            {
                p + "input_layernorm.weight": (h,),
                p + "post_attention_layernorm.weight": (h,),
                p + "self_attn.q_proj.weight": (q, h),
                p + "self_attn.k_proj.weight": (kv, h),
                p + "self_attn.v_proj.weight": (kv, h),
                p + "self_attn.q_norm.weight": (d,),
                p + "self_attn.k_norm.weight": (d,),
                p + "self_attn.o_proj.weight": (h, q),
                p + "mlp.gate_proj.weight": (inter, h),
                p + "mlp.up_proj.weight": (inter, h),
                p + "mlp.down_proj.weight": (h, inter),
                p + "attention_conv.base_kernel": (2, taps, h),
                p + "attention_conv.kernel_projection.weight": (2 * taps * groups, h),
                p + "mlp_conv.base_kernel": (2, taps, h),
                p + "mlp_conv.kernel_projection.weight": (2 * taps * groups, h),
            }
        )
    return expected


def attach_dflash2_to_qwen4_model(
    model: Model,
    dflash2_store: SafetensorsSource,
    target_cfg: dict,
    *,
    share_main_vocab: bool = True,
) -> dict:
    """Attach the `dflash2` component and all logical parameters to a Qwen4 Model."""
    target_text = extract_target_text_config(target_cfg)
    draft_cfg = parse_dflash2_config(dflash2_store.config, target_text)
    model.components["dflash2"] = {"config": draft_cfg, "target": "text"}

    if share_main_vocab and "text/token_embedding" in model.parameters:
        for role, target_param in (
            ("token_embedding", "text/token_embedding"),
            ("output_head", "text/output_head"),
        ):
            original = model.parameters[target_param]
            model.add(
                Parameter(
                    "dflash2/" + role,
                    original.shape,
                    original.source,
                    inputs=("dflash2/final_hidden",) if role == "output_head" else (),
                    direct_format=original.direct_format,
                    residency="dflash2",
                )
            )

    consumed: set[str] = set()

    def add(name: str, source: SafetensorsSource, field: str, shape: Sequence[int], *, inputs=()):
        shape_tuple = tuple(shape)

        def factory(selected: SafetensorsSource, format: str | None = None):
            if format not in (None, "bf16"):
                raise ValueError(f"{name}: DFlash2 source representation is bf16")
            info = selected.describe(field)
            if info.shape != shape_tuple or info.dtype != "BF16":
                raise ValueError(
                    f"{field}: expected BF16 {shape_tuple}, got {info.dtype} {info.shape}"
                )
            return tensor_source(selected, field, shape_tuple)

        consumed.add(field)
        model.add(
            Parameter(
                name,
                shape_tuple,
                factory(source),
                source_factory=factory,
                inputs=tuple(inputs),
                residency="dflash2",
            )
        )

    dflash.add_draft(model, add, dflash2_store, draft_cfg, target_text, "dflash2")
    source_keys = set(dflash2_store.weight_map)
    if consumed != source_keys:
        raise ValueError(
            f"DFlash2 source coverage differs: missing {sorted(source_keys - consumed)}, "
            f"extra {sorted(consumed - source_keys)}"
        )
    return draft_cfg


def apply_dflash2_recipe(
    model: Model,
    recipe: Recipe,
    *,
    quant_mode: str = "q8",
    q8_method: str = "mse",
) -> None:
    """Assign quantization formats, sharing, and placement for Qwen4 DFlash2 parameters.

    quant_mode:
      - "q8"   : Q8_G32_FP16 projections + Q8_G32_FP16 codebooks + BF16 conv/selector/norms (~410 MiB)
      - "fp8"  : FP8_E4M3FN_ROW_BF16 projections + Q8_G32_FP16 codebooks + BF16 conv/selector/norms (~385 MiB)
      - "bf16" : BF16 reference precision everywhere

    q8_method:
      - "mse"    : Exact discrete FP16 MSE search (default, fast on CUDA)
      - "absmax" : Fast group absmax scaling (useful for CPU conversion/testing)
    """
    if quant_mode not in VALID_QUANT_MODES:
        raise ValueError(f"unsupported quant_mode {quant_mode!r}; expected one of {VALID_QUANT_MODES}")
    if q8_method == "mse":
        q8_fn = grouped_mse
    elif q8_method == "absmax":
        q8_fn = grouped_absmax
    else:
        raise ValueError(f"unsupported q8_method {q8_method!r}; expected 'mse' or 'absmax'")

    recipe.place("dflash2/*", (2, 3))

    bf16_suffixes = (
        "/attention/context_key",
        "/attention/context_value",
        "/attention_conv/kernel_projection",
        "/mlp_conv/kernel_projection",
        "/candidate_selector/hidden_projection",
    )
    codebook_names = (
        "dflash2/candidate_selector/predecessor_codebook",
        "dflash2/candidate_selector/successor_codebook",
    )

    for name, parameter in model.parameters.items():
        if not name.startswith("dflash2/"):
            continue
        if name in codebook_names:
            if quant_mode in ("q8", "fp8"):
                recipe.assign(name, format=Q8_FORMAT, method=q8_fn)
            continue
        if not parameter.projection:
            continue
        if name in ("dflash2/token_embedding", "dflash2/output_head") or name.endswith(
            bf16_suffixes
        ):
            continue
        if quant_mode == "q8":
            recipe.assign(name, format=Q8_FORMAT, method=q8_fn)
        elif quant_mode == "fp8":
            recipe.assign(name, format=FP8_FORMAT, method=fp8_row_maxabs)

    if "text/token_embedding" in model.parameters and "dflash2/token_embedding" in model.parameters:
        recipe.share("dflash2/token_embedding", "text/token_embedding")
    if "text/output_head" in model.parameters and "dflash2/output_head" in model.parameters:
        recipe.share("dflash2/output_head", "text/output_head")

    num_layers = model.components["dflash2"]["config"]["num_hidden_layers"]
    for layer in range(num_layers):
        prefix = f"dflash2/layers/{layer}/attention/"
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


def build_companion_model(
    dflash2_store: SafetensorsSource,
    target_config: dict,
) -> Model:
    """Build a standalone companion Model containing only the `dflash2` component."""
    target_text = extract_target_text_config(target_config)
    model = Model(
        components={
            "text": {
                "config": {
                    "hidden_size": target_text["hidden_size"],
                    "vocab_size": target_text["vocab_size"],
                    "num_hidden_layers": target_text["num_hidden_layers"],
                    "companion_stub": True,
                }
            }
        }
    )
    attach_dflash2_to_qwen4_model(
        model, dflash2_store, target_text, share_main_vocab=False
    )
    return model


def convert_dflash2_companion(
    dflash2_model_path: str | Path,
    target_config_path: str | Path,
    output_path: str | Path,
    *,
    quant_mode: str = "q8",
    q8_method: str = "mse",
    device: str = "cpu",
    name: str | None = None,
) -> dict:
    """Convert RadixArk/Qwen4-35B-A3B-Dflash2 into a standalone v3 `.ninfer` companion."""
    target_raw = json.loads(Path(target_config_path).read_text(encoding="utf-8"))
    store = SafetensorsSource(dflash2_model_path)
    model = build_companion_model(store, target_raw)
    recipe = Recipe(model)
    apply_dflash2_recipe(model, recipe, quant_mode=quant_mode, q8_method=q8_method)
    return convert(
        model,
        recipe,
        output_path,
        name=name or f"qwen4_dflash2_{quant_mode}",
        provenance={
            "source_dflash2": str(dflash2_model_path),
            "target_config": str(target_config_path),
            "quant_mode": quant_mode,
        },
        device=device,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert RadixArk/Qwen4-35B-A3B-Dflash2 to a v3 .ninfer companion artifact."
    )
    parser.add_argument(
        "--dflash2-model",
        required=True,
        help="Directory containing RadixArk/Qwen4-35B-A3B-Dflash2 config.json and safetensors.",
    )
    parser.add_argument(
        "--target-config",
        required=True,
        help="Path to target Qwen4-35B-A3B config.json.",
    )
    parser.add_argument(
        "--quant",
        choices=VALID_QUANT_MODES,
        default="q8",
        help="Weight quantization mode (default: q8).",
    )
    parser.add_argument(
        "--q8-method",
        choices=("mse", "absmax"),
        default="mse",
        help="Q8 quantization method (default: mse; use absmax for fast CPU runs).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device for quantization (default: cpu; use cuda on Colab G4).",
    )
    parser.add_argument("--name", default=None, help="Optional artifact metadata name.")
    parser.add_argument("--out", required=True, help="Destination .ninfer output path.")
    args = parser.parse_args(argv)

    report = convert_dflash2_companion(
        args.dflash2_model,
        args.target_config,
        args.out,
        quant_mode=args.quant,
        q8_method=args.q8_method,
        device=args.device,
        name=args.name,
    )
    print(json.dumps({"out": args.out, "objects": len(report.get("objects", []))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
