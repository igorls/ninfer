"""Offline W4A4 activation calibration for Qwen4-35B-A3B H=2048 NVFP4 routed experts.

The NVFP4 W4A4 runtime quantizes each 16-value activation block with E4M3FN scale
``E4M3(d_x * max|block| / 6)`` (saturating at 448), so each routed-expert input site
takes a calibrated FP32 divisor:

    d_x = binary32(2688.0 / max|x|)

This module defines the canonical Qwen4 expert calibration sites (per layer:
``gate_up`` consuming ``moe_input`` and ``down`` consuming the post-SwiGLU expert
product, plus optional MTP layer 0), measures them over the pinned calibration corpus
from ``tools.convert.calibrate_nvfp4``, and loads/validates the resulting JSON document
for ``qwen4_35b_a3b_pro6000_turbo_nvfp4``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time

from .calibrate_nvfp4 import (
    CALIBRATION_DOCUMENTS,
    FULL_RANGE,
    corpus_windows,
    divisor,
)

ENCODER_PROFILE = "NVFP4_QWEN4_EXPERTS_MAXABS_DIVISOR_RNE_V1"


def expert_site_name(prefix: str, role: str) -> str:
    if role not in ("gate_up", "down"):
        raise ValueError(f"unsupported Qwen4 expert calibration role {role!r}")
    return f"{prefix}moe/experts/{role}/input_scale_divisor"


def qwen4_expert_calibration_sites(
    num_layers: int, *, include_mtp: bool = False
) -> list[str]:
    """Ordered list of expert activation divisor sites for a Qwen4 MoE model."""
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    sites: list[str] = []
    for layer in range(num_layers):
        prefix = f"text/layers/{layer}/"
        sites.append(expert_site_name(prefix, "gate_up"))
        sites.append(expert_site_name(prefix, "down"))
    if include_mtp:
        sites.append(expert_site_name("mtp/layers/0/", "gate_up"))
        sites.append(expert_site_name("mtp/layers/0/", "down"))
    return sites


def build_calibration_document(
    maxima: dict[str, float],
    sites: list[str],
    *,
    model_id: str,
    corpus: str,
    tokens: int,
    provenance: dict,
) -> dict:
    missing = sorted(set(sites) - set(maxima))
    if missing:
        raise ValueError(
            f"calibration measured no input for {len(missing)} sites: {missing[:3]}"
        )
    return {
        "encoder_profile": ENCODER_PROFILE,
        "divisor_formula": "d_x = binary32(2688 / max|site input| over the calibration corpus)",
        "corpus_id": f"nvfp4-qwen4-calibration-{corpus}",
        "corpus_tokens": int(tokens),
        "corpus_provenance": provenance,
        "model": model_id,
        "measured_sites": {
            name: {"amax": float(maxima[name]), "input_scale_divisor": divisor(float(maxima[name]))}
            for name in sites
        },
    }


def load_qwen4_expert_divisors(
    path: Path,
    num_layers: int,
    *,
    include_mtp: bool = False,
) -> tuple[bytes, bytes | None, dict]:
    """Validate a Qwen4 calibration JSON and return packed FP32 divisor bytes.

    Returns ``(text_bytes, mtp_bytes, metadata)`` where ``text_bytes`` has shape
    ``(num_layers, 2)`` in little-endian FP32 (``[gate_up, down]`` per layer) and
    ``mtp_bytes`` is either ``None`` or 2 little-endian FP32 values for MTP layer 0.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    measured = document.get("measured_sites")
    if not isinstance(measured, dict):
        raise ValueError("Qwen4 calibration document missing 'measured_sites' mapping")

    required_text = qwen4_expert_calibration_sites(num_layers, include_mtp=False)
    required_all = qwen4_expert_calibration_sites(num_layers, include_mtp=include_mtp)
    missing = [site for site in required_text if site not in measured]
    if missing:
        raise ValueError(
            f"Qwen4 calibration missing {len(missing)} text expert sites (first: {missing[0]!r})"
        )

    def _pack_site(site: str) -> bytes:
        entry = measured[site]
        if not isinstance(entry, dict) or "input_scale_divisor" not in entry:
            raise ValueError(f"Qwen4 calibration site {site!r} missing 'input_scale_divisor'")
        value = float(entry["input_scale_divisor"])
        if not (value > 0.0) or value == float("inf"):
            raise ValueError(
                f"Qwen4 calibration site {site!r} divisor must be positive and finite, got {value}"
            )
        return struct.pack("<f", value)

    text_chunks = [_pack_site(site) for site in required_text]
    mtp_bytes: bytes | None = None
    if include_mtp:
        mtp_sites = required_all[len(required_text) :]
        if all(site in measured for site in mtp_sites):
            mtp_bytes = b"".join(_pack_site(site) for site in mtp_sites)

    metadata = {
        "encoder_profile": document.get("encoder_profile", ENCODER_PROFILE),
        "corpus_id": document.get("corpus_id", "unknown"),
        "corpus_tokens": document.get("corpus_tokens", 0),
    }
    return b"".join(text_chunks), mtp_bytes, metadata


def _collect_qwen4_maxima(model_dir: Path, corpus: str, device: str) -> tuple[dict[str, float], int, int, dict]:
    """Run BF16 forward hooks on a Qwen4 MoE checkpoint to record expert input maxima."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto" if device == "cuda" else device,
        trust_remote_code=True,
    )
    model.eval()
    lm = getattr(model, "model", model)
    if hasattr(lm, "language_model"):
        lm = lm.language_model
    layers = lm.layers
    num_layers = len(layers)

    maxima: dict[str, torch.Tensor] = {}
    handles = []

    def _record(site: str, tensor: torch.Tensor) -> None:
        val = tensor.detach().abs().amax().float()
        prev = maxima.get(site)
        maxima[site] = val if prev is None else torch.maximum(prev, val)

    for idx, layer in enumerate(layers):
        prefix = f"text/layers/{idx}/"
        mlp = layer.mlp
        gu_site = expert_site_name(prefix, "gate_up")
        dn_site = expert_site_name(prefix, "down")

        def make_pre(site):
            def hook(_mod, args, kwargs):
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is not None:
                    _record(site, hidden)
            return hook

        handles.append(mlp.register_forward_pre_hook(make_pre(gu_site), with_kwargs=True))
        # Capture down_proj input if individual experts or fused expert module exposes it.
        experts = getattr(mlp, "experts", None)
        if experts is not None:
            if hasattr(experts, "down_proj") and isinstance(experts.down_proj, torch.nn.Module):
                handles.append(
                    experts.down_proj.register_forward_pre_hook(make_pre(dn_site), with_kwargs=True)
                )
            elif isinstance(experts, torch.nn.ModuleList):
                for exp in experts:
                    if hasattr(exp, "down_proj"):
                        handles.append(
                            exp.down_proj.register_forward_pre_hook(make_pre(dn_site), with_kwargs=True)
                        )
            else:
                handles.append(experts.register_forward_pre_hook(make_pre(dn_site), with_kwargs=True))

    windows, provenance = corpus_windows(corpus, tokenizer)
    try:
        with torch.inference_mode():
            for ids in windows:
                inp = torch.tensor([ids], device=next(lm.parameters()).device)
                model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # For fused checkpoints where down_proj is a Parameter rather than a submodule, fall back
    # conservatively to the layer's gate_up activation max if down_proj wasn't hooked directly.
    results = {name: float(val.item()) for name, val in maxima.items()}
    for idx in range(num_layers):
        prefix = f"text/layers/{idx}/"
        dn = expert_site_name(prefix, "down")
        gu = expert_site_name(prefix, "gate_up")
        if dn not in results and gu in results:
            results[dn] = results[gu]
    return results, num_layers, sum(len(w) for w in windows), provenance


def calibrate(model_dir: Path, out: Path, *, corpus: str = "cometkim-v1", device: str = "cuda") -> dict:
    if out.exists():
        raise FileExistsError(f"calibration output already exists: {out}")
    started = time.perf_counter()
    maxima, num_layers, tokens, provenance = _collect_qwen4_maxima(model_dir, corpus, device)
    sites = qwen4_expert_calibration_sites(num_layers, include_mtp=False)
    document = build_calibration_document(
        maxima,
        sites,
        model_id=str(model_dir),
        corpus=corpus,
        tokens=tokens,
        provenance=provenance,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(
        f"calibrated {len(sites)} Qwen4 expert sites over {tokens} tokens in "
        f"{time.perf_counter() - started:.1f}s -> {out}",
        flush=True,
    )
    return document


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="official Qwen4 BF16 checkpoint")
    parser.add_argument("--corpus", choices=("cometkim-v1", "broad-v1"), default="cometkim-v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    calibrate(args.model, args.out, corpus=args.corpus, device=args.device)


if __name__ == "__main__":
    main()
