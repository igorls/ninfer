"""Graft updated Qwen4Exp MTP weights into an existing v3 `.ninfer` artifact.

Re-encodes only the objects owned exclusively by the `mtp` component from a Hugging Face
Safetensors checkpoint, preserving every non-MTP byte, the directory layout, and the
16-byte `artifact_id` (so `.ninfer-overlay` compatibility is unchanged).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import prod
from pathlib import Path
import shutil
import time

import torch

from tools.artifact.framing import PAYLOAD_ALIGNMENT
from tools.artifact.reader import Artifact
from tools.artifact.schema import (
    ArtifactError,
    TensorObject,
    TensorSpec,
    binding_parts,
)
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import _Coverage

from .methods import (
    AuxiliaryValue,
    Method,
    MethodInput,
    PrepareRequest,
    cast_direct,
    fp8_block_maxabs,
    fp8_row_maxabs,
    grouped_absmax,
    grouped_mse,
    nvfp4_batched_maxabs,
    nvfp4_maxabs,
    stored_scale_mse,
    u4z8_maxabs,
)
from .model import Model
from .qwen4_exp import Builder, text_config
from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource


class _ObjectBufferWriter:
    """Minimal ArtifactWriter-compatible sink targeting one in-memory TensorObject buffer."""

    def __init__(self, obj: TensorObject) -> None:
        self.by_id = {obj.id: obj}
        self._obj = obj
        self._buf = bytearray(obj.bytes)
        self._coverage = _Coverage()

    def write_region(
        self, object_id: str, offset: int, data: bytes | bytearray | memoryview
    ) -> None:
        if object_id != self._obj.id:
            raise ArtifactError(f"unexpected object id {object_id!r}")
        view = memoryview(data).cast("B")
        end = offset + len(view)
        if offset < 0 or end > self._obj.bytes:
            raise ArtifactError(
                f"{object_id}: write [{offset},{end}) exceeds {self._obj.bytes} bytes"
            )
        if not view:
            return
        self._coverage.add(offset, end, object_id)
        self._buf[offset:end] = view

    def write_zeros(self, object_id: str, offset: int, length: int) -> None:
        if length == 0:
            return
        self.write_region(object_id, offset, bytes(length))

    def finish_bytes(self) -> bytes:
        if self._coverage.ranges != [(0, self._obj.bytes)]:
            raise ArtifactError(
                f"{self._obj.id}: incomplete encoded coverage {self._coverage.ranges} "
                f"(expected [(0, {self._obj.bytes})])"
            )
        return bytes(self._buf)


@dataclass(frozen=True, slots=True)
class _SliceSpec:
    parent_begin: int
    parent_end: int
    parameter: str
    param_begin: int
    param_end: int


def _slice_source(source: LogicalSource, begin: int, end: int) -> LogicalSource:
    total = prod(source.shape)
    if begin == 0 and end == total:
        return source
    length = end - begin
    return LogicalSource(
        (length,),
        f"{source.label}[{begin}:{end}]",
        lambda a, b: source.values(begin + a, begin + b),
    )


def _select_method(obj: TensorObject, *, grouped_mode: str = "mse") -> Method:
    fmt = obj.format
    if fmt in ("bf16", "fp32", "int32", "int64"):
        return cast_direct
    if fmt in ("fp8_e4m3fn_row_bf16", "fp8_e4m3fn_row_fp32"):
        return fp8_row_maxabs
    if fmt == "fp8_e4m3fn_block128x128_bf16":
        return fp8_block_maxabs
    if fmt == "nvfp4":
        if len(obj.shape) == 3 and obj.layout == "batched_block_scale_k16_m128x4_v1":
            return nvfp4_batched_maxabs
        if len(obj.shape) == 2:
            return nvfp4_maxabs
    if fmt == "u4z8_g16_fp16":
        return u4z8_maxabs
    if fmt == "nf4_g16_e4m3fn":
        return stored_scale_mse
    if fmt in ("q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "q8_g32_fp16"):
        return grouped_absmax if grouped_mode == "absmax" else grouped_mse
    raise ArtifactError(
        f"{obj.id}: unsupported MTP target encoding format={fmt!r} layout={obj.layout!r} "
        f"shape={obj.shape}"
    )


def _build_mtp_model(
    source_dir: Path, *, override_dir: Path | None = None
) -> tuple[Model, SafetensorsSource]:
    store = SafetensorsSource(source_dir)
    if override_dir is not None:
        for name, path in list(store.weight_map.items()):
            candidate = override_dir / path.name
            if candidate.is_file():
                store.weight_map[name] = candidate
    cfg = text_config(store.config)
    mtp_raw = store.config.get("text_config", store.config).get("mtp")
    if not isinstance(mtp_raw, dict) or mtp_raw.get("num_hidden_layers") != 1:
        raise ValueError("source checkpoint does not expose a single-layer Qwen4Exp MTP module")
    model = Model({"text": {"config": cfg}, "mtp": {"config": dict(mtp_raw), "target": "text"}})
    builder = Builder(model, store, cfg)
    h = cfg["hidden_size"]
    builder.hc("mtp/final_hc/", "mtp.hyper_connection_mixer.", False)
    for role, field, n in [
        ("pre_fc_embedding_norm", "pre_fc_norm_embedding", h),
        ("pre_fc_hidden_norm", "pre_fc_norm_hidden", h * cfg["hc_count"]),
    ]:
        builder.add("mtp/" + role, "mtp." + field + ".weight", (n,))
    for role, inp in [
        ("fc_embedding", "normalized_embedding"),
        ("fc_hidden", "normalized_hidden_streams"),
    ]:
        builder.add("mtp/" + role, "mtp." + role + ".weight", (h, h), inputs=("mtp/" + inp,))
    p = "mtp/layers/0/"
    s = "mtp.layers.0."
    builder.hc(p + "attention_hc/", s + "attn_hyper_connection.")
    builder.hc(p + "moe_hc/", s + "mlp_hyper_connection.")
    builder.qsa(p, s, True)
    builder.moe(p, s)
    expected = {k for k in store.weight_map if k.startswith("mtp.")}
    if builder.consumed != expected:
        raise ValueError(
            f"MTP source coverage differs: missing {sorted(expected - builder.consumed)}, "
            f"extra {sorted(builder.consumed - expected)}"
        )
    return model, store


def _plan_exclusive_mtp_objects(
    artifact: Artifact,
) -> tuple[list[tuple[TensorObject, list[_SliceSpec]]], dict[tuple[str, str], str], dict[tuple[str, str, str], AuxiliaryValue]]:
    directory = artifact.directory
    if "mtp" not in directory.components or "text" not in directory.components:
        raise ArtifactError("artifact must contain both 'text' and 'mtp' components")
    text_arch = directory.components["text"].get("config", {}).get("architectures")
    if text_arch != ["Qwen4ExpForCausalLM"]:
        raise ArtifactError(f"unsupported text architecture {text_arch!r}; expected Qwen4ExpForCausalLM")

    non_mtp_objects: set[str] = set()
    for param, binding in directory.bindings.items():
        if not param.startswith("mtp/"):
            for obj_id, _, _ in binding_parts(binding, artifact.by_id, param):
                non_mtp_objects.add(obj_id)

    pieces_by_obj: dict[str, list[_SliceSpec]] = {}
    for param, binding in directory.bindings.items():
        if not param.startswith("mtp/"):
            continue
        parts = binding_parts(binding, artifact.by_id, param)
        shared_flags = [obj_id in non_mtp_objects for obj_id, _, _ in parts]
        if all(shared_flags):
            continue
        if any(shared_flags):
            raise ArtifactError(f"{param}: mixes shared and MTP-exclusive objects")
        param_cursor = 0
        for obj_id, parent_begin, parent_end in parts:
            length = parent_end - parent_begin
            pieces_by_obj.setdefault(obj_id, []).append(
                _SliceSpec(parent_begin, parent_end, param, param_cursor, param_cursor + length)
            )
            param_cursor += length

    if not pieces_by_obj:
        raise ArtifactError("artifact has no MTP-exclusive tensor objects to graft")

    planned: list[tuple[TensorObject, list[_SliceSpec]]] = []
    for obj_id in sorted(pieces_by_obj, key=lambda oid: artifact.by_id[oid].offset):
        obj = artifact.object(obj_id)
        if not isinstance(obj, TensorObject):
            raise ArtifactError(f"{obj_id}: expected TensorObject")
        slices = sorted(pieces_by_obj[obj_id], key=lambda item: item.parent_begin)
        cursor = 0
        total = prod(obj.shape)
        for item in slices:
            if item.parent_begin != cursor:
                raise ArtifactError(
                    f"{obj_id}: non-contiguous MTP slice coverage at {cursor} vs {item.parent_begin}"
                )
            cursor = item.parent_end
        if cursor != total:
            raise ArtifactError(
                f"{obj_id}: incomplete MTP slice coverage {cursor} of {total} elements"
            )
        planned.append((obj, slices))

    policies: dict[tuple[str, str], str] = {}
    aux_overrides: dict[tuple[str, str, str], AuxiliaryValue] = {}
    for use in directory.uses:
        param = use["parameter"]
        if not param.startswith("mtp/"):
            continue
        inp = use["input"]
        policies[(param, inp)] = use["activation_policy"]
        for role, binding in (use.get("auxiliaries") or {}).items():
            aux_parts = binding_parts(binding, artifact.by_id, f"{param}/{role}")
            if len(aux_parts) != 1:
                raise ArtifactError(f"{param}/{role}: expected single auxiliary object")
            aux_id, a_begin, a_end = aux_parts[0]
            aux_obj = artifact.object(aux_id)
            if not isinstance(aux_obj, TensorObject):
                raise ArtifactError(f"{aux_id}: expected TensorObject auxiliary")
            raw = artifact.read_object(aux_id)
            if a_begin != 0 or a_end != prod(aux_obj.shape):
                elem_bytes = len(raw) // prod(aux_obj.shape)
                raw = raw[a_begin * elem_bytes : a_end * elem_bytes]
                shape = (a_end - a_begin,) if a_end - a_begin > 1 else ()
            else:
                shape = aux_obj.shape
            aux_overrides[(param, inp, role)] = AuxiliaryValue(aux_obj.format, shape, raw)

    return planned, policies, aux_overrides


def _encode_mtp_objects(
    artifact: Artifact,
    model: Model,
    planned: list[tuple[TensorObject, list[_SliceSpec]]],
    policies: dict[tuple[str, str], str],
    aux_overrides: dict[tuple[str, str, str], AuxiliaryValue],
    *,
    device: str = "cpu",
    grouped_mode: str = "mse",
) -> dict[str, bytes]:
    uses_by_param: dict[str, tuple[tuple[str, str], ...]] = {}
    for param, inp in policies:
        uses_by_param.setdefault(param, ())
        uses_by_param[param] = (*uses_by_param[param], (param, inp))

    encoded: dict[str, bytes] = {}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ninfer-graft-read") as reader:
        for obj, slices in planned:
            inputs = []
            for item in slices:
                if item.parameter not in model.parameters:
                    raise ArtifactError(
                        f"{obj.id}: missing MTP source parameter {item.parameter!r}"
                    )
                param_def = model.parameters[item.parameter]
                src = _slice_source(param_def.source, item.param_begin, item.param_end)
                inputs.append(
                    MethodInput(
                        item.parameter,
                        src,
                        uses_by_param.get(item.parameter, ()),
                    )
                )
            spec = TensorSpec(
                obj.id,
                obj.shape,
                obj.format,
                obj.layout,
                obj.layout_parameters,
            )
            request = PrepareRequest(
                target=spec,
                inputs=tuple(inputs),
                policies=policies,
                parameters={},
                device=device,
                auxiliary_overrides=aux_overrides,
                reader=reader,
            )
            method = _select_method(obj, grouped_mode=grouped_mode)
            prepared = method(request)
            sink = _ObjectBufferWriter(obj)
            prepared.produce(TensorOutput(sink, obj.id))
            encoded[obj.id] = sink.finish_bytes()
    return encoded


def _patch_files_in_place(
    artifact_path: Path,
    payload_offset: int,
    file_records: tuple,
    patches: list[tuple[int, bytes]],
) -> set[int]:
    """Write logical payload patches into the corresponding entry/continuation files."""
    prefixes = [0]
    for record in file_records:
        prefixes.append(prefixes[-1] + record.payload_bytes)
    touched: set[int] = set()
    handles: dict[int, object] = {}
    try:
        for logical_offset, data in patches:
            cursor = 0
            remaining = len(data)
            pos = logical_offset
            while remaining > 0:
                file_idx = bisect_right(prefixes, pos) - 1
                count = min(remaining, prefixes[file_idx + 1] - pos)
                file_off = (payload_offset if file_idx == 0 else PAYLOAD_ALIGNMENT) + (
                    pos - prefixes[file_idx]
                )
                if file_idx not in handles:
                    target = (
                        artifact_path
                        if file_idx == 0
                        else artifact_path.parent / file_records[file_idx].path
                    )
                    handles[file_idx] = target.open("r+b")
                fh = handles[file_idx]
                fh.seek(file_off)
                fh.write(memoryview(data)[cursor : cursor + count])
                touched.add(file_idx)
                cursor += count
                pos += count
                remaining -= count
    finally:
        for fh in handles.values():
            fh.flush()
            fh.close()
    return touched


def graft_mtp(
    artifact_path: Path,
    source_dir: Path,
    *,
    output_path: Path | None = None,
    in_place: bool = False,
    verify_against_existing: bool = False,
    override_dir: Path | None = None,
    device: str = "cpu",
    grouped_mode: str = "mse",
) -> dict:
    start = time.perf_counter()
    artifact_path = artifact_path.resolve()
    if sum(bool(x) for x in (output_path is not None, in_place, verify_against_existing)) != 1:
        raise ValueError("specify exactly one of --output, --in-place, or --verify-against-existing")

    chosen = torch.device(device)
    if chosen.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested for graft_mtp but CUDA is unavailable")

    model, _store = _build_mtp_model(source_dir, override_dir=override_dir)
    with Artifact(artifact_path) as artifact:
        planned, policies, aux_overrides = _plan_exclusive_mtp_objects(artifact)
        t_encode = time.perf_counter()
        encoded = _encode_mtp_objects(
            artifact,
            model,
            planned,
            policies,
            aux_overrides,
            device=str(chosen),
            grouped_mode=grouped_mode,
        )
        encode_seconds = time.perf_counter() - t_encode

        total_bytes = sum(len(v) for v in encoded.values())
        identical_count = 0
        diff_count = 0
        diff_details = []
        for obj, _ in planned:
            old_bytes = artifact.read_object(obj.id)
            new_bytes = encoded[obj.id]
            if old_bytes == new_bytes:
                identical_count += 1
            else:
                diff_count += 1
                diff_details.append((obj.id, obj.format, obj.shape, obj.bytes))

        summary = {
            "artifact": str(artifact_path),
            "artifact_id": artifact.artifact_id.hex(),
            "source": str(source_dir),
            "mtp_objects": len(planned),
            "mtp_bytes": total_bytes,
            "identical_objects": identical_count,
            "changed_objects": diff_count,
            "encode_seconds": encode_seconds,
            "device": str(chosen),
        }

        if verify_against_existing:
            summary["diff_details"] = diff_details
            summary["seconds"] = time.perf_counter() - start
            return summary

        file_records = artifact.directory.files
        payload_offset = artifact.payload_offset
        prefixes = [0]
        for rec in file_records:
            prefixes.append(prefixes[-1] + rec.payload_bytes)
        affected_file_indices: set[int] = set()
        patches: list[tuple[int, bytes]] = []
        for obj, _ in planned:
            patches.append((obj.offset, encoded[obj.id]))
            begin = obj.offset
            end = obj.offset + obj.bytes
            pos = begin
            while pos < end:
                idx = bisect_right(prefixes, pos) - 1
                affected_file_indices.add(idx)
                pos = min(end, prefixes[idx + 1])

    if in_place:
        _patch_files_in_place(artifact_path, payload_offset, file_records, patches)
        dest = artifact_path
    else:
        assert output_path is not None
        dest = output_path.resolve()
        if dest == artifact_path:
            raise ValueError("--output must differ from --artifact (use --in-place to mutate)")
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        same_dir = dest.parent == artifact_path.parent
        if same_dir and affected_file_indices == {0}:
            # Copy only the entry file; untouched continuation parts are shared cleanly
            # via identical sibling filenames and identical 16-byte artifact_id.
            tmp = dest.with_name(f".{dest.name}.graft.tmp")
            try:
                shutil.copyfile(artifact_path, tmp)
                _patch_files_in_place(tmp, payload_offset, file_records, patches)
                tmp.replace(dest)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            summary["shared_parts"] = [rec.path for rec in file_records[1:]]
        else:
            if same_dir:
                raise ArtifactError(
                    "MTP objects span continuation files; write to a separate directory or use --in-place"
                )
            for idx, rec in enumerate(file_records):
                src_f = artifact_path if idx == 0 else artifact_path.parent / rec.path
                dst_f = dest if idx == 0 else dest.parent / rec.path
                if dst_f.exists():
                    raise FileExistsError(dst_f)
                shutil.copyfile(src_f, dst_f)
            _patch_files_in_place(dest, payload_offset, file_records, patches)
            summary["copied_parts"] = [rec.path for rec in file_records[1:]]

    # Read back and validate the grafted artifact header, files, and all MTP object schemas.
    with Artifact(dest) as verified:
        if verified.artifact_id.hex() != summary["artifact_id"]:
            raise ArtifactError("grafted artifact_id changed unexpectedly")
        for obj, _ in planned:
            got = verified.read_object(obj.id)
            if got != encoded[obj.id]:
                raise ArtifactError(f"read-back mismatch on grafted object {obj.id}")

    summary["output"] = str(dest)
    summary["seconds"] = time.perf_counter() - start
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Graft updated Qwen4Exp MTP weights into an existing v3 .ninfer artifact."
    )
    parser.add_argument("--artifact", required=True, type=Path, help="Existing v3 .ninfer entry file.")
    parser.add_argument("--source", required=True, type=Path, help="HF Safetensors checkpoint directory.")
    parser.add_argument("--output", type=Path, default=None, help="Output .ninfer path (copy + patch).")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Patch MTP object byte ranges in place inside --artifact.",
    )
    parser.add_argument(
        "--verify-against-existing",
        action="store_true",
        help="Encode MTP from --source and compare byte-for-byte against --artifact without writing.",
    )
    parser.add_argument(
        "--source-override-dir",
        type=Path,
        default=None,
        help="Optional directory overriding matching shard filenames from --source.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device for quantization (default: cpu).")
    parser.add_argument(
        "--grouped-mode",
        choices=("mse", "absmax"),
        default="mse",
        help="Quantizer for Q4/Q5/Q6/Q8 MTP objects when present (default: mse).",
    )
    args = parser.parse_args(argv)
    result = graft_mtp(
        args.artifact,
        args.source,
        output_path=args.output,
        in_place=args.in_place,
        verify_against_existing=args.verify_against_existing,
        override_dir=args.source_override_dir,
        device=args.device,
        grouped_mode=args.grouped_mode,
    )
    print(
        f"artifact_id={result['artifact_id']} mtp_objects={result['mtp_objects']} "
        f"bytes={result['mtp_bytes']} identical={result['identical_objects']} "
        f"changed={result['changed_objects']} encode={result['encode_seconds']:.2f}s "
        f"total={result['seconds']:.2f}s"
    )
    if args.verify_against_existing:
        if result["changed_objects"] != 0:
            for oid, fmt, shape, nbytes in result["diff_details"]:
                print(f"  DIFF {oid} fmt={fmt} shape={shape} bytes={nbytes}")
            return 1
        print("VERIFIED: 100% bit-exact match across all MTP objects!")
    else:
        print(f"GRAFTED: {result['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
