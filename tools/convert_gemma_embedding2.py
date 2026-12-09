"""CLI entrypoint to convert EmbeddingGemma 2 (GGUF or HF safetensors) to a NInfer v3 `.ninfer` artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct invocation via `python tools/convert_gemma_embedding2.py ...`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.artifact.writer import DEFAULT_MAX_FILE_BYTES
from tools.convert.gemma_embedding2 import convert_gemma_embedding2


def _parse_resource_pairs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for item in values:
        role, sep, path = item.partition("=")
        if not sep or not role or not path or role in result:
            raise ValueError("--resource requires unique ROLE=PATH entries")
        result[role] = Path(path)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="path to GGUF v3 text blob (e.g. Ollama embeddinggemma-2) or HF checkpoint directory / .safetensors",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output v3 .ninfer artifact path",
    )
    parser.add_argument(
        "--name",
        default="embeddinggemma-2",
        help="public model name saved in artifact metadata (default: %(default)s)",
    )
    parser.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="override embedded resource (tokenizer.json or tokenizer_config.json)",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help="maximum single shard size in bytes",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing output artifact and conversion report if present",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-tensor progress lines",
    )
    args = parser.parse_args(argv)
    overrides = _parse_resource_pairs(args.resource)

    def progress(index: int, total: int, job) -> None:
        if args.quiet:
            return
        if index == 0 or (index + 1) % 50 == 0 or index + 1 == total:
            print(
                f"[{index + 1}/{total}] {job.spec.id}: {job.spec.format} {list(job.spec.shape)}",
                flush=True,
            )

    report = convert_gemma_embedding2(
        args.model,
        args.out,
        name=args.name,
        resource_overrides=overrides or None,
        max_file_bytes=args.max_file_bytes,
        overwrite=args.overwrite,
        progress=progress,
    )
    size_mib = report["payload_bytes"] / (1024.0 * 1024.0)
    print(
        f"wrote {args.out}: {report['tensors']} tensors + {report['resources']} resources "
        f"({report['parameters']} bindings, {report['uses']} uses), "
        f"{size_mib:.2f} MiB payload in {report['seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
