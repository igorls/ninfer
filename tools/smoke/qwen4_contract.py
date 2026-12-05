"""Thirty Qwen4 HTTP contract cases.

``--check`` validates the case table on this machine: coverage, request shape, and
the Wave 2 refusals. It does not open a socket and does not load a model.

``--base-url`` posts the same cases at a running server. Chat and tool cases need
the C++ server. Scoring cases match the routes in ``rust/crates/ninfer-serve``.
Box questions, image assets, and decision-policy escalation stay explicit 400s.

The chat wire follows ``src/serve/openai_chat_request.cpp``: ``reasoning_effort``
is ``none|minimal|low|medium|high|xhigh|max``, and thinking off is
``enable_thinking: false`` rather than the word ``off``. ``</think>`` and
``<tool_call>`` are the encoder control tokens emitted with ``allow_special`` true
(``rust/crates/ninfer-serve/src/encoding/qwen4.rs``).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

MODEL = "qwen4-35b-a3b"
RERANK_MODEL = "ninfer-choice-rerank-v1"
THINK_CLOSE = "</think>"
TOOL_OPEN = "<tool_call>"
EFFORTS = ("xhigh", "high", "low", "off")


class ContractError(RuntimeError):
    pass


@dataclass(frozen=True)
class Case:
    id: str
    method: str
    path: str
    body: dict[str, Any]
    expect: int
    tags: tuple[str, ...]
    # (token, allow_special). Empty when the case is not about a control token.
    control_tokens: tuple[tuple[str, bool], ...] = ()


def _chat(effort: str) -> dict[str, Any]:
    thinking = effort != "off"
    body: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with one word."}],
        "max_completion_tokens": 16,
        "temperature": 0,
        "enable_thinking": thinking,
    }
    if thinking:
        body["reasoning_effort"] = effort
    return body


def _messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Paris is the capital of France."},
        {"role": "user", "content": "Name the capital."},
    ]


def cases() -> list[Case]:
    """The Wave 2 Qwen4 contract. Order is the case index used in reports."""
    tool_message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\": \"capital\"}"},
            }
        ],
    }
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    built = [
        Case("reasoning-xhigh", "POST", "/v1/chat/completions", _chat("xhigh"), 200, ("reasoning", "xhigh"), ((THINK_CLOSE, True),)),
        Case("reasoning-high", "POST", "/v1/chat/completions", _chat("high"), 200, ("reasoning", "high"), ((THINK_CLOSE, True),)),
        Case("reasoning-low", "POST", "/v1/chat/completions", _chat("low"), 200, ("reasoning", "low"), ((THINK_CLOSE, True),)),
        Case("reasoning-off", "POST", "/v1/chat/completions", _chat("off"), 200, ("reasoning", "off"), ((THINK_CLOSE, True),)),
        Case(
            "preserve-thinking-true",
            "POST",
            "/v1/chat/completions",
            {**_chat("high"), "preserve_thinking": True},
            200,
            ("preserve_thinking", "true"),
        ),
        Case(
            "preserve-thinking-false",
            "POST",
            "/v1/chat/completions",
            {**_chat("high"), "preserve_thinking": False},
            200,
            ("preserve_thinking", "false"),
        ),
        Case(
            "preserve-thinking-default-false",
            "POST",
            "/v1/chat/completions",
            _chat("low"),
            200,
            ("preserve_thinking", "default"),
        ),
        Case(
            "responses-preserve-false",
            "POST",
            "/v1/responses",
            {
                "model": MODEL,
                "input": "Reply with one word.",
                "max_output_tokens": 16,
                "temperature": 0,
                "preserve_thinking": False,
                "reasoning": {"effort": "low"},
            },
            200,
            ("preserve_thinking", "responses"),
        ),
        Case(
            "json-schema",
            "POST",
            "/v1/chat/completions",
            {**_chat("off"), "response_format": schema},
            200,
            ("json",),
        ),
        Case(
            "tool-call-special",
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [_messages()[1], tool_message],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                        },
                    }
                ],
                "tool_choice": "required",
                "max_completion_tokens": 64,
                "temperature": 0,
                "enable_thinking": False,
            },
            200,
            ("tools",),
            ((TOOL_OPEN, True), (THINK_CLOSE, True)),
        ),
        Case(
            "rerank-order",
            "POST",
            "/v1/rerank",
            {
                "model": RERANK_MODEL,
                "query": "capital of France",
                "documents": ["Paris is the capital of France.", "Photosynthesis stores light."],
                "return_documents": True,
            },
            200,
            ("rerank",),
        ),
        Case(
            "rerank-top-n",
            "POST",
            "/v1/rerank",
            {
                "model": RERANK_MODEL,
                "query": "capital of France",
                "documents": ["Paris is the capital of France.", "Photosynthesis stores light."],
                "top_n": 1,
            },
            200,
            ("rerank",),
        ),
        Case(
            "rerank-empty-document",
            "POST",
            "/v1/rerank",
            {"model": RERANK_MODEL, "query": "capital", "documents": [""]},
            400,
            ("rerank", "reject"),
        ),
        Case(
            "score-token",
            "POST",
            "/v1/score",
            {
                "model": MODEL,
                "messages": _messages()[:1],
                "questions": [{"id": "q", "content": "Yes or no?", "candidates": ["Yes", "No"]}],
            },
            200,
            ("score", "token"),
        ),
        Case(
            "score-text",
            "POST",
            "/v1/score",
            {
                "model": MODEL,
                "messages": _messages()[:1],
                "questions": [{"id": "q", "content": "Continue.", "candidates": ["ab", "abcd"]}],
            },
            200,
            ("score", "text"),
        ),
        Case(
            "score-mixed-rejected",
            "POST",
            "/v1/score",
            {
                "model": MODEL,
                "messages": _messages()[:1],
                "questions": [{"content": "Continue.", "candidates": [32, "abcd"]}],
            },
            400,
            ("score", "reject"),
        ),
        Case(
            "score-text-response-format-rejected",
            "POST",
            "/v1/score",
            {
                "model": MODEL,
                "messages": _messages()[:1],
                "questions": [
                    {
                        "content": "Continue.",
                        "candidates": ["ab", "abcd"],
                        "response_format": {"type": "json_object"},
                    }
                ],
            },
            400,
            ("score", "reject"),
        ),
        Case(
            "systemone-noul",
            "POST",
            "/v1/systemone",
            {
                "model": MODEL,
                "state": "The city is Paris.",
                "questions": [{"id": "n", "type": "noul", "content": "Is the city Paris?"}],
            },
            200,
            ("systemone", "noul"),
        ),
        Case(
            "systemone-choice",
            "POST",
            "/v1/systemone",
            {
                "model": MODEL,
                "state": "Pick one.",
                "questions": [
                    {
                        "id": "c",
                        "type": "choice",
                        "content": "Which city?",
                        "options": ["Paris", "Lyon"],
                    }
                ],
            },
            200,
            ("systemone", "choice"),
        ),
        Case(
            "systemone-score",
            "POST",
            "/v1/systemone",
            {
                "model": MODEL,
                "state": "Rate the fit.",
                "questions": [
                    {
                        "id": "s",
                        "type": "score",
                        "content": "How relevant is this?",
                        "min": 0,
                        "max": 1,
                    }
                ],
            },
            200,
            ("systemone", "score"),
        ),
        Case(
            "systemone-alias",
            "POST",
            "/systemone",
            {
                "model": MODEL,
                "state": "The city is Paris.",
                "questions": [{"id": "n", "type": "noul", "content": "Is the city Paris?"}],
            },
            200,
            ("systemone", "alias"),
        ),
        Case(
            "systemone-box-refused",
            "POST",
            "/v1/systemone",
            {
                "model": MODEL,
                "questions": [{"type": "box", "content": "Where is it?", "image": "x"}],
            },
            400,
            ("systemone", "box", "refuse"),
        ),
        Case(
            "systemone-image-refused",
            "POST",
            "/v1/systemone",
            {"model": MODEL, "assets": [{"type": "image", "url": "data:image/png;base64,AA=="}]},
            400,
            ("systemone", "image", "refuse"),
        ),
        Case(
            "systemone-policy-refused",
            "POST",
            "/v1/systemone",
            {"model": MODEL, "policy": {"escalate": True}, "questions": [{"type": "noul", "content": "Yes?"}]},
            400,
            ("systemone", "policy", "refuse"),
        ),
        Case(
            "systemone-unknown-field",
            "POST",
            "/v1/systemone",
            {"model": MODEL, "not_a_field": 1, "questions": [{"type": "noul", "content": "Yes?"}]},
            400,
            ("systemone", "reject"),
        ),
        Case(
            "hidden-last-layer",
            "POST",
            "/v1/hidden_states",
            {"model": MODEL, "messages": _messages(), "layers": [-1]},
            200,
            ("hidden_states",),
        ),
        Case(
            "hidden-embedding-and-block",
            "POST",
            "/v1/hidden_states",
            {"model": MODEL, "messages": _messages(), "layers": [-2, 0]},
            200,
            ("hidden_states",),
        ),
        Case(
            "hidden-too-many-layers",
            "POST",
            "/v1/hidden_states",
            {"model": MODEL, "messages": _messages(), "layers": list(range(9))},
            400,
            ("hidden_states", "reject"),
        ),
        Case(
            "reasoning-off-conflicts-with-thinking",
            "POST",
            "/v1/chat/completions",
            {**_chat("off"), "enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False}},
            400,
            ("reasoning", "reject"),
        ),
        Case(
            "tool-result-continuation",
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Look up the capital."},
                    tool_message,
                    {"role": "tool", "tool_call_id": "call_1", "content": "Paris"},
                ],
                "max_completion_tokens": 16,
                "temperature": 0,
                "enable_thinking": False,
            },
            200,
            ("tools", "continuation"),
            ((TOOL_OPEN, True),),
        ),
    ]
    if len(built) != 30:
        raise ContractError(f"the Qwen4 contract is 30 cases, found {len(built)}")
    return built


def check(table: list[Case] | None = None) -> dict[str, Any]:
    table = cases() if table is None else table
    ids = [case.id for case in table]
    if len(table) != 30:
        raise ContractError(f"expected 30 cases, found {len(table)}")
    if len(ids) != len(set(ids)):
        raise ContractError("duplicate case id")
    efforts = {tag for case in table for tag in case.tags if tag in EFFORTS}
    if efforts != set(EFFORTS):
        raise ContractError(f"reasoning efforts are {sorted(efforts)}")
    for effort in ("xhigh", "high", "low"):
        match = next(case for case in table if effort in case.tags and "reasoning" in case.tags)
        if match.body.get("reasoning_effort") != effort or match.body.get("enable_thinking") is not True:
            raise ContractError(f"{match.id} does not send reasoning_effort {effort} with thinking on")
    off = next(case for case in table if case.id == "reasoning-off")
    if off.body.get("enable_thinking") is not False or "reasoning_effort" in off.body:
        raise ContractError("thinking off is enable_thinking false, not the word off")
    if not any(case.body.get("preserve_thinking") is True for case in table):
        raise ContractError("missing preserve_thinking true")
    if not any(case.body.get("preserve_thinking") is False for case in table):
        raise ContractError("missing preserve_thinking false")
    default = next(case for case in table if case.id == "preserve-thinking-default-false")
    if "preserve_thinking" in default.body:
        raise ContractError("the default preserve_thinking case must omit the field")
    if not any(case.body.get("response_format", {}).get("type") == "json_schema" for case in table):
        raise ContractError("missing json_schema response_format")
    specials = {token: flag for case in table for token, flag in case.control_tokens}
    if specials.get(THINK_CLOSE) is not True or specials.get(TOOL_OPEN) is not True:
        raise ContractError("control tokens must record allow_special true")
    required_paths = {
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/rerank",
        "/v1/score",
        "/v1/systemone",
        "/systemone",
        "/v1/hidden_states",
    }
    if {case.path for case in table} != required_paths:
        raise ContractError(f"paths drifted: {sorted({case.path for case in table})}")
    for name in ("box", "image", "policy"):
        refused = [case for case in table if name in case.tags]
        if len(refused) != 1 or refused[0].expect != 400:
            raise ContractError(f"{name} must be one explicit 400")
    text = next(case for case in table if case.id == "score-text")
    candidates = text.body["questions"][0]["candidates"]
    if candidates != ["ab", "abcd"]:
        raise ContractError("text-form score candidates drifted from the route test")
    hidden = next(case for case in table if case.id == "hidden-too-many-layers")
    if len(hidden.body["layers"]) != 9 or hidden.expect != 400:
        raise ContractError("hidden-state layer cap case drifted")
    return {
        "format": "qwen4_contract_v1",
        "cases": len(table),
        "refusals": ["box", "image", "policy"],
        "efforts": list(EFFORTS),
    }


def _post(base_url: str, case: Case) -> tuple[int, bytes, str]:
    payload = json.dumps(case.body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url + case.path,
        data=payload,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method=case.method,
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get_content_type()


def exercise(base_url: str) -> dict[str, Any]:
    check()
    results: list[dict[str, Any]] = []
    for case in cases():
        status, body, content_type = _post(base_url.rstrip("/"), case)
        if status != case.expect:
            detail = body.decode("utf-8", errors="replace")[:500]
            raise ContractError(f"{case.id} returned HTTP {status}, expected {case.expect}: {detail}")
        if case.expect == 200 and content_type not in {"application/json", "application/octet-stream"}:
            raise ContractError(f"{case.id} returned content-type {content_type}")
        results.append({"id": case.id, "status": status})
    return {"format": "qwen4_contract_v1", "base_url": base_url, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate the 30 cases without a server")
    parser.add_argument("--base-url", help="post the 30 cases at a running server")
    args = parser.parse_args()
    if args.check == bool(args.base_url):
        parser.error("pass exactly one of --check or --base-url")
    try:
        report = check() if args.check else exercise(args.base_url)
    except ContractError as error:
        print(f"qwen4 contract failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
