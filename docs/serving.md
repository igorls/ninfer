# HTTP serving

`build/rtx5090-release/apps/ninfer-serve` loads one v3 `.ninfer` artifact and exposes OpenAI- and
Anthropic-compatible HTTP endpoints over one resident NInfer Engine.

Qwen3.8-Flash-Next supports Text/Vision/MTP serving with segmented CUDA Graph decode.
Add `--vision` for media and `--spec mtp --draft-tokens 3` for native MTP with the full head.
See the [CLI example](cli.md) for commands and the
[execution reference](maintainer/qwen4_exp-execution.md) for support and resource limits.

## Start the server

See [CUDA synchronization](cli.md#cuda-synchronization) for the shared `NINFER_CUDA_SYNC` setting.

```bash
./build/rtx5090-release/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 240000 \
  --context-capacity auto \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --proposal-head optimized \
  --preserve-thinking
```

The command uses Qwen3.8-27B NVFP4. Each request has a 240,000-token logical ceiling.
Contexts beyond the native 262,144 positions need `--yarn-factor`; see
[the CLI guide](cli.md) for its limits and costs. `GET /monitor/info` reports `native_context`,
`position_capacity` and `yarn_factor` with the model, and the request log's `server_start`
record carries the same fields under `engine`.
State and all enabled KV histories share the Device Context byte capacity resolved at startup.
Requests allocate records as execution advances; if concurrent growth exhausts the pool, the
scheduler can pause a request and restore it later.

The default shared
pinned Host budget on RTX 5090 is 8 GiB plus eight model StateImages. This pool holds retained
state, KV and pause snapshots, including in-flight destinations; `--host-cache-capacity` sets an
explicit total instead. DGX Spark uses Device context storage with zero Host context capacity.

Other artifacts use the same command shape with their own path. For 35B-A3B DFlash, replace the MTP
selection with `--spec dflash --draft-tokens 7 --proposal-head optimized`. Qwen3.8-27B
artifacts with DFlash2 companion weights also support `--spec dflash2 --draft-tokens 7`, with
`--proposal-head optimized` optional. DFlash2 accepts draft counts 1..15 and supports the same sampling,
concurrency, prefix reuse, and image/video request surfaces. It may remain combined with
`--vision`.

When `--model-id` is omitted, the server advertises and accepts the artifact's `metadata.name`,
falling back to its architecture name when no name is stored. An explicit `--model-id` is a public
HTTP alias override and does not select or alter model execution. Each `--model-alias NAME`
(repeatable) adds another name requests may use; `GET /v1/models` lists it after the model id, and
responses report the model id. Every server also accepts the request model name `default` for
whichever model it serves, so a client configured with `default` works against any NInfer server;
`default` is not listed and cannot be configured as an alias.

Vision is disabled by default: its weights and Vision-specific unified-workspace extent are not
allocated, and media requests and token-count requests fail with HTTP 400 `vision_disabled`. Add
`--vision` when the server must accept image or video input. Speculative residency is likewise
frozen by `--spec mtp|dflash|dflash2|dspark` and `--draft-tokens`; omitting `--spec` loads no speculative backend.
`dspark` is Inkling-2-Mini's backend and uses `--proposal-head full`. Verification length follows
`--spec-length-policy`: the fork defaults to `fixed` on every entry point, while `adaptive` adds a
startup cost calibration and lets the Engine shorten or bypass verification per row.
`--proposal-head optimized` additionally loads the optimized proposal head. DFlash on 35B-A3B and DFlash2 on Qwen3.8-27B can be combined
with `--vision`; each accelerates generated-text decode after multimodal prefill, while Vision encode
and prefill remain outside speculative acceleration. A later request cannot enable a capability
omitted at startup. The artifact need only contain the Text backbone and the optional components
selected for this process.

## Docker

Build the runtime image on a host with the NVIDIA Container Toolkit:

```bash
docker build --tag ninfer:local .
```

Download the v3 artifact on the host using the [quick start](../README.md#download-the-model),
then mount the model directory, including any artifact part files. This example uses the same
two-lane Qwen3.8-27B NVFP4 profile as the README:

```bash
docker run --rm \
  --gpus '"device=0"' \
  --publish 8080:8080 \
  --volume "$PWD/models:/models:ro" \
  ninfer:local \
  ninfer-serve /models/qwen3_8_27b_nvfp4.ninfer \
  --host 0.0.0.0 \
  --max-context 32768 --context-capacity auto --max-concurrency 2 \
  --kv-dtype fp8 --desktop-reserve 6GiB \
  --spec mtp --draft-tokens 3 --proposal-head optimized --preserve-thinking
```

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | server liveness, Engine readiness and model residency |
| `GET /metrics` | Prometheus counters, gauges and latency histograms |
| `GET /v1/models` | public model id, each `--model-alias`, advertised rerank id, and effective `max_model_len` |
| `GET /v1/models/{id}` | lookup of the model id, an alias, `default` or the advertised rerank id, and effective `max_model_len` |
| `GET /props` | llama.cpp-compatible server properties for llama.cpp's web UI |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/score` | closed-set scoring of isolated questions against one shared prefix |
| `POST /v1/hidden_states` | per-token hidden states of a prompt at up to 8 layers, from one prefill pass |
| `POST /v1/rerank` | Jina-shaped document reranking scored by an in-process System One Choice |
| `POST /v1/embeddings` | OpenAI-compatible dense text embeddings (`float` / `base64`, Matryoshka `dimensions`, strict overflow) |
| `POST /api/embed` | Ollama-compatible dense text embeddings (`truncate` default `true`, Matryoshka `dimensions`) |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |
| `POST /v1/systemone` | TypeSafe System One structured decision, classification, and scoring |
| `POST /systemone` | alias for `POST /v1/systemone` |
| `GET /admin/vram` | Engine memory plan beside cached device-wide memory diagnostics |
| `GET /admin/stats` | cumulative runtime and Host-work statistics |
| `GET /admin/experts` | live routed-expert counts (with `--expert-stats`) |
| `POST /admin/quiesce` | hold the Engine still at an execution boundary (diagnostic) |
| `GET /admin/residency` | model residency and idle-unload limit |
| `POST /admin/residency` | change the idle-unload limit of the running server |
| `GET /admin/overlays` | loopback-only inventory of loaded runtime overlays, `base_artifact_id`, and server default |
| `POST /admin/overlays` | loopback-only hot-load of a `.ninfer-overlay` file at an Engine quiescence boundary |
| `DELETE /admin/overlays/{id}` | loopback-only hot-unload of a loaded runtime overlay (returns HTTP 409 while active) |
| `POST /admin/overlays/default` | loopback-only update of the default overlay stack applied when requests specify none |
| `POST /v1/overlays/patch-ple` | loopback-only in-VRAM sparse 72-byte NF4 PLE scratch row patch and revert |

`GET /health` returns HTTP 200 with `"status":"ok"` while the Engine can accept work. After an
Engine-wide failure it returns HTTP 503 with `"status":"unavailable"`. Temporary queue
saturation does not make the Engine unavailable. The body also carries the model's residency
([Idle unload and reload](#idle-unload-and-reload)): an unloaded or loading model still answers
HTTP 200 with `"status":"ok"`, because the next request loads it. The endpoint remains
unauthenticated.

Every OpenAI-compatible response carries a unique `x-request-id` header, including streaming and
error responses. Anthropic endpoints use their separate `request-id` contract.

`/admin/vram` schema 2 reports the Engine's startup budget (`plan`), rank-owned
allocations and workspace observations (`resources`), and physical Context pools (`context`)
beside device-wide free
memory from NVML (`device.source` is `cudaMemGetInfo` when NVML is unavailable), the desktop
reserve, and the compute processes on the device. Driver queries refresh at most once every two
seconds; while one is in progress, concurrent requests receive the previous snapshot with its
`device.age_ms`, or HTTP 503 before the first snapshot. The Engine memory plan is read without
waiting for an execution unit, so `/admin/vram` stays responsive under load.
`plan.cuda_graph_calibration_peak_bytes` reports the observed calibration peak; signed
calibration and preparation increments remain separate fields.
`resources.allocations` names physical owned storage; workspace cursor and required/measurement
peaks are separate observations, not estimates of live tensor bytes. The bundled Supervisor
uses this schema. `/admin/stats` schema 2 names session calls, executor polls/flushes and
scheduler yield explicitly; yield is wall time, not measured CUDA execution. `/admin/quiesce`
refuses admission until active requests drain, holds the Engine at an idle boundary for the
requested `hold_ms` (default 0, at most 10000), then resumes; requests that arrive meanwhile wait
and their admission deadlines are extended by the hold. It changes no capacity.

All three generation SSE endpoints emit the standard `: keep-alive` comment after five seconds
without a protocol event. The comment is transport-only: SSE clients ignore it, and it does not
change generated text, event ordering, usage, stored Responses, or request logs. On Linux, accepted
connections also use TCP keepalive and a 15-second `TCP_USER_TIMEOUT`; together with the heartbeat,
a dead or unacknowledging peer is normally cancelled within about 20 seconds, including while the
request is waiting or prefilling. A peer whose TCP stack remains connected and acknowledges data
cannot be distinguished from a reading application; proxies must close their upstream NInfer
connection when the downstream client disappears.

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `model` naming the public model ID, a configured alias or `default`; an omitted or null `model`
  selects it, as llama.cpp does, and any other name is `model_not_found`. Responses report the
  model ID;
- `system`, `developer`, `user`, `assistant`, and `tool` history, plus legacy `function` history;
- string content and ordered text/refusal parts; adjacent parts are preserved without inserted
  separators, and empty wire content remains an empty turn;
- User `image_url` parts, tool-result `image_url` parts used by compatible clients, and the User
  `video_url` extension using HTTP(S) or data URIs; image detail is omitted or `auto`;
- nonnegative `max_completion_tokens` and the legacy `max_tokens` spelling; zero performs prompt
  processing without generation, and llama.cpp's `-1` removes the output limit so the request
  stops at its context capacity;
- `temperature`, `top_p`, presence/frequency penalties, and signed integer `seed`;
- the compatible `top_k` (`0..20`), `min_p` (`0..1`), and `repetition_penalty` sampler extensions;
- up to four non-empty stop strings, applied to both reasoning and answer output;
- `n:1`, text-only `modalities`, and `response_format` `text`, `json_object` or `json_schema`
  (see [Structured output](#structured-output));
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`;
- llama.cpp-compatible terminal `timings`, plus opt-in `timings_per_token` and
  streaming `return_progress` observations;
- function tools, optional `strict:true` argument schemas, `tool_choice` `auto`/`none`/`required`,
  named selection, `allowed_tools`, and `parallel_tool_calls`; assistant tool-call history,
  tool-result messages, and legacy function-call history;
- the top-level `reasoning_effort` field, and llama.cpp's `thinking_budget_tokens` (a positive
  reasoning budget, or `-1` for none) for requests that think;
- `enable_thinking` and `preserve_thinking`, either at top level or in
  `chat_template_kwargs`;
- Assistant `reasoning_content` and `reasoning` history aliases.

Options whose observable behavior the Engine cannot provide are rejected when they request that
behavior. This includes nonzero `logit_bias`, requested log probabilities,
audio/file input or audio output, explicit low/high image detail, web search,
moderation, low/high verbosity, stored Chat Completions, and non-empty legacy `functions`.
Each capability rejection identifies the affected field and the guarantee NInfer cannot provide.

### Structured output

JSON mode and JSON Schema use the standard protocol fields:

| Endpoint | Field |
|---|---|
| Chat Completions | `response_format: {"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"answer","schema":{...},"strict":true}}` |
| Responses | `text.format: {"type":"json_object"}` or `{"type":"json_schema","name":"answer","schema":{...},"strict":true}` |
| Anthropic Messages | `output_config.format: {"type":"json_schema","schema":{...}}` |

`json_object` requires an object root. Schema mode follows the supplied root type and enforces the
[supported assertions](maintainer/constrained-decoding.md#42-json-与-schema-的执行合同), including when
`strict` is omitted or false. Unsupported assertions return HTTP 400 before generation. OpenAI
errors distinguish `invalid_json_schema`, `unsupported_json_schema` and `unsatisfiable_json_schema`;
`param` identifies the request field followed by the schema JSON Pointer. Anthropic uses its
`invalid_request_error` envelope with the schema location in the message. Responses echoes the
selected `text.format` in aggregate responses and SSE response objects.

JSON output accepts spaces, tabs, carriage returns and newlines between structural tokens and
before/after the root value, up to 128 bytes per run; declared property order is retained. Compact
and formatted forms are allowed, including container-valued const/enum entries. The first JSON
constraint compiled in a process takes longer than later ones. Whitespace inside strings remains part of
the value, and schema assertions still apply. State the desired content in the prompt; the schema
is not inserted into it. Only one output constraint may be supplied.

Output limits, context exhaustion and cancellation can leave an incomplete JSON prefix; inspect
the finish reason before treating such a response as normally completed JSON. A schema permitting
arbitrary strings also permits punctuation inside those strings; structural validity does not
guarantee the quality of their content.

Schemas support positional arrays (`prefixItems` plus tail `items`) and inclusive/exclusive
`number` ranges. Bounded numbers use exact int64 integers or finite binary64-compatible decimal
and scientific notation with up to 17 significant digits. Bounds must retain their value when the
schema is parsed; numbers requiring greater precision receive `unsupported_json_schema`.
These capabilities also apply to strict tool parameters.

GBNF, choice and regex are available through the NInfer extension `structured_outputs`
on Chat Completions, Responses and Anthropic Messages. Supply exactly one member:

```json
{"structured_outputs": {"grammar": "root ::= \"yes\" | \"no\""}}
```

```json
{"structured_outputs": {"choice": ["positive", "neutral", "negative"]}}
```

```json
{"structured_outputs": {"regex": "(BUG|TASK)-[0-9]{4}"}}
```

Choice returns one literal string, preserving case and whitespace. The list must be nonempty;
duplicate entries have no extra weight, and an empty-string entry permits empty content.
Regex matches the complete content. It supports character classes, groups, alternatives and
repetition; `.` excludes line terminators, `\d`/`\w` use ASCII ranges, and `\s` includes Unicode
whitespace. Empty regex permits only empty content. Anchors are supported at the ends of top-level
alternatives. Lookaround, backreferences, word boundaries, Unicode properties, flags and unknown
escapes return HTTP 400. See the [language contract](maintainer/constrained-decoding.md#41-gbnf--regex--choice).
Invalid choices and regexes use `invalid_choice` and `invalid_regex`, with the request field in `param`.

These constraints apply to answer content; thinking is separate. GBNF supports recursive rules,
Unicode and repetition. All modes support streaming and all speculative backends. For assistant
continuation, the grammar covers the existing assistant content plus the generated suffix. Completion uses the model's EOS tokens;
output limits and cancellation can produce an incomplete answer. JSON modes can be combined with
active tools; GBNF, choice and regex require no active tools or `tool_choice:"none"`.
Output constraints reject custom stops. OpenAI errors use
`invalid_grammar` for invalid grammars and `constraint_dead_end` for a reachable prefix without a
legal next token. Anthropic reports these through its `invalid_request_error` envelope.
The `grammar` and `guided_*` aliases are not accepted.

Constrained responses include a NInfer `constraint` observation. `branch` is `undecided`, `content`,
or `tools`; `complete` means the committed language can end, and `terminated` means it accepted EOS.
A complete JSON value can therefore have `complete:true`, `terminated:false` and a length finish
reason. The observation also includes `cache` (`hit`, `built`, `waited`), `mask_positions`,
`mask_upload_bytes`, and `timings_seconds` for preparation, CPU mask work and matcher work.
These times are parts of existing request time and can overlap GPU execution.
Streaming sends the observation once: the Chat finish/usage chunk, the Responses terminal response
object, or Anthropic `message_delta`. Unconstrained responses omit it.

Semantically neutral fields do not make an otherwise executable request fail. All-zero
`logit_bias`, `logprobs:false`, `top_logprobs:0`, `verbosity:"medium"`, empty legacy tool controls,
text-only `audio` configuration, and `prediction` are accepted without changing Engine execution.
Metadata, user/safety identifiers, service-tier and prompt-cache hints are likewise advisory.
Unknown top-level fields are ignored.

### Token log probabilities

`logprobs: true` on a Chat Completions request returns
`choices[0].logprobs.content`, one entry per generated token (reasoning tokens and the final stop
token included), in the OpenAI shape: `token`, `logprob`, `bytes`, and `top_logprobs` with up to
`top_logprobs` (0 to 20) alternatives. Every entry also carries `token_id` and `raw_logprob`.
On streaming requests (`stream: true`), `choices[0].logprobs` is delivered on the finish chunk once
generation completes.

All values are read from the target model's logits **before any sampling adjustment**: no
repetition/presence/frequency penalty, no temperature, no `top_k`/`top_p`/`min_p` truncation. They
are the model's own distribution at that position however the token was drawn, so a client can
apply its own temperature scaling for calibration.

- `raw_logprob` is the log softmax over the whole vocabulary.
- `logprob` is the log softmax over the tokens the structured-output grammar allows at that
  position, which is the distribution the sampler could actually draw from. Without
  `response_format` constraints the two are equal. Under a mask `top_logprobs` lists allowed tokens
  only and their probabilities sum to one over the allowed set.
- `logprob_candidates` (NInfer extension): an array of up to 1024 closed-set options, each a string
  that encodes to exactly one token or an integer token id. Every position then also reports
  `candidate_logprobs`, the distribution renormalised over exactly that list, in request order and
  not limited to 20. A candidate the grammar forbids reports the `-9999` floor. Check that each
  option is one token in the context where it appears: a leading space changes the token.
- A thinking-budget control token inserted by the engine is reported with `"forced": true`,
  `logprob` 0 and no alternatives.
- `-inf` is not valid JSON; vanishing or forbidden probabilities report `-9999`.
- `logprob_prompt_positions` (NInfer extension): ascending 0-based indices into the rendered
  prompt's tokens, at most 256, needing `top_logprobs` 0. The response adds
  `choices[0].logprobs.prompt`, one entry per position: the distribution over the token after that
  position, whose `token` is the prompt's own next token with its `logprob` (so summed entries
  score a continuation), plus `candidate_logprobs` when candidates are given. A position beyond the
  prompt is rejected. Every listed position is computed by the request: prefix reuse is limited to
  frontiers at or below the first position. A history assistant turn renders as the selected
  template writes it; where that omits the empty think block the generation prompt carries, the
  model expects `<think>` at the position before its content, so write the block into the content
  (`"<think>\n\n</think>\n\n" + answer`) to read an answer distribution there.

Both `logprobs` and `top_logprobs` (0 to 20) run on the device, copy only the requested scalars
and top-K entries per position, and keep speculative decoding enabled. The Responses API does not
report log probabilities.

With thinking off, the maintained Qwen templates render a continued final assistant message
(assistant prefill) with the same empty think block the generation prompt carries before its
content, so the continuation is conditioned exactly like an answer the model produces.

### Read-only cache participation

`prompt_cache_read_only: true` (NInfer extension, Chat Completions) lets a request start from an
already published prefix while capturing no checkpoint and publishing no continuation of its own.
Use it for one-shot requests, such as single-token classification over a shared document, whose
continuation will never be reused: a burst of them otherwise turns the bounded continuation
catalog over and evicts other conversations' cached state. A read-only request never creates the
shared prefix it reads; some earlier request has to publish it. Because nothing can later resume
from it, a read-only request also skips the prefill split that publishing requests make at the
prompt's rewrite execution frontiers, so a short one-shot prompt prefills in one pass over the
weights instead of two.

### Closed-set scoring: `POST /v1/score`

Scores many isolated questions against one shared prefix in a single call, for closed-set
classification with calibrated probabilities.

```json
{
  "model": "qwen3.8-27b",
  "messages": [{"role": "system", "content": "<instructions and document>"}],
  "questions": [
    {"id": "q1", "content": "Is the invoice overdue? Answer A for yes, B for no.", "candidates": ["A", "B"]},
    {"id": "q2", "content": "...", "candidates": ["A", "B", "C", "D"]}
  ],
  "candidates": ["A", "B"],
  "top_logprobs": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

`messages` is the shared prefix in Chat Completions format. Each of the 1 to 256 `questions`
becomes one user message appended after it, so questions never see each other. `candidates` are
strings or integer token ids; a question without its own list uses the top-level default. Each
question takes one of two forms, reported as `form`:

- `token`: every candidate is one token. One greedy request reads the distribution over the
  candidates at the first generated position (`candidate_logprobs`, `top_logprobs`,
  `outside_mass`). A question may carry its own `response_format`; the scored position is always
  the first generated token, so a format whose first token is punctuation (a JSON string quote) is
  not useful here.
- `text`: some candidate spans several tokens. One request per candidate renders it as the
  continued final assistant turn and reads the
  log-probability of each of its tokens at its prompt position. `candidate_logprobs[].raw_logprob`
  is their sum, the candidate's conditional log-probability; `logprob` renormalises the sums over
  the list; `tokens` lists the per-token entries with their positions, so a client can apply its
  own length normalisation. Token ids cannot be mixed into such a list, `response_format` does not
  apply, and the form needs thinking off. Cost is one prefill of the question and candidate per
  candidate, all reading the shared prefix. Scoring starts at the frontend's exact supplied-content
  boundary in that continuation; template-inserted content such as an empty thinking block is
  excluded. A template without an exact token boundary there cannot score that text candidate.

Every result also carries `entropy` (nats) and `margin` (top-two probability ratio) of its
distribution.

The response lists results in question order:

```json
{
  "object": "score", "model": "qwen3.8-27b",
  "results": [
    {"id": "q1", "index": 0, "token": "A", "token_id": 32,
     "candidate_logprobs": [{"token": "A", "token_id": 32, "logprob": -0.02, "raw_logprob": -0.03, "bytes": [65]}],
     "top_logprobs": [], "outside_mass": 0.004, "cached_tokens": 0}
  ],
  "usage": {"prompt_tokens": 12400, "cached_tokens": 6100, "completion_tokens": 2}
}
```

`candidate_logprobs[].logprob` is renormalised over the candidate list, `raw_logprob` is
vocabulary-wide, and `outside_mass` is the vocabulary-wide probability the model put outside the
list. A question that fails reports `{"id", "index", "error"}` in its slot and does not fail the
call.

The endpoint is orchestration over the ordinary Engine route, not a fused batch: the first question
carries an explicit shared-prefix boundary at the end of `messages` (and no implicit write
candidate), which prefills and publishes the prefix once; the remaining questions then run one at
a time against that prefix, read-only in the context cache. The published prefix stays in the
cache under normal retention, so a later call over the same `messages` starts warm.

A string `name` on a `tool` message is accepted as an ignored, output-neutral compatibility
extension for clients that mirror the function name onto tool results. It does not participate in
tool identity, prompt rendering, or output. Non-string values are malformed; non-empty names on
other message roles remain unsupported because they carry participant identity that the loaded chat
template cannot represent.

Chat Completions and Responses apply `repetition_penalty` through the native sampler (including
MTP and DFlash2). It must be positive and finite in FP32; malformed, non-positive, overflowing, or
underflowing values return a field-specific HTTP 400 on `repetition_penalty`. Omission or `null`
inherits the server/model default; an explicit `1` overrides that default with the neutral value.
Values above `1` discourage tokens present in the prepared prompt or generated history; values
below `1` encourage them. Raw model logprobs remain unchanged.

For commonly generated OpenAI-compatible payloads, `mm_processor_kwargs` is accepted when empty
or containing only null values. String-form image/video URLs are also accepted.

Malformed protocol values return field-specific HTTP 400 errors. Invalid media sources, bytes, or
decoded content use `invalid_media`; remote fetch and timeout failures retain their dedicated
server-error codes. Failures in the normalized prompt contract use `invalid_prompt`; typed capacity
and availability failures retain their dedicated codes. Internal invariant failures are not
relabeled as client input errors. When the chat template itself rejects a request, the message is
the template's own `raise_exception` text (or the interpreter's cause) after the template's source
name, without a template trace. Malformed tool history rejected during chat-template
preparation returns HTTP 400 with `invalid_prompt`.

The request `model` must be the public model ID (the artifact `metadata.name` by default, falling
back to its architecture name when absent, or the explicit `--model-id` override), a configured
`--model-alias`, or `default`.
Reasoning is returned separately as `reasoning_content`; answer text remains in `content`.

For non-strict tools, a direct parameter `type`, or an `anyOf`/`oneOf` composed entirely of
explicit primitive types, selects the parameter encoding before generation. String-admitting hints
use raw text, including empty strings, with incremental JSON escaping. Explicit non-string hints
use JSON value text and stream without changing numeric lexemes or object member order. The JSON
codec uses the existing tool representation domain, including finite numbers and Unicode scalars. Basic
constraints enforce JSON syntax, not the hinted type: an integer hint can produce `"tomorrow"`,
which remains a string with a schema-mismatch diagnostic. Bare non-JSON text, empty JSON blocks,
and non-JSON booleans such as `True` are not repaired or omitted.

Unknown names and unsupported type hints use parameter-buffered inference: trim outer format
whitespace, retain valid JSON text, otherwise encode it as a string. An opening `{`, `[` or `"`
does not commit an inferred parameter to JSON before its delimiter. These ambiguous parameters can
still have parameter-sized output delays. NInfer does not apply defaults, enforce required fields,
or perform recursive JSON Schema validation on this non-strict route.

On the unconstrained route, string parameters preserve function/tool-call markers and balanced nested
`<parameter=...>...</parameter>` text as value bytes. The Qwen wire format has no delimiter escape,
so an unmatched nested parameter opener or a standalone `</parameter>` cannot be represented
unambiguously. After a declared function header has started, malformed structure fails that request
with `invalid_tool_output`; earlier tool events are never retracted into ordinary content.
An unrecognized header on the free-generation route can still be returned as text.

### Prompt hidden states: `POST /v1/hidden_states`

Runs one prefill pass over a prompt and returns the hidden state of every prompt token at the
layers you name. Nothing is generated. It lets another program use the resident model as a text
and vision encoder.

```json
{
  "model": "qwen3.8-27b",
  "messages": [
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
      {"type": "text", "text": "A red door, lit from the left."}
    ]}
  ],
  "layers": [-2, 15, 47, 55, 63],
  "enable_thinking": false
}
```

`messages` is in Chat Completions format, including image parts, and goes through the model's
chat template. `model` is optional. `enable_thinking` defaults to `false`; a
`chat_template_kwargs` object replaces it when present.

Name the layers with `layers`, an array of 1 to 8 integers, or with a single `layer`; sending
both is an error, and sending neither reads the final normalized state (when `tap_point` is
omitted or `"post_layer"`).

An optional `tap_point` field selects which per-block hook point is captured:

| `tap_point` | Captured tensor | Allowed layers | Values per token on Qwen4 |
|---|---|---|---:|
| `"post_layer"` (default) | residual stream after the block (`0..N-1`), raw embedding (`-2`), or final normalized state (`-1`) | `-2`, `-1`, `0..N-1` | `streams x hidden_size` (`-2`, `0..N-1`) or `hidden_size` (`-1`) |
| `"attn_input"` | pre-attention RMSNorm input fed into the mixer | `0..N-1` (explicit) | `hidden_size` |
| `"attn_output"` | attention / mixer output (after active overlays) | `0..N-1` (explicit) | `hidden_size` |
| `"mlp_input"` | pre-MLP RMSNorm input fed into the FFN / MoE | `0..N-1` (explicit) | `hidden_size` |
| `"mlp_output"` | FFN / MoE output (after active overlays) | `0..N-1` (explicit) | `hidden_size` |

Block tap points (`attn_input`, `attn_output`, `mlp_input`, `mlp_output`) require explicit
non-negative block indices (`0..N-1`) and are currently supported on Qwen4Exp models.

| Layer | Hidden state (`tap_point: "post_layer"`) |
|---|---|
| `0` to `N-1` | the residual stream after that block |
| `-1` | the output of the final normalization |
| `-2` | the input embeddings, before the first block |

On the Qwen4 architecture (Qwen4-35B-A3B and Qwen3.8-Flash-Next) the residual stream is several
parallel streams, so a residual tap returns all of them: `hidden_size` in the header is the
stream count times the model's hidden size (4 x 2,048 = 8,192 for Qwen4-35B-A3B), and each
token's row holds the streams one after another.

| Layer on Qwen4 | Hidden state | Values per token |
|---|---|---:|
| `0` to `N-1` | the streams after that block: the output of that decoder layer in the reference implementation | streams x hidden size |
| `-2` | the streams before the first block: every stream holds the input embedding, or the vision feature at an image position | streams x hidden size |
| `-1` | the mixed and normalized output that the output head reads (`last_hidden_state`) | hidden size |

One response has one `hidden_size`, so on Qwen4 `-1` cannot be combined with other layers; such
a request is refused with status 400.

The request runs its own prefill: it neither reuses a cached prefix nor writes one.
`prompt tokens x layers` may not exceed 262,144. A Qwen4 residual layer is four times as wide
as the final output, so the same token and layer count returns four times the bytes (16,384
per token and layer on Qwen4-35B-A3B).

The response is `application/octet-stream` in three parts:

1. 8 bytes: the header's length in bytes, as a little-endian unsigned 64-bit integer.
2. The header, a UTF-8 JSON object.
3. The states: `seq_len x num_layers x hidden_size` little-endian bfloat16 values. Each token's
   row holds its layers in the order you asked for them.

| Header field | Value |
|---|---|
| `model` | the model id that answered |
| `seq_len` | prompt tokens, after the chat template and image expansion |
| `num_layers`, `layers` | how many layers, and which, in payload order |
| `layer` | the block index when one non-negative `layer` was asked for, else `null` |
| `tap_point` | the resolved tap point (`"post_layer"`, `"attn_input"`, `"attn_output"`, `"mlp_input"`, or `"mlp_output"`) |
| `hidden_size` | values per token per layer; on Qwen4 see the tables above |
| `dtype` | `"bf16"` |
| `token_ids` | the prompt's token ids |
| `token_types` | per token: `0` for text, `1` for an image position |
| `token_texts` | each token's bytes as text; bytes that are not valid UTF-8 are replaced |
| `token_byte_lens` | each token's length in bytes, for aligning with another tokenizer |
| `prefill_ms`, `vision_ms` | time spent in prefill and in the vision tower |

Errors use the Chat Completions error object.

### Tool constraints

The three protocols share one constrained tool implementation:

| Choice | Generated calls |
|---|---|
| `auto` | Text or calls; zero to many |
| `none` | No tool calls; declarations remain in the prompt |
| OpenAI `required` / Anthropic `any` | One or more calls |
| OpenAI named function | Exactly one call to that function |
| Anthropic named `tool` | One or more calls to that tool |
| OpenAI `parallel_tool_calls:false` / Anthropic `disable_parallel_tool_use:true` | At most one call; exactly one when a call is required |

OpenAI `allowed_tools` supports `auto` and `required`. Chat Completions entries use the documented
`{"type":"function","function":{"name":...}}` shape; the flat `{"type":"function","name":...}`
spelling of the Responses API is accepted too. Selection changes generation permissions,
while all declarations retain their original order in the prompt. Requests with tools enable
**basic structural constraints by default**, including ordinary `auto` calls without `strict`.
The model can answer normally or start a tool call; a call must use the model's tool framing and a
declared function name.

Non-strict parameter names and order remain open. Encoding hints do not enable strict schema
assertions, so open objects, root unions, and unsupported assertions remain usable. Each call's
top-level parameter names are unique: repeated names are excluded during sampling, including
speculative lookahead. Different calls can reuse the same names. Previously published values are
never overwritten.
`strict:true` additionally enforces the parameter contract below.

Top-level `tool_constraints:"auto"` opts into request-driven constraints: ordinary non-strict
`tool_choice:"auto"` then uses free generation. Strict tools, selection/count restrictions, and
`tool_choice:"none"` still enforce their requirements. `tool_constraints:"basic"` is the default.

With JSON object/schema output, `auto` permits either a JSON answer or a complete tool-call sequence.
Required/named choices permit calls for that turn; after supplying the tool result, use `auto` for
the final JSON answer. `none` permits only JSON. The JSON schema is validated on every turn.
This combination enforces tool framing even with `tool_constraints:"auto"`; `strict` continues to
control argument-value validation. Tool markers inside JSON strings remain ordinary string data.

A function's `strict:true` also constrains its argument values against its schema. Its parameter
root must reduce to a `type:"object"` schema with `additionalProperties:false`, including supported
`allOf` and local-reference combinations.
Properties are emitted in declaration order; optional properties may be omitted. Root
const/enum/unions are not supported. Values use the supported JSON Schema subset described above.
Top-level pure string parameters use raw text and preserve whitespace. Other values use JSON;
a top-level string/non-string union (such as string/null) is rejected because the Qwen parameter
format cannot distinguish those branches. Such unions inside JSON objects or arrays are supported.
Raw values cannot contain the delimiter `\n</parameter>`; unsatisfiable required values are rejected.
Integer arguments use signed 64-bit values; number arguments use finite binary64-compatible
representations. Unsupported schemas fail with HTTP 400 before generation.

For `auto` without JSON output, text can precede the first call. Required/named choices start directly with calls
(after thinking, if enabled). Once a constrained call starts, the suffix consists of complete calls
and model EOS. Active tool constraints require model EOS and reject custom stop strings.
For ordinary non-strict auto calls that need custom stops, select `tool_constraints:"auto"`.
Tool names are published as soon as their complete declared header is recognized. Parameters are
JSON-encoded incrementally, including within long strings and JSON containers; concatenating a
call's argument deltas produces its final `arguments_json`. Each call has stable wire identifiers
from start through completion. A completed call is closed immediately, before the request terminal.

Token and context limits retain `length`/`max_tokens`/Responses `incomplete` and preserve the exact
published parameter prefix. No missing JSON punctuation is invented. Custom stops retain Chat
`finish_reason:"stop"` even when an earlier call completed. Chat aggregate responses can contain
partial argument strings; Responses retain incomplete function Items, including in stored
responses. Only complete calls enter Responses conversation history; a result referencing an
incomplete call is rejected as invalid tool history. Anthropic aggregate `tool_use.input` remains a
complete object, so incomplete calls are omitted there. Cancellation closes transport without a
successful terminal. Malformed free output fails only its request with `invalid_tool_output`
(HTTP 500, or a protocol error event after SSE starts). A constrained output/decoder disagreement
is an internal contract error. Responses failure snapshots retain already-published item IDs and
argument text; partial calls never become executable history.

Assistant continuation may finish a partial call; a prefix containing a completed call is rejected.
The resumed call emits its seeded arguments once as initialization, followed by newly generated
deltas. Ordinary text continuation still emits only its new suffix; seeded bytes are not billed as
newly generated tokens.

Messages enter the selected template in their input order. The maintained Qwen templates keep
system/developer messages at their original positions.

Prompt-bearing JSON objects retain their received member order through request parsing and prompt
rendering, including tool schemas and historical tool inputs. Canonical model-origin tool arguments
retain that member order in aggregate and streaming responses, so an unmodified replay reconstructs
the same ordered tool call. NInfer does not canonicalize semantically equivalent JSON: if a client
reorders members, inserts defaults, or otherwise rewrites a tool object, the changed rendered input
does not match the model-held endpoint and can reuse only an earlier exact checkpoint.
Generated token segmentation can also differ from re-encoding the same text, limiting prefix reuse.

`--chat-template FILE` selects a local Jinja template; by default, the server uses the template
stored in the artifact. See the [CLI guide](cli.md#text-input) for an example.

Control-token spellings quoted in message content, tool data or ordinary template kwargs are
encoded as text. Media placeholders come from the template and bind to actual image/video inputs.

`chat_template_kwargs` passes a JSON object to the template in Chat Completions, Responses and
Anthropic Messages. Values duplicated in typed request fields must agree. Null standard options
mean unspecified; other null values remain `none`. Messages, tools, generation mode and tokenizer
special tokens cannot be overridden through kwargs.

`--thinking-budget N` sets a positive default thinking-token cap for requests that start
in thinking mode. Non-thinking requests receive no cap. It may coexist with `--no-thinking`
because requests can explicitly enable thinking. Anthropic
`thinking:{"type":"enabled","budget_tokens":N}` overrides this default for that request.

Add `--thinking-budget 512` to the startup command to cap model-origin thinking at 512
tokens for every thinking-enabled request.

At the cap boundary, Engine first honors a natural `</think>`, stop condition, cancellation, or
total output/context limit. If thinking remains open, it commits Qwen's canonical early-close
guidance and close marker to the same model sequence without sampling, streams the guidance as a
reasoning delta, and continues normal content or tool-call generation. Inserted tokens count in
completion usage and the request's `max_tokens`/`max_output_tokens` budget. If the effective output
capacity extends past the cap but cannot fit the complete tokenizer-derived control suffix plus one
post-close model token, preparation is rejected with HTTP 400 code
`thinking_budget_capacity_insufficient` rather than partially inserting control. The server does
not promise that the model will emit nonempty content or a tool call after the marker.

For Chat Completions, top-level `reasoning_effort` and `chat_template_kwargs.reasoning_effort` name
the same option and must agree. `reasoning_effort: "none"` requests disabled thinking with any
template. The selected template decides which other standard values (`minimal`, `low`, `medium`,
`high`, `xhigh`, `max`) exist: at startup, NInfer renders one user turn with each effort and records
the efforts the template accepts and the one it renders by default. The maintained Qwen3.8 template
accepts `low`, `medium` and `xhigh` (default). Any other effort returns HTTP 400 with code
`reasoning_effort_not_supported` on `reasoning_effort` before the prompt is rendered, and the
message lists the accepted efforts, for example
`Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low.` A template
that renders every effort like an unspecified one (the Qwen3.6 template) does not interpret
reasoning effort; any effort other than `none` then returns
`the loaded chat template does not support reasoning effort` with the same code. Conflicting explicit
`enable_thinking` and effort values return `conflicting_template_option`.

`preserve_thinking` controls reasoning retention according to the selected template. Request
options override server defaults set with `--no-thinking` and `--preserve-thinking`. Unless a
request or `--preserve-thinking` asks to keep it, closed-turn assistant reasoning sent back in the
history is dropped, even where the template would keep it by default (Qwen3.8). Unspecified
thinking and effort options use the template's defaults.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage. Aggregate and streamed usage include cached prompt tokens
and reasoning-token details; choices carry `logprobs: null` when log probabilities were not
requested, and aggregate assistant messages carry `refusal: null` because refusal output is not
supported.

### llama.cpp-compatible request observations

Every successful Chat Completions response includes a top-level `timings` object. This is a
llama.cpp-compatible response extension, not an OpenAI field. In a stream it is attached to the
last JSON chunk before `[DONE]`: the empty `choices` usage chunk when
`stream_options.include_usage` is true, otherwise the finish-reason chunk.

```json
{
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 83.0,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 129,
    "predicted_ms": 1140.0,
    "predicted_per_token_ms": 8.90625,
    "predicted_per_second": 112.28070175438596
  }
}
```

`cache_n` is the exact Engine-proven reused prompt prefix and `prompt_n` is the remaining prompt
suffix, so `cache_n + prompt_n` equals `usage.prompt_tokens`. Prompt time starts when admission
commits that exact reuse choice and ends when the first output token is committed. Generation time
starts at that first token and ends at the last committed output token. Accordingly, generation
speed uses `max(predicted_n - 1, 0)` token intervals; the first token belongs to prompt latency and
is not counted again as a decode interval. Zero-token, one-token, zero-duration, and exact-cache-hit
cases report finite zero rates rather than `NaN` or infinity. Speculative requests additionally
include terminal `draft_n` and `draft_n_accepted` when draft work occurred.

Set top-level `timings_per_token: true` on a streaming request to attach the latest cumulative
timing snapshot to each visible reasoning or content chunk. This does not enable terminal timings,
which are always present. A model commit that is temporarily hidden by UTF-8, stop-string,
reasoning, or tool-call buffering still advances the cumulative token count; the next visible chunk
observes that committed frontier. The option increases response serialization and transport volume
and is off by default.

Set top-level `return_progress: true` together with `stream: true` to receive prompt-processing
chunks:

```json
{
  "prompt_progress": {
    "total": 8192,
    "cache": 4096,
    "processed": 6144,
    "time_ms": 41
  }
}
```

The initial event has `processed == cache`. Later cumulative events are published only after the
corresponding prefill unit commits, may be coalesced when the consumer is slower than prefill, and
never move backwards. The final event has `processed == total` and precedes the first output delta.
For an exact full-prefix hit, the initial event already has `cache == processed == total` and no
synthetic prompt work is reported. `time_ms` is elapsed wall time since committed admission;
clients may calculate actual suffix progress as `(processed-cache)/(total-cache)` when the
denominator is nonzero.

### llama.cpp web UI

llama.cpp's web UI (`llama-ui`, shipped with llama.cpp 0.5.0) runs against NInfer as a single-model
llama.cpp server. At startup it reads `GET /props`; NInfer answers with the values its loaded Engine
determines:

```json
{
  "default_generation_settings": {"n_ctx": 131072},
  "total_slots": 8,
  "model_alias": "qwen3.8-27b",
  "model_path": "qwen3_8_27b_nvfp4.ninfer",
  "role": "model",
  "modalities": {"vision": true, "audio": false, "video": false},
  "chat_template": "{%- set image_count = namespace(value=0) %}..."
}
```

`n_ctx` is `--max-context`, `total_slots` the effective `--max-concurrency`, `model_alias` the
public model ID, `model_path` the artifact file name, and `vision` follows `--vision`. The chat
template is the Jinja source prompts are rendered with (the artifact's own, or `--chat-template`);
the UI inspects it to offer its thinking toggle. llama.cpp's sampling `params`, special tokens and
`build_info` are omitted, so the UI's settings show no server defaults: NInfer's sampling defaults
depend on whether the request thinks. A `?model=` query returns the same properties.

The UI calls relative paths, so it must be served from the same origin as the API. On Windows the
Supervisor serves it as a [web frontend](windows-app.md#web-frontends). Elsewhere, use a reverse
proxy that serves its files and forwards `/v1/*`, `/props`, `/health`, `/slots`, `/tools`, and
`/models*` to NInfer without buffering streams. `--cors` does not affect it. Its chat requests
omit `model`, send `timings_per_token`, and put its thinking toggle in
`chat_template_kwargs.enable_thinking`; answers stream `content` and `reasoning_content` deltas
with the timings above. Its reasoning-effort menu sends `thinking_budget_tokens`. Every request
also carries the UI's browser tools (`get_datetime`, `get_info`); tool calls stream as ordinary
`tool_calls` deltas, the UI asks the user before running one in the browser, and it returns the
result as a `tool` message.

llama.cpp-specific features without an NInfer route stay unavailable, and the UI degrades as it does
against a llama.cpp server started without them: `/slots` (the UI then assumes idle slots), server
`/tools` and MCP proxying (the UI logs the 404 and keeps its browser tools), `/v1/chat/completions/control` behind the "Skip reasoning" button, the
resumable-stream routes (`/v1/stream`, `/v1/streams/lookup`) that reattach a stream after a dropped
connection or reload, and router-mode `/models` loading. `reasoning_format` is ignored: reasoning
is always returned separately. Audio and llama.cpp's `input_video` content part are not accepted.

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. The current Vision runtime also
has a 32,768 merged-token envelope (131,072 raw patches); the effective Vision limit is therefore
`min(--max-context, 32768)`. There is no fixed image/video item-count limit: item count is admitted
through aggregate source-byte, decoded-pixel, raw-patch, Vision-token, and live-memory budgets.

Media cache misses run as independent decode → resize → BF16-pack tasks on a bounded host worker
pool. Prepared payloads are keyed by SHA-256 of the acquired bytes plus modality, so repeated media
in later requests reuses the exact immutable BF16 patch input; concurrent identical misses use one
single-flight build. `--media-cache-capacity` bounds LRU-retained payloads, while
`--media-live-capacity` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. A request-level preparation gate derived from the live limit prevents concurrent partial
builds from deadlocking the memory account.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, including
the prepared token count and configured context ceiling. A media preprocessing resource rejection
returns HTTP 400 `media_budget_exceeded`. HTTP 413 `request_too_large` is reserved for a raw request
body that exceeds `--max-request-size` before JSON parsing, on the wire or once decoded (see
[Request and response compression](#request-and-response-compression)); it is not used for
model-context or media resource errors.

## OpenAI prompt caching

Chat Completions and Responses translate OpenAI cache hints into optional shared-prefix write
candidates:

- omitted `prompt_cache_options` creates a default implicit candidate at the end of the latest
  cacheable content part;
- `mode:"implicit"` requests the same automatic candidate explicitly;
- `mode:"explicit"` disables that implicit write for the request;
- `prompt_cache_breakpoint:{"mode":"explicit"}` on supported content creates an explicit
  candidate.

The automatic candidate precedes the message closing tokens, allowing reuse when the same message
body grows and its previous tokens remain an exact prefix. An explicit marker keeps its requested
location. Responses applies this policy after expanding stored history.

One request carries at most four writes. Explicit markers take precedence: four explicit candidates
leave no extra slot for an automatic candidate. If more explicit markers appear in the history, the
latest four remain write candidates. Exact reads of already-published prefixes do not require the
request to repeat a marker.

These fields are optimization hints. A legal boundary that cannot be represented as an exact
rendered-token frontier is ignored without changing prompt content. `prompt_cache_key` is not an
Engine session key or prefix identity. Valid TTL/retention values are accepted, but NInfer does not
promise their wall-clock residency; physical retention follows the resource scheduler.

## OpenAI Responses Core

NInfer implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
supported model instances use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | NInfer Responses Core contract |
|---|---|
| `model` | required non-empty string: the public model ID (artifact-derived or `--model-id`), a `--model-alias`, or `default`; the Response reports the model ID |
| `input` | string or typed Item array; it may be omitted or empty only when `previous_response_id` already supplies a user query |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | non-negative integer; omission executes with `--max-tokens` but remains `null` in the Response object |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `client_metadata` | Codex client extension; an object or `null`, accepted as opaque tracing metadata with no generation effect |
| `reasoning.effort` | `none` requests disabled thinking; another standard effort must be one the selected template accepts, otherwise `reasoning_effort_not_supported` on `reasoning.effort` (see [Chat Completions](#openai-chat-completions)) |
| `chat_template_kwargs` | template parameters as a JSON object; standard options merge with typed fields |
| `preserve_thinking` | alias for `chat_template_kwargs.preserve_thinking`; conflicting values are rejected |
| `text.format` | `text` (default), `json_object`, or `json_schema`; see output constraints above |
| `tools` | direct function definitions or namespace groups containing function definitions; see below |
| `tool_choice` | `auto`, `none`, `required`, a named function, or function-only `allowed_tools` with mode `auto`/`required`; namespaced selection carries both `namespace` and `name` |
| `parallel_tool_calls` | `true` by default; `false` enforces at most one call |
| `max_tool_calls` | non-negative integer accepted as a hosted-tool no-op; NInfer does not execute hosted tools |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | omitted or `0` |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | omitted or an empty array |
| `stream_options.include_obfuscation` | optional boolean; accepted as a transport hint, but this local server emits no padding |
| cache and client hints | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, and explicit breakpoints follow [OpenAI prompt caching](#openai-prompt-caching); `safety_identifier` and `user` are accepted as client hints |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `refusal` | assistant-message replay part; its text enters assistant history |
| `input_image` | user- or assistant-message part with HTTP(S) or data-URI `image_url`; detail omitted or `auto`; requires server `--vision` |
| `input_video` | NInfer extension with HTTP(S) or data-URI `video_url`; requires server `--vision` |
| `reasoning` | raw replay Item with `reasoning_text` content; summary/encrypted metadata may accompany raw text but cannot replace it |
| `function_call` | completed assistant call with optional `id` and namespace, plus required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed result with required `call_id` and optional matching name/namespace assertion; `output` may be a string or a non-empty array of `input_text`/`input_image` parts |

Contiguous assistant-owned Items form one assistant history turn in the representable order
`reasoning` -> assistant message content -> `function_call`. Multiple message Items append their
content parts, multiple calls retain declaration order, and a reasoning-only turn is retained. A
user, system, developer, or `function_call_output` Item ends the group; an order that would require
rearranging assistant content fails with `invalid_assistant_history`. Results are validated by
`call_id` and reordered to call declaration order before prompt rendering; unknown, duplicate, or
unrepresentable partial result sets fail with `invalid_tool_history`. Canonical input Items retain
client order. Input Item IDs are preserved when supplied and generated otherwise; duplicate IDs
fail.

System and developer message Items retain their positions in the input array. Top-level
`instructions` is represented as a leading developer turn for the current request; target-specific
role lowering occurs only in the Qwen family frontend.

An `input_text`, `input_image`, or tool-result part may carry
`prompt_cache_breakpoint:{"mode":"explicit"}`. Write selection follows
[OpenAI prompt caching](#openai-prompt-caching); boundaries affect reuse opportunities, not prompt
identity or output semantics. String message status/phase metadata is accepted but has no Qwen
prompt representation.

`input_file`, `input_audio`, image `file_id`, non-`auto` image detail, reasoning metadata without raw
reasoning text, partial tool Items, and other Item/content types are not supported. HTTP media URLs
stored in a response chain are fetched again when that chain is continued; use data URIs when the
historical media bytes must be immutable.

### Function tools

Responses function definitions may be declared directly rather than inside Chat Completions'
nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": false
  },
  "strict": true
}
```

They may also be grouped in a Responses namespace:

```json
{
  "type": "namespace",
  "name": "mcp__weather",
  "description": "Weather service",
  "tools": [{"type": "function", "name": "get_current"}]
}
```

NInfer gives each namespace/function pair a distinct internal Engine identity and restores the
separate `namespace` and `name` fields in aggregate output, SSE events, and replayed Items. The same
function name may therefore appear in different namespaces. Namespace members remain ordinary
client-executed functions; this does not add a remote MCP executor.

NInfer renders these definitions in the Qwen prompt and parses model output into separate
`function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
`call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item in
a later request. Selection and strict argument enforcement follow the common tool contract above.

Hosted tools, remote MCP tools, custom free-form tools, deferred loading, output schemas, and
caller restrictions that exclude direct invocation remain unsupported.

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or
`cancelled` in `status`, and a typed `output` array. NInfer may emit:

- a `reasoning` Item containing raw `reasoning_text` and an empty summary;
- an assistant `message` containing an `output_text` part;
- one or more `function_call` Items.

Ordinary model/string stops produce `completed`. Output-token or context-capacity exhaustion
produces `incomplete` with `incomplete_details.reason: "max_output_tokens"`. Errors accepted after
an SSE response has started produce `response.failed`; validation and preparation errors remain
normal HTTP error responses. `completed_at` is populated only for completed Responses. A
reasoning-only incomplete result contains no invented empty assistant message.
An already closed reasoning or message Item retains `completed` when a later tool call is
interrupted. Item completion is independent of the enclosing Response's terminal status.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
checkpoint-proven prompt prefix reused by Engine. `output_tokens` is the count of accepted generated token
IDs, including a withheld stop token when applicable. `reasoning_tokens` is counted in the Qwen
output decoder while accepted tokens are still in the reasoning channel; it is not estimated by
re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

Function arguments use `response.function_call_arguments.delta` and `.done`. IDs, output indices,
and content indices remain stable, and concatenated deltas equal the terminal Item. Responses SSE
does not emit the Chat Completions `[DONE]` sentinel. With tools enabled, ordinary answer text and
recognized tool arguments both stream incrementally. Only undecided framing and value-normalization
bytes are held. An unrecognized free-generation tool header is returned as text; errors after a
recognized header produce `response.failed` without retracting earlier events.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so compatible
checkpoint reuse applies naturally.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
rendering and identity still determine reuse. Changing the boolean alone never invalidates an exact
checkpoint already proved compatible by the model runtime.

For Engine-local reuse, a stored root Response receives one bounded session key derived from its
response ID, and every `previous_response_id` child inherits that key. `store:false` roots remain
anonymous; a `store:false` child may read its inherited session checkpoint but does not replace the
stored chain's latest endpoint. Response-store eviction or deletion removes the HTTP object, not an
independently retained Engine checkpoint; the latter remains bounded by the Engine's own retention
and pressure policy. No session key or cache marker is added to the HTTP schema.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found`; stream recovery and non-empty `include` are rejected rather than ignored |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`); image URLs are redacted unless `include=message.input_image.image_url` |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A single Response larger than the configured store
capacity fails with `response_store_capacity_exceeded` rather than silently pretending it was
stored.

### Responses input token count

`POST /v1/responses/input_tokens` uses the same prompt path as Create and does not run generation.
It accepts `model`, `input`, `instructions`, `previous_response_id`, reasoning, function tools and
tool choice, supported text/truncation values, and the `preserve_thinking` extension. Parent lookup,
call-ID normalization, template rendering, and media expansion are therefore identical to the
corresponding Create request:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management, hosted
moderation, non-empty `include`, background execution, compaction,
files/audio, and OpenAI-hosted/MCP/custom tools. These are compatibility boundaries, not silently
accepted placeholders.

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint accepts top-level System text, ordered User/Assistant/System history, text and image
blocks, Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
and Anthropic SSE. Consecutive User or Assistant messages are joined without adding separators.
Mid-conversation System messages retain their input position. A final text-only Assistant message
is an Assistant prefill: generation continues its existing text instead of opening another turn.
Assistant prefill cannot contain media, Thinking, or tool calls and cannot start with Thinking
enabled.

Claude Code may place its attribution metadata in the first block of a top-level System array. If
that block is a text block beginning exactly with `x-anthropic-billing-header:`, NInfer consumes the
whole block before token counting, prompt preparation, and cache identity construction. The rule is
positional: a string-form System value, a later array block, or an inline System message with the
same text remains ordinary prompt content. A `cache_control` marker attached to the consumed block
is consumed with it rather than moved to adjacent content.

`max_tokens` is optional for local clients and otherwise uses `--max-tokens`; a positive
value is the complete output budget. `max_tokens:0` is rejected because NInfer does not expose a
completed zero-output cache-prewarm lifecycle. `temperature`, `top_p`, `top_k`, and
`stop_sequences` enter Engine execution. A matched custom stop is returned as
`stop_reason:"stop_sequence"` together with the actual `stop_sequence`; context exhaustion returns
`model_context_window_exceeded`.

Thinking supports `disabled`, `adaptive`, and `enabled`. Enabled Thinking requires
`budget_tokens >= 1024` and less than `max_tokens`, and that budget is passed to Engine. Visible
Thinking is returned with an opaque compatibility signature; SSE emits its `signature_delta`
before closing the block. Request lowering reconstructs the local prompt from the visible
`thinking` text and treats `signature` as non-semantic transport metadata, so retained history
remains usable across serve restarts.
`display:"omitted"` is rejected because NInfer cannot provide Anthropic's
encrypted hidden-reasoning restore semantics. `preserve_thinking` remains a NInfer extension for
closed-turn reasoning history. `output_config.effort` follows the Chat Completions effort rules: an
effort the selected template does not accept returns `invalid_request_error` with code
`reasoning_effort_not_supported` on `output_config.effort` and the list of accepted efforts.

User-defined tools support `name`, `description`, object `input_schema`, `input_examples`, and
`strict`. `tool_choice` accepts `auto`, `none`, `any`, or named `tool`; `disable_parallel_tool_use`
enforces a single-call limit. See the common tool contract above for schema and framing details.
Deferred tools, tools that exclude direct model calls, Anthropic-provided/server tools, toolsets,
MCP, and containers remain unsupported. `tool_result` preserves text/image order and marks
`is_error:true` explicitly in the model prompt. For a visible Assistant tool-use turn, the next
User turn must provide exactly one leading result for every declared ID; valid results are matched
by ID and normalized to call order. A history that begins with results remains valid as a truncated
or imported conversation.

Anthropic `content_block_start` publishes a tool's ID and name before its input. Set the per-tool
`eager_input_streaming:true` to receive `input_json_delta.partial_json` fragments within parameter
values. With the field omitted or false, the adapter buffers each parameter until its value has
been decoded, then flushes it. Both policies use the same Engine events and final argument values.
An eager stream can end with incomplete JSON at an output limit; inspect the terminal stop reason.

Block-level ephemeral `cache_control` on tools and supported System/User/Assistant/tool-history
blocks creates explicit shared-prefix candidates. At most four distinct block-level breakpoints are
accepted. Request-level `cache_control` targets the last cacheable block: it merges with an explicit
breakpoint at the same target and TTL, conflicts at the same target with a different TTL, and needs
an available fifth slot when four different explicit targets already exist. TTL must be `5m` or
`1h`; it is a protocol hint, not a wall-clock residency guarantee.

NInfer maps representable boundaries to exact prompt frontiers and ignores a legal but
unrepresentable advisory boundary without changing the prompt. Reuse still requires exact rendered
identity and can read an existing owner without another `cache_control`. Aggregate usage reports
verified reused tokens in `cache_read_input_tokens` and leaves cache creation unknown. Streaming
emits `message_start` after Engine admission commits the prefix selection and before
transfer/prefill output, so its uncached/cache-read split is already exact; terminal cumulative
usage matches the aggregate response.

Documents, Search Results, Files, Structured Outputs, server-tool results, container uploads, and
other execution-dependent blocks are rejected with the missing capability identified. Metadata,
service tier, inference geography, protocol-version/beta headers, cache TTL, and unknown advisory
fields do not block an otherwise executable request. The request `model` is any non-empty local
proxy label and is echoed in the response; it does not select the resident artifact.

Every Messages response carries a `request-id` header; error bodies also carry `request_id` and use
Anthropic error categories. Local admission overload maps to HTTP 529 and queue/media timeouts to
HTTP 504. Streaming owns the full Anthropic block lifecycle for Thinking, text, and tool use.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without generation. It shares the same prompt normalization, tools, Thinking mode, Assistant
prefill, media processing, and cache-marker interpretation as Messages; output-only sampling and
streaming fields do not affect the count:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

## TypeSafe System One

`POST /v1/systemone` (alias `POST /systemone`) serves TypeSafe's System One API from the loaded
model. Requests, answers and errors follow TypeSafe's published contract (OpenAPI 0.2.0, with the
image assets of Jev 1.14) and the observed behaviour of its hosted `jev-1.13` service, so a client
written for Jev, including the
official `typesafe-sdk` (Python) and `@typesafe-ai/sdk` (JavaScript), runs unchanged against this
server once its base URL points here. Every answer is read from next-token probabilities in one
forward step per question; nothing is generated. Independent questions over one `state` share its
prefill and never see each other.

### Request

```json
{
  "model": "jev-latest",
  "state": "Customer: 'I was charged twice for order #9482. Please refund immediately!'",
  "questions": {
    "is_urgent": {
      "type": "noul",
      "instructions": "Is this customer inquiry urgent?",
      "criteria": {
        "true": "Customer demands immediate resolution or financial correction",
        "false": "Routine informational inquiry"
      }
    },
    "department": {
      "type": "choice",
      "instructions": "Which department should handle this ticket?",
      "criteria": {
        "billing": "Charges, invoices, duplicate payments, refunds",
        "shipping": "Tracking, delivery delays, lost packages",
        "general": null
      }
    },
    "customer_frustration": {
      "type": "score",
      "instructions": "How frustrated is the customer?",
      "criteria": ["Calm and polite", "Mildly annoyed", "Very upset / demanding",
                   {"level": "Hostile", "examples": ["threatens a chargeback"]}]
    }
  }
}
```

| Field | Contract |
|---|---|
| `model` | Required nonempty string. `jev-latest`, `jev-preview`, a versioned `jev-*`, the served id and any other name are accepted and none changes execution; an empty name is `400 Unknown model: `. A trailing `-t<T>` (for example `qwen3.8-27b-t1.5`) sets the temperature when `temperature` is absent. |
| `state` | Required: a string (it may be empty), an object or an array. Objects and arrays reach the model as 2-space indented JSON. |
| `questions` | Required map of 1 to 8,192 questions. Keys come back in `answers`, are never shown to the model and cannot be empty. |
| `assets` | Optional map of at least one image, keyed by an opaque reference string. See [Images](#images). |
| `temperature` | NInfer extension. A finite positive number, default 1; candidate logits are divided by it before normalisation. |
| `policy` | NInfer extension. `{"readout": "single" or "averaged", "reasoning_budget": N, "escalate_entropy": F, "answer_weight": F}`, every field optional; omitted fields take the server's `--systemone-*` defaults, and an omitted object takes them all. See [Decision policy](#decision-policy). |

Any other top-level field, including `stream`, is
`400 {"detail": {"error_type": "api_usage_error", "message": "Invalid request."}}`, as on Jev.
Unknown fields inside a question are ignored. `instructions`, option and level descriptions and
Noul criteria each accept a string, an object or an array; objects and arrays reach the model as
2-space indented JSON, and field names inside them are the caller's own.

| `type` | `instructions` | `criteria` | Answer |
|---|---|---|---|
| `noul` | optional when a criterion describes yes or no | optional `{"true": ..., "false": ...}`; either may be null (undescribed); other keys are ignored | `noul` |
| `choice` | optional | required object of 1 to 255 options; a description may be null | `choice`, `confidence`, `probabilities` |
| `score` | optional | required array of 1 to 10 levels; a level cannot be null | `score`, `confidence`, `legend`, `probabilities` |
| `box` | what to locate; optional | none; ignored if sent | `box`, `confidence` (see [Box](#box)) |

A Noul reads the candidates `Yes` and `No` and answers P(Yes). A Score reads the level digits
`0` to `N-1`. A Box generates the box's coordinates.

#### Choice labels

Options are listed for the model with a label, and the answer is read at that label:

- If every key is one printable ASCII character, the key is its own label (`- A: description`).
- Otherwise up to 62 options are labelled `A`-`Z`, `a`-`z`, `0`-`9` in request order, with the key
  in brackets (`- A: [billing] description`). Each label is one native token, read at the first
  answer position.
- 63 to 255 options are labelled with a letter and a digit, `A0` to `Z4`. The first answer position
  gives P(letter); for every letter, an answer continued with that letter gives P(digit | letter).
  A label's log-probability is the sum of the two, and labels are normalised over the options
  exactly like one-token labels. The question's prefix is published once, so each
  letter branch prefills only the answer opener and its letter. The server checks per request that
  the tokenizer splits each label into its letter and its digit.

Labels are positional, so listing the same options in another order relabels them and can move
their probabilities.

#### Images

Images follow TypeSafe's Jev 1.14 contract ([docs.typesafe.ai/images](https://docs.typesafe.ai/images)).
`assets` maps a reference string of the caller's choosing (a UUID per image avoids accidental
matches) to an image:

```json
{
  "model": "jev-latest",
  "state": {"task": "Is the door open?", "camera": "3f6c1e2a-door"},
  "questions": {"door_open": {"type": "noul", "instructions": "Is the door open?"}},
  "assets": {"3f6c1e2a-door": {"type": "image", "format": "jpg", "data_base64": "/9j/4AAQ..."}}
}
```

| Asset field | Contract |
|---|---|
| `type` | optional; `"image"` when sent |
| `format` | `png`, `jpg` or `jpeg`; required with `data_base64`, optional with `part` |
| `data_base64` | standard base64 with `=` padding, no whitespace and no `data:` prefix |
| `part` | the name of a multipart file part holding the image; when present, `data_base64` is ignored |

- A request with `assets` must send the header `TypeSafe-Danger-Zone-Images: true`, and the server
  needs `--vision`.
- A reference is matched as plain text in every string of `state`, of each question's
  `instructions` and of its `criteria` (Choice option descriptions, Score levels, Noul `true` and
  `false`), at any depth of an object or array. Matches are taken left to right, the longest
  reference at a position first, and never overlap; object keys, option keys and question ids
  stay text. Each occurrence places one copy of the image there.
- A string that is exactly a reference becomes the image. Inside an object or array, other strings
  keep their JSON quotes around the text and images they hold. Every asset must be referenced.
- Answers repeat references as sent; a Score `legend` holds the reference, not the image.
- An image in `state` belongs to the shared prefix: with two or more questions it is prefilled and
  encoded once, and every question reads it from the prefix cache. An image in a question's
  instructions or criteria is part of that question only.
- The model sees the stored pixel grid. As TypeSafe drops image metadata, the server clears a
  JPEG's EXIF orientation instead of rotating the image, so rotate pixels upright before sending.

`multipart/form-data` carries the images as files instead of base64: the JSON body in a part named
`request` (`application/json` or no content type), and one part per image, named by exactly one
asset's `part`. An image part may be `image/png`, `image/jpeg`, `image/jpg`,
`application/octet-stream` or have no content type.

```bash
curl http://127.0.0.1:8080/v1/systemone \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -F 'request={"model": "jev-latest", "state": "3f6c1e2a-door",
       "questions": {"door_open": {"type": "noul", "instructions": "Is the door open?"}},
       "assets": {"3f6c1e2a-door": {"type": "image", "part": "door-photo"}}};type=application/json' \
  -F 'door-photo=@door-camera.jpg;type=image/jpeg'
```

#### Box

A Box question (Jev 1.14, [docs.typesafe.ai/primitives/box](https://docs.typesafe.ai/primitives/box))
locates one thing in an image. Its `instructions` say what to find; it has no `criteria`.

```json
{
  "model": "jev-latest",
  "state": "3f6c1e2a-door",
  "questions": {
    "handle": {"type": "box", "instructions": "the door handle"},
    "has_handle": {"type": "noul", "instructions": "Does the image show a door handle?"}
  },
  "assets": {"3f6c1e2a-door": {"type": "image", "format": "jpg", "data_base64": "/9j/4AAQ..."}}
}
```

The answer is `{"type": "box", "box": {"top", "bottom", "left", "right"}, "confidence"}`. Edges are
fractions of the image from its top-left corner, with left < right and top < bottom.

- A request with a Box question must send `TypeSafe-Danger-Zone-Images: true`, and the Box needs
  an image in `state` or in its own `instructions`.
- A Box always answers: there is no "not found". As TypeSafe recommends, ask a companion Noul
  when the thing may be absent. Send one image per Box; with several, the box refers to whichever
  image the model grounds in.
- A request holds at most 64 Box questions (400 `Too many box questions. Must have at most 64 box
  questions.`). Their confidence reads share a budget of 1,024 per request; a Box whose tree that
  budget cannot finish answers with `"confidence": null`, which TypeSafe's contract allows.

How the answer is produced:

1. The question becomes the grounding request Qwen-VL models answer natively:
   `Locate the object described as "<instructions>" in this image, and output its bbox
   coordinates in JSON format.` (`the main object` without instructions). The model answers
   `[{"bbox_2d": [x1, y1, x2, y2], ...}]` with integers 0 to 1000 relative to the image.
2. One greedy generation, thinking off, continues the assistant turn after
   ```` ```json\n[\n\t{"bbox_2d": [ ```` and is held by a regex constraint to four integers 0 to
   1000 and the closing bracket, so it always parses. The box is left = x1/1000, top = y1/1000,
   right = x2/1000, bottom = y2/1000, swapped into order; an edge pair of zero width is widened by
   1/1000.
3. `confidence` measures how spread each edge's value is. Every digit is one token, so an edge's
   distribution over 0 to 1000 is a digit tree: a node's next-digit probabilities are read over
   the whole vocabulary at one position, and the remaining mass ends the number (`100` may still
   become `1000`). The generation's own candidate logprobs give every node on the greedy path;
   each other node with path mass of at least 0.01 costs one one-token read from the cached
   prefix. Each edge is scored with the Score confidence over 1,001 levels,
   $1 - E|v - k| \,/\, (\lfloor 1001^2/4 \rfloor / 1001)$ with $k$ the edge's mode, and the box
   takes its least certain edge. It ranks boxes; it is not a calibrated probability.
4. `usage.output_tokens` counts the generated coordinate tokens. `usage.input_tokens` bills the
   generation prompt and every read past its prefix-cache hit.

Box questions run after the other questions of a call and are not read through a `policy`. On 100
RefCOCO validation boxes the Qwen3.8-27B NVFP4 artifact answered with mean IoU 0.834, the same as
its unconstrained Chat answer, in a median of 0.91 s per one-question call; see
[Box measurements](decision-arcade.md#box-measurements). Box reads every coordinate one digit
token at a time, as Qwen's tokenizer writes numbers. A model whose tokenizer merges digits, such
as Inkling-2-Mini, answers a request with Box questions HTTP 400 `api_usage_error` ("Box
questions need a model that writes numbers one digit per token") before running anything.

### Response

```json
{
  "model": "qwen3.8-27b",
  "answers": {
    "is_urgent": {"type": "noul", "noul": 0.942},
    "department": {
      "type": "choice",
      "choice": "billing",
      "confidence": 0.8275,
      "probabilities": {"billing": 0.885, "shipping": 0.082, "general": 0.033}
    },
    "customer_frustration": {
      "type": "score",
      "score": 2.15,
      "confidence": 0.57,
      "legend": {"0": "Calm and polite", "1": "Mildly annoyed", "2": "Very upset / demanding",
                 "3": {"level": "Hostile", "examples": ["threatens a chargeback"]}},
      "probabilities": {"0": 0.01, "1": 0.12, "2": 0.58, "3": 0.29}
    }
  },
  "usage": {"input_tokens": 348, "output_tokens": 0}
}
```

- `model` is what answered: the served id, with `-t<T>` when the logits were scaled. TypeSafe
  reports the versioned model the same way, so a client that logs it records the substitution.
- Answer fields appear in Jev's order: `type`, `choice`, `confidence`, `probabilities` for a Choice,
  `type`, `score`, `confidence`, `legend`, `probabilities` for a Score and `type`, `box`
  (`top`, `bottom`, `left`, `right`), `confidence` for a Box.
- `probabilities` are exact renormalised values that sum to 1 (Jev rounds to two decimals), and
  `choice` is their first maximum.
- `legend` returns every level exactly as sent, including objects and arrays.
- `usage.input_tokens` counts the shared state once plus each branch's tokens past a prefix-cache
  hit; image tokens are input tokens like any other. `usage.output_tokens` is 0, as the answer is
  a readout rather than generated text, except for the coordinate tokens a Box generates.
  `vision_tokens` (NInfer extension, requests with images only) is
  the largest vision-token count of one branch prompt, so a state's images count once; a client
  can require it to be nonzero before treating an answer as image-grounded.
- Every System One response, successful or not, carries `x-typesafe-request-id`, the same value as
  `x-request-id`.

#### Probabilities, score and confidence

Let $\ell_0, \dots, \ell_{N-1}$ be the candidate log-probabilities at the answer position and
$T > 0$ the temperature. With $\ell_{\max}$ the largest finite candidate,

$$P_i = \frac{\exp((\ell_i - \ell_{\max}) / T)}{\sum_j \exp((\ell_j - \ell_{\max}) / T)}$$

over finite candidates; a candidate that is not finite gets 0, and if none is finite the
distribution is uniform. Subtracting before dividing keeps the winner at very small temperatures.

$$\text{score} = \sum_{i=0}^{N-1} i \cdot P_i$$

Confidence is one minus the expected distance from the most probable answer, divided by that
distance for a uniform distribution, clamped to $[0, 1]$; one option or level has confidence 1.

- Choice, where every other option is at distance 1:
  $\text{confidence} = \dfrac{N \max_i P_i - 1}{N - 1}$.
- Score, where levels are $|i - k|$ apart and $k$ is the first most probable level:
  $\text{confidence} = 1 - \dfrac{\sum_i P_i\,|i - k|}{\lfloor N^2/4 \rfloor / N}$.
  Probability on the levels next to $k$ lowers it less than probability far away.

Both reproduce the confidences jev-1.13 returns for Choice answers and for Score answers of 1 to 10
levels, within their two-decimal rounding.

#### Decision policy

The default answers each question from one readout of the native prompt above, and its prompt
bytes do not change. The `policy` extension, or the server defaults `--systemone-readout`,
`--systemone-reasoning-budget` and `--systemone-escalate-entropy`, add two measured
improvements for questions with at most 26 options (a Noul, a Choice of up to 26 keys, a Score):

- `"readout": "averaged"` reads the question through three prompts and averages their
  renormalised distributions: the native prompt, a lettered decision prompt with the option
  order rotated by one (Choice only), and an evidence/criterion framing with the options listed as
  `A. key: description`. The lettered prompts render the state and the question themselves, so
  each costs one more prefill per question and publishes nothing to the prefix cache.
- `"reasoning_budget": N` (0 disables) escalates a question whose averaged distribution has
  normalised entropy above `escalate_entropy` (default 0.66) to one bounded-thinking generation
  over the lettered prompt, with `N` thinking tokens and 256 answer tokens. When the answer is
  exactly one declared letter, it is mixed into the distribution at `answer_weight` (default 0.7);
  any other outcome leaves the distribution as it was. An escalated question costs seconds, so
  the budget is a per-request or per-deployment latency decision.

`usage.policy` reports `readout`, the number of `escalated` questions and their
`reasoning_tokens` whenever a policy was active. `usage.input_tokens` bills every readout and
escalation prompt. On the 231 public JevBench items the averaged readout alone moved the
Qwen3.8-27B NVFP4 artifact from 189 to 204 correct (Brier 0.246 to 0.174) and escalating the
highest-entropy quarter with a 1,024-token budget to 210 (Brier 0.149); the study behind the
defaults is recorded in [the decision head plan](research/decision-head-plan.md).

### Errors

Errors use FastAPI's `{"detail": ...}` body with the statuses Jev returns:

| Status | `detail` | When |
|---|---|---|
| 422 | list of `{"type", "loc", "msg", "input"}` (and `"ctx"`) | the body is not valid JSON or is empty, or violates the schema: a missing or mistyped field, empty `questions`, a Score without levels, a null level, `assets` that is not a nonempty map of objects with string fields. Every violation is listed. |
| 400 | message | `Question key cannot be empty.`, `Noul question must have criteria or instructions: <id>`, `Choice question must have at least one choice: <id>`, `Too many choices. Must have at most 255 choices.`, `Too many score levels. Must have at most 10 levels.`, `Too many box questions. Must have at most 64 box questions.` |
| 400 | `{"error_type": "api_usage_error", "message"}` | an unknown top-level field or question type, an empty `model`, an invalid `temperature`; assets or a Box question without the `TypeSafe-Danger-Zone-Images: true` header, a Box without an image, an empty or whitespace reference, an unreferenced asset, a `type` other than `image`, a missing or unknown `format`, missing or invalid base64, an empty image; a multipart form without one JSON `request` part, a part no asset names, a part two assets name, an asset naming a missing part, a duplicate part name, an image part of another content type; a media failure such as an image the decoder rejects |
| 400 | `{"error_type": "max_tokens_exceeded"}` | a branch longer than `--max-context`, or more than 8,192 questions |
| 413 | `{"error_type": "api_usage_error", "message"}` | an image over 16 MiB (after base64 decoding); images over 32 MiB together, or over 32 MiB with every reference expanded (`state` counted once); more than 1,024 references to images; a reference over 1,024 UTF-8 bytes, references over 65,536 bytes together; or a body over `--max-request-size` |
| 401, 403 | `{"error_type": "authentication_error", "message"}` | with `--api-key`: a wrong key (401) or none (403) |
| 405 | `"Method Not Allowed"` | any method but POST; the response carries `Allow: POST` |
| 400, 413, 415 | `{"error_type": "api_usage_error", "message"}` | a compressed body that does not decode (400), decodes past `--max-request-size` (413), or uses a coding other than one `gzip`, `deflate` or `zstd` (415); see [Request and response compression](#request-and-response-compression) |
| 429, 503 | `{"error_type": "rate_limit_error"` or `"api_error", "message"}` | the request queue is full or its wait timed out; both SDKs retry these |
| 500 | `{"error_type": "api_error", "message"}` | an internal failure |

### Execution and prefix reuse

1. `state` becomes the system prompt `"You are an evaluation assistant. State to evaluate:\n" +
   state`; each question is one user turn after it, answered with thinking off. Chat templates and
   the media route take images only in user turns, so a state with images becomes the system
   prompt `"You are an evaluation assistant."` followed by the user turn
   `"State to evaluate:\n" + state`. Requests without images keep their prompt bytes.
2. A single question runs read-only in the context cache and publishes nothing: its prefix is
   never reused.
3. With two or more questions, the first branch places an explicit prefix boundary after the state,
   prefills it once and publishes it. Later branches read it and prefill only their own question.
4. A Choice with letter-digit labels also publishes its question, so each letter branch prefills
   only the answer opener and one letter.
5. Box questions run after the others. A Box generation publishes its question, image included,
   and each confidence read prefills only the answer head, the earlier coordinates and its digits.
6. Branches run one after another as separate Engine requests, so a call's latency grows with its
   question count, with the letters of a large Choice and with a Box's confidence reads. Jev
   evaluates a whole call in one pass.
   The Python SDK's default timeout is 10 seconds; raise it for calls with hundreds of questions.

### Differences from Jev

- The loaded model answers, not Jev: probabilities differ, and thresholds tuned on Jev need
  revalidation.
- Probabilities are exact rather than rounded, `usage.output_tokens` is 0 and `input_tokens`
  counts this server's prompt.
- Option order matters, because labels are positional.
- Latency grows with the number of questions (see above).
- Model names are not validated.
- Beyond Jev's limits: `temperature`, state up to `--max-context` tokens per branch (Jev
  allows 32k tokens of state and longest question, 64k in total) and up to 8,192 questions.
- Request compression: Jev accepts `gzip`, `x-gzip` and `zstd` within 32 MiB; this server accepts
  `gzip`, `deflate` and `zstd` within `--max-request-size` and answers `x-gzip` with 415. The
  SDKs send `zstd`.
- Images are more lenient than on Jev. Any format the media route decodes is accepted, whatever
  `format` says, and an image outside Jev's 280 to 1,568 pixel sides or 78,400 to 2,458,624 pixels
  is resized to the model's vision geometry instead of rejected. The request body is bounded by
  `--max-request-size` rather than Jev's 32 MiB, and the `request` part may sit anywhere in a
  multipart form. Jev's 32 MiB limits on all images and on the expanded request do apply, and
  this server also caps a request at 1,024 references to images.
- A Box answers the box of one greedy generation, where TypeSafe defines each edge as the expected
  value of its predicted position. On 300 RefCOCO validation boxes the per-edge expected value was
  slightly worse (mean IoU 0.846 against 0.860), as it averages between candidate objects when an
  edge's distribution has two peaks, and it would cost about 85 reads per box. Box confidence is
  this server's dispersion measure, not Jev's.
- Error messages are this server's own; their statuses and shapes follow Jev.

### Client usage examples

The [decision arcade](decision-arcade.md) provides interactive [Tetris](tetris-demo.html),
[Chess](chess-demo.html), [Kitchen Rush](kitchen-demo.html) and [Cube](rubiks-demo.html) clients. They expose the full choice
distribution, measured client latency, exact requests/responses and a separately labeled local
reference policy. Kitchen Rush compares paired kitchens with identical seeded orders and either
real-time or paused decision clocks. Its cooperative mode assigns independent model actors to
two chefs in one shared kitchen, exposing handoffs and resource conflicts; stale responses never
substitute a different job.
Chess retains every legal move; positions above its 62-code alphabet use piece selection followed
by move selection, with both conditional distributions shown. The guide covers controls,
measurement boundaries and reproducible evaluation commands.

#### Existing Jev clients

Both TypeSafe SDKs append `/v1/systemone` and `/v1/models` to their base URL, so the base URL is the
server root, not `/v1`. An application already built on Jev switches with two environment variables
and no code change:

```bash
TYPESAFE_BASE_URL=http://127.0.0.1:8080
TYPESAFE_API_KEY=local-secret   # the server's --api-key; any printable value when it has none
```

`GET /v1/models` answers both SDK families from one body: `data` for OpenAI clients and `models`
(`name`, `description`, `release_date`) for TypeSafe's `models.list()`, listing the served id and
the `jev-latest` and `jev-preview` aliases. `data` lists the served model first, then each `--model-alias`, then the
advertised rerank id (`ninfer-choice-rerank-v1` unless `--rerank-model-id` replaces it) when that
id is not already listed; a client that discovers the chat model reads `data[0]`.
`GET /v1/models/{id}` resolves any listed id and `default`.

#### cURL

```bash
curl http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jev-latest",
    "state": "Customer: '\''I was charged twice for order #9482. Please refund immediately!'\''",
    "questions": {
      "is_urgent": {"type": "noul", "instructions": "Is this customer inquiry urgent?"},
      "department": {
        "type": "choice",
        "instructions": "Which department should handle this ticket?",
        "criteria": {"billing": "Charges and refunds", "shipping": "Delivery", "general": null}
      }
    }
  }'
```

#### Python (`typesafe-sdk`)

```python
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

with TypeSafeClient(base_url="http://127.0.0.1:8080", api_key="local-secret") as client:
    response = client.system_one(
        state="Customer: 'I was charged twice for order #9482. Please refund immediately!'",
        questions={
            "is_urgent": Noul(instructions="Is this customer inquiry urgent?"),
            "department": Choice(
                instructions="Which department should handle this ticket?",
                criteria={"billing": "Charges and refunds", "shipping": "Delivery", "general": None},
            ),
            "customer_frustration": Score(
                instructions="How frustrated is the customer?",
                criteria=["Calm and polite", "Mildly annoyed", "Very upset / demanding"],
            ),
        },
    )

print(response.model)  # the served model, e.g. qwen3.8-27b
print(response.answers["is_urgent"].noul)
department = response.answers["department"]
print(department.choice, department.confidence, department.probabilities)
print(response.answers["customer_frustration"].score)
```

#### JavaScript / TypeScript (`@typesafe-ai/sdk`)

```typescript
import { TypeSafeClient, choice, noul } from "@typesafe-ai/sdk";

const client = new TypeSafeClient({ baseURL: "http://127.0.0.1:8080", apiKey: "local-secret" });

const response = await client.systemOne({
  state: "Customer: 'I was charged twice for order #9482. Please refund immediately!'",
  questions: {
    is_urgent: noul("Is this customer inquiry urgent?"),
    department: choice("Which department should handle this ticket?", {
      billing: "Charges and refunds",
      shipping: "Delivery",
      general: null,
    }),
  },
});

console.log(response.model, response.answers.is_urgent.noul, response.answers.department.choice);
```

## Document reranking: `POST /v1/rerank`

Jina-shaped reranking. Each document is one System One Choice over the query, executed in-process
on the loaded model. The route does not call `POST /v1/systemone`. The four Choice labels stay
inside that scoring step; the response does not name them. Like System One questions, the
documents run as consecutive Engine requests, one per document, so latency grows with the
document count. Unlike System One, rerank only reads the prompt cache: the prefix its documents
share is the short query, so it publishes and captures nothing and cannot evict cached
conversations.

```json
{
  "model": "ninfer-choice-rerank-v1",
  "query": "where is the invoice?",
  "documents": ["The invoice is in the drawer.", {"text": "The weather is clear."}],
  "top_n": 2,
  "return_documents": true
}
```

`query` is a required nonempty string. `documents` is a required array of 1 to
`--rerank-max-documents` entries (256 by default, the same cap as `POST /v1/score`). An entry is a
string or an object with a nonempty `text` string. Other fields on a document object are ignored.
An empty string is HTTP 400.

`model` is optional, and `null` counts as omitted, as on `POST /v1/chat/completions`. Any other
value must be a nonempty string naming the served model (its id, an alias or `default`) or the
advertised rerank id (`--rerank-model-id`, `ninfer-choice-rerank-v1` by default). Every name runs
the loaded model. An
empty string or a non-string value is HTTP 400. Any other id is HTTP 404 `model_not_found`.

`top_n` is an optional integer. Omitted or `null`, it equals the document count. Any integer
outside `1..N`, including one beyond the 32-bit range, is clamped into that range; a non-integer is
HTTP 400. Unknown top-level fields are ignored.

`return_documents` defaults to true. Each result then includes `document.text`. `false` omits
`document`.

```json
{
  "model": "ninfer-choice-rerank-v1",
  "results": [
    {"index": 0, "relevance_score": 0.91, "document": {"text": "The invoice is in the drawer."}}
  ],
  "usage": {"total_tokens": 1842}
}
```

`results` are best-first by `relevance_score`, descending. Equal scores keep the lower original
`index` first. `index` is the position in the request `documents` array. `model` is always the
advertised rerank id. `usage.total_tokens` is the billed prompt tokens of the Choice batch, counted
the same way System One counts `input_tokens`: the first question bills its whole prompt and each
later question bills only the tokens past the shared query.

The relevance score is the expected value of the four options, in this order:

| Option | Prompt criteria | Default weight |
|---|---|---:|
| exact | Document answers the query directly / is an exact match | `1` |
| substitute | Document is a useful near-match or substitute answer | `0.6` |
| complement | Document is related / complementary but not sufficient alone | `0.25` |
| irrelevant | Document is unrelated to the query | `0` |

`relevance_score = 1.0·P(exact) + 0.6·P(substitute) + 0.25·P(complement) + 0·P(irrelevant)` with
the defaults. `--rerank-weight-exact`, `--rerank-weight-substitute`, `--rerank-weight-complement`
and `--rerank-weight-irrelevant` replace those coefficients. Each question's instruction is exactly
`How relevant is this document to the query?`, a blank line, `Document:`, and the document text.

With `--api-key` set, a missing or wrong bearer token or `x-api-key` is HTTP 401 and the body is
the OpenAI error object `{"error":{"message","type","param","code"}}`. A request that fails
validation is HTTP 400 in that same object. A generation failure is HTTP 500 `internal_error`.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI/TypeSafe bearer token or Anthropic
`x-api-key` header. `--api-key-file PATH` reads the key from a file instead, so it does not appear
in the process command line that other local processes can read; startup fails if the file is
unreadable or empty. `GET /health` and CORS preflight requests remain unauthenticated.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default. Preflight allows the
request headers `Authorization`, `Content-Type`, `Content-Encoding`, `X-API-Key`,
`anthropic-version`, `anthropic-beta`, `anthropic-user-profile-id`,
`TypeSafe-Danger-Zone-Images` and `TypeSafe-Danger-Zone-Long-Context`.

## Request and response compression

Every route accepts a request body sent with one `Content-Encoding` of `gzip`, `deflate` (zlib
format) or `zstd`, in any letter case; `identity` and no header mean an uncompressed body. The
body is decoded before the handler reads it, so a compressed request behaves exactly like the same
request sent uncompressed. The current TypeSafe SDKs compress every body of 1 KiB or more with
`zstd` by default. `--max-request-size` bounds the body both on the wire and once decoded.

| Request body | Status | Error |
|---|---|---|
| decodes past `--max-request-size` | 413 | `request_too_large` |
| not valid data for its coding | 400 | `invalid_content_encoding` |
| any other coding (`x-gzip`, `br`, `compress`, ...) or more than one coding | 415 | `unsupported_content_encoding` |

Errors use the route's protocol: the OpenAI error object, the Anthropic error envelope, or
TypeSafe's `{"detail": {"error_type": "api_usage_error", "message": ...}}` on System One. A `br`
body is refused before it is read, and closing a socket with unread bytes can reset the
connection before that 415 arrives.

Responses are compressed when the client's `Accept-Encoding` allows `gzip` or `zstd` (`gzip`
preferred) and the body is JSON or text, with `Vary: Accept-Encoding`. Server-sent event streams,
including every streamed generation, are never compressed, so events are not held back. Common
clients such as `requests`, `httpx` (used by the OpenAI and Anthropic Python SDKs) and Node and
browser `fetch` advertise gzip and decode it transparently; `curl` asks for none unless given
`--compressed`.

## Idle unload and reload

`--idle-unload DURATION` (`server.idle_unload`, default `0ms`, which keeps the model loaded)
unloads the model after that long without a request that needs it. The HTTP server keeps
listening on the same port; only the Engine and its device memory are released.

While the model is unloaded:

- `GET /health` answers HTTP 200, for example
  `{"status":"ok","model":"unloaded","idle_unload_ms":1800000,"loads":1,"unloads":1,...}`.
  `model` is `loaded`, `loading`, `unloading` or `unloaded`; `loads` counts completed loads,
  including the startup load; `last_load_seconds` and `last_unload_seconds` time the latest of
  each. `/health` needs no API key, so it never carries the load error text; after a failed
  reload, `GET /admin/residency` (same fields) adds `last_load_error`, and the operational log
  records it.
- `GET /v1/models`, `GET /v1/models/{id}` and `GET /props` answer as when loaded.
- `GET /metrics` stays readable, reports `ninfer_engine_ready 0` and
  `ninfer_model_resident 0`, and has no Engine counters; counters start again with each load.
- `/monitor/info`, `/monitor/snapshot`, `/admin/vram`, `/admin/stats`, `/admin/experts` and
  `/admin/quiesce` answer HTTP 503 with code `model_not_resident`; they never trigger a load.
  `/monitor/events` keeps streaming.

The first authenticated request to a model route (`/v1/chat/completions`, `/v1/responses`,
`/v1/responses/input_tokens`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/score`,
`/v1/hidden_states`, `/v1/rerank`, `/v1/systemone`, `/systemone`) after an unload reloads the same
artifact with the startup options, including warmup, then is served normally. Requests that arrive
during the reload wait for that same load instead of starting another. A request whose body cannot
be parsed, or that fails authentication, is rejected without loading the model. If the reload fails, every
request that waited for it receives HTTP 503 with code `model_unavailable` and the load error in its
protocol's error shape (TypeSafe's for System One, Anthropic's for `/v1/messages`); the model stays
unloaded and the next request tries again. A reload refuses an artifact whose model name changed
since startup, because clients hold the startup name.

The idle clock restarts when each request and its response are released, including the end of a
stream. An in-flight request or open stream keeps the model loaded however long it runs. Status
reads (`/health`, `/metrics`, `/admin/*`) neither restart the clock nor keep the model loaded.

`GET /admin/residency` returns the same residency object as `/health`, plus `last_load_error`
after a failed load. `POST /admin/residency` with `{"idle_unload_ms": N}` changes the limit of
the running server (0 disables it) and returns the new state; the idle clock keeps counting from
the last request. Both follow the API key.

Serve logs `model unloaded | idle … | unload …`, `model reloading`, `model reloaded | …` and, on
failure, `model reload failed | … | the next request retries`, followed by the usual load,
capacity and warmup records. Each load is a new Engine instance: runtime counters, `/metrics`
Engine series and the monitor baseline restart from it, and the throughput log reports no interval
that spans an unload. The JSONL `server_start` record is written once per process.

The unloaded process keeps its CUDA context and host-side state, so it holds a small amount of
device memory rather than none. A reload pays the full startup load and warmup time; set the limit
well above the gap between bursts of traffic that needs a fast first token.

Upgrading an existing installation needs no migration. A server started without `--idle-unload`
behaves as before. To adopt the behaviour, add `--idle-unload 1800s` (or `idle_unload = "1800s"`
under `[server]`) and restart once; afterwards the limit can be changed through
`POST /admin/residency` without a restart. A load balancer or health check that treats only
HTTP 200 from `/health` as healthy keeps routing to an unloaded server, whose next request then
waits for the reload; a router that needs to prefer a resident model can read `model` from the
body.

## Server options

The complete field, default, unit and file/argv precedence contract is in
[Startup configuration](startup-configuration.md), including the fork's desktop,
model aliases, expert observation, System One and rerank fields. The executable
`--help` uses the same catalog. Use `--config FILE` for TOML or pass explicit flags.

Sampling fields at startup are request defaults. An explicit HTTP request field takes
precedence, including temperature; use `--temperature 0` for a greedy default.
`--preserve-thinking` enables closed-turn assistant reasoning by default; it remains
off unless selected, and `--preserve-thinking=model` restores the template policy.

Context-cost coefficients resolve once at startup from generic defaults, matching compiled values,
and optional transfer or prefill entries from `--context-cost-presets FILE`. Prefill entries match
the hardware and a signature derived from the actual Text/Vision configuration, bindings and Uses.
A new representation without a matching measurement uses generic prefill coefficients. A malformed
file aborts startup; the operational context-cost record and JSONL `server_start` identify the
selected source.

Engine selects sampling defaults from the loaded architecture and the request's resolved thinking mode.
Qwen3.6-27B and Qwen3.8-27B use `1.0/0.95/20/0/0` for
temperature/top-p/top-k/min-p/presence penalty in thinking mode and `0.7/0.80/20/0/0` in
non-thinking mode. Qwen3.6-35B-A3B uses a presence penalty of `1.5` in both modes.
Frequency penalty is `0` for all registered presets. Process flags override registered values,
request fields override process settings. `--temperature 0` sets the default to greedy sampling;
an explicit request temperature takes precedence.

`--context-capacity SIZE|auto` sets the shared Device backing for KV and State on each rank.
Host State and KV share a separate startup-fixed byte budget; `--host-cache-capacity 0B` disables
that backing. These capacities do not limit total process RAM.
`--no-prefix-reuse` disables cross-request history reads and writes; pause/replay recovery remains
available, and the capacity flags may still be specified.

Run `./build/rtx5090-release/apps/ninfer-serve --help` for the exact option contract.

Serve writes human-readable operational records to stderr using
`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`. Normal output covers material startup milestones,
readiness, request lifecycle, fixed-interval throughput, and shutdown; `--log-level debug` exposes
internal startup and resource-planning detail. A terminal may use one transient line during startup,
but Serve throughput is always a persistent record. Redirected stderr contains no terminal control
sequences. Pretty values use readable units and rounded rates; use the independent request JSONL for
complete fields and full precision. Operational records never contain prompts, generated text,
request bodies, credentials, or arbitrary client error messages.
If a tool marker is returned to text because its structure or tool identity cannot be represented,
Serve emits one warning with only the failure classification, never the generated markup.

Shutdown accepts SIGINT/SIGTERM on Linux and Ctrl+C/Ctrl+Break on Windows.
The control thread stops the Engine before joining HTTP workers. A pending
non-streaming generation can return HTTP 503 while its client stays connected.
Preparation, prompt counting and prompt description also observe Engine shutdown.

## Live metrics

`GET /metrics` serves Prometheus text format 0.0.4 on the same port. It follows the server's
API-key authentication and works independently of `--request-log-jsonl` and
`--stats-interval`. Engine failure leaves the endpoint readable with
`ninfer_engine_ready 0`. Counters start after startup warmup and reset when the server restarts.

```bash
curl http://127.0.0.1:8080/metrics
```

| Metrics | Meaning |
|---|---|
| `ninfer_model_info{model_name,speculative_backend,speculative_length_policy}` | Resident model, backend, and effective length policy |
| `ninfer_max_concurrency`, `ninfer_max_context_tokens`, `ninfer_spec_decode_draft_window` | Startup limits for active requests, per-request context, and draft window |
| `ninfer_requests_{running,waiting,paused,prefilling,decode_ready,replaying,materializing}` | Current Engine gauges. Prefill, decode, and replay are subsets of resident requests |
| `ninfer_prompt_tokens_total`, `ninfer_prompt_tokens_cached_total` | Full input and reused tokens counted once on initial binding |
| `ninfer_prefill_tokens_total`, `ninfer_replayed_tokens_total` | Actual initial prefill and separate recovery recomputation |
| `ninfer_generation_tokens_total`, `ninfer_decode_tokens_total` | All committed outputs, or decode/control outputs excluding the first token; include thinking and injected control tokens |
| `ninfer_spec_decode_{rounds,proposed_tokens,draft_tokens,accepted_tokens,bypass_steps,fallback_steps}_total` | Row-level verification rounds, drafts generated before narrowing, drafts evaluated by verification, accepted drafts, steps with a grant and zero verified drafts (bypass), and steps without a grant (fallback) |
| `ninfer_spec_decode_committed_draft_tokens_total` | Accepted drafts retained after output limits, stops, and cancellation |
| `ninfer_spec_decode_position_tokens_total{kind,position}` | Attempted and accepted draft tokens at each zero-based position |
| `ninfer_{preemptions,snapshot_restores,replay_restores}_total` | Pressure pauses and recovery routes |
| `ninfer_context_pool_bytes{rank,domain,kind}` | Per-rank Device/Host capacity, live, reserved, pending retirement, padding, assigned/unassigned free and tail bytes |
| `ninfer_context_pool_live_bytes{rank,domain,kind}` | Disjoint `in_use` and `cached` portions of live records |
| `ninfer_context_pool_reserved_detail_bytes{rank,domain,kind}`, `ninfer_context_pool_peak_bytes{rank,domain}` | Relocation subset, future reservations and peak physical occupancy |
| `ninfer_context_{state,history}_objects`, `ninfer_context_kv_page_groups{pool_id}` | Logical object counts, without independent capacity quotas |
| `ninfer_context_metadata_{budget,allocated,reserved}_bytes` | Coordinator Context metadata budget and usage |
| `ninfer_context_transfer_bytes_total{resource,pool_id,direction}` | Completed State or KV payload transfers; `pool_id` is present for KV |
| `ninfer_host_work_seconds_total{phase}`, `ninfer_scheduler_yield_seconds_total`, `ninfer_executor_flush_seconds_total` | Worker call wall time by phase, scheduler yield/relock wall time, and executor flush wall time. The flush counter reports the `executor_flush` Host phase separately |
| `ninfer_constraint_requests_total{outcome}`, `ninfer_constraint_cache_total{result}` | Settled constrained requests by completion state and compilation-cache access |
| `ninfer_constraint_{prepare,mask,matcher}_seconds_total`, `ninfer_constraint_mask_{positions,upload_bytes}_total` | Constraint work aggregated at request settlement, including truncated/cancelled results |
| `ninfer_requests_total{outcome}`, `ninfer_response_failures_total` | Generation attempts entering preparation and subsequent response failures; protocol/model validation failures and token-count requests are excluded |
| `ninfer_time_to_first_token_seconds` | Histogram updated once at the first committed token, including preparation, queueing and binding |
| `ninfer_request_duration_seconds`, `ninfer_request_queue_seconds` | Histograms for settled generation outcomes, including cancellation; exceptional failures have separate counts |

Histograms expose `_bucket`, `_sum` and `_count`. Metrics have bounded labels; they do not retain
request IDs or request text. Rates are calculated by the consumer, for example:

```promql
rate(ninfer_generation_tokens_total[1m])

rate(ninfer_spec_decode_accepted_tokens_total[1m])
/ rate(ninfer_spec_decode_draft_tokens_total[1m])
```

The handler copies published snapshots and formats them outside the Engine worker. Scraping does
not reset counters or initiate device work. Detailed per-request records remain available through
the JSONL log. Monitoring tools with engine-specific metric names need an NInfer adapter.

## Routed-expert statistics and trace

For models with routed experts (Qwen3.8-Flash-Next), `--expert-stats` records which experts every
executed unit selected: prefill chunks, decode rounds, MTP proposal steps and MTP verifications.
Startup reserves a device slice per routed layer for the widest unit (`10 x max(prefill chunk,
concurrency x (drafts + 1)) x 4` bytes per layer, about 16 MB at an 8192-token chunk) and a pinned
mirror of the same size. Each MoE call copies its final top-10 selection into its slice, and the
round copies the slices to the host before its existing synchronization. Generated text, logits
and scheduling are unchanged. A model without routed experts rejects the options at startup.

`GET /admin/experts` returns live counts as JSON: `geometry` (text layers, the MTP layer index or
`null`, experts per layer, top-k), unit and column counts per kind, and `decode.heat` and
`prefill.heat`, one row of 512 activation counts per routed layer (text layers, then the MTP
layer), decayed with a 60-second half-life. Decode heat counts decode rounds, MTP verifications and
MTP proposals; `decode.experts_for_80_percent` gives, per layer, the fewest experts holding 80% of
the decayed decode activations. `?totals=1` adds the undecayed counts since start. Without
`--expert-stats` the route answers HTTP 404 `expert_stats_disabled`.

`--expert-trace DIR` also appends every record to `DIR/expert-trace-<server instance>.nxtr`, named
by the request log's `server_instance_id` (a timestamp when the request log is off). Each column
carries the request-log `request_id` of its request and the absolute token position. The file is
written by a background thread through a 64 MiB queue; a full queue, or a file at its
`--expert-trace-max-size` limit, drops records and counts them under `trace.records_dropped`
instead of delaying the Engine. Decode rounds and MTP units keep one row per logical input
column; inactive rows and padding in a ragged verification are excluded. A
prefill chunk of 52 or more tokens is stored as one per-layer histogram of expert counts (about
49 KB for 48 layers instead of about 1 KB per token). The format and the cache simulator
that replays it are documented in `tools/bench/expert_trace/README.md`.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or speculation blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

`--request-log-max-size SIZE` sets a byte cap for diagnostic use with one writer. At startup
and before an append would exceed a nonzero cap, the server prunes the file to the newest
complete records within one quarter of the cap, leaving room for the incoming record and
preserving the running instance's startup records. Pruning stages the replacement beside the
log in `FILE.prune.tmp`. A record too large to fit is skipped with a warning. The standalone
default is `0B`, which keeps the full history for measurement campaigns.

Every line is one `ninfer_serve_request_log` schema-v31 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer, cache hit/miss/single-flight, and payload-size fields;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `startup_config` | before model loading: active entry, configuration path, merged values, per-field default/file/argv sources, environment controls and redacted argv |
| `server_start` | artifact path, architecture, public name, actual formats and prefill signature; resolved Engine and context-cache capacities, thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, unified Host context capacity and occupancy, KV sizing ledger, measured CUDA Graph rebuilding estimate and signed calibration/preparation deltas, CUDA/GPU environment, and redacted argv |
| `request_start` | protocol, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape, `client` (the `User-Agent` header), and `tools_digest` (an FNV-1a fingerprint of the ordered tool definitions; a change between two turns of one conversation invalidates its whole cached prefix) |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, the same `client` and `http_request_id` a start would record, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection such as a full request queue |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, preemption/recovery counters, thinking-budget application counters, unrounded request-stage seconds, per-request Engine Host exposure, and complete speculative-decoding counters |
| `request_scheduling` | request identity, pause/restore/recovery transitions, Snapshot revocation, Engine observation time and cumulative global/request work counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` records the explicit option, or `null` when unspecified;
`preserve_thinking` records the resolved value, including the server default.
`enable_thinking` records whether the response starts in thinking mode.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, schema-mismatched arguments
preserved for consumer validation, and a stable text-fallback reason. Fallback reasons are `none`,
`malformed_structure`, `invalid_tool_name`, and `undeclared_tool`. `tool_call_count` and
`structured_call_count` count complete calls, excluding an interrupted call's parameter prefix.
Free-generation format errors after a recognized header use `request_error` with `invalid_tool_output`
instead of text fallback; constrained decoder disagreements are internal errors. These counters
contain no tool arguments or generated text.

`request_done.constraint` carries the same constraint observation as the HTTP terminal result,
or `null` for unconstrained requests. Preparation failures and execution errors use the existing
rejection/error records rather than successful constraint outcomes.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and `total`
as full-precision JSON numbers. Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, and `accepted_per_position`. Rates can be
derived downstream from raw token counts and seconds instead of rounded stderr strings.
`generation.scheduling` records preemptions, snapshot/replay restores, replayed tokens, paused time
and request-owned transfer bytes. Replay rebuilds committed state without adding new output usage.

`generation.admission` records the initial `preferred_reused_tokens`, `source_wait_seconds`,
`revoked_checkpoints`, and `fallback_reason`. Source waiting is a subset of initial queue time;
selecting or retaining a checkpoint does not itself count as a cache hit. Revocations count retained
checkpoint references removed under resource pressure. Fallback reasons are `none`, `source_invalid`,
`source_revoked`, `cost_changed`, `capacity_limit`, and `isolated_capacity`.

`request_scheduling` records `pause_started`, `paused`, `restore_started`, `restored`,
`replay_complete`, `recovery_complete`, `snapshot_revoked`, and a `terminal` boundary for preempted
requests. `preemption_index` identifies each pause cycle; `route` is `snapshot`, `replay`, or `null`
while pause preparation has not yet selected the saved representation. `steady_ns` is captured on
the Engine worker, and `elapsed_ns` starts at Engine submission; JSONL writes happen on the request
consumer thread. Compare `steady_ns` rather than delivery order across requests. `restored` ends
binding; `recovery_complete` marks the first fresh committed unit or normal terminal progress,
not merely rebuilding the old frontier. Cancellation can end the cycle without that event.

Each event's `progress` carries global and request-owned prefill, decode/control and replay token
counters. Between two boundaries, subtract the request delta from the global delta to measure
other requests' completed work. In particular, `restored` to `replay_complete` establishes whether
other work advanced during Replay without relying on periodic scheduler gauges. Events are enabled
only with request logging and add no per-token records.

For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
When Vision is enabled, `vision_workspace` reports the aggregate prompt and maximum-item token
bounds plus encode peak and handoff layout/usage within that same allocation; these bytes must not
be added to `workspace.capacity_bytes`. The field is `null` when Vision is disabled.

`request_done.engine_timing` reports `queue_wait_seconds`, `scheduler_yield_exposed_seconds`, and
`host_exposed_seconds`. Host exposure has six mutually exclusive phases (`engine_boundary`,
`session_call`, `executor_poll`, `executor_flush`, `engine_commit_output`, and `engine_maintenance`),
with `total` equal to their sum. The nested `decode` object contains `host_exposed_seconds`,
`scheduler_yield_exposed_seconds`, and `rounds`. The `units` object counts `prefill` and `control`
units. Each participating request sees the batch's exposure, so use interval Host-work deltas
for aggregation across concurrent requests.

`request_done.first_output_timing` freezes observations immediately before Engine publishes its
first nonempty text or tool-argument delta; call metadata does not count. It is `null` when no such
output exists. This boundary differs from the first committed model token and the client's first
HTTP output. Engine elapsed time begins at submission. Initial queue time ends when the successful
binding attempt starts, initial binding ends when the binding is installed, and paused time
includes pause preparation, waiting, and restoration. The `engine` object uses the
`engine_timing` fields with observations up to first output, including Host and scheduler-yield
exposure. The `prefill` and `replay` objects report execution exposure, and `pending_execution`
describes work still in flight when available. Terminal `engine_timing` covers the whole request.

`context_transfers` contains `state` and a `kv_pools` array indexed by startup `pool_id`. Each
resource reports `d2h`, `h2d`, `d2d` entries with `images`, `page_groups`, `bytes`, `copy_operations`
and transfer-event `seconds`. Only completed request-owned copies are included, also when the
request is later cancelled. Engine interval records expose `context_cache.state_transfers` and
`context_cache.kv_pools`; each KV entry also carries its diagnostic `label`, `occupied_page_groups`
and `capacity_page_groups`. GPU intervals overlap Host submission and waits, so they are
separate evidence, not additional wall-time stages. Background reclamation remains Engine-wide.

`result.generated_token_ids` records committed output token IDs for exact prefix analysis.
The JSONL file never records an API-key value; `argv` replaces it with `<redacted>`.
Operational stderr summaries are rounded and are not the
aggregation source. OpenAI Responses, OpenAI Chat, and Anthropic generation requests receive a
request ID when they enter synchronous preparation. Successful preparation produces
`request_start`; a preparation failure produces `request_rejected` without a matching start. Each
started generation transaction then has exactly one machine terminal: `request_done` when Engine
returns its outcome, or `request_error` when generation fails before an outcome exists. Later
response rendering, Responses storage, or terminal transport failures are operational response
events only and do not add a second JSONL terminal. Schema/model validation rejections before
preparation and token-count-only calls are not measurement requests and do not receive request IDs.

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits; `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `paused`, `replaying`, `materializing`,
`capture_pending`, and `terminal_pending` fields are the Engine scheduler snapshot at the end of the
interval. The JSONL `context_cache` object reports selections, captures, StateImage operations,
transfers, tail-page COW and pressure spills as interval deltas; `occupancy` and `last_selection` are
end-of-interval gauges. The separate `scheduling` object reports preemptions, restores and replayed
tokens. Occupancy includes Host reservations while transfers are in flight.

Use the JSONL `throughput.host_work` object for aggregation. The Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same six
mutually exclusive Host phases as `engine_timing.host_exposed_seconds` and their `total`.
`scheduler_yield_seconds` counts yield/relock time separately. `executor_flush_seconds` repeats
the `executor_flush` phase already included in `total`. `work_class_seconds` reports Host and
scheduler-yield times for decode, prefill, and control.
`detail_subset_seconds` and `detail_invocations` expose stats-publication work; these detail values
are already contained in a top-level Host phase and must not be added to `total`.
Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. Pretty throughput contains nonzero token rates and counts,
the current running/prefill/decode-ready composition, nonzero waiting/materialization/terminal
states, average decode batch, and Host-active time plus its fraction of the interval. Use JSONL for
complete measurement analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.

## Execution behavior

The server owns one resident Engine with `1..8` execution lanes fixed at startup. At each decode
boundary, eligible decode-ready requests form one compact batch, processed by one model traversal
and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. The absolute
`--pending-timeout` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
Once admitted, a request may pause for resource pressure without restarting this initial-admission
deadline. Fresh requests enter in FIFO order with a bounded bypass allowance when an earlier request
cannot fit. There is no admission ETA or unbounded overflow queue.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-size` limit. Media preparation uses a shared permit pool sized from `--media-live-capacity`
and the maximum supported prepared-payload size per request. Waiting media requests retain the same
cancellation and timeout deadline. Model output is bounded by the same finite request count and
each request's effective output-token limit; output callbacks and network serialization run
outside the GPU executor and do not delay formation of the next batch.

`--max-context` is each sequence's logical ceiling. `--context-capacity` is a byte capacity for
active and retained KV/State records. Its default `auto` accounts for the complete enabled runtime
and the model's minimum working sets. Both explicit and automatic capacity use the configured
`--memory-headroom` planning cushion (default `1GiB`; `0B` is allowed). Actual startup allocation
may consume it while preserving the desktop and Host resource budgets.
Backing capacity resolves once at startup; the mix of KV and State records changes with demand.

Before each prefill, decode or replay unit, the runtime reserves the additional pages and temporary
storage required by that unit. It first reclaims inactive cache resources when capacity is short.
If resident requests still cannot advance together, it pauses a younger request while preserving
progress for the oldest resident request. A paused request does not block fresh requests that fit
the remaining capacity. Restoration follows original request order and reserves enough space to
rebuild the saved frontier and complete one new execution unit.

A paused request keeps its committed output and protocol state. With sufficient Host backing, it
can restore a snapshot; otherwise it rebuilds model state from retained input and committed tokens.
Replay does not resample or republish those tokens, but it consumes compute and can increase gaps in
the output stream. The policy and ownership rules are defined in
[Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The pretty completion record
shows `cache N (P%, path)` using readable path labels; JSONL retains the exact
`prefix_cache_hit_tokens` and `prefix_reuse_path` fields (`root` or `checkpoint`). Reuse requires
matching KV, recurrent state, hidden state, selected-backend state and exact prefix identity.

Completed conversation endpoints serve direct continuations. A separate input checkpoint preserves
the stable boundary before a response that a later prompt may normalize or replace. With
`preserve_thinking=true`, that boundary precedes the response's generation prologue; with `false`,
it precedes the assistant turn whose closed reasoning may be omitted. The next request can therefore
recompute the changed suffix while retaining the preceding conversation. Capture follows these
semantic boundaries and shared-prefix hints.

Changing `preserve_thinking` or reasoning effort changes the rendered prompt where applicable;
already retained exact prefixes remain usable. An appended mid-conversation system message is an
ordinary suffix. Modifying, removing or moving a historical message changes the prefix and may
require an earlier checkpoint or a root prefill.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools. Tool framing and argument constraints follow the
[Tool constraints](#tool-constraints) contract.

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.


## Admission, terminal cleanup and monitoring

Chat, Responses and Anthropic streaming adapters establish Engine admission before
committing HTTP stream headers, so a queued rejection can retain its endpoint-shaped
HTTP error. Engine terminal publication follows transaction/resource cleanup; a
completed result does not leave its lane occupied for a later request to discover.
These changes require final-source serving acceptance, including cancellation.

The existing API-key policy also protects `/monitor/info`, `/monitor/snapshot` and
`/monitor/events`; `/health` remains available for readiness checks. Info reports
redacted normalized configuration, selected model, startup resources and placements.
Snapshot combines Engine scheduling/resource facts with service ingress/transport
facts. Events uses SSE with at most four subscribers, each bounded to 64 events and
64 KiB; overflow closes that subscriber. Events has no replay/history. The native
Supervisor remains the workstation control surface; the separate upstream dashboard
is not activated as a second application.

## Runtime overlays

Qwen4Exp serving supports hot-loaded `.ninfer-overlay` v1 artifacts:

- `subspace_v1`: output subspace projections with optional MPOA row-norm scales and selective
  `routed_expert_mask`;
- `ple_engram_v1`: per-request L2-resident NF4 PLE row overrides;
- `lora_v1`: per-layer dense residual adapters (`attn_in_out`, `mlp_in_out`), per-projection
  adapters (`attn_out`, `shared_mlp_down` with optional MPOA `row_norm_scale`), and shared-B
  sparse-expert MoE down adapters (`routed_mlp_down` with `expert_indices`, `lora_A`,
  `lora_B_shared`) — rank `1..256`, `BF16`/`F32` weights, optional `lora_bias`, `activation`
  `none`/`relu`/`silu`, and `norm_input`. Unknown `lora_v1` tensor targets return HTTP 501
  `unsupported`.
- `kb_cartridge_v1`: host-CPU knowledge cartridges (`kb.manifest_json`) with entity + BM25
  retrieval and `B_user_prefix` prompt injection (zero VRAM, composable with GPU overlays).

Overlays validate `base_artifact_id` against the active `.ninfer` v3 artifact (when non-empty), run
without modifying base weights, compose per request across `subspace_v1`, `lora_v1`, and
`ple_engram_v1`, isolate prefix-cache domains by a deterministic 128-bit SHA-256 + quantized-scale
signature (`{0, 0}` for Stock), and keep Stock and `ple_engram_v1` on the untouched Stock CUDA Graph
while capturing a lazy dedicated `overlay_graphs` suite for `subspace_v1` / `lora_v1` topologies.

Configure startup overlays with repeatable `--overlay ID=PATH|PATH`, `--overlay-dir DIR`, and
`--default-overlay SPEC`, or hot-manage them from loopback clients via `GET /admin/overlays`,
`POST /admin/overlays` (`{"id","path"}`), `DELETE /admin/overlays/{id}`, and
`POST /admin/overlays/default` (`{"default":"..."}` or `{"overlays":[{"id","scale"}]}`).
Loopback training loops may also patch/revert sparse 72-byte NF4 PLE rows in place via
`POST /v1/overlays/patch-ple`.

Per-request selection works across `/v1/chat/completions`, `/v1/responses`, `/v1/score`, and
`/v1/hidden_states` via either:

- **Model suffix:** `<model>:<ov1>+<ov2>` or `<model>+<ov1>+<ov2>`, with optional `@scale`
  (e.g. `Qwen4-35B-A3B:style@0.85+kb`) or `:stock` to bypass any server default; or
- **Explicit JSON field:** `"ninfer_overlays": [{"id": "style", "scale": 0.85}]` (`[]` forces
  Stock). Supplying both a model suffix and `ninfer_overlays` returns HTTP 400.

`GET /v1/models` advertises loaded overlay aliases (`<model>:<id>`, plus `<model>:stock` when a
server default overlay is active). Structured request logs (`requests.jsonl`) record
`request.requested_model`, `request.overlays`, and `request.overlays_source` (`client`,
`server_default`, or `stock`).

Request JSONL schema is 31. Benchmark readers must use the matching source schema
and correlate terminal records by response/request identity. Shared Context pool
occupancy and request versus retained ownership are reported from actual backing;
estimated token capacity is diagnostic and is not a fixed scheduling quota.

## Linux supervisor

Build the dashboard with `cmake --build build --target ninfer-supervisor -j`. Run it in
the foreground with `build/apps/ninfer-supervisor/ninfer-supervisor --config supervisor.json`
and open `http://127.0.0.1:8099/`. The HTML is embedded in the executable.

For an engine already managed by systemd, use this configuration. Run the supervisor as
a user that can write the log directory. Add `engine.api_key_file` for authenticated engine
endpoints and `engine.request_log` to read the engine's request JSONL.

```json
{
  "engine": {"unmanaged": true, "engine_host": "127.0.0.1", "engine_port": 8010, "device": 0},
  "supervisor": {"host": "127.0.0.1", "port": 8099, "monitor_only": true, "logs_dir": "./supervisor-logs"}
}
```

The monitor reconnects when the engine returns. Process controls return HTTP 409 in this
mode. For a supervisor-owned engine, remove `unmanaged` and `monitor_only`, then set
`engine.executable` to the path of `ninfer-serve`, `engine.workdir` to its working
directory, and `engine.args` to its argument array, for example
`["/models/model.ninfer", "--port", "8010"]`. The supervisor captures stdout and stderr
in `engine.log`, applies the configured restart policy, and stops its child process group
with SIGTERM at shutdown. A group that still runs after five seconds receives SIGKILL. For systemd, use the foreground command as `ExecStart` and set
`WorkingDirectory` for any relative paths. SIGINT and SIGTERM shut down the dashboard.

GPU memory and per-process allocations come from the NVIDIA driver's NVML library when
available. Process names and available host RAM come from `/proc`. The dashboard reports
unavailable readings when the driver or container cannot expose them. Windows keeps its
tray, login settings, and DXGI and PDH readings.

## Embeddings

When `ninfer-serve` loads an encoder-only embedding v3 artifact (such as `GemmaEmbedding2`), the
Engine runs in `EnginePurpose::Embedding` mode with dynamic ragged micro-batching and bucketed
CUDA Graph replay (`32..8192` tokens by default; oversized single sequences up to `max_context`
fall back to eager execution, and oversized multi-document batches split transparently across the
batch token cap). Generation endpoints (`POST /v1/chat/completions`, `/v1/responses`,
`/v1/messages`, `/v1/score`, `/v1/rerank`, `/v1/systemone`, `/v1/hidden_states`) return HTTP 400
on an embedding server, and embedding endpoints return HTTP 400 on a generation server.

```bash
./build/rtx5090-release/apps/ninfer-serve models/embeddinggemma_2_bf16.ninfer \
  --host 127.0.0.1 \
  --port 8081 \
  --max-batch-tokens 8192
```

- `--max-batch-tokens N` sets the maximum ragged token capacity packed per GPU forward step
  (default `8192`).
- `POST /v1/embeddings` follows the OpenAI embeddings contract:
  - `input`: single string, array of strings, single array of token IDs, or array of token-ID
    arrays (pre-tokenized inputs are forwarded verbatim).
  - `encoding_format`: `"float"` (default) or `"base64"` (IEEE-754 little-endian `float32`).
  - `dimensions`: optional Matryoshka truncation (`1..output_dim`, re-applying L2 normalization).
  - Strict context validation: any sequence exceeding `max_model_len` returns HTTP 400.
- `POST /api/embed` follows the Ollama embeddings contract:
  - `input`: single string or array of strings.
  - `truncate`: defaults to `true` (truncates inputs to `max_model_len`, preserving framing tokens);
    `truncate: false` returns HTTP 400 on overflow.
  - `dimensions`: optional Matryoshka truncation (`1..output_dim`, re-normalized).
  - Returns `embeddings`, `prompt_eval_count`, `total_duration`, and `load_duration`.

`ninfer-supervisor` also supports running embedding servers alongside a primary generation engine
via the `sidecars[]` configuration list.
