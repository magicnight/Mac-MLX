# Reasoning effort per request: design

Status: approved and implemented, 2026-12-25. Scope: `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (with `count_tokens`), and the one place prompts are rendered.

## Why

Clients can say how hard a model should think. macMLX mostly drops it:

| Endpoint | Field | Today |
|---|---|---|
| `/v1/chat/completions` | `reasoning_effort` | not read at all, so `none` still thinks |
| `/v1/responses` | `reasoning.effort` | `none` and `minimal` switch thinking off, every other level is dropped |
| `/v1/messages` | `output_config.effort` | dropped; `thinking: disabled` switches thinking off |

What a template can do with it differs:

| Template | `enable_thinking` | `reasoning_effort` |
|---|---|---|
| Qwen 3.5 / 3.6, Gemma 4, GLM-OCR, Mellum2 | yes | not read |
| gpt-oss | not read | any text, written into the prompt; default `medium` |
| Qwen4 | yes | only `xhigh`, `high`, `low`, `off`; anything else is an error; default `high` |

So a value cannot be passed on as it is. `medium`, a normal value for OpenAI clients, would make every Qwen4 request fail, and `xhigh` would put a word into gpt-oss's prompt that its template does not document.

Qwen4 also refuses `enable_thinking=false` together with an effort. A user who configures `reasoning_effort: low` for the model gets an error from every request that turns thinking off: `response_format`, `thinking: disabled`, effort `none`.

On main today the visible gains are `reasoning_effort: "none"` on chat completions for the Qwen, Gemma and GLM models, and real levels for gpt-oss. Qwen4 cannot be loaded yet; this makes it work when it can.

## Approaches considered

**A. The endpoints forward the level, the renderer translates it.** (Picked.) Each endpoint puts the client's word into the template variables. `TokenizerBridge.applyChatTemplate`, which every render passes through and which knows the template, turns it into a word that template accepts.

**B. Translate in the server.** The server does not know the template when it builds the request: the model may not be loaded yet, and the load happens later, under the generation lock.

**C. A table of model families.** Exact for the families listed, silent for all others, and one more list to maintain. Templates already say what they accept.

**D. Forward the word and retry without it when the template refuses.** This is what the Qwen4 spike does (67f9b34). It cannot help gpt-oss, which refuses nothing, and it turns `medium` into "no preference" only by failing first.

## Design

### Endpoints

- Chat completions reads `reasoning_effort`, Responses `reasoning.effort`, Messages `output_config.effort`.
- The value goes into the template variables as `reasoning_effort`, over the per-model setting.
- `none` and `minimal` also set `enable_thinking=false`, as Responses already does.
- `thinking: disabled` and `response_format` keep setting `enable_thinking=false`, whatever effort came with them.
- No other level sets `enable_thinking=true`. Some clients send a level with every request, so a user who switched thinking off for a model keeps it off.
- A word that is not one of the levels below is ignored with a debug log line. It is not a 400, in line with how these endpoints treat fields they do not honour.

### Renderer

Applied to `reasoning_effort` wherever it came from, request or per-model setting:

1. The template does not mention `reasoning_effort`: nothing changes.
2. `enable_thinking` is false and the template reads that too: drop the effort. Off wins, and Qwen4's conflict error goes away.
3. Otherwise find the template's own words: the levels that appear in it as quoted strings. With fewer than two, assume `low`, `medium`, `high` besides (gpt-oss quotes only `medium`).
4. A word the template has is passed on. Any other level becomes the nearest one on this scale: `none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. A tie goes up.
5. Text that is not a level is passed on unchanged, so a per-model setting for some other template still works.

| Client sends | Qwen4 | gpt-oss | Qwen 3.x and the rest |
|---|---|---|---|
| `none`, `minimal` | off | low (it cannot be switched off) | off |
| `low` | low | low | model default |
| `medium` | high | medium | model default |
| `high` | high | high | model default |
| `xhigh`, `max` | xhigh | high | model default |

`medium` becomes `high` on Qwen4 because that is the template's default, so a client that sends its own default level gets what it gets today.

The words are read once, when the tokenizer is loaded, next to the existing check for `reasoning_content`.

## Limits

- Step 3 reads the template's text and does not run it. A template that quotes level words for another purpose could be misread; the result is then a neighbouring level or the template's own error, which now reaches the client. I checked the Qwen4 and gpt-oss templates only.
- The level is part of Qwen4's and gpt-oss's system text, so changing it in the middle of a conversation means the cached prompt cannot be reused for that turn.

## Out of scope

- `thinking.budget_tokens`: a number of tokens, not a level, and nothing enforces it.
- `chat_template_kwargs` in the request body, as vLLM takes it.
- The app's chat window, which sends no per-model template variables at all. That is a separate gap.
- `/api/*`, the raw completions endpoint, and a level control in the app or CLI.

## Tests

Written first, each seen failing:

- Every cell of the table above, through `TokenizerBridge`, with small templates that copy the relevant lines of the three kinds.
- Per-model `reasoning_effort: low` with thinking switched off renders without an error; per-model `medium` on the Qwen4 kind renders as `high`.
- Per-model `enable_thinking: false` stays off when the request sends `high`.
- For each endpoint, the template variables that reach the engine: a level, `none`, an unknown word, no field, and a level together with `thinking: disabled` or `response_format`.
- `count_tokens` renders the same prompt as the message request.

By hand on a real model: Qwen3.5-4B over chat completions with and without `reasoning_effort: "none"`. Qwen4 with its real template and weights on the spike branch. gpt-oss is not on this machine, so it would be covered by template tests only.

`api-contracts.md` and the changelog are updated with the code.
