# Replaying a chat's past reasoning as reasoning — design

Status: approved and implemented, 2026-12-23. Scope: the GUI chat, `macmlx run`, the in-app MCP tool loop, and the engine's prompt construction. The HTTP endpoints' responses do not change.

## Why

A thinking model's turn reaches the app as one text: reasoning, `</think>`, answer. When the template opens the block in the prompt (Qwen 3.5, 3.6, Qwen4), the opening tag is not in that text. Three first-party callers keep the text and send it back whole as the assistant turn's `content`:

- GUI chat: `ChatViewModel.generate()`
- `macmlx run`: `ChatTUI.run`
- the MCP tool loop: `ToolCallingSession.runLoop` (the earlier audit missed this one)

The HTTP server does not: it returns `reasoning_content` separately (except a non-streaming or batched reply cut off while thinking, which has no tag and still comes back as `content`; out of scope here), and `ChatMessage.reasoning` carries it back. The first-party callers never set that field.

I rendered the same history through seven local templates (Python Jinja, not swift-jinja; the tests will repeat it through `TokenizerBridge`). What the model sees for the past turn:

| Case | Qwen 3.5 / 3.6, Mellum2, GLM-OCR | Gemma 4 | Qwen4 |
|---|---|---|---|
| Finished turn, sent whole (today) | correct, the template splits it | reasoning and a stray `</think>` in the answer | `<think></think>` + reasoning + `</think>` + answer |
| Finished turn, reasoning sent separately | the same text as today, bar the exceptions below | correct | correct |
| Turn cut off while thinking (today) | **reasoning becomes the answer** | **same** | **same** |
| Cut-off turn sent separately, then a new question | empty answer, reasoning dropped | same | reasoning kept as reasoning, empty answer |
| Cut-off turn sent separately, inside a tool loop | reasoning kept as reasoning | same | same |

So there are two defects:

1. **Finished turns.** With released dependencies this only shows when a conversation started on a thinking model continues on one whose template does not split, such as Gemma 4. Qwen4 has it on every second turn, but main cannot load Qwen4 yet. For someone who stays on Qwen 3.6, fixing this alone changes nothing.
2. **Cut-off turns.** Pressing Stop, or reaching the token limit, while the model is still thinking leaves reasoning with no closing tag, and every template presents it as the answer. This affects thinking models on main today. Where the template opened the block (Qwen 3.5, 3.6, Qwen4) the text has no tag at all, so only the caller can know. Mellum2 and GLM-OCR write their own opener.

The GUI has a visible form of the second defect: until `</think>` arrives, live reasoning is drawn as ordinary answer text, and it stays that way if the turn is cut off.

## Approaches considered

**A. Make the text say where reasoning starts, and split it in the engine.** (Picked.) First-party callers receive a stream that begins with `<think>` when the prompt opened the block, so what they show, store and replay says what it is. The engine's `userInput(for:)`, the one place requests become prompts, turns an assistant turn that starts with `<think>` into reasoning plus answer.

**B. Store reasoning in its own field.** `StoredMessage` and `UIChatMessage` gain `reasoning`, and each caller runs `ReasoningStreamSplitter`. The cleaner model, but the view, the store, both GUI paths, the CLI and the tool loop all change, and an older app version opening a new conversation would silently lose the reasoning.

**C. Keep the text and store a flag, "this turn began inside a block".** No visible tag, and no ambiguity with an answer that starts with a literal `<think>`. But every place that parses or appends a turn must carry the flag. A gets the same result for all but that rare answer with fewer changes.

**D. Split in each caller when building history, nothing else.** Smallest, but it cannot fix cut-off turns.

## Design

1. **A stricter probe.** `promptOpensThinkBlock` reports true when the last `<think>` in the final 64 prompt tokens has no `</think>` after it. On Gemma 4, the question "What does the `<think>` tag do?" passes that test. Today this mislabels one HTTP stream; stored in a conversation it would hide the whole answer. The rule becomes: the prompt, trailing whitespace removed, ends with `<think>`. The HTTP streaming endpoints get the same correction.

2. **Explicit opener.** An extension on `InferenceEngine` wraps `generate`: it runs the probe and, if true, puts `<think>` in front of the first non-empty text. It adds no chunk of its own, so the GUI's "no output" check still works, and it checks for cancellation before starting the engine. `EngineCoordinator` gets a second method that shares `generate`'s body and swaps only the engine call, so the pool's in-flight count, status and Stop cover the probe. `generate` itself stays as it is, because the Benchmark tab uses it and its time to first token must not include the probe. GUI chat, the tool loop's generator and `ChatTUI` use the wrapper. The HTTP server, one-shot `macmlx run`, piped input and `macmlx mcp serve` do not.

3. **Split in `userInput(for:)`.** For an assistant message with no `reasoning` of its own whose content starts with `<think>` (after whitespace): reasoning is the text up to the first `</think>`, or all of it when there is none; the answer is the rest. One repeated opener is dropped. Newlines at the ends of the reasoning and at the start of the answer are removed, which Mellum2 needs to render as it does today. A `<think>` later in the content is left alone. HTTP clients that send `<think>…</think>` inline get the same treatment.

4. **Only where the template reads it.** Splitting is safe only if the template can render `reasoning_content`. Hunyuan's cannot, and stock vision loads have no way to pass it; there, splitting would lose the reasoning inside a tool loop. At load, the engine notes whether the template in use (override included) names `reasoning_content`. If it does not, if that cannot be determined, or if the load has no message generator, the content stays whole as today, except that an unclosed block is closed with `\n</think>\n\n`.

5. **Errors stay visible.** The GUI appends `[Error: …]` to the turn's text. In an open block it would be drawn as part of the thought and replayed as reasoning, so both places close the block first.

6. **Copy and Read Aloud use the answer only.** Both take the stored text today, reasoning included, and would now also include the tag. They use the same split as the engine, for assistant turns only; user messages and tool cards are copied whole. If a turn has no answer, Copy falls back to the reasoning and Read Aloud is disabled.

7. **Old conversations are left as they are.** Where the template opened the block their turns have no opener, so they replay exactly as today. Turns from a model that writes its own opener (Mellum2, GLM-OCR) are stored with it and get the split in 3. Guessing from a bare `</think>` would delete the start of any answer that mentions the tag. No file is rewritten.

## Behaviour changes to expect

- **After Stop during thinking, the next question no longer carries the unfinished reasoning.** On all local templates but Qwen4 the past turn becomes an empty answer, because those templates drop past reasoning on purpose. Someone who types "continue" gets a fresh start on the question rather than a continuation of the partial text. This is what the templates' authors intend and what the HTTP server already does for clients that return `reasoning_content`.
- GUI: reasoning appears in its block from the first token, instead of as answer text that is restyled when `</think>` arrives.
- `macmlx run`, interactive: the reasoning is preceded by a visible `<think>`.
- Copy and Read Aloud no longer include reasoning.
- A finished Qwen 3.x turn renders as before, so its prompt cache still matches, with three exceptions, each costing one cache mismatch at that turn: an answer with a second `</think>` (kept whole now, cut by the template today), reasoning that contains `<think>` (likewise), and an answer whose first line is indented (the template trims that indentation once the answer is sent alone).
- An answer that itself starts with a literal `<think>` is read as reasoning. The GUI already displays it that way.

## Cost

One extra template render and tokenization per first-party turn, which the HTTP server's streaming path already pays. I have not measured it. I will, on a long conversation, and report it in the PR; if it is noticeable, the engine can report the opener from the prompt it has already tokenized.

## Tests, each written first

- Probe: a user message that mentions `<think>` on a template that does not open the block.
- Split, unit: finished, cut off, already separated, tag in mid-answer, second `</think>`, repeated opener, model that writes its own opener, tool-call turn, no message generator.
- Templates, through `TokenizerBridge`: the table above, the three exceptions, and a Hunyuan tool loop that must keep its reasoning.
- Wrapper: opener with the first text only, none when the prompt does not open a block, none on an empty stream, Stop during the probe starts no generation and leaves the pool count balanced.
- Tool loop: the coordinator's new method driven through `ToolCallingSession`, checking the second request. The generator currently sits inside `AppState`, where tests cannot reach it.
- GUI, with a new scriptable stub engine: two turns, stopped while thinking, failed while thinking, an old file reloaded, Copy on each kind of row. `ChatTUI` reads stdin directly, so its history step moves into a function that can be tested.
- Real model, Qwen3.5-4B: stop while thinking, ask again, and check that the second prompt has the empty turn. Qwen4 is checked on the spike branch only.

Then `scripts/ci-local.sh`, all four jobs, and an independent review.

## Out of scope

- Loads that cannot take separate reasoning (design 4) still show the first defect after a model switch.
- Old finished conversations continued on a template that does not split.
- `</think>` with no opener in HTTP content: it cannot be told from an answer that mentions the tag.
- Gemma's own thinking markers (`<|channel>`), which its template already strips.
- The GUI not sending per-model template settings such as `enable_thinking`.
- Tool calls and results from earlier GUI turns, which are not saved.
- Error and "No output" messages being replayed as assistant text.
