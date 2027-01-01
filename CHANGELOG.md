# Changelog

All notable changes to macMLX will be documented here.

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Added
- **A model that cannot fit the machine is refused before it loads.** A
  model whose weight files are larger than 90% of physical memory used to
  load anyway, into swap, with no message. The engine now refuses it with an
  error that gives both sizes, on every path: the app, `macmlx run`,
  `macmlx serve`, the MCP bridge and the API's cold swap, where the model
  that was serving stays loaded. Above 70% the model loads with a warning:
  the app asks once per model before a load you start, the CLI prints a line
  to stderr, and an API-triggered load is not held up. To load an oversized
  model anyway, turn on "Load models larger than memory" in Settings
  (`allowOversizedModels` in `settings.json`) or pass `--allow-oversized` to
  `macmlx run` or `macmlx serve`. The check weighs the weight files against
  physical memory only; it does not count what generation adds.

- **A request can say how hard the model should think.**
  `/v1/chat/completions` reads `reasoning_effort`, `/v1/responses` every
  level of `reasoning.effort` and `/v1/messages` `output_config.effort`,
  over the model's own setting. `none` and `minimal` switch thinking off
  where the model can (Qwen, Gemma 4, GLM). A model with levels gets the
  nearest one its chat template has: `xhigh` is `high` on gpt-oss. A model
  without levels keeps its default, and a level never switches thinking on
  for a model it was turned off for.

### Changed
- **swift-jinja moves from 3.2.1 to 3.4.0.** 3.4.0 accepts a block tag's
  name as a variable name, which Qwen4's chat template needs (it loops with
  `{% for call in ... %}`; 3.2.1 failed the request with "Expected
  identifier but found call"). This does not add Qwen4 support, which waits
  for the model itself in mlx-swift-lm. 3.4.0 also follows Jinja2 in a few
  more places: a `set` inside a `for` loop no longer carries into the next
  iteration, integer `//` and `%` round down, and `round` sends ties to the
  even digit. None of the local templates depends on the old behaviour: ten
  conversations (plain, system, multi-turn, tools, tool calls and results in
  history, reasoning in history), each with and without the generation
  prompt, rendered the same text on both versions through the templates of
  the ten local checkpoints (Gemma 4 E2B, E4B, 26B and 31B, Qwen 3.5 4B,
  three Qwen 3.6 27B, Mellum 2, GLM-OCR). A custom template that relied on a
  `set` leaking out of a loop iteration will render differently, as it would
  in Python.
- **The engine is upstream mlx-swift 0.33.1 (core v0.32.5); the fork is
  retired.** Since 2026-07 the engine was built on a fork of mlx-swift that
  carried upstream MLX fixes no release had yet. 0.33.1 is the first release
  with the last two, `mlx#4775` (affine quantize range for an all-negative
  group, reached through `kv_bits`) and `mlx#4903` (the NAX attention kernel
  at head dimension 256 and 512, which Gemma 4's prefill reaches on M5), so
  MacMLXCore now declares `ml-explore/mlx-swift` from 0.33.1 and the CLI and
  the app take it from there. The regression tests for every carried fix
  stay. The move also brings the eighteen Metal fixes of core v0.32.5 that
  the fork did not carry, among them `layer_norm`, `addmm` precision, GPU
  sort offsets and conv2d out-of-bounds reads.
- **A request with `kv_bits` uses the prompt cache.** It used to skip it
  entirely, so an agent that sent `kv_bits` prefilled its whole history on
  every turn. Now it reuses what earlier turns stored, plain or `kv_bits`,
  and stores its own turn, in the hot tier and on SSD. Entries stay full
  precision: the cache is allocated at full precision and mlx-swift-lm
  3.33.0 quantizes it after prefill, so the full-precision layers the turn
  leaves behind are what is stored, and a hit computes what the same turn
  computes cold. On models with sliding-window layers (Gemma 4, Mellum 2),
  which are never quantized, those layers are rewound to the quantized ones
  before the turn is stored, which works while the conversation fits the
  window; past it the turn stores no entry. A model with layers that cannot
  be rewound (the linear attention of Qwen 3.5/3.6) stores no entry for a
  `kv_bits` turn; it takes the history-boundary snapshot, prefilled without
  quantization, as a plain turn does. Checked on Gemma 4 E2B and E4B: a
  growing conversation with `kv_bits: 4` reuses the cache every turn and
  answers as it does cold. Two side effects. FalconH1 and LFM2, whose cache
  3.33.0 builds quantized from the first token when `kv_bits` is set, now
  prefill at full precision and quantize after, as every other model does,
  on every path that uses the prompt cache (the speculative and image paths
  are unchanged); a long prompt then needs the full-precision cache's memory
  during prefill, where it needed the quantized one's. LFM2 stores its
  `kv_bits` turns like the others; FalconH1, whose attention layers sit
  inside lists that are quantized in place, keeps only its history-boundary
  snapshot. And a request that combines `kv_bits` with `logit_bias`, XTC,
  `logprobs` or `response_format`, where `kv_bits` has no effect, no longer
  loses the prompt cache.
- **mlx-swift 0.33.0 and mlx-swift-lm 3.33.0.** The MLX core moves from
  v0.32.2 to v0.32.4. The fork of mlx-swift is rebuilt on 0.33.0 and carries
  two fixes where it carried five: four of the five are in the new core, the
  GPU affine-quantize fix (`mlx#4775`) is still ahead of any release, and one
  is new, below. What changes for a user:
  - **The SSD prompt cache starts over once.** The move changes what several
    models compute (the norm epsilon in the gated-delta layers of Qwen
    3.5/3.6 and Qwen3-Next, RoPE scaling for Gemma 3 checkpoints that store it
    in `rope_parameters`), and a KV snapshot is only as good as the numerics
    that produced it. Files written by an earlier build are never served
    again: they are deleted on first launch, or when first looked up if the
    cache's index is missing. The cache refills as conversations run.
  - **Qwen 3.8 loads as text.** mlx-swift-lm 3.33.0 adds `qwen3_8`,
    `qwen3_8_moe` and `prism_hadamard_qwen35`. They load through the text
    path, with the prompt cache and tool calls; images are not read, since no
    checkpoint was available to run the image gate on. None of the three was
    run here.
  - **Diffusion Gemma is not supported.** `diffusion_gemma` generates a block
    of tokens at a time and the engine decodes one token at a time; loading
    one fails with an unsupported-type error.
  - **A Gemma 2 request on its own no longer depends on macMLX's copy of the
    model.** Upstream's Gemma 2 prefill is causal as of 3.33.0. The copy
    stays, because upstream still misapplies the per-row mask of a batch.
  - **A LoRA adapter that targets a subclass of a linear layer now fails to
    apply** with an error (for example the Hadamard-rotated layers of
    `prism_hadamard_qwen35`). 3.32.3 wrapped such a layer as a plain linear
    one and lost what the subclass adds.
  - **Speculative decoding on a Gemma 4 checkpoint with its vision tower no
    longer goes through a wrapper.** 3.32.3 dropped the first token of a
    speculative answer when the target prefilled its own prompt, and macMLX
    wrapped the target to avoid it. 3.33.0 emits the token.
- **mlx-audio-swift v0.2.1 and swift-huggingface 1.0.1.** The audio fork is
  rebuilt on upstream v0.2.1 (now at Neywa-Labs/mlx-audio-swift), which
  needs swift-huggingface 1.x and adds facebook/zstd to the build. What
  changes for a user:
  - **Many more audio model families load.** The speech-to-text loader
    dispatches on 49 `model_type` values (24 before) and the text-to-speech
    one on 81 (38 before): MiMo, Fun-ASR-Nano, Qwen2-Audio, Higgs Audio 3,
    Granite Speech 5 and NAR and Nemotron Transcribe among the new
    speech-to-text families, Bark, Dia, OuteTTS, MeloTTS, Voxtral TTS,
    VoxCPM and Zonos among the new text-to-speech ones. The library lists
    a downloaded checkpoint by its `config.json`, as before. Both loaders
    take the `vibevoice` type, VibeVoice ASR in one and VibeVoice TTS in the
    other, and the config does not say which a checkpoint is, so the
    library does not list it; a `qwen2` one is listed as speech-to-text
    only when its config carries MiMo's audio fields; Pocket TTS configs,
    which carry no type key, are recognised by their `flow_lm` and `mimi`
    sections, as upstream does. A Phonon2 checkpoint kept in a `.zst`
    archive or a container rather than `safetensors` (Phonon-2.5) loads by
    repo id and is not listed; its download is fetched with the files its
    loader asks for, ahead of the load as for every other model. A
    repository with no top-level `config.json` is refused before anything
    is downloaded, which leaves out TADA packages (they keep it under
    `model/`). None of the new families was run here.
  - **A cached snapshot is completed the way upstream does it now.** The
    fork's own completeness rules (#135) give way to v0.2.1's: the Hub's
    file list for the snapshot's commit is stored beside it, and a load
    fetches the files its patterns match that are missing, at that commit.
    A model downloaded by an earlier build has no such list. Its first load
    whose loader asks for more than the default files (Whisper, Moonshine
    and SenseVoice among them) reads the list of the commit it was fetched
    from, so it needs the network once, and fails if the Hub no longer has
    that commit (delete the model and download it again). The 10-minute
    pause after a slow listing failure is gone.
  - **Audio downloads stay in `~/.mac-mlx/audio-models/`** for the families
    v0.2.1 still sent elsewhere: Chatterbox and OmniVoice, the codecs of the
    Qwen3 and Llama voices (VyvoTTS and Orpheus among them) and Echo, the
    local-directory loads of twelve text-to-speech families, Pocket TTS
    voices given as `hf://` URLs, and VibeVoice ASR's fallback tokenizer,
    which went to `~/Documents/huggingface` and the shared Hugging Face
    cache. The clients that carry a token use `HF_ENDPOINT` like the rest.
- **Hummingbird 2.29.0.** 2.28.1 stops a request-body handler spinning when
  the inbound stream is already closed. 2.29.0 changes one default:
  `LocalFileSystem` no longer follows symbolic links. macMLX serves no files
  from disk, so nothing changes for it. No other pin moved.
- **swift-transformers 1.4.0.** Besides the decode fix below, the release
  moves the encoder closer to the Rust `tokenizers` library, so a prompt can
  encode to different ids than before. Across 1,401 texts (prose, code,
  Chinese, emoji, and 350 with CRLF line ends), Gemma 4, Qwen 3.5, Qwen 3.6
  and Mellum 2 produced the same ids on both versions; GLM-OCR produced
  different ids for 133 of the 350 CRLF texts and the same ids for
  everything else. Prompt-cache entries are keyed on
  ids, so a prompt that encodes differently misses the cache once and is
  stored again. A tokenizer whose Split or Replace regex cannot be compiled
  now fails to load with an error that names the pattern; 1.3.4 ignored a
  bad Split pattern and crashed on a bad Replace one. The move also
  brings yyjson 0.13.0.

### Fixed
- **Overlapping loads no longer mix up LoRA adapters.** When a second model
  was loaded in the app before the first one was fully set up, the first
  model's adapter could be applied to the second, and the Parameters panel
  could stay on the first.
- **The model in use stays in memory after quick switches.** When loads
  overlapped, the protection from being unloaded under memory pressure could
  stay on a model that was no longer in use, and the current one could be
  unloaded instead.
- **A message sent right after switching models uses the new model's
  parameters.** Until the new model's parameter file had been read, chat
  sent the previous model's system prompt, sampling settings and LoRA
  adapter. It now waits for the file.
- **A reply that uses MCP tools is finished by the model that began it.**
  When the model was switched while a tool was running, the rest of the reply
  came from the new model with the previous one's system prompt, sampling
  settings and LoRA adapter. If the first model is no longer loaded, the
  reply now ends with an error that says so.
- **A model loaded while another is being unloaded stays loaded in the app.**
  Once the unload ended, the app showed no model, although the new one was in
  memory.
- **Changing a model's LoRA adapter replaces the old one completely.** After
  picking another adapter for a model that was still in memory and switching
  back to it, the new adapter went on top of the old one, which stayed
  active on every layer the new one does not cover. An adapter that does not
  fit the model now leaves the base model instead of a mix of both.
- **A reply keeps the LoRA adapter it began with.** Switching models, a chat
  message or an API request could change the adapter while another reply was
  running on the same model. The rest of that reply came from other weights,
  and the prompt cache could keep the mixed state and use it for later
  replies. A request that needs another adapter now waits until the running
  replies end; replies on the same adapter still run side by side. An API
  request that names no adapter is no longer batched while one is on, where
  it got the adapter's output. After editing an adapter's files, unload the
  model and load it again: switching to it no longer reads them anew. "Clear
  All KV Caches" in Settings removes mixed entries an older version stored.
- **A model that finishes loading late no longer replaces a newer one.** When
  a model was unloaded or another one loaded in the meantime, the late one
  took its place anyway.
- **`macmlx mcp serve` handles `chat` calls that arrive together.** Calls for
  one model load it once. A call for another model waits for the replies under
  way, where it used to take the model away from them.
- **A request that the model's chat template refuses says why.** The
  template's own message, such as the list of values it accepts, was replaced
  with "The operation couldn't be completed", and the failure was reported as
  the model failing to load. The error now carries the message and says that
  the prompt could not be built.
- **A model without a chat template can be used in chat.** Its messages were
  meant to be joined as plain text, but the missing template was not
  recognized and every request failed. Base models often ship without one.
- **An error that ends a stream is always valid JSON.** A line break, tab or
  backslash in the error text broke the error frame on every streaming
  endpoint except `/v1/responses`.
- **The Parameters panel no longer overwrites a parameter file edited by
  hand.** Moving any control rewrote the whole file from the values read when
  the model was loaded, so an `alias`, `ttlSeconds` or `templateKwargs` added
  since then was lost. A save now writes only what was changed in the panel.
  The file is read again when the panel opens and when the model is reloaded.
  A file that cannot be read is left alone and the panel says so; it used to
  be replaced with the defaults. A change is also no longer lost when the
  model is switched and another control is moved right after it.
- **`/v1/chat/completions` no longer drops instructions.** A message with the
  `developer` role, which OpenAI's newer clients send in place of `system`,
  was ignored without an error, and so was every `system` message after the
  first. Both roles are now read as on `/v1/responses`: the leading ones form
  the system prompt, and a later one stays at its place in the conversation
  as user text. That includes a lone `system` message that is not first,
  which used to be moved to the front.
- **An instruction between a tool call and its result no longer hides the
  result.** On `/v1/responses` and `/v1/messages`, a system or developer turn
  there became a user turn in between, and Gemma 4's template then left the
  result out. It is now placed after the results.
- **A non-streaming chat reply cut off while the model was thinking is
  returned as reasoning.** With a template that opens the `<think>` block in
  the prompt, such as Qwen 3.5's, a reply that hit the token limit before
  `</think>` came back in `content` as if it were the answer. It is now in
  `reasoning_content`, as in a stream.
- **Concurrent chat requests keep reasoning out of the answer.** Two or more
  chat requests at once are decoded together on some architectures. On that
  path a model whose template opens the `<think>` block in the prompt, such
  as the DeepSeek-R1 distills, streamed its whole reasoning as `content`.
- **The chat window applies a model's chat-template arguments.** The
  `templateKwargs` in a model's parameter file, such as
  `"enable_thinking": false`, reached the model from the server, the CLI and
  the MCP bridge but not from the app's own chat.
- **Changing the chat while a reply is still streaming no longer crashes the
  app.** With no MCP tools connected, pressing New Chat, regenerating,
  rewinding or deleting an earlier message during a reply ended the app with
  an index out of range. Around the same paths: a reply that was stopped no
  longer marks a newer one as finished or saves an empty conversation when it
  ends; deleting the open conversation no longer writes it back to disk, so
  it stays gone from the sidebar; and deleting the bubble that is being
  written stops the reply.
- **A reply stopped while the model was thinking is no longer replayed as
  its answer.** Qwen 3.5, 3.6 and other templates open the `<think>` block in
  the prompt, so the model's text starts inside it with no tag. The app and
  `macmlx run` kept that text as it came; a turn cut off by Stop, the token
  limit or an error before `</think>` then went back to the model as an
  ordinary answer, and the chat showed it as one. The opening tag is now part
  of the text from the start, and when the engine replays a turn it hands the
  reasoning to the template as `reasoning_content` and the rest as the
  content. This also covers a conversation that moves to a model whose
  template does not split `</think>` itself, such as Gemma 4, which used to
  get the whole reasoning as the answer. What this changes in use:
  - After Stop during thinking, "continue" starts the thinking again: the
    half-finished reasoning is not sent back.
  - Copy and Read Aloud take the answer only. A reply with no answer copies
    its reasoning and cannot be read aloud.
  - An error during thinking appears below the thinking block, not inside it.
  - `macmlx run` in a chat prints the opening `<think>`, where it used to
    print only the closing tag.

  A template that never reads `reasoning_content` (Hunyuan V1 Dense) still
  gets the text whole. Conversations saved by earlier versions are not
  rewritten. A saved reply without the opening tag is replayed as before; one
  that begins with it, from a model that writes the tag itself (Mellum 2,
  GLM-OCR), gets the new treatment.
- **A question that mentions `<think>` no longer turns the streamed answer
  into reasoning.** The server decides whether a stream starts inside a
  thinking block from the end of the prompt, and took a tag inside the last
  message for one. Only a prompt that ends with the tag counts now.
- **Tool-call arguments arrive with the types the tool declared.** Qwen 3.5,
  Qwen 3.6 and Qwen3-Coder write a call's arguments as bare text
  (`<parameter=days>3</parameter>`), and every one of them reached the client
  as a string: `"days": "3"`, `"hourly": "True"`. A client that validates
  against its own schema rejected the call. An argument whose schema rules a
  string out is now read as JSON and sent as the declared integer, number,
  boolean, array, object or null, on every API and in the MCP tool loop.
  Schemas that use `anyOf`, `oneOf`, `allOf`, `enum`, `const` or a local
  `$ref` (what Pydantic generates) are followed. An argument that may be a
  string stays one, so a postal code `75001` declared as a string is not
  turned into a number, and a value that does not match its declared type is
  passed on as the model wrote it.
- **The server removes the temp files it decodes request images into.** Each
  base64 image sent to `/v1/chat/completions`, `/v1/messages`,
  `/v1/messages/count_tokens` or `/v1/responses` is written to a temp file
  for the engine to read, and none was ever deleted. Agent clients resend
  their whole history every turn, so every image was written again on every
  request and the temp directory grew for as long as the server ran. The
  files of a request are now removed when its response has been written, and
  also when the request is rejected, the engine fails, or the client goes
  away mid-stream.
- **Tool schemas reach the chat template with their keys in the order the
  client sent them.** A template that prints a tool with `tojson` (Qwen,
  Command R7B and most others) got the keys sorted:
  `{"function": {"description": …, "name": …, "parameters": …}, "type":
  "function"}` where Python transformers prints `{"type": "function",
  "function": {"name": …, "description": …, "parameters": …}}`. It is the
  same JSON and a different prompt from the one the checkpoints were trained
  on. The order was lost twice: the request decoded into Swift dictionaries,
  and swift-transformers sorts a dictionary's keys when it builds the
  template context. `/v1/chat/completions`, `/v1/messages` and
  `/v1/responses` now keep the order of the request body, and the tools go
  to the template in that order. Most requests with tools render to
  different token ids than before (not one whose keys were already in
  sorted order, nor one for a template that does not print the schema with
  `tojson`), and prompt-cache entries are keyed on ids, so such a
  conversation misses the cache once and is stored again.
  Not covered: a tool that comes from an MCP server (the app's chat and
  `macmlx`) still has the inside of its `parameters` sorted, because the MCP
  SDK decodes a schema into an unordered dictionary; and the arguments of a
  tool call replayed from history, on any endpoint, are still sorted. Gemma
  4's template sorts the keys itself (`dictsort`) and renders as before.
- **A deeply nested request body is refused instead of crashing the
  server.** Two parts of a request decoded by recursion, on a thread with a
  512 KB stack, and a body nested a few hundred levels ran off the end of
  it. Any client that could reach the port could stop the process that way.
  - A free-form JSON value (a tool schema, a `response_format` schema,
    template kwargs) overflowed at about 200 levels in a debug build and
    about 500 in a release one. Such a value may now sit at most 64 levels
    below the top of the body, and a deeper one gets a 400. A body between
    65 and those few hundred levels used to be accepted and is now refused.
  - On `/v1/messages`, a `tool_result` whose content held another
    `tool_result`, and so on, overflowed at about 150 levels. Only the text
    blocks of a tool result were ever read, so only the `type` and `text` of
    its blocks are decoded now and anything else inside one is ignored. A
    body refused before because of a malformed field in such a block is now
    served.
- **A Gemma 4 prefill of 1,024 tokens or more in one pass would have crashed
  on an M5 with stock mlx-swift 0.33.0; the fork carries the fix.** An image
  request prefills that way. Since core v0.32.3 the attention kernel
  for head dimensions 256 and 512 on the M5 GPU fails to build at run time
  (`mlx#4832`: one template argument too many), which ends the process. Only
  Swift builds are affected, since the Python wheel ships its kernels
  compiled. No macMLX release shipped it: the fix (upstream PR #4903, merged
  after core v0.32.4 and in no release yet) is carried on the fork, with a
  test that builds the kernel.
- **A prompt-cache hit is only served when the cache can rewind exactly as
  far as the hit needs.** mlx-swift-lm 3.33.0 gives LFM2 a cache that can step
  back 64 positions and no further, and reports itself trimmable all the
  same. The store took that at its word, so a hit further back than 64 would
  have reused a cache still positioned at the end of the earlier request.
  It now checks the distance, and the SSD tier writes the new cache under its
  own type name instead of its parent's. Found by reading the upgrade's
  diff; no macMLX release shipped it.
- **Gemma 4 output keeps the spaces the model wrote before punctuation.**
  Gemma 4's tokenizer config does not set `clean_up_tokenization_spaces`,
  swift-transformers 1.3.4 treated that as on, and the cleanup removed the
  space before `.`, `,`, `!`, `?` and before contractions such as `n't` and
  `'s`. The tokens for `x != y , is n't it ?` came back as `x!= y, isn't
  it?`, which mattered most in code. swift-transformers 1.4.0 follows
  Transformers 5.7.0: cleanup is off unless the config asks for it, and BPE
  tokenizers skip it unless the config sets a second, explicit override.
  Checkpoints that set the flag to `false`, such as Qwen 3.6 and GLM-OCR,
  decode as before; a BPE checkpoint that set it to `true`, as some Llama 3.x
  configs do, now keeps those spaces as well.
- **Chat templates render the way Python renders them in three more
  places.** swift-jinja 3.2.1 follows Jinja2 much more closely than 2.5.1
  did. Ten hand-built conversations, each with and without the generation
  prompt, went through the tokenizer and the 19 chat templates on the
  development machine, and the token ids were compared with transformers
  5.23.0: 2.5.1 differed on 140 of 380, 3.2.1 on 66. That measures the
  template engine; the server's own message building sits in front of it and
  is covered by the end-to-end suites. What changed:
  - Gemma 4's tool declarations lost a stray space after each opening brace
    (`parameters:{ properties:{ city:{` is now `parameters:{properties:{city:{`),
    so all four local Gemma 4 checkpoints now match Python on every render.
  - A boolean printed by a template is `True` or `False`, not `true` or
    `false`. This reaches MiniCPM3's tool signatures and the tool-call
    arguments Seed-OSS and Qwen 3.5 replay from history. Both models write
    `True` themselves (checked with mlx-lm on Qwen3.5-4B and Seed-OSS-36B),
    so the replayed call now reads the way the model wrote it, and the prompt
    cache can be reused across it; with 2.5.1 the replay said `true` and the
    two parted at that token. Values a template passes through `tojson` were
    already right and are unchanged.
  - A template's final newline is dropped, as Python drops it. Of the local
    templates only Qwen3-Reranker's and ctxl-rerank's end in one, and
    reranking does not render a chat template, so this shows only when such
    a checkpoint is used for chat.

  Qwen 3.6, Mellum 2, GLM-OCR, Hunyuan and Command R7B rendered the same ids
  on both versions. The 66 renders that still differ are all tool schemas
  with the same content in a different key order: a tool reaches the template
  as a Swift dictionary, which has no order, swift-jinja sorts its keys, and
  Python keeps the order the client sent. That is older than this change and
  not fixed by it; the entry at the top of this list fixes it. A prompt that renders differently is reused from the
  prompt cache only up to the first token that differs.

  One render that used to work can now fail. swift-jinja 3 stops a macro
  that calls itself at 16 levels, where 2.5.1 and Python have no such limit
  in practice. Gemma 4's and MiniCPM3's templates walk a tool's parameter
  schema with a recursive macro, so a schema nested about 15 levels deep
  now fails the request with "Maximum recursion depth of 16 exceeded" instead
  of rendering. Ten levels render on every template.

## [0.11.0] - 2026-11-17

Codex and Claude Code can run their agent loops against macMLX: the
Responses API, `count_tokens` and the reasoning round trip are in, an agent
turn reuses the previous turn's history on hybrid and sliding-window models,
Xcode 27 and Apple's Foundation Models client were checked end to end, and
Gemma 4 E4B and dense Qwen3.5/3.6 read images. MTP decoding, planned for this
release with the mlx-swift-lm 3.33 move, is not in it: 3.33 is not tagged
yet, so MTP moves to the release that takes it. Dependencies are unchanged.

### Added
- **Images on Gemma 4 E4B.** A Gemma 4 checkpoint that ships its vision
  tower, in the shape the parity run covered, now loads as a vision model, so
  the chat window shows the image button and
  chat completions, Anthropic messages and responses read the images sent to
  it. Before, the checkpoint loaded as text and its images were dropped. It
  loads through the VLM factory but runs on the text generation path, so it
  keeps what its text requests had: the prompt cache and its history-boundary
  snapshots, tool calls, structured output, logit bias, logprobs, replayed
  reasoning and speculative decoding. A checkpoint is a vision model only
  with a `vision_config`, the `vision_tower` and `embed_vision` weights, and
  processor metadata naming `Gemma4Processor` in the file mlx-swift-lm reads
  first, and only in E4B's shape: no `attention_k_eq_v`, no bidirectional
  vision attention, no MoE block, and `use_double_wide_mlp` set to `false`
  (both classes read a config without it as double-wide). Those run in separate
  code in the text and vision classes, so the 31B dense, the 26B-A4B and E2B
  stay text until each passes its own run; only E4B was run. Any other Gemma 4 checkpoint loads
  as text, as before. A vision
  Gemma 4 stays in the draft-model picker, loaded as text. An image request
  reuses the prompt cache up to its first image, records nothing, never
  speculates, and prefills the text after its last image in chunks, as a
  text request is prefilled. Checked on gemma-4-e4b-it-8bit against its text
  load: agent-shaped prompts (tools, tool calls and results, replayed
  reasoning) render to the same tokens, the next-token log-probabilities
  differ by at most 0.38 against a bound of 0.5 (four bfloat16 steps of the
  top logit), a greedy continuation is the same up to the first near-tie,
  the second turn reuses the same 1,452 tokens, speculating with the model
  as its own draft gives the same text, and the vision tower adds 0.34 GB
  resident. Over the API it read text from an image, passed it to a tool
  call, and still read it behind replayed reasoning and a tool result. An
  agent session with an image re-prefills from that image on every later
  turn, since image requests record nothing (in the session measured, the
  image came in turn 1, so from the start): turn 5 of a 22.7k-token session
  started in 3.6 s at a 9,160 MiB peak, against 3.0 s and 9,477 MiB without the
  image in the same run. The text before an image prefills in chunks too,
  so an image sent late in a long conversation costs about what its own
  block does: with the same session's image moved to turn 5 (22.7k tokens,
  1,450 reused), the first token came after 3.6 s at a 9,486 MiB peak,
  against 2.4 s and 9,337 MiB for the text turn before it (17.4 s and
  41,957 MiB when that text went through `prepare` with the image). The
  parity run caught two differences, fixed before the switch: the
  family's message generator rendered a tool call with no text as a list,
  which Gemma 4's template reads as a closed turn, so a prompt ending in a
  tool result opened no model turn; and mlx-swift-lm 3.32.3's speculative
  iterator drops the first token of a target whose `prepare` returns logits,
  as Gemma 4's vision class does. Prompt-cache entries a Gemma 4 vision
  checkpoint left on SSD under the text load miss once. `gemma4_unified`
  still loads as text.
- **Images on dense Qwen3.5/3.6.** A `qwen3_5` checkpoint that ships its
  vision tower now loads as a vision model on the same path as Gemma 4 E4B,
  so it keeps the prompt cache, tool calls, structured output, logprobs and
  replayed reasoning when it reads images. It needs a `vision_config`, the
  `vision_tower` weights and processor metadata naming `Qwen3VLProcessor`
  in the file mlx-swift-lm reads first, and the shape the parity runs covered: a `default`
  RoPE type in `text_config.rope_parameters`, no experts, a
  `linear_conv_kernel_dim` of 4, a `full_attention_interval` of 4 and a
  `vocab_size`. The text and vision classes run separate code for the
  other values. The vision class also loads an MLX-format checkpoint's
  tensors without its sanitizer, so a checkpoint that keeps `mtp.` tensors,
  an `lm_head` beside tied embeddings, or a language-model tensor outside
  `language_model.` stays text, where it loads; a failed vision load is not
  retried as text. So does a raw Hugging Face layout (`model.visual.*`,
  such as `Qwen/Qwen3.6-27B` itself). `qwen3_5_moe` still loads as text. Checked on
  Qwen3.6-27B-4bit and Qwen3.5-4B-MLX-8bit against their text loads: the
  agent prompts render the same tokens; next-token log-probabilities differ
  by at most 1.44, 2.01 and 0.62 on the 27B (against bounds of 1.71, 2.16
  and 1.09, from the text load's own difference when the same prompt is
  prefilled in 128-token chunks) and 0.37, 0.27 and 0.37 on the 4B (against
  0.62, 0.5 and 0.5); greedy continuations are the same up to the first
  near-tie (which came within two tokens on one prompt of each); the
  second turn reuses the same 1,662 tokens; and the vision tower adds
  0.92 GB and 0.67 GB resident. Neither load speculates, since the
  linear-attention cache cannot be rewound. Over the API both read text from
  an image, passed it to a tool call, read it behind replayed reasoning and
  a tool result, and read it with `kv_bits` 8 and 4. This family reads
  small text poorly: the original Qwen3.6-27B weights in transformers read
  "MACMLX 2026" drawn at 1280×320 as "maxsong" and at 2560×640 as
  "MACMLX 2020", and read it right at 3840×960, the size the tests now use.
  Upstream's `Qwen35.prepare` already runs an image in windows, so a
  23.9k-token session with an image in turn 1 (22.7k without it) peaks at
  18,715 MiB on the 27B, as it does without the image, but takes 50.9 s to
  the first token in turn 5 against 37.6 s, since image requests record
  nothing. An image sent in a
  new user message after an agent loop reuses what a text message there
  would: on the 4B, nothing, because the chat template drops the earlier
  turns' reasoning once a new user message arrives. Prompt-cache entries a
  vision Qwen3.5/3.6 checkpoint left on SSD under the text load miss once.
- **Gemma 4 MoE checkpoints load.** The 26B-A4B is no longer refused at load
  time; it loads as text. Its text output was checked against mlx-lm 0.32.2
  on gemma-4-26b-a4b-it-8bit: on three agent prompts, the same greedy tokens
  through each tool call, and next-token log-probabilities no further from
  mlx-lm's one-shot prefill than mlx-lm's own prefill in 128-, 512- or
  2,048-token chunks gets on the same prompt. With itself as a draft, its greedy output differed
  from its output without one (22 of 24 drafts accepted); the cause is not
  known yet.
- **OpenAI Responses API: `POST /v1/responses`.** Codex, and any other client
  that speaks the Responses API, can run its agent loop against macMLX: text,
  streamed reasoning, function tools (Codex's namespaced tools included, with
  the `namespace` field on the call so Codex dispatches it), `custom`
  freeform tools, multi-turn tool results, structured output through
  `text.format` (the same schema subset and 400s as `response_format`), and
  usage with prompt-cache hits. Streaming follows OpenAI's event sequence,
  from `response.created` to one terminal `response.completed`,
  `response.incomplete` (at `max_output_tokens`) or `response.failed`. The
  reasoning item streams as `reasoning_text` and, because Codex prints only
  reasoning summaries (it ignores raw `reasoning_text` unless
  `show_raw_agent_reasoning` is set), also as one summary part with the same
  text. `reasoning.effort` `"none"` or `"minimal"` turns a thinking
  template's `enable_thinking` off. Without `max_output_tokens` (Codex sends
  none, and has no setting to send one) a response may run to 32,768 tokens,
  as a chat completion now may (see below), so a long think still reaches
  its tool call. A `system` or `developer` item after the first turn is
  folded into a user turn, since many chat templates accept a system turn
  only first, at the place it was sent: it is appended to the user turn
  just before it, or, after an assistant turn or a tool output, starts a
  user turn of its own
  that a user message right after it joins. Earlier turns are never
  rewritten, so folding no longer forces them to be prefilled again, and the
  prompt cache serves them on the next turn on hybrid (linear-attention) and
  sliding-window models too (see Fixed). A custom tool's input grammar (`format.definition`, such as `apply_patch`'s)
  is appended to the description the model sees. Bodies up to 64 MB are
  accepted, since the whole conversation is sent every turn.

  It is stateless: macMLX stores no responses, so `store` is ignored
  (responses report `"store": false`), and `previous_response_id`,
  `item_reference` items, `background` and file ids are a 400 — send the
  whole conversation in `input`, as Codex does. There is no `GET` or
  `DELETE /v1/responses/{id}`. Hosted tools (`web_search`, `file_search`,
  `code_interpreter`, `mcp`, …) are not offered to the model and are ignored
  rather than rejected, since Codex always declares `web_search`. Reasoning
  items sent back in `input` reach the model (see the reasoning round trip
  below).
  `tool_choice` other than `"none"` and `parallel_tool_calls` are echoed, not
  enforced. Images must be base64 data URLs; an image in a tool output or a
  system message reaches the model as a placeholder line saying it was left
  out. Requests are served one at a time, so Codex sub-agents queue behind
  each other rather than run in parallel.

  To use it from Codex, add a provider to `~/.codex/config.toml`:

  ```toml
  model = "Qwen3.6-27B-4bit"
  model_provider = "macmlx"
  [model_providers.macmlx]
  name = "macMLX"
  base_url = "http://127.0.0.1:8000/v1"
  wire_api = "responses"
  # Only with bearer auth on: Codex sends this variable's value as the key.
  # env_key = "MACMLX_API_KEY"
  ```

- **Claude Code on `/v1/messages`: `thinking`, and
  `POST /v1/messages/count_tokens`.** `thinking: {"type": "disabled"}` turns
  a thinking template's `enable_thinking` off; `"enabled"` and `"adaptive"`
  keep the model's default and return its reasoning as a `thinking` block
  before the text (streamed as `thinking_delta`s and one `signature_delta`),
  with empty text when `display` is `"omitted"`, which is what Claude Code
  sends (see the reasoning round trip below). `budget_tokens` is accepted
  and not enforced. Without `thinking` the reasoning is dropped, as before.
  `count_tokens` takes
  a `/v1/messages` body (without `max_tokens`) and returns
  `{"input_tokens": N}`, the length of the prompt `/v1/messages` would
  generate from — tools, system turns and images included. It loads the
  model like a generation and waits behind one that is running. Fields
  Claude Code sends that macMLX does not act on (`output_config`,
  `context_management`, `safeguards`, `metadata`, `cache_control`) and
  `top_k`, `stop_sequences` and `service_tier` are accepted and ignored.

  To use it from Claude Code:

  ```bash
  export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
  export ANTHROPIC_API_KEY=sk-local   # any value
  # With bearer auth on, set ANTHROPIC_AUTH_TOKEN to the key instead.
  export ANTHROPIC_MODEL=Qwen3.6-27B-4bit
  export ANTHROPIC_DEFAULT_OPUS_MODEL=Qwen3.6-27B-4bit
  export ANTHROPIC_DEFAULT_SONNET_MODEL=Qwen3.6-27B-4bit
  export ANTHROPIC_DEFAULT_HAIKU_MODEL=Qwen3.6-27B-4bit
  # Older name of the Haiku setting, for older Claude Code versions.
  export ANTHROPIC_SMALL_FAST_MODEL=Qwen3.6-27B-4bit
  claude
  ```

  Map every alias: one left unmapped makes Claude Code request a `claude-*`
  model id, which macMLX answers with a 404.

- **Reasoning round trip.** When a client replays an earlier assistant
  turn's reasoning, the chat template now gets it as that turn's
  `reasoning_content`, so a thinking model sees its own reasoning inside a
  tool loop, as the Qwen3.x, Mellum2 and Gemma 4 templates are built for
  (they render it for the turns after the last user query; Gemma 4 only on
  turns with tool calls). Read from an assistant message's
  `reasoning_content` (or `reasoning`) on chat completions, from `thinking`
  blocks on `/v1/messages`, and from `reasoning` items on `/v1/responses`
  (their `reasoning_text` content; a summary is never taken for the
  reasoning). So that clients which replay only opaque fields give it back,
  a Responses reasoning item carries `encrypted_content` when `include`
  asks for `reasoning.encrypted_content` (Codex does), and a `thinking`
  block's `signature` carries the reasoning; both are the text in base64
  behind a `macmlx.r1.` prefix, not encryption. With `display: "omitted"`
  the reply now has a `thinking` block with empty text, as Anthropic's API
  returns, where it had none, so Claude Code has a block to replay. A
  request without replayed reasoning renders exactly as before. The
  think-tail probe (whether the prompt opens `<think>`) now renders tools
  too, as generation does. Inside a tool loop the prompt stays append-only,
  so the prompt cache keeps serving it: on Qwen3.6-27B-4bit a real Codex
  loop's second turn carried 33 more prompt tokens of reasoning and reused
  9,465 of 9,679. At a new user query the template stops rendering the
  loop's reasoning, so reuse falls back to the end of the previous query
  (1,664 of 3,204 tokens in a measured four-turn loop, with the SSD tier on;
  with only the 512 MiB in-memory tier, whose larger later snapshots evict
  that one, 0). The Parameters Inspector's template kwarg
  `preserve_thinking: true` makes Qwen3.6 render every turn's reasoning,
  keeping the render append-only across queries (3,239 reused of 3,298).
  VLMs on the stock vision path are out of scope (their processors build
  the prompt without it, so GLM-OCR and the other stock-path VLMs never get
  it), as are the Ollama endpoints; the full-path Gemma 4 E4B and
  Qwen3.5/3.6 vision loads get it (see Added). On
  `/v1/messages` only, a system turn right after a tool result is now
  appended to that result rather than opening a user turn: Claude Code ends
  each request in a tool loop with one (`<total_tokens>…</total_tokens>`
  metadata), and the Qwen3.6 and Mellum2 templates took the user turn for a
  new query and stopped rendering the loop's reasoning. `/v1/responses`
  still opens a user turn there, since a Codex developer item after a tool
  output is an instruction the model should not read as tool output.
  Claude Code replays those system turns unchanged in later requests, so the
  prefix stays stable: in a real four-request Claude Code loop on
  Qwen3.6-27B-4bit the prompts carried 28, 50 and 72 more tokens of earlier
  reasoning and reused 16,827 of 16,947, 17,029 of 17,065 and 17,147 of
  17,183 tokens. A Claude Code user turn that carries text blocks beside its
  `tool_result`s still becomes a user turn of its own, so from that request
  on those templates stop rendering the loop's earlier reasoning.

- **Xcode 27 and Apple's Foundation Models client, checked end to end.** I
  ran a real `macmlx serve` behind Xcode 27's locally hosted model provider
  on Qwen3.6-27B-4bit, and behind `ChatCompletionsLanguageModel` from
  apple/foundation-models-utilities on Qwen3.6-27B-4bit and Gemma 4 E4B.
  Xcode lists the downloaded models, loads the one picked when the first
  message is sent, and answers follow-ups in the same conversation. Through
  the Foundation Models API, `respond` and `streamResponse`, sessions over
  several turns (the reasoning a session records reaches the template),
  tools and tool loops (served from the prompt cache: on Qwen3.6 the turn
  after the tool output reused 402 of 429 prompt tokens), `.greedy`, and
  guided generation for flat, nested, array, enum, `.range` and optional
  `@Generable` types (and `Double`, run on Gemma only), streamed or not, all
  work. `@Guide(.pattern)` is a 400, and on a thinking model `.greedy` can
  reason in a loop until the limit. An unbounded `Double` has no digit limit
  in the constraint, so a model could run one on; it did not in these runs.
  It took the two changes below and the leading-blank-lines, `top_p: 0` and
  unbounded-`integer` fixes under Fixed.
  Setup, what was checked on which model, and the limits are on
  [Xcode 27 and Foundation Models](docs/foundation-models.md). Not checked
  yet: images, other models, what an app sees with no server running, and
  the Ollama endpoints.
- **`GET /v1/models` lists every chat model in the model directory**, the
  loaded one first and the rest in id order, each under its alias when one
  is set, not only the loaded one. A request naming any of them loads it, as
  before. Embedders, rerankers and audio models are not listed, nor are
  models the app finds only in the Hugging Face cache. Ollama's `/api/tags`
  lists the same models. With nothing loaded the list was empty, and Xcode
  27 reads an empty list as a failed connection, so it could not be set up
  until a model had been loaded by hand. A request that carries an `Origin`
  header, as a web page's does, still sees only the loaded model, so that a
  page cannot learn which models are downloaded.
- **A chat completion with no `max_tokens` or `max_completion_tokens` may
  run to 32,768 tokens**, as on `/v1/responses`, not 2,048. Xcode 27 sends
  neither, and a thinking model can spend 2,048 tokens reasoning: in one
  Xcode conversation Qwen3.6-27B-4bit did, and Xcode showed no answer. The
  legacy `/v1/completions`, `POST /` and `POST /v1` routes, which take the
  chat path, get the same budget. The continuous batcher's per-row ceiling
  rose from 4,096 to 32,768 with it, so a batched request is not cut short
  of that budget (and an explicit `max_tokens` above 4,096 is no longer cut
  to 4,096 when the request is batched; above 32,768 it still is, while the
  single-stream path honors it). The cost is that the batcher's rows, up to
  32 of them, may each run eight times longer than before, with no memory
  guard over the batch, and a model swap waits for that cohort to finish.
  An explicit limit is otherwise honored as before, and the Ollama
  endpoints keep their 2,048 default for `num_predict`.

### Fixed

- A JSON null in a request no longer fails it with HTTP 500 ("Cannot
  convert value of type NSNull to Jinja Value"). Zed's agent sends tool
  schemas with `"default": null`, so none of its requests got through
  ([#175](../../issues/175)). A null in a tool schema, in
  `chat_template_kwargs` or in the arguments of a tool call replayed in the
  conversation now reaches the chat template as null. One case still
  fails: a replayed tool call with a null argument on a model loaded on
  the stock vision path (Qwen2/2.5/3-VL, Gemma 3, Mistral 3, Pixtral,
  SmolVLM and the other vision families; every Gemma 4 and Qwen3.5/3.6
  checkpoint is fixed, with images or as text), which waits for the
  mlx-swift-lm release after 3.32.3.

- Agent turns now reuse the previous turn's history on hybrid
  (linear-attention, e.g. Qwen3.6) and sliding-window (e.g. Mellum2) models.
  Codex and Claude Code send the whole conversation every turn, and the
  cache entry a turn left behind (its prompt and what it generated) is not
  a prefix of the next turn on Qwen3.6 and Mellum2, whose templates render
  a previous turn differently from how the model produced it; on Qwen3.6
  the prompt itself is not one either,
  since the next turn renders the `<think>` that opened the reply
  differently. Serving the shared part needed a trim those caches cannot
  do, so every agent turn prefilled the whole conversation again. On a
  model whose cache has such a layer, the engine now also stores the cache
  at the end of the last message before the generation prompt (the chat
  rendered without it, kept only when that is an exact prefix of the prompt
  and at least 256 tokens past what the cache already served), and the
  next turn reuses everything up to there. On Qwen3.6-27B-4bit, the second
  turn of a 1.7k-token tool loop reuses 1,662 of 1,712 prompt tokens and
  takes 1.0 s instead of 2.8 s, and that of a 7.2k-token one reuses 7,222
  of 7,272 and takes 1.2 s instead of 9.9 s (each against the same prompt
  run cold, 24 tokens generated); Mellum2
  reuses 1,594 of 1,632. On these models a turn keeps one cache entry, not
  two: after the snapshot, the turn's own entry is not stored, since it
  could serve only a prompt that repeats it exactly, which these templates
  never send, and even then a trim these caches cannot do. The snapshot
  costs about what that entry did: 263 MB for 1,662 tokens on Qwen3.6-27B
  (about 150 MB of it the fixed linear-attention state, then 64 KB a token),
  69 MB on Mellum2. Past about 5,800 tokens on Qwen3.6-27B it is larger than
  the 512 MiB in-memory tier and is written once to the SSD tier and served
  from there. A turn whose history adds fewer than 256 tokens takes no
  snapshot and still stores its own entry. Rendering the history costs
  about 160 ms at 17k tokens on Qwen3.6. Gemma 4 E4B, whose template
  repeats the turn verbatim, no longer reuses the previous turn's generated
  tokens once the prompt is past its 512-token sliding window, only its
  history. A model whose cache is all plain or quantized attention layers,
  none sliding-window, takes no snapshot: its turn's own entry serves the
  next turn's history through a trim, as before.
- Prompt-cache entries larger than the in-memory tier now go straight to
  the SSD tier, once, and are served from it without being promoted.
  Before, such an entry evicted every other in-memory entry and then
  itself, and each later hit promoted it only to evict and rewrite it.
- A prompt-cache entry promoted back from the SSD tier always returned as
  the least-kept class, whatever it had been demoted as. It now keeps its
  class (stored in the file's metadata; files written before return as
  before).
- `/v1/messages` dropped `role:"system"` turns inside `messages`. Claude Code
  sends its reminders that way (your CLAUDE.md, memory and skills, after the
  first user turn, and a context-usage note at the end of later requests),
  so the model never saw them. They now reach it, placed by the same rule as
  the Responses API's mid-conversation `developer` items (see above), with
  the top-level `system` ahead of any leading ones.
- `/v1/messages` answered any `tool_choice` but `auto` with a 400. `none` now
  offers no tools, and `any` and `tool` offer them all without forcing a
  call, as `tool_choice` already works on chat completions and Responses.
- `/v1/messages` reported an unknown model (404) or a failed load (500) in
  OpenAI's error shape; both now use Anthropic's (`not_found_error`,
  `api_error`). And a thinking model's reply that went straight to a tool
  call opened a text block holding only the blank lines after `</think>`;
  the text block now starts at the first non-whitespace text. More
  generally, a `/v1/messages` reply's leading whitespace is now dropped, as
  on `/v1/responses`.
- Claude Code's first `system` block is billing metadata
  (`x-anthropic-billing-header: cc_version=…; cc_entrypoint=…;`) whose
  version suffix differs between sessions. At the very start of the system
  prompt it kept a new session from reusing the cached system prompt and
  tools of an earlier one. `/v1/messages` and `count_tokens` now leave that
  block out when `system` is sent as blocks, as Claude Code sends it (a
  plain-string `system` is left alone); no other block is touched. Whether
  a later session then hits the cache still depends on the model: hybrid
  and sliding-window caches can't be trimmed back to the shared prefix.
- `/v1/messages` rejected a body over 2 MB with a 413. Claude Code sends the
  whole session every turn, tool results and file contents included, so a
  long session would hit that limit for good. `/v1/messages` and
  `/v1/messages/count_tokens` now accept bodies up to 64 MB, as
  `/v1/responses` does, and answer a larger one with a 413 in Anthropic's
  envelope (`request_too_large`).
- A tool-calling request that arrived while another request was being served on a model the continuous batcher covers (the dense Qwen 2/3, Llama and Gemma families) could be batched, and the batched path never parsed tool calls, so the call came back as plain text in `content` instead of `tool_calls`. A request that offers tools now always takes the single-stream path; `tool_choice: "none"` and `tools: []` still batch, since there is nothing to parse. A lone request on an idle server was never affected (the batcher hands it to the single-stream path), which is why this survived since v0.6: it takes concurrency, such as an agent running subagents. The cost is that concurrent tool-using agents now queue on the single-stream path instead of batching, until the batched path learns to parse tool calls. Covered by stub tests; I have no batch-covered checkpoint locally to reproduce it on real weights.
- A chat completion's answer started with the blank lines a thinking
  template puts after `</think>` (Qwen3.6's `\n\n`), so Apple's Foundation
  Models client showed every answer after two empty lines, and on a turn
  that only called tools it stored those lines as a response of its own and
  replayed the reasoning on that blank assistant message, apart from the
  tool calls. The answer now starts at its first non-whitespace text,
  streamed or not and batched or not (the legacy completion routes too), as
  `/v1/messages` and `/v1/responses` already did. The Ollama endpoints are
  unchanged.
- `top_p: 0` sampled the whole vocabulary at the requested or default
  temperature, since mlx-swift-lm reads a `topP` of 0 as no nucleus filter.
  Apple's Foundation Models client sends `.greedy` as exactly that, with no
  temperature, so a greedy session sampled at random. A
  `top_p` of 0 or below now samples greedily; three greedy runs of one
  prompt on Gemma 4 E4B gave the same answer.
- An `integer` with no bounds in a `response_format` schema took any number
  of digits. Gemma 4 E4B wrote over 300 digits for a city's population,
  which Apple's client read as a `Double` (`5.18e+307`) and failed to parse
  as the `Int` it asked for. Such an integer is now held to the range of a 64-bit
  integer, `Int.min` to `Int.max`, so it always parses. The value is still
  the model's to choose within it, and Gemma often filled it with zeros
  (5180000000000000000); a `.range` guide bounds it where that matters.
- The model library's list of vision-language `model_type`s had not been
  refreshed since v0.5, so FastVLM (`fastvlm`, `llava_qwen2`), Qwen3-VL MoE
  (`qwen3_vl_moe`), MuseGlimmer (`muse_glimmer`) and LFM2-VL checkpoints
  that say `lfm2-vl` were sent to the text factory, which has none of them,
  so they failed to load with an unsupported model type. It also held three
  types upstream never registered: `fast_vlm`, `qwen3_5_vl` and `smolvlm2`
  (SmolVLM2 checkpoints say `smolvlm`). Every key of mlx-swift-lm 3.32.3's
  VLM registry is now classified, and a test compares that classification
  with the registry the build resolved (under `swift test`, as CI and
  ci-local's spm job run it, where a missing source fails the test rather
  than skips it), so an mlx-swift-lm bump that adds a key fails until it is
  placed. Gemma 4 and Qwen3.5/3.6, which that registry
  also lists, are not routed to a stock VLM load: it has no prompt cache,
  batching, replayed reasoning or history snapshots, which are what macMLX
  serves agents with. They take images through the full path instead, on
  the checkpoints the two image entries under Added name, and stay
  text-only otherwise.
  This is routing only, checked against the registries and the published
  checkpoints' `processor_class`; I have no checkpoint of the newly routed
  types, so none was run here.

## [0.10.0] - 2026-10-29

Structured output learns the schemas Apple's Foundation Models client sends,
unloading a model finally gives its memory back, and the DMG ships the
dependency graph its tests ran on.

### Added
- **Nested JSON schemas in `response_format`.** Structured output now
  accepts nested objects, arrays with `minItems`/`maxItems` (including arrays
  of objects and arrays of arrays), `$ref` to the root's `$defs` or
  `definitions`, and a string `const` — the shapes Apple's Foundation Models
  client sends for nested `@Generable` types. `examples` and `$comment` are
  accepted and ignored anywhere, like `description`, `title` and `default`;
  `x-order` is accepted and ignored on object schemas only (the root and
  nested objects), not on arrays, scalars or next to `$ref`. A schema may
  nest at most 32 containers deep; after `$ref` expansion it may hold at most
  4,096 nodes, 65,536 enum and `const` values and 4 MiB of property names and
  values, and `minItems` may not exceed 65,536. A recursive schema is a 400,
  since nothing would bound its documents. Still unsupported: `null` and
  unions, and `pattern`.
- **Any string as a key, enum or `const` value, and any type at the root of
  a `response_format` schema.** Keys and literal values may now contain
  characters outside ASCII, quotes, backslashes and control characters: the
  constraint matches them scalar by scalar, and the model may spell a scalar
  outside ASCII raw or as a JSON escape (`\uXXXX`, a surrogate pair above
  the BMP), so a literal the tokenizer cannot produce raw is still reachable
  through its ASCII escape. The
  quote, the backslash and control characters take their escape; every
  other ASCII scalar is matched raw only, because a model nudged off its
  preferred word otherwise drifts into spelling the rest of the literal as
  `\u00XX` escapes (seen on Qwen3.6-27B). Apple's TripPlanner sample, whose destination enum
  holds "Lençóis Maranhenses", now compiles as the framework emits it. The
  root may be an array, a string, a number, an integer, a boolean, an enum,
  a `const` or a `$ref` as well as an object — the shapes `@Generable`
  emits for `[T].self`, `String.self` or an enum type; a root number is
  complete without a terminator, as under `json_object`.
- **`minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum` on
  numbers and integers in a `response_format` schema** — what
  `@Guide(.range(…))`, `.minimum(…)` and `.maximum(…)` emit. The constraint
  judges every digit: a digit is legal only while some value the digits so
  far can still become lies in the range, and the number may end only on a
  value in it, so an out-of-range value is never produced and no legal
  prefix is a dead end. An integer's bounds fold to the nearest integers
  inside them (`exclusiveMaximum: 3` is `maximum: 2`, `minimum: 1.5` is
  `minimum: 2`). A bounded number is spelled as a plain decimal — no
  exponent — of at most 19 significant digits and 19 decimals, and is
  compared with its bounds exactly, as decimals; a range that holds no such
  number is refused, as is a bound beyond those limits. A fractional bound
  reaches the decoder as a double and is enforced as the shortest decimal
  naming that double: the digits as written for anything a double carries
  (`0.3333333333333333`, as serialisers write a third), the rounded value
  for a longer literal (`1.0000000000000001` is 1). Apple's Person sample,
  whose rating is `@Guide(.range(1...10))`, now compiles as the framework
  emits it. Still unsupported: `multipleOf`, `pattern`, `null` and unions.
- **`stream_options.include_usage` on streaming chat completions.** When a
  client sets it, every chunk carries `usage: null` and one usage-only chunk —
  empty `choices`, the whole request's token counts — is sent before
  `[DONE]`, exactly the OpenAI contract. Apple's Foundation Models
  `ChatCompletionsLanguageModel` asks for it. Honored on the batched path and
  the legacy `/v1/completions` alias too; ignored on a non-streaming request,
  whose body already carries usage.
- **`max_completion_tokens` is honored** as the newer spelling of
  `max_tokens`, and wins when both are sent, as mlx-lm's and vLLM's servers
  do. Apple's client sends only the new one, so its response-length setting
  used to fall back to the default.
- **Prompt-cache hits are reported in usage.** The MLX engine now says how
  much of the prompt the prompt cache served, 0 on a miss and on the paths
  that never consult the cache: `prompt_tokens_details.cached_tokens` on
  OpenAI-shaped responses, where `prompt_tokens` keeps including them, and
  `cache_read_input_tokens` on `/v1/messages`, where — as Anthropic defines
  it — `input_tokens` becomes the uncached remainder so that the two sum to
  the prompt. The figure is an exact prefix oracle against every cached
  prompt, so it is withheld from requests that carry an `Origin` header
  (cross-origin browser callers, which the server otherwise answers without
  credentials); native clients see it.

### Fixed
- **A vision model's patch embedding could be padded with a stray value
  instead of zero.** When a convolution's channel count is not a multiple of 16, MLX
  pads the channels from a zero scalar that it freed as soon as the work was
  queued, before the GPU read it; a scalar created in that window got the
  same buffer and became the padding (`ml-explore/mlx#4660`). The vision
  encoders of Qwen2-VL, Qwen2.5-VL, Qwen3-VL and GLM-OCR open with a
  3-channel `Conv3d`, which takes that path, and the generation loop
  evaluates asynchronously. Reproduced here: a 3-channel conv3d of ones
  under `asyncEval`, followed by a few scalar allocations, returned 128
  instead of 24 in 297 of 300 runs, and the 2D sibling 144 instead of 72 in
  300 of 300. It was not reproduced through a real VLM checkpoint, and how
  often the window opens during an image prefill was not measured. Carried
  on the fork with a regression test.
- **Batched long-context decode attention read the first request's keys for
  every request** in one kernel: `sdpa_vector_2pass_1_gqa`, chosen for a
  single query with no mask, a GQA factor of exactly 8, head dim 64 or 128
  and at least 8192 keys, offset its keys and values by head but not by
  batch (`ml-explore/mlx#4431`). Reproduced here at batch 2: row 0 matched a
  plain attention reference and row 1 was off by 0.61. No macMLX path
  reaches it today: single-stream decode has batch 1, and batched decode
  always passes the array mask the batch cache builds, which selects a
  different kernel. Carried on the fork with a regression test so a later
  batching change cannot walk into it.
- **A quantized KV cache stored all-negative groups with the wrong scale.**
  GPU affine quantization started its running maximum at 0, so a group
  whose values were all negative was quantized over `[min, 0]` rather than
  its real range, with a coarser scale and a larger reconstruction error
  than the CPU path gives (`ml-explore/mlx#4775`, on mlx main and in no
  release yet). macMLX quantizes on the GPU whenever a request sets
  `kv_bits`, one group per `kv_group_size` slice of a head. Reproduced here:
  unit-spaced negative grids came back off by 1.0 at every group size and
  bit width, where the CPU path restores them exactly. The effect on a real
  model's output was not measured. Carried on the fork with a regression
  test.
- **Gemma 2 ran without a causal mask, and in a batch without its padding
  mask.** mlx-swift-lm 3.32.3's Gemma 2 builds its mask with the overload of
  `createAttentionMask` that never asks the cache, and adds that boolean mask
  to the attention scores instead of applying it: +1 where a key is visible,
  +0 where it lies in the future, so nothing was masked. Every prompt longer
  than one token was prefilled with each position also attending to the
  positions after it; one-token decode steps, which get no mask, were right.
  And because the mask never came from the cache, a Gemma 2 request decoded
  beside a longer one in continuous batching also attended to the
  zero-filled left-pad columns the cache's mask exists to hide. macMLX now
  loads `gemma2` checkpoints through its own copy of the model
  (`Gemma2OverlayModel`, same parameter names and weights), which takes the
  mask from the cache and applies a boolean mask by selection, as mlx-lm
  does; that type is on the batching allowlist and upstream's `Gemma2Model`
  is refused. Upstream fixed the same defect on its main branch after 3.32.3
  (ml-explore/mlx-swift-lm#728), so the copy goes when a release carrying it
  is adopted, which a test expecting 3.32.3's model to disagree with itself
  will flag. The other six allowlisted architectures (Gemma, Gemma 3, Gemma
  4, Qwen 2, Qwen 3, Llama) take every mask from the cache at 3.32.3. On
  tiny random-weight models with TF32 off, a whole-prompt prefill now matches
  token-by-token decode to 3e-6, where upstream's was off by up to 11, and a
  two-prompt ragged cohort matches each prompt decoded alone to 3e-6, where
  upstream's padded row was off by 1.58. Verified on random weights only; no
  real Gemma 2 checkpoint was run here. Gemma 2 had been on the batching
  allowlist since continuous batching shipped in v0.6.0. The copy also no
  longer aborts the process when `kv_bits` is set: the quantized cache that
  setting swaps in has no plain update, which upstream's Gemma 2 called, so
  the copy reads the quantized keys and values back dense for its
  soft-capped attention (checked against the unquantized cache on random
  weights).
- **Structured output no longer runs away on whitespace.** JSON permits any
  amount of whitespace between tokens, so a constrained decode could spin:
  after `{` the automaton accepted spaces, tabs and newlines forever, and a
  model whose preferred continuation was masked kept sampling them until
  `max_tokens` — a 200 with an empty document (seen on a real checkpoint
  through Apple's Foundation Models client). After three consecutive
  whitespace-only tokens the constraint processor now withholds whitespace at
  structural positions for the rest of the generation; a space inside a
  string value stays data, and whitespace is still let through when it is
  the only thing the vocabulary allows.
- **Releasing a prompt cache with a long cached sequence crashed the process.**
  The prompt-cache trie stores one node per token, and letting the runtime
  release that chain on its own nested one deallocation per token; a few
  hundred levels overflowed the stack of the thread the cache actor runs on.
  That is how `macmlx serve` died on SIGTERM after a chat, and how a model
  swap or "Clear All KV Caches" could crash after a conversation of a few
  hundred tokens. The trie now tears itself down with an explicit worklist;
  a test releases a 200,000-token chain on a cooperative thread.
- **A string escape could cut a structured-output document short.** The
  schema automaton checked the surrogate range of a `\u` escape only at its
  fourth digit, so `\uDC`–`\uDF` outside a pair and `\uD83D\u00` were
  accepted although no byte could follow them; generation then ended on a
  forced EOS with a truncated document. Such an escape is now refused at the
  first digit that rules out every completion.
- **Structured output on thinking models.** Found by driving a live Qwen3.6
  checkpoint through Apple's Foundation Models client. First, a streaming
  `response_format` request returned its whole JSON answer as
  `reasoning_content`: the stream was seeded as "inside a think block" because
  the rendered prompt opens one, but a constrained generation is JSON from its
  first byte and can never be reasoning. Second, once every declared key had
  been emitted the schema automaton still accepted a comma, after which only
  whitespace was legal, so the model could never close the object and ran to
  `max_tokens` emitting blanks. A constrained request now also renders its
  chat template with `enable_thinking` off, so a Qwen3-style template puts
  the model in answer mode instead of opening a think block it cannot close,
  and the reasoning splitter is bypassed entirely, so a think tag that happens
  to sit inside a JSON string value is left alone as data.
- **A sorted quantized MoE product on a ragged K returned mostly garbage**
  on M5 hardware: at group size 32 with a hidden or MoE-intermediate size
  that is 32 mod 64, the NAX kernel bounded its K tail by the full tile and
  zeroed the wrong axis, corrupting 92–97% of the output
  (`ml-explore/mlx#4009`). Carried on the fork with a regression test.
- **The quantized MoE gather path could not compile its kernel under JIT**
  on M5 hardware: two kernel-name strings carried a trailing underscore the
  instantiated kernels do not have (`mlx#4372`, the half of that fix an
  earlier triage had excluded by title). Fixed by the new base.
- Kernels now compile under the Metal 4.1 language version that core
  v0.32.2 requests on macOS 27 (`mlx#3963`, in the base).
- **Searching Hugging Face in the Model Library could freeze the app
  (#143).** After a search, the library fills in download sizes, up to four
  at a time. When only one to three results still needed a size, the loop
  that starts those fetches never finished, and it ran on the main thread.
  That was the ordinary case while typing: every keystroke searches again,
  sizes the session already fetched are filled in from memory, and
  consecutive results mostly overlap, so pausing on `llama-3` and then
  typing `.` left a single new result to size. A search whose list held
  one to three results froze it on its own. The same loop in the size
  lookup held the downloader, and every later search and download, on a
  repository with one to three files of undeclared size. Both date from
  v0.3.6. Clearing the search field while a search was running also left
  "Searching Hugging Face…" up until the next search.
- **Model Library sizes were kept for one launch only, and a failed size
  lookup could report a model at a few KB.** The size cache
  (`~/.mac-mlx/hf-cache/sizes.json`) was written with ISO 8601 dates and read
  back expecting numeric ones, so every read failed silently, each launch
  started empty, and the first new size overwrote the file. Sizes now survive
  a restart for the seven days the cache promises. A file whose size had to
  be asked for with a HEAD dropped out of the sum when that HEAD failed, and
  one answered with an error status counted the error body, a few bytes, so
  a model whose weights met a 404 or 503 came out at a few KB. A result now
  shows no size unless every file got one, a HEAD counts only on a 2xx, and
  it asks for the uncompressed length, since the Hub otherwise sends text
  files compressed with no `content-length`.
- **A cached audio snapshot is certified against the whole repository
  listing.** The fork's completeness check read `listFiles`, which returns
  only the first page of a Hub tree listing, so a repository past one page
  would have been certified against a partial listing, and a pattern only
  a later page names recorded as having no file and never fetched. The
  fork now reads every page through `listAllTree`, still as one bounded
  attempt in which only the first page tells "not found" from "failed"; the
  snapshot download's own listing is still the library's single request,
  so a fresh fetch of such a repository brings the first page's files; the
  next resolve completes what a loader's own patterns name, while files
  only the default patterns name, weights included, do not come from a
  later page. The audio repositories the smokes load list on one page
  (SenseVoiceSmall has six entries), so none of them was affected; the
  fork's tests put a pattern's file on each page, fail a later page, 404 a
  later page at a cached commit, and fetch a paged repository fresh (#149).
- **The DMG ships the dependency graph the tests ran on.** The app's
  workspace lockfile was gitignored, so a release archive on a fresh runner
  took the newest release each manifest allowed on the day: v0.9.0 shipped
  swift-jinja 2.4.2 while every chat-template test had run on the 2.3.6
  that MacMLXCore's and the CLI's lockfiles pinned, and the next DMG would
  have taken swift-huggingface 0.13.0 under an audio cache path that has
  only ever run on 0.9.0 (#149). The lockfile is committed now, pinned to
  MacMLXCore's graph plus Sparkle; the release archive, the CLI tarball
  build and the app's CI build use only the versions their lockfiles
  record; and `scripts/check-lockfile-parity.py`, run on
  the CLI's and the app's lockfiles in CI and in the local gate, fails when
  any package MacMLXCore pins is pinned differently or left out, as does
  `AppLockfileParityTests` inside Xcode. swift-huggingface then moved to
  0.13.0 in all three roots with the fork's listing fix (see Changed), by
  the procedure the fix documents.
- **A reranker, embedder or speech model whose load into an empty slot
  failed part-way kept its allocations in MLX's cache.** The server's two
  auxiliary slots and the audio engine drained a failed load only when they
  had just released a resident model, so a cold load that failed after
  allocating (for a reranker or embedder, weights that do not match the
  model: mlx-swift-lm reads and evaluates every tensor before the model
  rejects the set; for a speech model, a tokenizer or codec that fails after
  the weights were evaluated) left what it had read in the cache, and
  nothing in the server drained it until a later swap, unload or stop, or
  the next plain generation's own clear. They now drain under the chat
  engine's rule (#136): whenever a model has loaded somewhere in the
  process, so Metal is known to be up. A load that fails after allocating
  before any model has loaded in the process is still not drained, since
  Metal may not be up, and a load that fails before touching MLX still
  never initializes it.
- **A response that ended on a stop token recorded its prompt cache one
  position long (#142).** mlx-swift-lm's token iterator steps the model on
  each token before returning it, and its loop breaks on a stop token
  without yielding it, so once a response ended on EOS the working cache
  held the stop token's position past the key the engine recorded it under,
  the prompt plus the generated tokens; a response that ended on
  `max_tokens` did not. The store trims a hit by the key's length, so a
  later turn of such a conversation was prefilled one position late (after
  the stop token's state when the new prompt extended the key, after
  another token of the old sequence on a partial hit), and every later turn
  inherited the shift. As old as the prompt cache, on every model that ends
  its turns on a stop token. The engine now asks the loop for the stop
  token (`includeStopToken`), keeps it out of the text, the logprobs and the
  token counts, and records the cache under the key with the stop token
  appended, so the key names every position the cache holds for every cache
  kind, hybrids and sliding windows included; a turn whose prompt continues
  through that same token, as Gemma 4's template renders it, reuses every
  position the previous turn recorded, and that hit needs no trim. Entries
  written to the cold tier before this release may hold the extra position
  and cannot be told apart, so the cold tier's format version is bumped (a
  store opening an index from before the stamp reclaims every cold file
  under the root and starts a new index; an older build sharing the
  directory rewrites its old index, and the next open of this build
  reclaims the files again, so only cache is lost) and files without the
  new `recordVersion` stamp are rejected and deleted when touched; a hit
  whose caches report other than the key's positions is refused as well.
- **Unloading a chat model gave back almost none of its memory (#136).** The
  engine dropped the model, but MLX keeps freed buffers in its cache and
  gives them back only when the cache passes its limit, an allocation
  crosses the collection threshold, or something clears it (mlx-swift-lm's
  decode loop does at a generation's first token and every 256 after, which
  does nothing for a model unloaded while nothing generates): after
  unloading Mellum2-12B-A2.5B-Thinking-4bit the process still held 7,021 MB
  of the 7,035 MB the model had used, until a later allocation reused them,
  MLX trimmed its cache under pressure, or the next plain generation began.
  That
  is what the pool's eviction left
  behind before a bigger model loaded (the victim's bytes were reusable by
  MLX but not free, while the budget assumed they were gone), what the idle
  sweep reclaimed, and what the Models tab's unload came to, with Activity
  Monitor still showing the full size. This has been so for as long as there
  has been an unload. The engine now drains MLX's cache once it has released
  the model: at once when no generation is running on it, and otherwise when
  the last one ends, since a stream holds the weights until then; a
  cancelled stream is waited for until the token worker has let go. A
  cancelled response records no prompt cache entry, since the worker may
  have stepped tokens nobody received and the cache then no longer matches
  the key, and a cancelled vision or speculative response is reported as
  cancelled rather than completed. The draft model is handed back the same
  way when a request drops or swaps it. A response produced with
  speculative decoding has no worker to wait for: a cancel there can let
  the drain run before the current speculative round has let go of the
  weights, which then wait for the next drain, the next generation in the
  process that is neither speculative nor batched (those two never clear
  MLX's cache; a plain decode loop does at its first token), or allocator
  pressure. The drain runs only once Metal is known to be up: after a
  model this engine held, or after any model has loaded in the process
  (chat, embedder, reranker or speech),
  so a load that failed before reaching MLX never initializes it; once a
  model has loaded in the process, a load that fails drains what it
  allocated (a first-ever load that fails after allocating is left to the
  next plain generation's clear). A load over a resident model releases it
  first.
  Measured on the 12B: after the unload MLX's cache was empty and 15 MB
  stayed active, nearly all of it the in-memory tier of the prompt cache
  (a run that recorded no entry ended at 7 KB), which an unload does not
  release (up to 512 MiB by default; it returns to MLX's cache when the
  pool discards the engine, after the drain, and goes at the next plain
  generation's first decode step or under allocator pressure); the next
  load, which allocates its buffers afresh instead of reusing cached ones,
  took about half a second from the page cache, and the unload, drain
  included, about 50 ms.
- **Six speech-to-text families and several text-to-speech ones downloaded
  into `~/.cache/huggingface` (#135).** `AudioEngine` hands the upstream loaders
  the app's cache (`~/.mac-mlx/audio-models`) and, since the audio entry
  below, fetches the snapshot there before taking the lock. But voxtral,
  cohere, canary, wav2vec2/mms, lasr and moonshine resolved the model a
  second time inside their loader without the cache they were given, so the
  weights they read came from a second full download into the shared
  Hugging Face cache, and on the text-to-speech side Chatterbox and
  OmniVoice did the same for their whole model (Chatterbox's S3 tokenizer,
  495 MB, with it), and the Llama and Qwen3 voices (their SNAC codec,
  79 MB) and Echo (its Fish codec, 1.87 GB) for the codec they fetch from a
  second repo: twice the disk for a model fetched whole, a copy the model
  library does not manage either way, and,
  once the audio entry below moved the load under the generation lock, a
  first use that stalled every chat, embeddings and rerank request for the
  length of that download (in v0.9.0 it ran beside them). The controlled
  fork of mlx-audio-swift now passes the cache through those loaders (both
  halves are reported upstream on Blaizzy/mlx-audio-swift#279) and carries
  upstream's
  pending fix for the completeness check (Blaizzy/mlx-audio-swift#257),
  reworked: a cached snapshot counted as complete as soon as it held weights
  and a config, so a loader that asks for more than the first resolve
  fetched (cohere's `tokenizer.model`, SenseVoice's `am.mvn` and
  `*.bpe.model`) found those files missing. A snapshot now records the
  patterns the Hub's listing has confirmed complete, including those a repo
  has no file for (Whisper asks for `*.model`; no Whisper repo ships one); a
  load that asks for more lists the repo, given ten seconds (twice when
  the Hub no longer has the cached commit), and fetches, at the revision
  the snapshot came from (or at `main` when the app's Hub cache does not
  record that revision or the Hub no longer has the commit; the files then
  come from `main` and may be newer than the snapshot), one by one only
  the listed files not yet on disk, so the weights are neither downloaded
  nor copied again, refusing a listed path that cannot be written under
  the model directory;
  a name with no glob characters whose file is on disk is complete by
  itself. Without a listing the snapshot is served as it is and nothing is
  recorded, and a manifest left beside a snapshot that could not be used
  is dropped before the fetch; a repo whose listing ran out of time, or
  took two seconds or more to fail, is not asked again for ten minutes, so
  a network that drops packets or a proxy that answers late costs one
  attempt per repo every ten minutes, not that much per resolve under the
  lock, while a failure that comes back at once (no network, a refused
  connection, a 404) is asked again at the next load. The first load of a
  model cached by v0.9.0 therefore asks the Hub for a listing (two when the
  Hub no longer has the cached commit), for a few small files
  at most, and a snapshot not confirmed since cannot be completed offline:
  cohere's app copy lacks `tokenizer.model` until one online load. The
  copies v0.9.0 left in the Hugging Face cache (`mlx-audio/<org>_<name>` and
  `models--<org>--<name>`, under `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
  `~/.cache/huggingface/hub`) are not removed. Still fetched into the
  default cache: the tokenizer or codec of a model loaded from a local
  directory rather than by repo id (Chatterbox's S3 tokenizer, the SNAC
  codec, Echo's Fish codec, Irodori's text tokenizer), Kokoro's and Kitten's
  grapheme-to-phoneme model, 9 MB (Blaizzy/mlx-audio-swift#242), and, for a
  non-English Kokoro voice, its 83 MB byT5 grapheme-to-phoneme model or a
  lexicon of up to 24 MB. The fork's token-bearing Hub clients now follow
  `HF_ENDPOINT` like the plain one.
- **SenseVoice loaded without its CMVN file and tokenizer in v0.9.0.** Its
  snapshot was fetched with the default patterns and counted as complete,
  so the loader found neither `am.mvn` nor the `.bpe.model`, which upstream
  reports as transcriptions of raw token ids. With the completeness fix
  above its first load fetches both: two files, verified against
  mlx-community/SenseVoiceSmall.
- **A sampled token the constraint cannot walk no longer leaves the rest of
  the generation judged against a stale position.** The constraint processor
  kept its state when a sampled token did not walk, then went on masking the
  vocabulary from that state while the text had moved on. It now keeps the
  state, logs once at error level, and forces EOS at the next step; one token
  still reaches the client before the stream ends, since the sampler runs a
  token ahead of the processor. Seen once on Qwen3.6-27B as an unpaired
  surrogate escape inside a string value; the cause is not understood.
- **`/v1/audio/transcriptions` and `/v1/audio/speech` loaded their model
  outside the generation lock, and could answer with another request's
  model.** Each handler loaded (and cold-swapped) first, queued for the lock
  second, and then ran on whatever model was resident when the lock came
  free. So a load ran beside an LLM generation, and while one request was
  parked at the lock a second one could replace the model: the first then
  transcribed or spoke with the wrong model, or found the slot empty and got
  a 500. Since v0.9.0. Both handlers now fetch the model's files first,
  outside the lock — a first download can take minutes, and nothing else
  should queue behind it — then take the lock, load, run on the model their
  own load produced, and release. A repo the Hub cannot deliver (a typo, a
  gated repo, no network) fails with a 500 before the lock is touched; a
  malformed id is still a 400, answered without waiting for the lock. A swap
  also drains MLX's buffer cache between dropping one model and loading the
  next, as the embedder and reranker swaps do. The app's transcription and
  playback go through the same model-bound call: they cancel a superseded
  request and start the next at once, and the superseded one can still be
  inside the engine; a superseded request now stops at the next checkpoint,
  before it loads or, if its load was already running, before it runs,
  though two syntheses can still overlap on the app's engine, which has no
  lock of its own yet. Known gap: the fetch covers what upstream's own first
  step downloads, so whatever a loader fetches on its own now happens under
  the lock, since the load does — Whisper fetches tokenizer files from the
  matching `openai/whisper-*` repo when its snapshot lacks them, a loader
  that needs files the first resolve did not fetch gets them there (a listing, two when the Hub no longer has the
  cached commit, and at most a few small files, once per model; see the
  entry above), and the text-to-speech families that fetch a second repo at load
  (Chatterbox's S3 tokenizer, 495 MB; Marvis's Mimi codec, 385 MB; the SNAC
  codec of the Llama and Qwen3 voices, 79 MB; Echo's Fish codec, 1.87 GB;
  Irodori's text tokenizer repo, 311 MB, since that fetch takes the repo's
  weights along with its tokenizer; Kitten's grapheme-to-phoneme model,
  9 MB; IndexTTS's tokenizer repo when its snapshot carries none) do so
  under it; in v0.9.0 those downloads ran outside the lock, with everything
  else. Kokoro's first synthesis fetches its grapheme-to-phoneme model (and
  a non-English voice its byT5 model or a lexicon), under the lock as in
  v0.9.0, since synthesis always ran there.
- **A `/v1/embeddings` or `/v1/rerank` request that raced another request's
  model swap could be answered by the other model.** After confirming its
  model was resident the handler read the shared engine slot again, and a
  swap that finished in between handed it the other model's engine; the
  reply still named the requested model. Present since the embedder path of
  v0.5.3 and the cross-encoder path of v0.9.0. Each request now keeps the
  engine it confirmed or loaded, and the swap itself runs under the
  generation lock, as the chat model's does.
- **RoBERTa-tokenizer rerankers scored a different input than the one they
  were given.** swift-transformers' `RobertaProcessing` ignores
  `addSpecialTokens: false` and always wraps the tokens in `<s> … </s>`;
  mlx-swift-lm's pair encoder relies on the flag, encodes the query and the
  document bare and adds the special tokens itself, so every segment arrived
  wrapped twice. Measured on `cross-encoder/nli-MiniLM2-L6-H768`: entailment
  probabilities of 0.0028 / 0.0008 / 0.0033 / 0.0013 where PyTorch gives
  0.0046 / 0.0004 / 0.0036 / 0.0012 — the top passage flipped, with no error
  anywhere. The tokenizer bridge now bypasses the post-processor when no
  special tokens are wanted; the probabilities match the reference. This
  affected every reranker with a RoBERTa tokenizer since `/v1/rerank` moved
  to `MLXRerankers` — `stsb-roberta-base` and `quora-distilroberta-base`
  were already routed there, and the `nli-*roberta*` heads this release
  routes would have hit it on arrival; BERT and XLM-RoBERTa tokenizers use
  `TemplateProcessing`, which honours the flag, and were not affected.

### Changed
- **Model Library sizes come from one request per result.** The size shown
  for a Hugging Face search result used to take a HEAD request for every
  file in the repository, about 200 for a 20-result search. The repository
  listing is now asked for with `?blobs=true`, which carries every file's
  size, weights included. Gated repositories, whose HEADs the Hub refuses
  without a token, now get a size too. A mirror that leaves sizes out of
  that listing still gets one HEAD per file it did not size.
- **Hummingbird 2.28.0 and Sparkle 2.10.1.** Hummingbird 2.26.0 fixed three
  denial-of-service advisories in 2.25.1 and earlier (GHSA-wqpw-qq6j-p4x2,
  GHSA-62cf-93wq-244m, GHSA-97r6-mq85-c3rv). None of them reaches macMLX: the
  server uses no `FileMiddleware`, `MediaType` or URL-encoded form decoding,
  and the parser defect behind the first one, which 2.25.0 also hits when it
  parses a URI ending in a three-byte UTF-8 character such as `€`, cannot be
  reached over HTTP/1, because SwiftNIO answers a request line with raw
  non-ASCII bytes with a 400 before Hummingbird sees it. One default changes
  with the move: since 2.25.1 the server rejects a request whose headers add
  up to more than 80 KiB, down from 1 MiB, and accepts up to 1,000 header
  fields instead of 256; macMLX keeps the defaults. The move brings
  swift-nio-ssl 2.37.5, swift-nio-http2 1.46.0, swift-http-types 1.8.0 and
  swift-distributed-tracing 1.7.2, and with it swift-service-context 1.5.1:
  tracing 1.7 took over the `ServiceContextModule` target, and next to
  swift-service-context 1.3.0, which still declares it, Xcode refuses to
  resolve the graph. Sparkle 2.10.1 fixes an update installing before the
  app quits when the app sits in an NFC-encoded path.
- **Swapping the reranker or the embedder releases the resident model before
  loading the replacement, and drains MLX's buffer cache in between (#130).**
  The old order loaded the new engine first, so both models were resident for
  the whole load: a second Qwen3-Reranker-4B (bf16) took the peak to 14.98 GB
  against 7.66 GB for one copy, and with Qwen3-Reranker-0.6B-4bit under two
  ids a swap peaked at 639 MB, two 320 MB copies. With the change the same
  0.6B probe never rises above its first request's 591 MB, and after a swap
  to ms-marco 5 MB stays in MLX's cache instead of 932 MB; the 4B run was not
  repeated. Swaps now happen under the generation lock, so requests that
  arrive during one wait for it instead of loading their own copy or holding
  on to the model being replaced; a chat request on the server's
  single-stream path waits behind a swap for the load's duration (about a
  second for a 4B reranker from the page cache). A swap whose load fails
  leaves no reranker or embedder resident; the next request for the previous
  model reloads it.
- **The reranker and the embedder now live in the model pool's budget
  (#130).** The two engines the server keeps for `/v1/rerank` and
  `/v1/embeddings` were loaded beside the pool and never counted: the pool
  could fill its budget while a Qwen3-Reranker-8B held 16 GB next to it,
  and nothing ever unloaded them (no idle sweep, no unload path, only
  replacement by the next one). Since v0.5.3 for the embedder and v0.9.0
  for the cross-encoder reranker. In the app, the server now admits each of
  them to the pool before loading, so the pool evicts to make room and
  reserves the cost first, exactly as for a chat model; from then on they
  are least-recently-used candidates for eviction when a bigger model needs
  the room, are reclaimed, at the next load or admission, once the model's
  TTL (the same per-model setting chat models use) has run out, and are
  spared while a request is computing on them, from the admission or the
  hit that found them resident, marked in one step with the pool; a hit
  that finds the pool has already let the model go (an eviction or sweep,
  whether or not its release has reached the server) drains what it held
  and loads it afresh rather than computing on a model the pool no longer
  counts. They keep their own keys in
  the pool, `reranker:<id>` and `embedder:<id>`, so a reranker and a chat
  model with the same id never share an entry. When the pool lets one go,
  the server drops it and drains MLX's cache; a release that arrives after
  the server has already swapped the model out does nothing. Stopping the
  server lets both go once it has stopped serving. An admission the slot
  moved past before the engine was installed (a stop that did not wait for
  the request) is served on the engine it loaded, never installed, and the
  request drains MLX's cache itself afterwards. `POST /x/models/unload` takes
  `{"model": id}`, the exact id, and unloads the resident reranker or
  embedder by it (those two slots are checked first), or the chat model
  when the id is the active model's or there is no body; an id that is
  neither is a 404 where it used to unload the chat model regardless, and a
  body that is not a JSON object with an optional string `model` is a 400
  where it used to be ignored. `GET /x/status` reports both slots as
  `reranker` and `embedder`. The Models tab no longer offers to pin a
  reranker or an embedder, since the pin never reached the pool's entry for
  them. The CLI's server has no pool and loads them directly, as before, but
  has the unload door too. Whether the two should share one slot when
  memory is tight is left where #130 left it.
- **A sequence-classification head is classified by what `MLXRerankers` can
  do with it, and is never an embedder (#131).** A `*ForSequenceClassification`
  checkpoint whose `model_type` is `bert`, `roberta` or `xlm-roberta` is a
  reranker when it has one label, or several labels one of which names
  relevance (`entailment`, `relevant`, `relevance`, `true`, `yes`), or two
  labels one of which is `positive` or `LABEL_1`; it then scores as that
  class's probability, so the 3-way NLI cross-encoders qualify. This is
  narrower than upstream's own positive-class rule on purpose: on a 3- or
  5-way head `positive` and `LABEL_1` are sentiment classes
  (`negative / neutral / positive`, or transformers' default `LABEL_0…n`
  names), and upstream would serve P(positive sentiment) as a relevance
  score; those stay plain models here. So does a classification head on any
  other `model_type` (`electra`, a `Qwen3ForSequenceClassification`
  conversion, a config with no `model_type`): those used to get the Rerank
  badge and then a 500 from the factory. Multi-label heads used to fall
  through to the embedder path, where `/v1/embeddings` pooled their hidden
  states (a 26-token batch came back as 19,968-dimensional "vectors") and
  the cosine fallback of `/v1/rerank` ranked an unrelated passage first; a
  sequence-classification head now never reaches `/v1/embeddings`.
- **`/v1/rerank` now runs on mlx-swift-lm's `MLXRerankers`.** The hand-written
  BERT cross-encoder that v0.9.0 shipped unvalidated is gone; a `.reranker`
  checkpoint is loaded through upstream's factory, which reads `config.json`
  and picks the implementation. Three families come with it: encoder
  cross-encoders with a sequence-classification head (BERT, RoBERTa and
  XLM-RoBERTa — the BERT-based `cross-encoder/ms-marco-MiniLM-*` and
  TinyBERT checkpoints, `BAAI/bge-reranker-base` and `bge-reranker-v2-m3`),
  Qwen3 causal rerankers (`Qwen3-Reranker-*`, scored by their yes/no logit
  margin) and Jina reranker v3 (`JinaForRanking`, listwise). What was
  actually run: ms-marco-MiniLM-L-6-v2 matches the PyTorch fp32 reference to
  2e-6 on the logit scale with TF32 off, and to 0.025 under the TF32 matmuls
  M5 enables by default; Qwen3-Reranker-0.6B-4bit puts the documents that
  answer the question above the ones that do not (0.99 against 5e-5 and
  9e-6). Not run: the XLM-RoBERTa path (BGE) and Jina v3 — both are served
  by the same code path, neither met a checkpoint here. Detection learned the two new shapes,
  narrower than upstream's own name test: `JinaForRanking` is a reranker
  unless the config declares sliding-window layers (Jina v3.5, which
  upstream's Qwen3 model would score wrongly without an error), and a
  `qwen3` + `Qwen3ForCausalLM` checkpoint — byte-identical in config to a
  chat model — is one only when its repo name reads `Qwen3-Reranker` and,
  if it ships Sentence-Transformers' `1_LogitScore/config.json`, that file
  declares both the true and the false token; `zerank-2-reranker` and
  `ctxl-rerank-v2`, which carry a different protocol, stay chat-typed and
  keep answering 400 on `/v1/rerank`. A directory so detected is no longer
  loadable as a chat model. `relevance_score` is unchanged for BERT
  rerankers (the sigmoid of the single logit) and is the model's normalized
  0...1 relevance for Qwen3; Jina v3 reports a cosine similarity. Pairs are
  micro-batched (16 pairs or 8,192 token slots per forward pass; Qwen3 input
  is capped at 8,192 tokens) instead of one padded batch of everything, and a
  blank query or document is now a 400 before the model is even resolved —
  v0.9.0 scored an empty document as `[CLS] query [SEP] [SEP]`.
- **`response_format` schemas: keywords nothing enforces are now a 400 at the
  root too.** The root object used to accept `allOf`, `anyOf`,
  `minProperties`, `patternProperties` and any other keyword and enforce
  none of them. It now answers `unsupported schema feature: unsupported
  schema keyword '<name>' at the schema root`, as properties always have. A
  type array such as `["string","null"]` is now reported as an unsupported
  feature rather than an invalid `response_format`, on object and array
  schemas as on scalars. A flat root with more than 4,096 properties is now a
  400 (`schema too large`), and so is a flat enum of more than 65,536 values
  or a schema with more than 4 MiB of property names and values; all of these
  used to be accepted. A `required` list that names a property twice is now a
  400 (JSON Schema requires its entries to be unique). `deprecated`,
  `readOnly` and `writeOnly` are accepted and ignored everywhere; on a
  property they used to be a 400.
- **swift-jinja moves to 2.5.1 and the two built-in chat-template overrides
  are gone.** The fixes macMLX reported upstream — integer-keyed object
  literals (Seed-OSS), a literal `}}` (Command R7B) and `strip(arg)`
  argument handling (Hunyuan) — are in 2.4.0; 2.4.1 restored compatibility
  with swift-transformers, and 2.4.2 is the floor swift-transformers 1.3.4
  declares, so that floor moves to 1.3.4 to carry the requirement to every
  build. Every checkpoint's own
  template now renders natively; a per-model `macmlx.chat_template.jinja`
  file still overrides it. Prompts change in three places users may notice:
  `tojson` now emits Python `json.dumps`-style output (tool descriptions in
  every tool-carrying prompt); templates that use `{#-`/`-#}` comments (Llama
  3.1, gpt-oss) get their whitespace rendered as Jinja does; and a Hunyuan
  history turn with `<answer>` tags is stripped the way Python strips it. For
  Command R7B, a request that carries `tools` now renders the checkpoint's
  `tool_use` template instead of having tools silently dropped; macMLX has no
  parser for the Command-R action markup it asks for, so tool calling on that
  model is not supported (see `docs/model-support.md`).
- **The controlled MLX fork now sits on mlx-swift 0.32.3** (core v0.32.2)
  instead of 0.31.6 (core v0.31.1). Twelve of the thirteen correctness fixes
  the fork used to carry are in that base, so it carries two of those,
  `ml-explore/mlx#3922` and `mlx#4009`, both only in core v0.32.3, plus
  three fixes the release scan found (`mlx#4660`, `mlx#4431`, `mlx#4775`,
  under Fixed): five in all, at the fork's 420dd05. The
  cross-thread evaluation abort that kept the fork on the old core is gone —
  0.32.3 registers every stream globally — and `CrossThreadEvalTripwireTests`
  now guards against regressing it rather than predicting it.
- mlx-swift-lm moves to 3.32.3 with it. Prefill chunking is pinned to the
  legacy `.remainder` stride rather than 3.32.3's new `.balanced` default,
  which keeps the generic text and vision prefill boundaries where they were
  (checked by reading, not by an output comparison, which this project cannot
  run). Gemma3Text's prefill was reworked upstream on its own and is not
  covered. Adopting `.balanced` is a separate, measured change.
- mlx-audio-swift moves from upstream v0.1.3 to a fork
  (`magicnight/mlx-audio-swift`, branch `v0.1.5-macmlx`): upstream v0.1.5
  plus the cache and listing fixes under Fixed, because no released version
  keeps audio downloads in the cache it is given, completes a cached
  snapshot by the Hub's listing, reads that listing past its first page, or
  sends its token-bearing clients to `HF_ENDPOINT`. With
  it come upstream's v0.1.4 and v0.1.5 changes, among them Spark-TTS and
  Breeze TTS 2, quantized Whisper and Voxtral checkpoints loading,
  Nemotron's English streaming checkpoints, Fish Speech streamed
  progressively, OmniVoice's seed, cancellation and progress, the Chatterbox
  emotion override, the Voxtral streaming front end, the Qwen3-ASR mel front
  end and batched padding, the FireRedASR2 beam search and the FireRedASR2
  and SenseVoice fbank scaling, and v0.1.5's own rework of text-to-speech
  generation for Swift 6 `sending` (the Llama and Qwen3 voices through a new
  `TTSGenerationCache`, Marvis's caches built directly, Parakeet compiled
  with its weights as inputs). The audio model registry lists Breeze; Spark
  loads by repo id over the API but is not listed, since its config says
  `qwen2` and upstream tells it apart by the repo name alone. No test here
  runs audio inference, so none of this is exercised; the two gated cache
  smokes, which load moonshine-tiny and VyvoTTS with its SNAC codec through
  the new pin, passed. With the fork's paged listing comes
  swift-huggingface 0.13.0 in every root's lockfile, where 0.9.0 had been:
  the fork needs 0.11.0 for `listAllTree`, and 0.13.0 is the newest release
  below the breaking 1.0.0. The fork's ModelUtils suite and the gated cache
  smokes (moonshine-tiny, VyvoTTS with SNAC, and SenseVoiceSmall, whose
  `am.mvn` and `*.bpe.model` reach the app cache only through the listing)
  ran at that version. mlx-swift-lm stays at 3.32.3 and mlx-swift at the
  controlled fork's 420dd05.

### Removed
- `BatchPositionedCacheWrapper`, the shim over the batched single-token RoPE
  defect that core v0.32.0 fixed (`mlx#3498`). Its test file had scheduled
  its own deletion for this move; a scalar-RoPE regression guard stays.

## [0.9.0] - 2026-08-28

Audio arrives, reranking becomes a real cross-encoder, and the shipped app
finally runs the MLX engine we have been patching for two months.

### Added
- **Speech to text and text to speech, running in-process on MLX.** Transcribe
  an audio file or synthesise speech from text through
  `POST /v1/audio/transcriptions` and `POST /v1/audio/speech`, both
  OpenAI-shaped. The engine is `mlx-audio-swift` — MIT, and every one of its
  dependencies was already in our graph — so there is still no Python anywhere,
  and no Core ML detour. Downloads land under `~/.mac-mlx/audio-models`.
  Formats are reported honestly: a request for a container we cannot produce is
  refused rather than silently served as something else.
- **Audio in the app.** Transcription is an attachment in the chat composer —
  pick a file, watch a cancellable row, get the text dropped into the input so
  you can edit it before sending. Playback is a button on each assistant
  message, with takeover, so starting one stops the other. The model library
  lists audio checkpoints, which needed its own scan: `mlx-audio` writes a flat
  layout and often ships no `tokenizer.json`, so the usual format detection
  cannot classify them.
- **A true cross-encoder reranker.** `/v1/rerank` previously scored each
  [query, document] pair as two independent embeddings and a cosine similarity
  — a bi-encoder approximation. A pair is now tokenized jointly and run through
  a BERT encoder with a single-logit classification head, so the score reflects
  query-document interaction. Bi-encoder scoring remains as the fallback for
  checkpoints that are not rerankers.
- **Multi-token-prediction drafters are registered and detectable.** A draft
  model can now be identified as an MTP block drafter from its `config.json`
  alone, before any weights load. The engine is deliberately not wired to it
  yet: the iterator needs the target model to emit drafter state, and the only
  upstream model that does is unreachable from any checkpoint macMLX can load
  today.

### Fixed
- **macMLX.app was not running the patched MLX engine at all.** The app is
  built from an Xcode project, and that project declared no `mlx-swift`
  dependency of its own — so when our controlled fork and the upstream
  `mlx-swift` that `mlx-swift-lm` pulls in collided on the same package
  identity, upstream won and the app linked it. Every release since the fork
  was introduced therefore shipped a GUI without any of its correctness
  cherry-picks, even though `MacMLXCore`'s own tests verified each one. This is
  the first DMG that actually carries them. The CLI had the same defect from a
  different root and was fixed alongside.
- **Long-context attention returned garbage on M5 hardware.** Past a 32K KV
  sequence the NAX attention kernel wrapped its tile positions through a 16-bit
  type and read the mask from the wrong offsets, producing non-finite output
  with no error — exactly the context lengths the tiered SSD KV cache exists to
  reach (`ml-explore/mlx#3361`).
- **Quantized mixture-of-experts dropped output rows, and narrow quantized
  products dropped their tail columns.** A sorted expert dispatch left rows
  unwritten once the gathered activation matrix passed 32768 rows — one row per
  token-expert pair, so an 8K-token prompt through top-4 routing already
  reaches it (`mlx#3922`); and a quantized vector-matrix product at group size
  32 never dispatched the columns past the last whole tile (`mlx#4251`). Both
  reproduced here before being carried.
- **Ten further upstream MLX correctness fixes** the fork's pin predated,
  covering quantized matmul batch strides and edge tiles, split-K GEMM dtype
  selection, MoE row strides, a kernel-cache lookup that inserted under a read
  lock, and teardown while the GPU is busy. Apple Silicon before M5 is
  unaffected by most of them.
- **Cancel now actually stops a benchmark run**, and a cancelled run can no
  longer clobber the state or the bottleneck attribution of the run that
  replaced it. Warm-up frames no longer skew that attribution.
- **The cold KV cache write no longer holds the eval lock**, so spilling to SSD
  stops stalling other requests.
- **A speech playback failure is surfaced** instead of leaving the button stuck
  in a speaking state.

### Changed
- The app gained a unit-test target, so GUI code is testable for the first
  time; the benchmark run lifecycle is covered by it.
- Releases now scan upstream MLX for correctness fixes the pinned fork does not
  carry, because pinning by revision buys reproducibility at the cost of
  silently missing them.

### Known limitations
- The audio and reranker paths are code-complete and unit-tested, but have not
  been validated against real checkpoints on this machine.
- Multi-token prediction is registered and detectable, not yet used for
  decoding.


## [0.8.0] - 2026-07-19

Tiered SSD KV cache, hardened end to end: the cold cache is now bounded,
weight-safe, survives a restart, and no longer stalls other requests while it
spills.

### Added
- **Cross-session prompt reuse survives a restart.** The cold (SSD) KV cache
  now persists an index alongside its safetensors payloads, so a follow-up turn
  that extends a prompt from an earlier session reuses the shared prefix
  straight off disk (longest-common-prefix) — not only an exact re-hit of an
  identical prompt. A missing, unreadable, or version-mismatched index degrades
  to exact re-hits, never to wrong output. (PR #100)

### Fixed
- **The cold (SSD) KV cache is now bounded.** The on-disk KV cache
  (`~/.mac-mlx/kv-cache`) previously grew without limit; it now honors the
  Cold (SSD) budget (default 20 GiB), pruned oldest-first, and the Hot (RAM)
  budget is likewise wired. A new "Spill to cold (SSD) tier" toggle opts the
  whole cold tier out. On the first launch after this change an over-budget
  cold directory is trimmed down to the budget — this only removes regenerable
  cache, never model files or settings. (PR #98)
- **A restored cache can no longer be served against the wrong weights.** Each
  cold entry is fingerprinted against the model's weight identity (its
  `config.json` plus every safetensors shard). If the same path later holds
  re-downloaded, re-quantized, or swapped weights, the stale entry is rejected
  and deleted rather than restored into silently wrong output. (PR #99)

### Changed
- **Cold-tier writes no longer stall concurrent requests.** Persisting an
  evicted KV snapshot — hundreds of milliseconds for a large cache — moves off
  the cache actor onto a serial background writer, so one request's spill no
  longer blocks another request's cache lookup. The write lands atomically
  (temp file then rename) and the on-disk result is unchanged. (PR #101)

## [0.7.0] - 2026-07-18

Silicon-metrics observability: a live view of what's actually limiting
inference on your Mac, fusing hardware counters with the engine's own
in-process phase state — the signal external monitors can't reach. Plus
per-run benchmark bottleneck attribution and OCR-model recognition.

### Added
- **Activity panel** (new main-window tab) — live Apple Silicon readouts
  (GPU occupancy, memory bandwidth, thermal and memory pressure, per-rail
  power), a prefill/decode throughput split, and the current inference
  **bottleneck** with actionable advice ("decode is memory-bandwidth-bound
  → try a lower-bit quantization"; "prefill is compute-bound → expected").
  All sudoless — no admin rights, no separate helper. (PR #95)
- **Bottleneck classifier** — fuses the hardware samples with the engine's
  live prefill/decode phase (the differentiator: an external process only
  sees the GPU, not which inference phase is running) to attribute the
  limit. Priority memory > thermal > compute/bandwidth, hysteresis to stop
  the verdict flapping, a self-calibrating bandwidth ceiling, and 3-frame
  smoothing. (PR #94)
- **Silicon sampling layer** — a runtime IOReport bridge (resolved via
  `dlopen`, so a future macOS that renames or removes the private
  framework degrades to "unavailable" rather than failing to launch)
  plus samplers for GPU occupancy, memory bandwidth, thermal/memory
  pressure, and ANE power. (PRs #92, #93)
- **Benchmark bottleneck attribution** — a benchmark run samples the
  silicon while it generates and attaches what limited its decode steady
  state (memory / thermal / bandwidth / compute) to the saved result, with
  a confidence and the representative hardware behind it — the same
  in-process fusion an external monitor can't produce. (PR #96)
- **OCR model recognition** — dedicated OCR models are labeled with an
  "OCR" badge distinct from the generic "Vision" one. GLM-OCR is verified
  end-to-end: it loads through the stock VLM path with no new model code
  and reads image text back. (PR #97)

### Honesty
- Estimated values are never dressed up as measured: bandwidth is tagged
  "estimated", ANE shows a power proxy with no fabricated utilization
  percentage, the Media Engine (no duty-cycle signal) is omitted, an
  unavailable IOReport renders "—" with the reason rather than zeros, and
  an idle engine shows "no active generation" instead of a stale verdict.
- Benchmark attribution flags low-confidence and estimate-based calls, and
  reports a run too short to attribute as "unavailable" rather than
  inventing one; the "OCR" badge only appears on models that actually load.

### Changed
- Model-port quality tail from the Track G wave: the MiniCPM3 parity
  fixture hardens the RMSNorm eps-source split, the four newest ports
  adopt `let` conformance, the InternLM3 batched-rope path carries the
  array offset, and the Cohere2 fixtures give the final norm a non-unit
  weight. (PR #91)

## [0.6.2] - 2026-07-11

Track G model wave: four new architectures, one promotion, and the
template-override machinery that unblocked them.

### Added
- **Per-model chat-template overrides** — three-level template
  resolution (a user-supplied `<model dir>/macmlx.chat_template.jinja` →
  a built-in override keyed by `model_type` → the checkpoint's own
  template) that rescues models whose stock templates swift-jinja cannot
  parse. Every built-in override is proven byte-for-byte equivalent to
  the reference rendering on the standard conversation path, ungated, by
  its parity suite; whitespace-only user files take the empty-file skip
  path with a diagnostic instead of rendering a blank prompt.
  (PRs #85, #86)
- **Seed-OSS-36B** (`seed_oss`) promoted to ✅ Tested — full 1e-4 parity
  suite plus an 18.2 tok/s real-checkpoint smoke on the 4-bit; its
  integer-keyed thinking-budget template table ships as a built-in
  override (upstream parser limitation reported as swift-jinja#62).
  (PRs #84, #85)
- **Hunyuan V1 Dense** (`hunyuan_v1_dense`, 0.5B–7B) ✅ Tested —
  per-head q/k RMSNorm applied *after* RoPE and a DynamicNTK-alpha
  scaled base; 80.3 tok/s on the 1.8B 4-bit; the checkpoint's own
  template renders natively. (PR #87)
- **Cohere Command R7B** (`cohere2`) ✅ Tested — parallel residual block
  (single LayerNorm feeding attention and MLP), interleaved
  sliding-window/global attention with NoPE global layers, a mixed
  rotating/simple KV cache, and a built-in template override (the stock
  template's tool/RAG branch trips a swift-jinja lexer limitation,
  reported as swift-jinja#63); 21.7 tok/s on the 7B 4-bit. (PR #88)
- **MiniCPM3-4B** (`minicpm3`) ✅ Tested — materialized multi-head
  latent attention, longrope, and muP's three numerical scalings;
  18.7 tok/s on the 4-bit. (PR #89)
- **InternLM3-8B** (`internlm3`) at the ⚠️ Theoretical tier — the port
  corrects four verified rope defects in the upstream mlx-lm reference
  implementation (reported as mlx-lm#1545) and is fully parity-verified;
  generation awaits a checkpoint that ships a `tokenizer.json`
  (requested upstream — every published checkpoint currently carries
  only a SentencePiece `tokenizer.model`, which the Swift tokenizer
  stack cannot load). (PR #90)

### Changed
- The model-support tier legend now covers toolchain-gap blockage (e.g.
  no `tokenizer.json` in any published checkpoint) alongside
  hardware-size blockage, so a tier badge can never contradict its row's
  notes.

## [0.6.1] - 2026-07-11

### Fixed
Hardening wave from the post-release audit of all external review-bot
findings across v0.6's PRs — every item independently re-verified against
the code before fixing. (PR #83)

- **LoRA adapter identity desync** — adapters applied via the GUI's
  auto-pin were invisible to per-request reconciliation: `adapters:nil`
  could not shed them, a second adapter could stack on top, and
  prompt-cache entries were shared between base and adapted weights
  (cache poisoning). Identity is now recorded at the point of
  application and the GUI request carries its own pin, keeping both
  clients coherent.
- **VLM requests silently ignored `response_format`** — images +
  `response_format` now return 400 before generation; previously
  clients expecting constrained JSON got unconstrained text with no
  warning. `tools` + `response_format` likewise 400s (the tool-call
  processor could swallow the entire constrained document on
  JSON-format models).
- **Speculative decoding was silently disabled for MCP users** — with
  any MCP server connected, every GUI chat turn routed through the tool
  loop, whose per-turn requests dropped `draftModelID` /
  `numDraftTokens`. Per-turn requests now preserve all seed-request
  fields, and acceptance-rate telemetry displays in tool loops.
- **`kv_bits: 0` enabled 2-bit quantization** — 0 (and negatives) now
  disable KV-cache quantization like `nil`.
- Streaming `logprobs` were dropped on tool-call turns; now attached to
  the first tool-call frame.
- OpenAI `tool_calls` on non-assistant messages are ignored (assistant
  only), so mispaired histories fail with a clean orphan 400 instead of
  an opaque template error.
- Model library: duplicate rows and `isDownloaded` false-negatives when
  the same model exists in both a managed directory and the HF cache
  (id schemes now leaf-normalized; HF scans dedup across roots).
- Batched requests still queued when a cohort failed during a model
  drain hung until the stall watchdog; they now fail fast.
- Mellum2 weight sanitization no longer discards tensors when a
  checkpoint has an incomplete per-expert set.
- `package-cli.sh` no longer masks xcodebuild failures (a failed build
  could previously package stale products).

## [0.6.0] - 2026-07-11

### Added
- **Agent tool loops on both protocols** — multi-turn tool calling now
  works end-to-end for real agent clients. OpenAI
  `/v1/chat/completions`: assistant `tool_calls` + `role:"tool"` history
  fully decoded with strict `tool_call_id` pairing validation
  (orphaned/duplicate/double-answered results are explicit 400s).
  Anthropic `/v1/messages`: `tools` / `tool_choice` decoding,
  `tool_use`/`tool_result` content blocks, `tool_use` response blocks
  (non-streaming + streaming), `stop_reason:"tool_use"`, native
  Anthropic error envelope, and no empty text block on tool-only
  replies. Engine-side: `toolCallFormat` backfill for model families
  upstream's inference misses (plain Qwen3 / Qwen2.x), fixing tool-call
  detection for the GUI MCP loop too. Verified by a real-world
  benchmark: Claude Code pointed at `localhost:8000` autonomously fixed
  a failing test suite in 4m22s over 6 tool-loop rounds
  (Qwen3.6-27B-4bit). (PR #81)
- **Continuous batching** — a self-built orchestrator over upstream's batch
  cache primitives: RoPE-correct batch cache infrastructure, a ragged
  `BatchKVCache` port, a continuous admission/eviction scheduler, and a
  server seam with drain-on-swap. 2.5-3.2× aggregate throughput with 4
  concurrent clients versus the serial path. Batching engages only under
  real concurrency — a sole in-flight request keeps the proven
  single-stream path (and its prompt cache). Per-model coverage gate with
  automatic fallback to the legacy FIFO path. (PRs #65-#67, #69-#71)
- **Prefix (LCP) prompt cache** — the exact-key prompt cache is now a
  token-prefix trie: multi-turn agent conversations reuse the longest
  common prefix, trim, and incrementally prefill only the new suffix
  instead of a cold prefill each round. Classified-LRU hot tier (RAM) +
  safetensors cold tier (SSD); `usage.prompt_tokens` keeps OpenAI billing
  semantics (full prompt length, reused + incremental). (PR #74)
- **Structured output** — `response_format: {"type": "json_object"}` and a
  JSON-schema subset, enforced during decoding by a byte-level pushdown
  automaton masking illegal tokens each step. Zero third-party
  dependencies; unsupported schema keywords are explicit 400s, never
  silent. (PR #75)
- **Speculative decoding** — classic draft-model path wired to upstream's
  iterator: `draft_model` / `num_draft_tokens` on the API, a per-model GUI
  toggle with acceptance-rate telemetry. Hybrid/linear-attention targets
  (non-trimmable caches) are detected and fall back gracefully.
  (PRs #68, #77)
- **API compatibility pack** — `logit_bias`, `logprobs` + `top_logprobs`,
  the XTC sampler, per-request LoRA `adapters`, KV-cache quantization
  (`kv_bits` / `kv_group_size` / `quantized_kv_start`), and OpenAI `tools`
  pass-through with `tool_calls` responses (the client runs the loop).
  Parameter combinations form an explicit matrix — unsupported pairs
  return 400 instead of silently degrading. (PRs #64, #76)
- **GUI wave** — discover models already in `~/.cache/huggingface` (zero
  re-download) with a multi-directory editor; ModelCard upgrade; copy-ID
  buttons; speculative-decoding controls. (PR #77)
- **New architectures** (see [docs/model-support.md](docs/model-support.md)):
  Qwen3.6 weights validated (20.6 tok/s); **Mellum2-12B-A2.5B** ported
  tested-tier (68.9 tok/s); **Solar-Open-100B** and **GLM-5.1/DSA** ported
  theoretical-tier (parity-verified, real weights untested); Kimi K2.5
  blocked on an upstream internal initializer (loud error, contract test
  in place). (PRs #72, #78, #79)

### Changed
- **mlx-swift dependency** moved to a controlled minimal fork
  (`magicnight/mlx-swift@0.31.6-rope3498`) carrying exactly one
  upstream-merged fix (ml-explore/mlx#3498, batched single-token RoPE
  dispatch); no API-surface changes, dropped as soon as upstream ships a
  release containing it. A tripwire test watches for the upstream
  regression landing. (PR #73)

### Fixed
- `usage.prompt_tokens` after a prompt-cache hit reported only the
  incremental tokens; it now reports the full prompt length (reused +
  incremental), matching OpenAI semantics. (PR #74)
- Model sizes for HuggingFace-cache discoveries now resolve symlinks, so
  blob-backed snapshots report true sizes instead of link sizes. (PR #77)
- **CLI tarball inference was broken since its introduction** — the
  packaged binary shipped without mlx-swift's Metal library and aborted
  on the first inference with "Failed to load the default metallib".
  The tarball now bundles `mlx-swift_Cmlx.bundle` next to the binary
  (built via the Xcode pipeline, which is the only one that compiles
  the Metal shaders) and the Homebrew formula installs both into
  `libexec` behind a `bin` shim. The GUI DMG was never affected.
  (PR #82)

## [0.5.3] - 2026-07-08

### Added
- **DeepSeek V3.2 pure-Swift port** — the full architecture (DSA sparse
  attention with the lightning indexer, absorbed MLA, noaux_tc MoE routing)
  implemented natively and registered into mlx-swift-lm's model factory as an
  external overlay (`model_type: deepseek_v32`, zero fork). Every component
  parity-gated at `1e-4` against the Python mlx-lm reference; full-model,
  sanitize round-trip, and registration tests. Real-checkpoint smoke pending
  a downloaded model. (PR #52)

- **Embeddings + rerank (v0.5.2)** — MLXEmbedders-backed `EmbeddingEngine` + `POST /v1/embeddings` (OpenAI shape) and `POST /v1/rerank` (bi-encoder cosine MVP; a true cross-encoder reranker is a follow-up). `.embedder` model-format detection for encoder families (decoder-family embedders like Qwen3-Embedding stay `.mlx` — a documented limitation) + Models-tab type badge. Pooling is mask-aware. Caveat: `/v1/embeddings` does not gate on `.embedder`, so a chat model returns vectors (possibly meaningless).
- **Server hardening (v0.5.1)** — optional `--api-key` bearer auth on `/v1/*` + `/api/*` (PR #48); Anthropic-compatible `POST /v1/messages` incl. named-event streaming (PR #49); per-model aliases, idle TTL (GUI-wired, in-flight-safe sweep), and chat-template kwargs threaded to server + CLI (PR #49/#50).
- **MCP client pool** (v0.5 MCP track, part 2 of 2). `MCPClientPool`
  actor spawns each configured `mcpServers` entry as a subprocess,
  speaks MCP over stdio via swift-sdk's `StdioTransport`, and exposes
  `connectAll` / `listAllTools` / `callTool` / `disconnectAll` for the
  chat-side tool router. Partial failures are tolerated (a broken
  server logs to stderr without taking the pool down). Two dead-server
  robustness fixes: a process-wide `SIGPIPE` ignore, and a connect
  timeout + `disconnect()` working around a swift-sdk 0.12.1 busy-loop
  when a spawned server dies before `initialize`. (PR #45)
- **API reasoning separation** (issue #30). Reasoning models' `<think>`
  chain-of-thought now goes in the response's `reasoning_content` field
  (DeepSeek / mlx-lm / LM Studio convention) instead of leaking into
  `content`, for both non-streaming and streaming `/v1/chat/completions`.
  `MessageSegmenter.splitReasoning` (whole-text) + `ReasoningStreamSplitter`
  (incremental, handles `<think>` tags split across stream chunks) + a
  new `InferenceEngine.promptOpensThinkBlock` that seeds the streaming
  splitter from whether the chat template opened a `<think>` block
  (qwen3's implicit opener). Non-reasoning models are untouched. (PR #46)

### Fixed
- **v0.5.3 server/pool stability wave** — 7 defects found by a systematic
  debug round (PR #51): the GUI-launched server no longer generates from a
  frozen engine reference after a pool cold-swap (could silently answer as
  the wrong model or 500 forever); model swap + generation are now atomic
  under the generation lock; the lock can no longer leak on early client
  aborts (cancellation-aware waiters, same-scope acquire/release); a
  stall-based generation watchdog (`generationStallTimeoutSeconds`, default
  120 s, 0 = off) bounds the issue-#29 hang presentation; the active model
  is pinned against pool eviction (incl. dangling-pointer reconciliation on
  failed loads); Stop now cancels engine-side generation end-to-end instead
  of burning GPU to completion; `evict` respects in-flight generations and
  server generations are marked in-flight. Streaming unknown-model requests
  return 404 before headers again on all four streaming paths. 7 regression
  tests cover the exact escape mechanisms. Embeddings/rerank handlers
  adapted to the throwing generation lock (PR #53).
- **P2 hardening** (PR #56): the GUI-launched server now honors
  `serverAPIKey` (was CLI-only; empty string counts as no-auth); bearer
  tokens compared constant-time; concurrent loads of different models can
  no longer combine past the pool's byte budget (in-flight reservation);
  evicted engines free *before* the replacement allocates; `/x/models/load`
  + `/x/models/unload` run under the generation lock; the in-flight marker
  is a refcount, so overlapping GUI + server generations on one model keep
  their eviction protection.
- **P3 cleanup** (PR #57): legacy `{"prompt"}` bodies accepted on
  `/v1/completions`; Ollama `/api/tags` reports aliases; streaming
  telemetry counts real completion tokens instead of frames; `unload`
  during an in-flight `load` no longer resurrects the model; a residency
  miss reconciles the GUI status instead of leaving a stale `.ready`; the
  engine always emits a terminal chunk on non-cancel stream ends (reasoning
  splitters flush held-back partial tags); `/v1/embeddings` + `/v1/rerank`
  return 400 `model_not_embedder` for non-embedder targets.
- **CI** (PR #55): MLX-touching tests are properly gated — bare `swift
  test` (no metallib) skips instead of fatally aborting, and strict 1e-4
  parity suites skip on GitHub's paravirtualized-Metal runners
  (`MACMLX_UNTRUSTED_METAL`) while remaining enforced on real hardware.

### Changed
- **Release workflow bumped to `softprops/action-gh-release@v3`**
  (Node.js 24), clearing the Node 20 deprecation warning. (PR #43)

---

## [0.5.0] - 2026-05-10

The biggest minor since v0.3 — **engine parity with oMLX (KV cache,
multi-model pool, MCP server)** + **vision-language models** + **LoRA
adapter inference (HuggingFace PEFT format, drop-in)**. Audio schema
is in place; STT / TTS runtime lands in v0.6.

### Added
- **Settings audio fields** (v0.6 audio foundation). Schema-only —
  no runtime audio yet, just persistence so the v0.6 STT / TTS
  feature work has settled storage to talk to. Five new keys with
  audio-off defaults: `audioEnabled`, `sttModel`, `ttsModel`,
  `ttsVoice`, `ttsAutoSpeak`. Backwards-compatible decode: pre-v0.6
  `~/.mac-mlx/settings.json` files load unchanged (every new key
  decodes via `decodeIfPresent` and falls back to "audio off"). 3
  new tests cover defaults / round-trip / legacy-JSON decode.
- **MCP Client Config** (v0.5 MCP track, part 1 of 2). Pure-Swift
  data layer for connecting macMLX to external MCP servers (mirror
  of v0.4.0's MCP server role, but reversed: now we *are* the host
  and chat models tool-call out to other people's MCP servers).
  - `MCPClientConfig` Codable struct mirroring Claude Desktop's
    `~/.claude_desktop_config.json` `mcpServers` shape — users
    with existing MCP setups can copy the file across without
    reformatting.
  - `MCPClientConfigStore` actor reads / writes
    `~/.mac-mlx/mcp.json`. Missing-file → empty config (no error
    on first run). Malformed JSON → empty config; the bad bytes
    stay on disk for the user to fix manually.
  - 7 new unit tests cover Claude Desktop schema decode, JSON
    round-trip, missing-file behaviour, and malformed-JSON fall-
    through. Subprocess pool + chat-side tool-call routing follow
    in v0.5 MCP track part 2.
- **LoRA Parameters Inspector picker** (v0.5, part 4 of 4). User-
  facing surface for selecting and applying LoRA adapters.
  - `AppState.adapterStore` actor + `availableAdapters: [LocalAdapter]`
    @Observable property + `adaptersDirectory` (real
    `~/.mac-mlx/adapters/`). Initial scan runs after `bootstrap()`.
  - `AppState.refreshAdapters()` re-runs the scan; the parameters
    inspector exposes a refresh button so users can drop a new
    adapter and pick it up without restarting the app.
  - `EngineCoordinator.onModelLoaded` callback now resolves the
    pinned `ModelParameters.adapterName` against the adapter cache
    and calls `engine.applyAdapter(_:)` after the base model loads.
    Missing-adapter / apply-failure paths log to Pulse's `engine`
    category — the model still loads text-only.
  - `ParametersInspector` grows a "LoRA Adapter" section with:
    - menu picker bound to `params.parameters.adapterName` (None /
      every detected adapter)
    - refresh button to rescan `~/.mac-mlx/adapters/`
    - empty-state hint when the directory is empty
    - orange warning when the configured adapter name no longer
      exists on disk (load will skip it cleanly)
- **LoRA Engine integration** (v0.5, part 3 of 4). Engine-side
  glue tying the v0.5 LoRA Foundation (#36) and PEFT → mlx
  Converter (#37) together so a downloaded HuggingFace adapter
  works end-to-end via the InferenceEngine protocol.
  - `InferenceEngine.applyAdapter(_:)` — new protocol method with
    a default `extension`-level no-op so test stubs and future
    CPU/Python engines compile unchanged. Implementations that
    DO support adapters wire it to their LoRA loader.
  - `MLXSwiftEngine.applyAdapter(_:)` — auto-routes PEFT-format
    adapters through `LoRAAdapterConverter` (cached at
    `~/.mac-mlx/adapters/.cache/<adapter-name>/` so repeat loads
    skip conversion), then calls
    `LoRAContainer.from(directory:)` and
    `LanguageModel.load(adapter:)`. Throws
    `EngineError.adapterApplyFailed(reason:)` on either step.
  - `EngineCoordinator.load(_, adapter:)` — optional adapter
    parameter; default `nil` keeps every existing call site
    unchanged. When provided, the adapter is applied immediately
    after the base model loads.
  - `AdapterStore.scan(_:)` now detects mlx-native format
    (`adapters.safetensors` + mlx-schema `adapter_config.json`)
    in addition to PEFT, with mlx-native taking precedence when
    both files coexist (caller already has the converter output
    side-by-side with the source).
  - `LocalAdapter.format: Format` (`peft` / `mlx`) drives the
    engine's auto-conversion branch. Backwards-compatible decode
    defaults pre-v0.5 records to `.peft`.
  - `ModelParameters.adapterName: String?` persists the user's
    adapter pick per model. Custom decoder defaults to nil so
    pre-v0.5 `~/.mac-mlx/model-params/*.json` files load unchanged.
  - 4 new tests (2 LocalAdapter format/round-trip, 2 AdapterStore
    mlx detection / dual-format precedence). 137/137 Core green.
  - Parameters-inspector picker UI lands in v0.5 part 4.
- **LoRA PEFT → mlx Converter** (v0.5, part 2 of 3). Pure-Swift
  in-process converter that turns a HuggingFace PEFT-format adapter
  directory into the mlx-swift-lm native format that
  `MLXLMCommon.LoRAContainer.from(directory:)` expects. Three
  translations: PEFT `r` / `lora_alpha` / `target_modules` →
  mlx `lora_parameters.{rank, scale, keys}` (scale = alpha/rank);
  PEFT keys `base_model.model.<path>.lora_A.weight` → mlx
  `<path>.lora_a` (drop wrapper, lowercase, drop `.weight`);
  PEFT tensor shapes `[r, in]` / `[out, r]` → mlx `[in, r]` /
  `[r, out]` (transpose). `num_layers` auto-inferred from the
  deepest `model.layers.<N>` index in the input keys. 8 pure-Swift
  unit tests cover key rewrite + layer-index extraction + config
  translation; 6 MLX-backed XCTest tests cover end-to-end
  filesystem round-trip (gated on Metal — skip cleanly under
  `swift test`, run under `xcodebuild`). Engine application of the
  converted adapter (parameters-inspector picker + Settings
  adapters section) lands in v0.5 part 3.
- **LoRA Foundation** (v0.5, part 1 of 3). Pure-Swift Core layer
  for HuggingFace LoRA adapter discovery — no engine integration
  yet, no UI. `LocalAdapter` value type holds adapter metadata
  parsed from PEFT's `adapter_config.json` (`base_model_name_or_path`,
  `r`, `lora_alpha`, `target_modules`, `peft_type`). `AdapterStore`
  actor scans `~/.mac-mlx/adapters/<name>/` for directories that
  contain both `adapter_config.json` and `adapter_model.safetensors`
  — best-effort, malformed configs / missing weights silently drop.
  10 new unit tests cover decode + scan paths. Engine application
  via `MLXLMCommon.LoRAContainer.from(directory:)` (after PEFT →
  mlx conversion) and the parameters-inspector picker land in
  v0.5 part 3.
- **Prompt cache tiering** (v0.4.0 engine parity, part 1 of 3).
  Successive chat turns on the same model now reuse the KV cache
  when the new prompt extends the previous one — the shared prefix
  skips prefill. In-memory hot tier (LRU, 8 entries in MVP) backed
  by on-disk cold tier at `~/.mac-mlx/kv-cache/`, 16-way sharded
  safetensors round-tripped through mlx-swift-lm's `savePromptCache`
  / `loadPromptCache`. Coding-assistant workflows (Claude Code,
  Cursor, Zed re-sending conversation history each turn) see
  reduced time-to-first-token on repeat prefixes.
- Settings → "KV Cache" section with hot/cold budget steppers and
  a "Clear All KV Caches" button. Steppers currently inform future
  byte-accurate budgeting (v0.4.0.1) — today's enforcement is the
  8-entry hot LRU cap plus manual Clear.
- Debug-level Logs tab entries `Prompt cache HIT — restored N
  tokens` / `Prompt cache MISS — cold prefill of N tokens` under
  the `engine` category, so you can see cache effectiveness.
- **Multi-model pool** (v0.4.0 engine parity, part 2 of 3). Load
  multiple models at once — previously the engine had to unload
  the old model before loading a new one, which meant every API
  cold-swap paid the full weight-read cost. Pool is bounded by a
  user-configurable resident memory cap (Settings → Model Pool;
  default 50% of total RAM). Least-recently-used non-pinned
  models auto-evict when the cap is exceeded. Pin a model from
  its row in the Models tab (pin icon) to keep it resident
  regardless of LRU order. Pinned state is in-memory for this
  release; persistence across restarts is a follow-up.
- **MCP server** (v0.4.0 engine parity, part 3 of 3). New CLI
  subcommand `macmlx mcp serve` exposes macMLX's local MLX
  inference to MCP clients (Claude Desktop, Cursor, Zed, Claude
  Code, …) over stdio. Two tools ship in this MVP:
  - `list_models` — returns every locally-downloaded model with
    its id / displayName / sizeBytes / format / quantization /
    parameterCount / architecture.
  - `chat` — runs a buffered chat completion against a model id,
    lazy-loading the engine on first call and lazy-swapping the
    loaded model when the requested id changes. Optional
    `temperature` / `max_tokens` / `system` arguments. System
    prompt handling matches HummingbirdServer's OpenAI-compat
    path so Qwen3 / Gemma / DeepSeek strict Jinja templates don't
    reject the prompt.

  Built on [`modelcontextprotocol/swift-sdk`](https://github.com/modelcontextprotocol/swift-sdk)
  v0.12.x — pinned per-minor since the SDK is still pre-1.0. CLI-
  only dependency, so the GUI release stays lean. Logs (SDK +
  ours) go to stderr so stdout stays a pure JSON-RPC stream.
  Honours `Settings.preferredEngine` (same engine selection as
  `macmlx serve` and `macmlx run`). Drop into Claude Desktop's
  `claude_desktop_config.json` as
  `{ "mcpServers": { "macmlx": { "command": "macmlx", "args": ["mcp", "serve"] } } }`.
- **VLM UI + Persistence + HTTP** (v0.4.1, part 3 of 3). Lights up
  the user-facing surfaces for vision-language models. Closes the
  v0.4.1 work begun in PRs #33 (Foundation) and #34 (Engine).
  - **Chat input image picker.** New paperclip button in the chat
    input opens SwiftUI's `.fileImporter` (image UTTypes only:
    jpeg / png / webp / gif / heic / bmp), populating a horizontal
    thumbnail strip above the text field. Click the × on a thumbnail
    to drop it. The button is disabled when the loaded model isn't
    a VLM, with an explanatory tooltip ("Load a vision-capable model
    (Qwen-VL, Gemma-3, SmolVLM, …) to attach images"). Image-only
    messages (no text) are now valid sends on a VLM.
  - **Inline thumbnails on chat bubbles.** `ChatMessageView` renders
    a 96pt LazyVGrid of attached images above the text bubble for
    any turn that has images. Click a thumbnail to open the file in
    Preview via `NSWorkspace`.
  - **Conversation persistence.** `StoredMessage.images` round-trips
    through `ConversationStore`. On save, every external image URL
    is copied into `<conversations>/<conv-uuid>/images/` and the
    stored URL is rewritten to point there — chats survive the user
    moving the picked file. On `delete(id:)`, the per-conversation
    directory is torn down so images don't leak. Pre-v0.4.1
    conversations decode unchanged (missing key → empty array).
  - **OpenAI multimodal HTTP.** `/v1/chat/completions` now accepts
    OpenAI's `content` array shape:
    ```json
    {"role":"user","content":[
      {"type":"text","text":"What's this?"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}
    ]}
    ```
    Plain-string `content` continues to work — the decoder tries
    string first, falls through to `[Part]`. base64 data URLs
    decode to tmpfile-backed `ImageAttachment` values; caps: 10 MB
    per image, 4 images per message; `http(s)://` and `file://`
    URLs are not fetched (defence-in-depth on a localhost-bound
    server). Ollama's `/api/chat` / `/api/generate` stay text-only
    — Ollama's wire format uses a separate top-level
    `images: [base64]` field; revisit in a follow-up.
- **VLM Engine** (v0.4.1, part 2 of 3). MLXSwiftEngine now branches
  on `model.format` to load text-only models through
  `MLXLLM.LLMModelFactory` and vision-language models through
  `MLXVLM.VLMModelFactory`. Runtime modality stored in a new
  `LoadedSupport` enum (`.none / .llm / .vlm`).
  - `runGeneration(_:)` splits into `runLLMGeneration` (existing
    prompt-cache flow — hot/cold KV tier, suffix prefill, save
    extended cache after stream) and `runVLMGeneration` (fresh KV
    cache per call; bypasses the prompt cache for now since
    multimodal cache keys would need to fold image bytes into the
    chained hash).
  - `Chat.Message` mapping respects modality: VLM models receive
    `ChatMessage.images` as `UserInput.Image.url(URL)` so the VLM's
    `UserInputProcessor` can inject image tokens; LLM models drop
    accidental attachments with a debug-level Pulse warning.
  - `MLXVLM` added to `MacMLXCore` package dependencies (sibling
    product of `MLXLLM` already in our `mlx-swift-lm` 3.31.x pin —
    no new SPM dependency tree).
  - Three new unit tests cover unsupported-format rejection
    (gguf, unknown, missing-VLM-directory). 111/111 Core tests
    green. Real VLM smoke (loading e.g. SmolVLM-Instruct-4bit) is
    a manual-QA item — multi-GB download.
  - Image picker, multimodal HTTP, and conversation persistence
    land in the v0.4.1 part-3 PR.
- **VLM Foundation** (v0.4.1, part 1 of 3). Pure-Swift Core changes
  for vision-language model support. No MLX integration yet, no UI,
  no HTTP changes.
  - `ImageAttachment` value type (`fileURL`, `mimeType`) sits next
    to `LocalModel` / `HFModel` and round-trips through Codable.
    MIME-type helper covers jpeg / png / webp / gif / heic / bmp.
  - `ChatMessage` gains an `images: [ImageAttachment]` field with a
    custom `init(from:)` that defaults to empty when the key is
    absent — pre-v0.4.1 conversation JSON loads unchanged, no
    migration step.
  - `ModelFormat.mlxVLM` distinguishes vision-language directories.
    `ModelLibraryManager.scan(_:)` peeks `config.json`'s
    `model_type` and tags 14 known VLM families: qwen2_vl,
    qwen2_5_vl, qwen3_vl, qwen3_5_vl, gemma3, smolvlm, smolvlm2,
    paligemma, pixtral, idefics3, fast_vlm, lfm2_vl, glm_ocr,
    mistral3. Malformed / missing `model_type` falls back to
    `.mlx`. 13 new unit tests cover detection edge cases.
  - Engine integration (MLXSwiftEngine VLM branch via
    `MLXVLM.VLMModelFactory`) and UI / HTTP work land in follow-up
    PRs.

---

## [0.3.7] - 2026-04-18

Maintenance release — four items agreed after the v0.3.6 post-QA pass.

### Added
- **MLX stdout/stderr → Logs tab.** `StdoutCapture.install()` dups
  the process's STDOUT/STDERR to a Pipe at launch, tees each line
  to both the original fd (terminal visibility preserved) and
  `LogManager.shared.debug(category: .system)`. Users reporting
  "model is slow" can now see what `mlx-swift-lm` is printing
  without attaching a debugger.
- **HF model-update detection.** Downloaded models now get a
  `.macmlx-meta.json` sidecar recording the Hub's commit SHA +
  `lastModified` at download time. Models tab throttle-checks
  (once per 24 h) each sidecar against `/api/models/{id}`. Rows
  whose Hub head has advanced get an orange "Update available"
  badge. Delete-and-re-download is the update action for now.
- **Shared `~/.mac-mlx/macmlx.pid`.** `PIDFile` moved from the CLI
  target into `MacMLXCore`; `Record.owner` enum (`.gui | .cli`)
  distinguishes the two. GUI writes the file on `startServer()`,
  clears it on `stopServer()`. CLI's `macmlx serve` pre-flights
  with `kill(pid, 0)` and refuses to double-bind when a live
  record exists, naming the owner in the error so users know
  which process to close. `macmlx ps` now shows "Owner: GUI | CLI".

### Changed
- **GitHub Actions pinned to Node.js 24.** `actions/checkout` and
  `actions/cache` bumped from `@v4` (Node 20, deprecated) to `@v5`
  (Node 24). Silences the deprecation warning that surfaced on the
  v0.3.6 release run.

### Notes
- **Full Ollama-style daemon mode** (CLI commands proxied through
  the GUI's HTTP API rather than spinning their own engine) remains
  a future scope. This release just gets them to stop stepping on
  each other at the port-binding layer.
- **Backward compatibility**: pre-v0.3.7 PID files (no `owner` key)
  decode as `.cli`. Pre-v0.3.7 downloads without sidecars simply
  don't get an update-check until the user re-downloads them once.

---

## [0.3.6] - 2026-04-18

Bug-fix and UX-polish release covering thirteen user-reported issues
across the Models, Chat, and Logs surfaces. No schema changes.

### Added
- **Collapsible `<think>` renderer** in the Chat view. Qwen3,
  DeepSeek-R1 and Gemma-style reasoning blocks now render as a
  default-expanded disclosure with a small braille spinner while
  streaming and an italic secondary-color body when finished. Click
  the chevron to collapse; re-click to expand. Handles the Qwen3
  implicit-opener case where the chat template injects `<think>` in
  the prompt and only `</think>answer` shows up in the stream.
- **Model size badge** on Hugging Face search results. Shows a
  hard-drive glyph + size (e.g. `4.5 GB`) once the sibling-enrichment
  fetch resolves. Sizes that the Hub leaves `null` (LFS-backed
  weights) fall back to HEAD against `/{id}/resolve/main/{file}`
  and prefer `x-linked-size` over `content-length`.
- **Persistent HF size cache** at `~/.mac-mlx/hf-cache/sizes.json`
  with a 7-day TTL. Re-searching for a model you've already seen
  surfaces its size instantly instead of re-hitting the Hub.
- **Copy-model-name button** next to the model switcher in the Chat
  toolbar. Keyboard shortcut ⇧⌘C. Useful when pasting the ID into
  Cursor / Continue / Open WebUI configs.
- **Generate() diagnostic logging** under the `inference` category —
  starts / chunk count / token count / errors. A user reporting
  "no output" can inspect the Logs tab and see whether the stream
  yielded zero chunks, threw mid-stream, or completed empty.
- **Empty-output fallback message** in the assistant bubble when the
  stream completes with zero chunks and empty content — the user
  sees `[No output — model returned zero tokens…]` instead of an
  ambiguous blank bubble.
- **Friendly Gemma 4 MoE error** at model-load time. Loading a
  `gemma-4-*-a4b-*` Mixture-of-Experts checkpoint previously threw
  a cryptic `Unhandled keys [experts, router, …]` error; now a
  preflight inspects `config.json` and surfaces an explicit message
  pointing at [mlx-swift-lm#219](https://github.com/ml-explore/mlx-swift-lm/issues/219)
  with a hint to use dense E2B / E4B variants until the upstream
  port lands.

### Changed
- **HF download state survives tab switches.** `ModelLibraryViewModel`
  lives on `AppState` (same pattern `ChatViewModel` uses) so switching
  from Models to Chat mid-download no longer resets the progress bar.
- **Smoother speed + ETA display.** `SpeedSampler` throttles EMA
  updates to ≈2 Hz and lowers the smoothing factor (alpha 0.3 → 0.15),
  eliminating the multi-Hz digit flicker.
- **Stricter HF search matching.** Typing `gemma-4` no longer returns
  gemma-3 / gemma-2 results. We post-filter the Hub response so every
  whitespace/hyphen-split query token must appear in the repo name
  (org prefix excluded).
- **Bottom-anchored sparse chat.** Short conversations sit above the
  input box like every other chat app instead of cramming the top.
- **Vertically-centered input cursor.** Replaced the multi-line
  `TextEditor` (cursor anchored top) with `TextField(axis: .vertical)`,
  which keeps the cursor on the single-line baseline and auto-grows
  up to five lines. macOS 14+ API.
- **Switching models auto-creates a new chat.** Prevents the new model
  from inheriting tokens produced by the previous model's chat
  template. The old conversation is preserved in the sidebar.
- **Conversation sidebar rebuilt.** Hand-built scroll + tap rows
  replace `List(selection:)` — macOS SwiftUI's selection binding
  silently swallowed right-click Delete actions on the currently
  selected row. New implementation uses plain views with
  `.onTapGesture` + `.contextMenu`, and deletes immediately instead
  of presenting a confirmation dialog (matches Mail / iMessage).
- **HF tab layout.** Eliminated the blank strip between the toolbar
  and the results list.
- **Pulse log store capped at 100 MB.** `LogManager` owns its own
  `LoggerStore` with an explicit `sizeLimit = 100 MB` — Pulse
  auto-evicts oldest entries once the cap is reached.
- **Initial library scan after bootstrap.** Users who skip the
  onboarding wizard now see their existing downloaded models in
  the Models tab on first open without having to toggle anything
  in Settings.

### Fixed
- Conversation delete context menu is honoured regardless of whether
  the row is currently selected.
- `<think>` blocks that contain the entire response no longer hide
  the content behind a collapsed disclosure — blocks default to
  expanded.

### Post-QA hot patches (2026-04-18 afternoon)

These landed after hands-on QA surfaced regressions in the initial
drop:

- **App Sandbox disabled.** Sandboxed reads of `~/.mac-mlx/models/`
  were being denied ("permission to view it") even though it's our
  own dotfile data root. Apple's "dotfile exemption" for `~/.<path>`
  is not reliable across macOS versions. Turn sandbox off to
  converge the GUI and CLI on the same `~/.mac-mlx/` — matches LM
  Studio / Ollama / oMLX. Gatekeeper remains the user-trust layer.
- **DataRoot now returns the real user home under sandbox.**
  `NSHomeDirectoryForUser(NSUserName())` was returning the sandbox
  container home (`~/Library/Containers/.../Data/`) rather than the
  real `/Users/<user>` despite the Foundation docs. Construct the
  path directly from `/Users/` + `NSUserName()`. Relevant if anyone
  re-enables sandbox in the future.
- **HTTP server now auto-starts in the GUI.** The `autoStartServer`
  setting existed since v0.1 but nothing in the GUI read it — users
  toggling "Auto-start server on launch" saw no effect. Wire a full
  `HummingbirdServer` lifecycle onto `AppState`: `startServer()` /
  `stopServer()`, observable `server` / `serverPort` /
  `isServerToggling` state, `bootstrap()` auto-starts when the
  setting is on (rehydrating last-loaded model first), and the
  Settings toggle now drives start/stop on change.
- **Chat rendering fixed.** Task 7's VStack+ForEach `renderedContent`
  collapsed to zero size under the bubble's padding/background stack
  when the response was a single plain-text segment — so the most
  common case (model replies "Hi!") rendered as an invisible bubble.
  Single-`.text` segments now go through `inlineMarkdown` directly,
  matching pre-v0.3.6 rendering exactly. The segmented VStack only
  kicks in when there's an actual think block.
- **Task 9 GeometryReader reverted.** Bottom-anchoring sparse
  messages via `GeometryReader { geo in … .frame(minHeight: geo.size.height) }`
  interacted badly with ScrollView's unbounded vertical space —
  `geo.size.height` reported zero, collapsing the entire message
  list. Reverted to a plain `LazyVStack`. Input-cursor centering
  (the user's real complaint) is handled separately by
  `TextField(axis: .vertical)`.
- **Sidebar row rebuilt three times before landing.** Final form is
  plain VStack + single `.onTapGesture` + `.contextMenu`, inside a
  `ScrollView` + `LazyVStack`. `List(.sidebar)` and `List(selection:)`
  both had modes where rows disappeared or right-click actions got
  swallowed. The true cause of the delete-on-focused-row bug turned
  out to be `switchTo(_:)` calling `persistNow()`, which bumped the
  outgoing conversation's `updatedAt` — the sidebar's
  `updatedAt`-desc sort then reordered between the left-click and
  the follow-up right-click, so Delete targeted a different row.
  `switchTo` no longer persists (sends, edits, and renames all
  persist on their own).
- **Port no longer shows as 8,000.** SwiftUI's `Text` interpolates
  `Int` with locale-aware thousand separators, so the Settings
  "HTTP Server" section was rendering `"http://localhost:8,000/v1"`.
  Switch the Stepper label and Base URL line to `String(serverPort)`
  to bypass locale formatting.
- **Models tab force-refreshes on scan completion.** The `@Observable`
  registrar occasionally missed the async `localModels` mutation on
  the hoisted `ModelLibraryViewModel`, leaving the tab showing
  "No Local Models" despite a successful scan. Force a view-identity
  change via `.id(appState.modelLibrary.localModels.count)` so
  SwiftUI rebuilds the subtree when results arrive.
- **Input cursor vertically centered.** Replaced `TextEditor` (cursor
  anchored top) with `TextField(axis: .vertical)` — cursor sits on
  the single-line baseline, auto-grows up to five lines. macOS 14+.
- **Content-preview log line.** `ChatViewModel.generate()` now dumps
  the first 240 chars of each completed response at `.debug` level
  so users reporting "no output despite chars=N" can see exactly
  what the stream produced (wrapper tags, invisible tokens, etc.).
- **Local model scan logs the path + subdirs.** Zero-result scans
  now log a warning listing the raw subdir names so it's clear
  whether the scan is looking at the wrong path, hit a permission
  error, or the content doesn't match any model format.

### Post-QA hot patches — server & external-client compat

These landed during a second QA pass when the user tried pointing
external tools (Zed, Immersive Translate, Open WebUI) at the
macMLX HTTP server:

- **CORS middleware** on every response. Browser-based clients
  enforce `Access-Control-Allow-Origin` on fetch and returned
  "NetworkError / fetch error" before. Allow-origin `.all` is the
  right setting for a localhost-only server — the reach boundary is
  the 127.0.0.1 bind, not the origin header.
- **Request-logging middleware.** Every inbound request logs at
  `.debug` level (`→ METHOD PATH`) under the `http` category. 404
  responses (both returned and thrown as `HTTPError(.notFound)`)
  re-log at `.warning` with a `"unhandled route"` tag — so when a
  client reports a generic "fetch error" the Logs tab shows exactly
  which endpoint it tried.
- **Discovery & alias routes.** Probe paths several clients hit
  before committing to real endpoints:
  `GET /`, `GET /v1`, `GET /v1/health`, `GET /v1/status` all return
  a tiny JSON ack. `POST /`, `POST /v1`, `POST /v1/completions`, and
  `POST /v1/chat/completions/chat/completions` (for users who mis-
  configure base URL as the full endpoint path) all route to the
  same chat-completions handler.
- **Ollama API compatibility layer** (non-exhaustive but covers
  probe + chat): `GET /api/version`, `GET /api/tags`,
  `POST /api/show`, `POST /api/chat`, `POST /api/generate`. Chat
  and generate support **NDJSON streaming** (default when
  `stream` is omitted — Ollama's convention, opposite of OpenAI).
  Covers Zed's Ollama provider, Immersive Translate, and the
  Ollama CLI's probe pattern.
- **Duplicate system-message bug fixed.** `handleChatCompletions`
  was leaving system messages in the messages array AND extracting
  the same text into systemPrompt — `GenerateRequest.allMessages`
  then re-prepended the systemPrompt so the engine saw
  `[system, system, user, …]`. Qwen3 / Gemma / DeepSeek's strict
  Jinja templates reject consecutive systems with a
  `Jinja.TemplateException`, which surfaced as a 500
  "Model failed to load: Jinja.TemplateException error 1" on the
  client. Filter system out of the downstream messages array.
- **Generation serialised across requests.** MLX model state
  (tokenizer, KV cache, allocator) isn't safe across overlapping
  generate calls. Hummingbird actor serialises method entry but
  `generate` returns an AsyncStream iterated outside the actor —
  so parallel clients stomped on each other and either crashed or
  hung. Added a FIFO binary semaphore around every chat/completion
  code path (OpenAI and Ollama, streaming and non-streaming).
  Requests queue under load instead of crashing.
- **GUI auto-start server** honours `settings.autoStartServer`.
  Rehydrates last-loaded model before starting so the server
  survives app restart in a useful state.
- **Menu-bar Start/Stop Server button.** Popover now exposes a
  server-level Start/Stop with a "Server" row showing the base
  URL (or "Stopped"). Status dot reflects server health (green
  running / gray stopped / orange toggling / red engine error).
- **Copy-model-name button** in the Chat toolbar (⇧⌘C) for pasting
  the loaded model ID into external tool configs.
- **Cold-swap routed through EngineCoordinator.** External API
  requests triggering a cold-swap used to go straight to
  `engine.load()`, bypassing the coordinator so the GUI / menu bar
  still showed "no model loaded" while the engine was generating.
  `HummingbirdServer` now takes an optional `LoadHook` closure; GUI
  installs one that routes through `coordinator.load(_:)` so
  observable state (`currentModel`, `status`, `onModelLoaded`) stays
  in sync.

### Notes
- **Gemma 4 MoE not runnable.** Confirmed upstream gap
  ([ml-explore/mlx-swift-lm#219](https://github.com/ml-explore/mlx-swift-lm/issues/219)).
  Dense E2B / E4B variants work fine.
- **Raw MLX stdout capture** (so library-level prints land in the
  Logs tab) is v0.3.7 — needs file-descriptor redirection at launch.
- **Model-update detection** (warn when a downloaded model has been
  updated on the Hub) is also v0.3.7.

### Tests
- New `SpeedSamplerTests` (4 cases) — throttle window, EMA lag on
  rate jump, convergence, negative-bytes guard.
- New `MessageSegmentTests` (9 cases) — balanced tags, streaming
  open, Qwen3 implicit opener, multiple blocks, edge cases.
- New `MLXSwiftEnginePreflightTests` (5 cases) — Gemma 4 MoE
  detection, dense-Gemma not flagged, Mixtral not flagged,
  nested `text_config`, missing config.
- HFDownloader gets one declared-sizes test; HEAD-fallback path
  verified at runtime (MockURLProtocol hangs on HEAD requests).

---

## [0.3.5] - 2026-04-17

CLI TUI refresh: the three dashboards (`macmlx pull` / `macmlx serve`
/ `macmlx run` interactive) now render via a tiny in-house ANSI
helper instead of a stub-linked SwiftTUI dependency. SwiftTUI has
been unmaintained for over a year and is incompatible with Swift 6
strict concurrency (its `View` protocol is `nonisolated`, clashes
with our `@MainActor` state classes). Shipped through v0.3.4 as a
zombie import; now cleanly removed.

### Added
- `macmlx-cli/Sources/macmlx/Shared/CLITerm.swift` — small ANSI
  toolkit: colour / bold / dim helpers, TTY detection (so piped
  output stays clean), unicode block progress bars with sub-cell
  precision (U+258x), and box-drawing header/footer for section
  titles.
- **Unicode progress bar** on `macmlx pull` — replaces the bare
  `[2/4]  47%` text line with `[2/4] ██████████▌           47%`
  plus speed and ETA. Sub-cell precision means the bar advances
  smoothly even for small percentage deltas.
- **Boxed startup banner** on `macmlx serve` — coloured key/value
  rows inside a unicode box, including the health and status URLs.
- **Tidier REPL header** on `macmlx run` interactive — dimmed hint
  line, cyan `>` prompt, red error lines.
- `.claude/features/cli-tui.md` gains a "Historical: SwiftTUI"
  section documenting the decision, rationale, and reintroduction
  criteria.

### Removed
- **SwiftTUI** dependency from `macmlx-cli/Package.swift`. No code
  actually used it; the three `_*View` stubs were linker decoys.
- The `_PullDashboardView` / `_ServeDashboardView` / `_ChatTUIView`
  stub types that existed only to keep the SwiftTUI product
  referenced.
- **PulseUI** + **PulseProxy** package products from the
  `macMLX.xcodeproj` (maintainer action). Added in v0.3.4 on the
  assumption we'd drop in `PulseUI.ConsoleView`, but Pulse 5.x
  gates that view behind `#if !os(macOS)` — we wrote the Logs
  viewer natively against `LoggerMessageEntity` instead and never
  imported PulseUI from Swift. Pulse core stays (still the backing
  store for `LogManager` + the Logs tab).

### Notes
- GitHub issue #18 closed — the underlying ask (real live CLI
  dashboards) is satisfied by the CLITerm-based rendering without
  requiring SwiftTUI as the vehicle. If SwiftTUI resumes
  development AND ships Swift 6 compatibility we can revisit for
  richer full-screen dashboards.
- CLI tests: 16/16 green. `macmlx list` smoke-tested against a
  local model directory. Core tests: 90/90 still green.

---

## [0.3.4] - 2026-04-17

Logs tab (#16). A native macOS log viewer built on top of Pulse's
`LoggerStore` Core Data stack — every log line from the coordinator,
downloader, HTTP server, benchmark runner, and chat pipeline shows
up here with search + level filter.

### Added
- **Logs tab** in the sidebar (`list.bullet.rectangle` icon, between
  Benchmark and Settings). SwiftUI `Table` with columns for time,
  coloured level badge, category, and message. Search field +
  level picker in the toolbar. "Clear" button for wiping the
  on-disk store.
- `LogManager.store` is now `public nonisolated let` (was private)
  so the UI can read the backing `LoggerStore` synchronously from
  `@MainActor` without an await hop.

### Notes on PulseUI
- Originally planned to drop in `PulseUI.ConsoleView` directly; Pulse
  5.x `ConsoleView` turns out to be `#if !os(macOS)`-gated. PulseUI
  on macOS is intended for use with the standalone *Pulse for Mac*
  app (users export a `.pulse` bundle and open it there). We built
  the viewer natively against `LoggerMessageEntity` instead so the
  Logs tab works in-process with no external app required. PulseUI
  stays linked to the app target for any macOS-compatible pieces
  we might adopt in a future Pulse release.

---

## [0.3.3] - 2026-04-17

Server-side change: the OpenAI-compatible `/v1/chat/completions`
endpoint now auto-loads any locally-downloaded model on demand, so
external clients (Claude Code, Cursor, Continue, raw `curl`, anything
OpenAI-compatible) can point at `localhost:8000` and pick whichever
model they need without pre-arranging a manual load.

### Added
- **Cold-swap model loading** on `HummingbirdServer` (v0.3.3). When a
  chat completion arrives naming a model that isn't currently loaded,
  the server resolves the ID against the user's model directory,
  unloads whatever was current, loads the requested model, and
  proceeds — no observable difference to the client except the first
  request on a cold model takes longer.
- `HummingbirdServer.ModelResolver` typealias + second init that
  accepts it. Existing single-arg init still works (cold-swap off —
  back-compat with any caller that relied on the pre-v0.3.3 "only
  explicitly-loaded models answer" contract).
- Concurrency guardrail: an actor-local `loadInFlight: Task` serialises
  concurrent cold-swap requests. Two requests for the same not-yet-
  loaded model share a single load (no double disk-read); requests
  for different models queue cleanly instead of thrashing. Matches
  strategy "a — serialise + wait" from the v0.3 UX plan.
- +2 tests (`coldSwapLoadsResolvedModel`, `coldSwapReturns404WhenModelMissing`).
  Both use a foreground HTTP round-trip through a `StubInferenceEngine`
  + closure resolver, on ports 19_200 / 19_210.

### Changed
- `macmlx serve` (CLI) now wires the resolver up against
  `ModelLibraryManager.scan(settings.modelDirectory)` so a running
  serve sees every locally-downloaded model, not just the one passed
  to `--model`. `--model` still loads-at-startup for cold-start
  latency; omitting it now works (first chat completion loads on
  demand).
- `GET /v1/models` behaviour note: still returns only the loaded
  model (compatibility), but the cold-swap feature means clients can
  ask for any model by ID anyway. Future change: populate this
  endpoint from the resolver's full list. Deferred — not every
  resolver can enumerate.

### Error shape
Missing model → HTTP 404 with OpenAI-style
`{"error": {"code": "model_not_found", …}}` body.
Load failure → HTTP 500 with `load_failed`.

---

## [0.3.2] - 2026-04-17

Chat history management — the conversation-store backend that shipped
in v0.2 #9 finally has a UI. Power-user feature for people who keep
multiple ongoing threads and occasionally want to roll back mid-stream.

### Added
- **Conversation sidebar** (⌘⌃S to toggle). Collapsible left pane on
  the Chat tab lists saved conversations newest-first with title +
  relative timestamp. Single-click switches; double-click inline-
  renames; right-click menu offers Rename / Delete (with confirmation).
  Default collapsed — existing users' first impression unchanged.
- **"Rewind to here"** context menu on every chat message. Drops
  everything after the clicked message; keeps that message and every
  earlier one. User decides what to do next (often: edit the last
  kept message and resend).
- **New Chat ⌘N** inside the sidebar creates a fresh conversation
  (flushes the current one to disk first).
- `ChatViewModel` extensions: `reloadConversationList()`,
  `switchTo(_:)`, `createNew()`, `rename(_:to:)`,
  `deleteConversation(_:)`, `truncateAfter(_:)`, `currentConversationID`,
  `conversations` (sorted list), plus private `persistNow()` that
  skips empty-chat writes so the sidebar doesn't spam empty rows.
- `ChatMessageView` grows an optional `onTruncate` closure; every
  existing context-menu entry stays; `Rewind to here` with
  `arrow.uturn.backward` SF Symbol.
- `ConversationSidebar.swift` — standalone view. Inline-rename via
  `TextField` state; delete via `confirmationDialog`; empty-state
  via `ContentUnavailableView`.

### Changed
- Chat layout is now two columns (sidebar + main) with the existing
  Parameters Inspector as an optional third. Main column stays
  flush-left when the sidebar is collapsed — no layout shift for
  users who never open it. `HStack` + animation rather than a nested
  `NavigationSplitView` to avoid double disclosure chevrons under
  macOS.
- `ChatViewModel.clearHistory()` is now a one-line alias for
  `createNew()` (was the same thing minus sidebar refresh).
- `persist()` now fires `reloadConversationList()` after each save
  so `updatedAt` bumps re-sort the sidebar in real time.

### Notes
- No unit tests added for the new view-model methods — the app target
  doesn't have a test bundle set up, and the VM methods are thin
  wrappers over well-tested `ConversationStore` primitives
  (6 tests in `ConversationStoreTests` already cover save / list /
  delete / corrupt-file tolerance / ordering). Adding an app-side
  test bundle is a separate chore-commit candidate.

---

## [0.3.1] - 2026-04-17

Patch release — five UX fixes surfaced during v0.3 bring-up use, plus
a CLI segfault fix that would have hit any `macmlx list` user on a
non-empty model store.

### Fixed
- **`macmlx list` segfault** on any non-empty local model store
  (`%s` + Swift `String` UB in the printf-based table formatter).
  Replaced with Swift-native `padding(toLength:…)` helpers. `list`
  exit code now 0; `list --json` already worked. (`1d68a94`)
- **Chat "No model loaded" banner flicker** during generation.
  `EngineStatus.isLoaded` now returns `true` for both `.ready` and
  `.generating` — a model generating *is* loaded from the UI's
  perspective. Fixes the banner flashing on every send → first-token
  window. Test updated to reflect the correct behaviour.
- **Assistant-message Markdown renderer was collapsing paragraphs.**
  `AttributedString(markdown:)` with `interpretedSyntax: .full` consumed
  block-level markers AND the `\n\n` paragraph separators, and SwiftUI's
  `Text(AttributedString)` flattened the result into a single run.
  Switched to `.inlineOnlyPreservingWhitespace` — paragraph breaks
  preserved, inline bold/italic/code/links still highlighted, block
  markers pass through as literal text (better than losing them).
- **Manually-copied models not appearing in the Models tab** until the
  user toggled the directory in Settings. Models view now auto-rescans
  when `currentSettings.modelDirectory` changes, and the empty-state
  spells out the actual scanned path so users can tell immediately
  whether the app is looking where they expect.

### Changed
- **Max tokens control in Parameters Inspector** now a `TextField`
  with `format: .number` (direct entry, clamped to 128–32768) plus
  a side Stepper for ±128 nudges. Pre-v0.3.1 Stepper-only took ~112
  clicks to go from 128 to 16384.
- **Chat toolbar model selector is finally functional.** Previously a
  `.constant`-bound Picker that only displayed the loaded model. Now
  a Menu that lists local models, checkmarks the loaded one, and
  loads on tap. Disabled mid-generation to prevent mid-stream swaps;
  shows a ProgressView while load is in flight. Refresh action in the
  menu re-scans the model directory on demand.
- **Release workflow hardening** — appcast push now rebases against
  fresh `origin/main` + retries up to 3 times with backoff, and is
  `continue-on-error: true` so a push race cannot block the DMG from
  shipping as a GitHub Release. `Create GitHub Release` step is
  `if: always()`. Caught by the v0.3.0 publish attempt (DMG built +
  signed but never released; recovered by re-tagging on the fix
  commit). (`6d45083`)

---

## [0.3.0] - 2026-04-17

v0.3 shipped the **local benchmark feature**, a sweep of
cross-cutting defects flagged by an independent code review of the
v0.1+v0.2 surface, a second pass on CLI/engine parity with the GUI,
the VLM (#23) implementation plan for v0.4, and a release-pipeline
hardening that fixes the race this very tag tripped over on its
first publish attempt.

### Added
- **Benchmark tab** (⌥⌘ sidebar) — local benchmark runner with config (model / prompt tokens / gen tokens / runs / notes), last-result readout (prefill + generation TPS, TTFT, peak memory, load time), history list with delete + clear, `Share to Community` (pre-fills a GitHub issue via `benchmark_submission.yml`), `Copy as JSON`. (#22, `88545ad` / `e3cf815` / `e155a7a`)
- `MacMLXCore/Util/DataRoot.swift` — single source of truth for `~/.mac-mlx/` paths under App Sandbox (replaced 5 inline copies of the `NSHomeDirectoryForUser` dance).
- `MacMLXCore/Managers/BenchmarkStore.swift` — actor persisting results to `~/.mac-mlx/benchmarks/{uuid}.json`.
- `MacMLXCore/Managers/BenchmarkRunner.swift` — measurement actor (warm-up + N measured runs + median aggregation, peak RSS via Mach `task_info`).
- `MacMLXCore/Util/HardwareInfo.swift` — chip / memory / macOS version via `sysctlbyname`.
- `MemoryProbe` gained `residentMemoryBytes()` + `residentMemoryGB()` (used by benchmark sampler **and** `HummingbirdServer`'s `/v1/status`, which now reports real RSS instead of 0).
- **Simplified Chinese README** (`README.zh-CN.md`) with bilingual switcher header on both files.
- `.github/ISSUE_TEMPLATE/benchmark_submission.yml` — target template for the app's Share-to-Community link.
- `MacMLXCore/Util/JSONCoding.swift` — shared `precisionEncoder()` (`.secondsSince1970`) + `tolerantDecoder()` that accepts both legacy ISO-8601 and new Double-seconds date shapes. Enables sub-second ordering for rapid-save scenarios without breaking v0.2 users' saved conversations.
- `.omc/plans/v0.3-vlm-plan.md` — full research + implementation blueprint for VLM support (#23). Finding: `MLXVLM` already ships in our `mlx-swift-lm` dependency with 16 supported VLM architectures. 7-step build plan targeting v0.4.0.

### Changed
- **SettingsManager no longer writes to the sandbox container** (CRITICAL). Pre-v0.3 `SettingsManager.init()` used `FileManager.default.homeDirectoryForCurrentUser` → `~/Library/Containers/<bundle-id>/Data/…`, so the GUI's `settings.json` lived inside the container while the CLI (and `Settings.default.modelDirectory`) used real `~/.mac-mlx/`. GUI and CLI were quietly disagreeing. Routed through `DataRoot.macMLX`. (`9764628`)
- **CLI honours the user's HF endpoint mirror** (CRITICAL). `macmlx pull` was hitting `huggingface.co` even when the GUI had the user on `https://hf-mirror.com` — #21 only ever wired the GUI side. `CLIContext.bootstrap()` now calls `downloader.setBaseURL(_:)`. (`9764628`)
- **Parameters Inspector overrides auto-load on model load** (CRITICAL). Pre-v0.3 `loadForModel(_:)` only ran from the Inspector's `.onAppear`; users who chatted without opening the Inspector saw persisted per-model temperature/top_p/system-prompt ignored. `EngineCoordinator` gained an `onModelLoaded` callback, `AppState` wires it to `parameters.loadForModel`. (`9764628`)
- **Background URLSession identifier is process-scoped**. Suffixed with `.app` or `.cli` based on `Bundle.main.bundlePath.hasSuffix(".app")` so GUI + CLI don't fight for the same identifier when both run. (`9764628`)
- **`PeakMemorySampler.stopAndCollect()` is now deterministic** — stores the Task handle, cancels, and awaits its value. Pre-v0.3 the sampling loop could run for ~50ms after stop returned, holding `self` until the next tick. (`9764628`)
- **`EngineCoordinator` exposes `engineVersion`** synchronously on the @MainActor (refreshed on init + after every `switchTo(_:)`). Lets the benchmark view model attach the real engine version to the result without awaiting the engine actor. (`e3cf815`)
- **TUI deferral comments** now point at [#18](https://github.com/magicnight/Mac-MLX/issues/18) (upstream SwiftTUI Swift 6 blocker) instead of stale `// TODO: v0.2`.
- **CLI `macmlx run` / `macmlx serve` now honour `Settings.preferredEngine`** via a new `CLIContext.makeEngine()` helper. Previously both hard-coded `MLXSwiftEngine()` — CLI and GUI disagreed silently on engine choice.
- **CLI `macmlx run` layers explicit flags over persisted per-model `ModelParameters`** via `CLIContext.resolveParameters(for:…)`. A user who set `temperature=0.3` for `Qwen3-8B-4bit` in the GUI Parameters Inspector now sees that value in `macmlx run Qwen3-8B-4bit` unless they pass `--temperature` explicitly. `--temperature`, `--max-tokens`, and `--system` are now `Optional` so "unset" is distinguishable from the old compile-time defaults.
- **CLI `macmlx list` empty-state displays the real configured model directory** (via `ctx.settings.modelDirectory`), not a hard-coded `~/models` guess. Moved-directory users no longer get wrong instructions.
- **ConversationStore date precision** — encoder switched from `.iso8601` (whole seconds only) to `JSONCoding.precisionEncoder()` (`.secondsSince1970` Double); decoder accepts both for backward compatibility. Rapid autosaves during active chat now have deterministic sort order in `list()`.
- **Release pipeline hardening** (`.github/workflows/release.yml`) — appcast push now rebases + retries (main advances during the 15-20 min Xcode archive step), and is `continue-on-error` so a push race doesn't block the DMG from landing as a GitHub Release. A race here took out the first v0.3.0 publish attempt (DMG built + signed but no Release artifact created); fix lets the job proceed to `Create GitHub Release` regardless.
- `.gitignore` now covers Xcode 16's `xcshareddata/swiftpm/` editor state (was a persistent untracked-file source for every developer).

### Fixed
- **Missing test coverage for v0.2 stores** — `ConversationStoreTests` + `ModelParametersStoreTests` (+12 tests total) cover save/load round-trip, sort ordering, delete, corrupt-file tolerance, empty store, and the slash-in-model-ID filesystem-safety edge case. Top-level test functions wrapped in `@Suite` structs so identical names across store test files don't collide.
- Miscellaneous stale `// TODO: v0.2` markers that were never resolved: `ModelLibraryManager.parameterCount/architecture` now marked "v0.3+ requires config.json parser", `MLXSwiftEngine.toolCall` note cleaned, `PSCommandTests` phantom v0.2 integration-test TODO dropped.

---

## [0.2.0] - 2026-04-17

v0.2 focused on **download and chat polish**. Subprocess engines
(SwiftLM, Python MLX) deferred to v0.3 pending App Sandbox policy
review.

### Added
- **Download: real per-chunk progress + UI progress bars.** `DownloadProgress` reports `currentFileBytesDownloaded`, `currentFileTotalBytes`, `completedFiles`, `totalFiles`. `HFModelRow` renders a determinate progress bar for the current file plus a file-count counter. (`902b25e`)
- **Download: speed (MB/s) + ETA** on `DownloadProgress` via `SpeedSampler` (EMA over URLSession didWriteData callbacks, NSLock-protected). Row shows `"12.5 MB/s · 2m 13s"`. (#7, `b02d11f`)
- **Download: Cancel button** in `HFModelRow` during in-flight downloads, replacing the Download icon. `ModelLibraryViewModel` tracks `downloadTasks: [String: Task<Void, Never>]` and cleans up partial directories on cancel. (#5, `8276ada`)
- **Download: resumeData persistence across cancel/restart.** Cancel captures `URLError.downloadTaskResumeData` and persists to `~/.mac-mlx/downloads/{encoded-modelID}/{current-file.txt, resume.dat}`. Next download for the same model skips completed files and resumes the interrupted file via `URLSession.download(resumeFrom:)`. (#6, `78f7769`)
- **Download: background URLSession** — transfers survive App Nap and full app quits. New `DownloadSessionRouter` (session-level delegate) + `withCheckedThrowingContinuation` + `withTaskCancellationHandler` bridge delegate callbacks to async/await. Session identifier `com.magicnight.macmlx.downloader`. (#8, `d4a9aae`)
- **Download: configurable HF endpoint for mirrors** (`https://hf-mirror.com` etc. for restricted regions). Settings → Downloads section exposes the endpoint TextField; `HFDownloader.setBaseURL(_:)` hot-swaps for in-flight downloads. (#21, `fc746f0`)
- **Chat: conversation persistence** to `~/.mac-mlx/conversations/{uuid}.json` via `ConversationStore` actor. Auto-save on every message; load-latest on launch. Sidebar UI for multiple conversations deferred. (#9, `2324f0f`)
- **Chat: Parameters Inspector panel** (⌘⌥I) — right-side SwiftUI inspector for temperature, topP, maxTokens, systemPrompt per model. Persists to `~/.mac-mlx/model-params/{model-id}.json` via `ModelParametersStore` + debounced `ParametersViewModel`. (#15, `1e8e5ba`)
- **Chat: Markdown rendering for assistant messages** via `AttributedString(markdown:options: .init(interpretedSyntax: .full, failurePolicy: .returnPartiallyParsedIfPossible))` — supports block-level markdown during streaming. (#10, `c746f2a`)
- **Chat: message editing + regeneration + delete** via right-click context menu on each message. `EditMessageSheet` for user messages; `regenerate(from:)` for assistant messages. Shared private `generate()` helper between send and regenerate. (#11, `301fb3c`)
- **Settings: Install Guide links** on the deferred engines in the engine picker, pointing at SwiftLM and mlx-lm install docs. (#14, `21361b0`)

### Changed
- **Downloader progress is now honest** — replaced the misleading aggregate-bytes bar with per-file bar + file-count counter. The HF manifest doesn't report LFS sizes, so the old aggregate would jump 0 → 100% mid-download. (`8521cb3`)
- **Default model directory is `~/.mac-mlx/models` under real user home**, not the sandbox container. `Settings.default` uses `NSHomeDirectoryForUser(NSUserName())` to bypass the sandbox redirect; App Sandbox's dotfile exemption makes this directory writable without `user-selected.read-write` entitlements or security-scoped bookmarks. (`df45bda`)
- **Chat view model hoisted to `AppState`** — the streaming Task now survives sidebar tab switches instead of being torn down with the view. (#1, `e834239`)
- **Single-instance enforcement** on app launch via `NSRunningApplication.runningApplications(withBundleIdentifier:)` — a second launch activates the existing window and exits. (#2, `e834239`)
- **Onboarding: removed LM Studio / Ollama directory detection** from the model directory step. macMLX is MLX-ecosystem only; surfacing unrelated tools' paths created confusion. (#3, `e834239`)
- **Menu bar popover: Quit button** (⌘Q). (#17, `e834239`)

### Fixed
- Various Swift 6 strict-concurrency warnings in the Chat and Settings surfaces.

---

## [0.1.0] - 2026-04-17

Initial release. Native macOS LLM inference desktop app for Apple
Silicon, built on mlx-swift-lm.

### Added
- **Stage 1 bootstrap**: `MacMLXCore` SPM library (mlx-swift-lm@3.31.3, hummingbird@2.22.0), `macmlx-cli` SPM executable (swift-argument-parser@1.7.1, SwiftTUI revision-pinned), `macMLX` SwiftUI Xcode project (Bundle ID `com.chaosdevops.macMLX`, macOS 14.0+, Swift 6, LSUIElement=YES). GitHub Actions CI green.
- **Stage 2 core types**: `InferenceEngine` actor protocol, `EngineID`, `EngineStatus`, `LocalModel` (with `ModelFormat` heuristic), `HFModel`, `BenchmarkResult` (+ `SystemInfo`), `GenerateRequest` (with `ChatMessage`, `MessageRole`, `GenerationParameters`), `GenerateChunk` (with `FinishReason`, `TokenUsage`), `EngineError`, `InferenceServiceError`, `MemoryProbe`. All public, all `Sendable`, 29 Swift Testing tests passing.
- **Stage 3 core modules**: `MLXSwiftEngine` (wraps mlx-swift-lm 3.31.3 + MLXLMCommon + swift-transformers 1.3.x), `ModelLibraryManager` + `HFDownloader` (Foundation-only, filesystem scan + HF Hub REST + multi-file URLSession download), `Settings` + `SettingsManager` (JSON persistence at `~/.mac-mlx/settings.json` with corrupt-file preservation), `LogManager` (Pulse 5.1.4 wrapper), `HummingbirdServer` (Hummingbird 2.22.0 actor, OpenAI-compatible routes + port retry + SSE streaming). 60 Swift Testing tests passing.
- **Stage 4 SwiftUI surfaces**: `AppState` + `EngineCoordinator` (`@Observable @MainActor`), `macMLXApp` + `MainWindowView` (NavigationSplitView with sidebar status footer), `MenuBarManager` + `MenuBarPopoverView` + `AppDelegate` (NSStatusItem with engine status), 5-step `OnboardingWindow`, `ModelLibraryView` (Local + Hugging Face tabs), streaming `ChatView`, `SettingsView`.
- **Stage 5 CLI + TUI**: `macmlx` binary with 6 subcommands — `serve` (OpenAI-compatible HTTP server, PIDFile coordination, SIGINT/SIGTERM handling), `pull` (HF Hub model download), `run` (single-shot, interactive stdin REPL, and non-TTY stdin loop modes), `list` (local model table + `--json`), `ps` (running serve status + `--json`), `stop` (SIGTERM via PIDFile + poll). Shared infrastructure: `CLIContext`, `PIDFile`, `TTYDetect`. SwiftTUI linked; full TUI dashboards deferred.
- **Stage 6 distribution scaffolding**: `appcast.xml` template + `scripts/build.sh` + `scripts/package-dmg.sh` + `scripts/ExportOptions.plist` + `scripts/update_appcast.py` (Sparkle EdDSA signature injection) + rewritten `.github/workflows/release.yml` (Xcode 16.4, MARKETING_VERSION injection, Sparkle sign + appcast commit + GitHub Release creation).

### Changed
- `CITATION.cff`: license MIT → Apache-2.0; references list expanded from 4 entries to 17, in sync with `CITATIONS.bib`.
- `.gitignore`: fixed `xcuserdata` pattern to recurse via `**/xcuserdata/`; added OMC runtime-state ignores (plans + project-memory remain tracked).
- `.github/workflows/ci.yml`: rewrote to test the actual SPM packages on `macos-15`; deferred Python backend, SwiftLint, signing to later stages.
