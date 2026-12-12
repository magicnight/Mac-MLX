# Memory: a fit check before loading, and a ceiling on MLX's buffer cache

Date: 2026-12-12. Status: waiting for approval.

## Why

An audit of how macMLX accounts for memory found two gaps that can be closed
without guessing at per-architecture numbers.

1. **Nothing compares a model with the machine before loading it.** The model
   pool charges a model its weight files' bytes against a budget (half of
   physical memory by default), evicts other models to make room, and then
   loads the model whether or not it fits: `evict(toFit:)` clamps a negative
   target to zero and the load goes ahead. `macmlx run`, `macmlx serve`, the
   MCP bridge and the server's own cold swap call `engine.load` with no pool
   and no check at all. A model larger than the machine loads into swap until
   the system stalls or kills the process, with no message.

2. **MLX's buffer cache has no ceiling of ours.** MLX keeps freed buffers for
   reuse and trims them only past its cache limit. We never set that limit,
   so it is MLX's default: `min(1.5 × recommended working set, 0.95 × memory)`
   (`backend/metal/allocator.cpp` at the pinned mlx-swift 0.33.1), which on
   this 128 GB machine is no ceiling in practice. mlx-swift-lm 3.33.0 clears
   the cache after every prefill chunk and every 256 tokens of plain
   decoding. Speculative and batched decoding never clear it, and we clear it
   only when a model is replaced or unloaded (`EngineMemory`). Apple's own
   `MLXFoundationModels` in the same package sets 256 MB.

Out of scope, and why:

- **Counting runtime memory against the pool budget** (KV cache, prefill
  activations, image prefill). It needs per-architecture estimates, which is
  where other projects have been wrong by 4× to 10×. The 88 GB last-turn
  image on Gemma 4 31B belongs here and is not addressed.
- **The pool for the CLI.** `macmlx serve` keeps one engine.
- **Embedders, rerankers and audio models.** They are small next to the chat
  model and go through their own residency.

## Part 1: fit check

### Approaches

A. **Refuse above a ratio, no override.** Simple, but a user with a machine
   that copes (fast SSD, nothing else running) has no way through, and the
   weight files' size is only a proxy for the loaded size.

B. **Warn only.** Never blocks, so the case that is certain to fail (weights
   larger than memory) still fails the slow way.

C. **Two thresholds: refuse what cannot fit, warn about what is tight.**
   Picked.

### Design (C)

A pure function in Core, `MemoryFit.assess(weightBytes:physicalBytes:)`,
returns one of:

- `fits`
- `tight`: weights above 70% of physical memory. The model loads, but
  leaves little for the KV cache and the rest of the system.
- `doesNotFit`: weights above 90% of physical memory.

The two ratios are constants in one place. They are my choice, not measured:
70% is where a 4-bit 27B model on a 24 GB machine starts to matter, 90%
leaves the system its minimum. Weight bytes are what the pool already uses:
`LocalModel.sizeBytes`, or the sum of the `.safetensors` files.

Where it is enforced:

- **`MLXSwiftEngine.load`** throws a new
  `EngineError.modelTooLargeForMemory(model:weightBytes:physicalBytes:)` on
  `doesNotFit`, before it touches MLX. This is the one place every path goes
  through: the GUI's pool, the server's cold swap, `macmlx run`, `macmlx
  serve`, the MCP bridge. The message gives both sizes in GB and names the
  setting below.
- **Server**: the error surfaces through the existing load-failure mapping
  (`ModelSwapError.loadFailed` → 500 with the message; Anthropic and
  Responses shapes likewise). No new status code.
- **GUI**: on `tight`, the load asks for confirmation once per model per
  launch, stating both sizes. On `doesNotFit` it shows the error.
- **CLI**: `tight` prints a one-line warning to stderr and continues.

Override: a setting `allowOversizedModels` (default false) in
`~/.mac-mlx/settings.json`, shown in Settings next to the pool budget, and
`--allow-oversized` on `macmlx run` and `macmlx serve`. With it on,
`doesNotFit` is treated as `tight`.

The check looks at physical memory only, not at what is free right now and
not at other resident models. Free memory moves too much to refuse on, and
the pool already evicts to its budget.

### Tests

- `MemoryFit`: the three outcomes at the boundaries, zero and unknown sizes
  (unknown physical memory or zero weight bytes → `fits`, never a false
  refusal).
- Engine: a fixture directory whose safetensors sizes exceed an injected
  physical-memory figure fails with the new error and never reaches the
  loader; with the override it proceeds to the loader.
- Server: a cold swap to an oversized model returns the mapped error on all
  three surfaces.
- App: the view model asks for confirmation on `tight` and does not ask twice.

## Part 2: buffer cache ceiling

### Measure first

The right number is not known. Before choosing it I measure, on this machine
with local checkpoints (Gemma 4 E4B 8-bit, Qwen 3.6 27B 4-bit), through the
gated real-model path:

- peak memory, cache size after each turn, and tokens per second
- for plain decoding, speculative decoding and the batch path
- over a short prompt, a long prefill (about 30k tokens) and a multi-turn
  conversation
- with the limit unset and at 256 MB, 1 GB and 4 GB

The measurement harness is a gated test that writes a table; it stays in the
repo so the numbers can be redone when mlx-swift-lm changes its clearing.

### Then

Set the limit once, when the first engine is created, in `EngineMemory`. The
value is a constant chosen from the table: the smallest one that costs less
than about 2% in tokens per second on plain decoding. If the measurement
shows no setting that helps (the upstream clearing already keeps the cache
small on the paths we use), nothing is set and the PR is the harness and the
table alone.

Speculative and batched runs, which upstream never clears, get the same
periodic clear upstream applies to plain decoding only if the table shows
their cache growing without bound. That would be a second decision, brought
back with the numbers.

No user setting for the limit in this round.

## Delivery

Two pull requests: Part 1, then Part 2. Part 2's value is decided with the
measured table in hand, before any limit is set.

## Open choices for review

1. The 70% and 90% thresholds.
2. Whether `doesNotFit` should refuse by default (as proposed) or only warn.
3. Whether the override belongs in Settings, or is better left as a
   CLI flag and a settings.json key with no UI.
