# kv_bits with the prompt cache — design

Status: draft for approval, 2026-12-05. Scope: MacMLXCore engine and prompt cache, single-stream LLM path. Pinned upstream: mlx-swift-lm 3.33.0 (ca661dc).

## Why

A request with `kv_bits` (KV-cache quantization) never touches the prompt cache: `MLXSwiftEngine.shouldBypassPromptCache(kvBits:adapterID:)` returns true for it, so it neither reads an entry nor stores one, hot tier or SSD tier. An agent client that sends `kv_bits` on every turn therefore prefills its whole history on every turn, which is exactly the workload the prompt cache exists for. The README lists this as in progress ("today a request with `kv_bits` bypasses the prompt cache").

The bypass was put there so a `QuantizedKVCache` would never be stored and later handed to a plain request. That concern is real (with `kv_bits` nil and no `maxKVSize`, 3.33.0 validates nothing and generates on whatever cache it is given), but the bypass is wider than it needs to be.

## What 3.33.0 does with kv_bits (facts the design rests on)

- Quantization does not change cache objects in place. `TokenIterator` keeps the array in its own `KVCacheStorage` and, after prefill and after each decode step, replaces `KVCacheSimple` elements with new `QuantizedKVCache` objects (`maybeAffineQuantizeKVCache` → `toQuantized`). The replaced `KVCacheSimple` objects are left as they were at the moment of conversion. The iterator's array is not public (`TokenIterator.cache` is internal, `KVCacheStorage` is package-level), so the quantized caches cannot be read back after a generation.
- In 3.33.0 a fresh `kv_bits` run prefills the whole prompt at full precision into `KVCacheSimple` and converts after prefill (or once `offset > quantizedKVStart`). Two models are the exception: FalconH1 and LFM2 allocate `QuantizedKVCache` layers up front when `kvBits` is set (see change 2a). Eager quantization from token 0 (#704, #858) is on mlx-swift-lm main only.
- Only `KVCacheSimple` layers convert. `RotatingKVCache`, `MambaCache`/`ArraysCache` and unknown types stay as they are, so on hybrid and sliding-window models the converted and the unconverted layers end at different offsets.
- The engine's `workingCache` is the array it passed in. After a quantized generation its `KVCacheSimple` layers therefore hold the full-precision K/V of the tokens processed before conversion, and nothing after.
- A `QuantizedKVCache` can be copied, trimmed exactly at any length and serialized, but none of that is needed below.

## Approaches considered

**A. Entries stay full precision; kv_bits requests read and write them.** (Picked.)
- Read: a `kv_bits` request looks up the prompt cache like a plain one. The hit is a full-precision prefix. The iterator prefills the suffix at full precision on top of it and converts after prefill, which is what a fresh 3.33.0 `kv_bits` run does over the whole prompt. So a hit and a cold run compute the same thing, up to prefill chunking, the same property the plain path's tests hold.
- Write: after the generation, the `KVCacheSimple` layers in `workingCache` are a full-precision snapshot of the tokens processed before conversion, all at one offset P. Layers of other kinds kept growing to the end of the turn. Each of those is rewound to P when it can be rewound exactly (`n <= maxTrimCount`: a `RotatingKVCache` before its window wraps), and the array is then stored under the first P tokens of prompt + output, as an ordinary entry. When a layer cannot be rewound exactly (a `MambaCache`, a sliding window that has wrapped), the turn entry is not stored; the history-boundary snapshot, which such models already take through a separate unquantized prefill, is still taken.
- Revision (2026-12-06, after the first real-weights run): the first draft stored nothing whenever a layer had grown past P. On Gemma 4 and Mellum 2, whose sliding-window layers never convert, a `kv_bits` turn then stored nothing at all while a plain turn reused every previous turn. Rewinding the grown layers keeps them on par.
- No quantized cache is ever stored, so plain and `kv_bits` requests share every entry, the key does not change, and the SSD format does not change.
- Cost: the hot tier holds full-precision snapshots for `kv_bits` traffic, inside the same byte budget as everything else. `kv_bits` still saves memory during generation, which is what it is for.

**B. Store quantized entries, keyed by representation (bits, group size, start).** Rejected for now. It needs the iterator's converted caches, which 3.33.0 does not expose: we would have to drive the iterator ourselves or patch upstream. It splits the cache by representation, so a plain turn and a `kv_bits` turn of one conversation cannot share entries. And in 3.33.0 a hit on a quantized prefix is not numerically a cold run (the suffix would attend to quantized history while a cold run attends at full precision), which breaks the hit-equals-cold property the tests rely on. It becomes the right design after we move past #704, where a cold run with start 0 also prefills into a quantized cache from token 0; see Later.

**C. Read only.** `kv_bits` requests read plain entries but never write. Simplest, exact, but a client that always sends `kv_bits` never fills the cache, which is the case this work is for.

## Changes

1. `shouldBypassPromptCache` no longer takes `kvBits`; adapters still bypass (the store is keyed by base model id). The custom pipeline, which ignores `kv_bits`, stops losing the cache as a side effect (today the bypass keys on `kv_bits` alone; `FullPathVLMEngineTests` pins that and will be updated).
2. After a stock-path generation with `kv_bits`, the engine decides what to store from the layer offsets of `workingCache`: the `KVCacheSimple` layers at one common offset P > 0, and every other layer at P or exactly rewindable to it ⇒ rewind those and store under `(prompt + output)[0..<P]`; otherwise ⇒ store no turn entry. A `CacheList` reports offset 0, so the check reads its leaves, as `cacheNeedsHistorySnapshot` already does. The rule checks every layer before it rewinds any, and lives in one function so it can be tested without a model.
2a. The engine allocates a cold cache with the KV-quantization fields removed (`kvBits`, `kvScheme`; capacity kept) and still hands the iterator the request's parameters, which quantize after prefill. Revision (2026-12-06, independent review): in 3.33.0, FalconH1 and LFM2 build `QuantizedKVCache` layers up front when `kvBits` is set, so their history-boundary snapshot would have stored quantized layers that a plain request could later be served from. With this, every model leaves full-precision layers behind; FalconH1 and LFM2 then prefill at full precision and quantize after, like the rest.
3. Before any store, the turn entry and the history-boundary snapshot alike, a guard rejects an array that contains a `QuantizedKVCache` (or any `QuantizedKVCacheProtocol` / `TurboQuantKVCache` leaf). With the rule above this never fires; it is there so a later upstream change (eager quantization, a public iterator cache) cannot leak a quantized entry into a plain request without a test failing.
4. The history-boundary snapshot path is enabled for `kv_bits` requests (today it is off because the whole cache is bypassed). It already prefills without a quantization plan.
5. Stale comments are corrected (the one at ~2104 says the iterator mutates the cache in place).
6. CHANGELOG and README: `kv_bits` requests reuse and fill the prompt cache; entries are stored at full precision.

Unchanged: the speculative and VLM paths (they never use the prompt cache), batching (`kv_bits` stays unbatchable), adapters, the SSD format and its version stamps, `kv_bits` clamping.

## Tests (written first, each failing before the change)

- Pure: the store rule (common offset ⇒ key length P; mixed offsets ⇒ nothing; `CacheList` children; nothing converted ⇒ full key; a sliding-window layer that can rewind is rewound to P, one that cannot store nothing, and nothing is rewound then), and the quantized-leaf guard.
- `shouldBypassPromptCache` truth table without `kvBits`.
- Engine, gated E2E on a real checkpoint (Qwen3 4-bit or one of the local ones), modelled on `PromptCacheIncrementalPrefillE2ETests`:
  - a growing conversation with `kv_bits: 4` reuses its prefix (cached tokens > 0) and produces the same tokens as the same turn run cold with `kv_bits: 4`;
  - a plain turn after a `kv_bits` turn hits an entry the `kv_bits` turn stored, and produces the same tokens as cold;
  - with `quantized_kv_start` larger than the prompt, the stored key length follows the conversion point;
  - on Gemma 4 (sliding-window layers), `kv_bits` turns reuse the cache turn after turn as plain turns do; Qwen 3.5 reuses nothing on a conversation this short whether or not `kv_bits` is set, so it is not the model for this check.
- Mutation check: reintroducing the old bypass, or storing at the wrong P, fails a test.

## Out of scope

- Quantized entries (approach B), until the eager-quantization work (#704, #858) is in a release we pin.
- Batching with `kv_bits`; `kv_bits` on the speculative and VLM paths' cache use.
- GPT-OSS with `kv_bits` drops attention sinks in 3.33.0 (fixed on main by #794); not this change.

## Later

When we move to an mlx-swift-lm release with #704/#858, a cold `kv_bits` run with start 0 prefills quantized from token 0, so a full-precision hit is no longer the same computation. Revisit then: either key entries by representation (B) or accept the difference with a measured bound. The quantized-leaf guard and the hit-equals-cold E2E test are what will flag it.
