# Changing a LoRA adapter while a reply is running — design

Status: approved on 2027-01-01 and implemented. Scope: `MLXSwiftEngine`, its batched path, and the app's setup after a model load. "Why" was written from reading the code. Tests then reproduced the changed replies (single and batched), the mixed prompt-cache entry and the batching with an adapter on; a crash was not seen.

## Why

An engine holds one copy of a model, and an adapter is a change to that copy's layers. `applyAdapter` makes the change inside `container.perform`. That keeps it apart from the setup of a generation, but tokens are decoded outside it, so nothing stops a change while another reply is being decoded.

It can happen in four ways:

1. **Switching models in the app.** Switching back to a model in memory applies its pinned adapter again, even when it is already on. An API reply running on that model is affected.
2. **Sending a chat message.** Chat names the pinned adapter in every request. If the model has none on, because an API request took it off, the message puts it back while an API reply may be running.
3. **An API request with `adapters`** while batched replies run. Batched replies do not take the server's generation lock, so the lock does not keep the two apart.
4. **Two requests starting together.** A request settles its adapter first and then waits for its prompt to be prepared. Another request can change the adapter in between.

What follows from it:

- The rest of the reply comes from other weights. The layers are also replaced while another thread may be reading them, which could crash.
- **The prompt cache can keep the damage.** A reply that began without an adapter is stored under the base model's key. If an adapter arrived halfway, the stored state is a mix, and later base-model requests reuse it, from the SSD too.

Related problems in the same code:

- Taking an adapter off reloads the model. A running reply keeps the old copy, so its text is right, but two copies of the model are in memory until it ends.
- `loadedAdapterID` can name the wrong adapter when two applies overlap, or when an apply finishes after the model was reloaded.
- A batched request does not check the adapter. With a pinned adapter on, an API request that names none gets the adapter's output if it is batched, and the base model's if it is not.

## Approaches considered

**A. A reply keeps its adapter until it ends; a request that needs another one waits.** (Picked.) Replies with the same adapter still run side by side.

**B. Change at once and stop the running reply.** The new request starts sooner, but an API client gets a cut-off reply because of something done in the app.

**C. A second copy of the model for the second adapter.** Nobody waits, but memory use doubles, which rules it out for the large models this app is for.

**D. Run one reply at a time per engine.** The simplest lock, but it gives up batching and chat alongside the API when the adapter is the same, which is the usual case.

## Design

1. **A gate in the engine.** A new type, `AdapterGate`, counts the replies running on the current adapter and keeps a first-come, first-served queue.
   - A request whose adapter is already on joins the running replies, unless someone is queued. Then it queues too, so a steady stream of requests cannot hold up a change forever.
   - A request that needs another adapter waits until no reply is running, makes the change alone, and then counts as a running reply itself.
   - Cancelling a waiting request (Stop, a client that disconnects, the stall timeout) removes it from the queue.

2. **What a reply holds.** From before its adapter is settled until `runGeneration` returns, on every path: text, vision, speculative. The container and the adapter's name are read once, under the gate, and the prompt-cache decision uses that name. After a wait the engine checks again that a model is loaded.

3. **Reloads go through the gate too**, when a request needs an adapter taken off or replaced. Two copies are then no longer in memory at once for this reason. The model stays `loadedModel` during such a reload, so a request that arrives meanwhile queues instead of failing with "no model loaded", and the server does not load the model a second time.

4. **Batched replies.** A request is batched only if no adapter is on and nobody is queued; otherwise it takes the single path, which goes through the gate. The batch loop counts as one running reply until it ends.

5. **Switching models never waits.** The step after a load becomes a head start: if the pinned adapter is already on, or the model is busy, it does nothing. The next chat message names the adapter and puts it on through the gate. An adapter that fails to apply is then reported in the chat, as it is today when that happens on a message.

6. **The name follows the weights.** Applies can no longer overlap. An apply that finishes after the model was unloaded or reloaded does not record its adapter.

Unloading a model, and the server's own model swap, do not wait for the gate. A running reply keeps its own copy, as today.

## Behaviour changes to expect

- **A chat message can wait for an API reply on the same model, and the other way round, when their adapters differ.** The chat shows its usual waiting state and Stop works. Without adapters nothing changes.
- **An API request that waits longer than the stall timeout (120 s by default) fails with the existing "Generation stalled" error.** Today it would run beside the chat on a second copy of the model. I would keep the timeout: a waiting request holds the server's generation lock, so the other unbatched API requests wait behind it.
- API requests that name no adapter are not batched while one is on. The first one takes it off, and batching is possible again.
- Editing an adapter's files and switching models no longer picks up the edit. Unloading and loading the model does.

## Out of scope

- **Taking an adapter off without reloading.** Possible since the last fix, and it would make switching between chat with an adapter and API requests without one much faster. An adapter file can also hold weights for the base model, which only a reload restores, so it needs its own look.
- Cleaning up prompt-cache entries already stored with mixed weights. They cannot be told apart from good ones; "Clear All KV Caches" in Settings removes them.
- A speculative reply that was cancelled can finish its last round after the engine counts it as over, as its comment says. Its output goes nowhere, but that round could still overlap a change.

## Tests

The first four fail on the code before this change. They run on a tiny random checkpoint through the engine's real load.

1. Apply an adapter while a reply runs on the tiny test model: the reply matches one that ran alone.
2. The same, then a base-model request: it gets no prompt-cache entry with mixed weights.
3. A request that names an adapter while a batch runs: the batched replies match ones that ran alone.
4. A batch-eligible request while an adapter is on is not batched.
5. What the app does after switching to a busy model: the apply returns without touching the adapter, and the next message puts it on. Tested on the engine, where the rule lives.
6. The gate by itself: same adapter side by side, order of the queue, cancelling while queued, a failed change lets the next one in, an unload while queued.

Then the full local CI, and a run with a real model and a real adapter if you have one I can use. Without one, that part stays unverified.
