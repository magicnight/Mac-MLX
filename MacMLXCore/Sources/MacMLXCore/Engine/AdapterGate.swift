// Copyright © 2026 macMLX. English comments only.

import Foundation
import os

/// Keeps a LoRA adapter on its model for as long as a reply runs on it.
///
/// An adapter is a change to the one copy of the model an engine holds, and
/// tokens are decoded outside the model's own lock. Replies that want the
/// adapter that is on run side by side; one that wants another waits until
/// none runs, changes the model alone, and then counts as running itself.
/// Waiters are served first come, first served, and a reply that could join
/// queues behind them, so a steady stream of replies cannot hold up a change
/// for good.
///
/// Every step is synchronous under a lock, so the engine can check and act
/// without giving up its actor in between.
final class AdapterGate: Sendable {

    /// A running reply, or a change under way. Given back with ``leave(_:)``.
    struct Hold: Sendable, Equatable {
        /// The caller has to put the adapter it asked for on, alone, and then
        /// call ``finishChange(_:)``.
        let mustChange: Bool
        fileprivate let id: Int
    }

    private struct Waiter {
        let id: Int
        let adapter: String?
        let continuation: CheckedContinuation<Hold, Error>
    }

    private struct State {
        var adapter: String?
        var running: Set<Int> = []
        var changing: Int?
        var queue: [Waiter] = []
        var changeWaiters: [CheckedContinuation<Void, Never>] = []
        var nextID = 0

        mutating func newID() -> Int {
            nextID += 1
            return nextID
        }

        /// A hold for the caller if it need not wait.
        mutating func grant(_ id: Int, adapter wanted: String?) -> Hold? {
            guard changing == nil else { return nil }
            if adapter == wanted {
                running.insert(id)
                return Hold(mustChange: false, id: id)
            }
            guard running.isEmpty else { return nil }
            changing = id
            return Hold(mustChange: true, id: id)
        }

        /// Let in, in order, every waiter that need not wait any longer.
        mutating func admit() -> [(Waiter, Hold)] {
            var admitted: [(Waiter, Hold)] = []
            while let next = queue.first, let hold = grant(next.id, adapter: next.adapter) {
                queue.removeFirst()
                admitted.append((next, hold))
            }
            return admitted
        }

        /// Everyone waiting for a change to end, once none is under way.
        mutating func changeEnded() -> [CheckedContinuation<Void, Never>] {
            guard changing == nil else { return [] }
            defer { changeWaiters = [] }
            return changeWaiters
        }
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    /// The adapter on the model, or nil for the base model.
    var adapter: String? { state.withLock { $0.adapter } }

    /// How many requests wait for the running replies or a change to end.
    var waiterCount: Int { state.withLock { $0.queue.count } }

    /// Whether `hold` still counts: the model it was given for has not been
    /// unloaded or replaced since.
    func isCurrent(_ hold: Hold) -> Bool {
        state.withLock { $0.running.contains(hold.id) || $0.changing == hold.id }
    }

    // MARK: Entering

    /// Wait until a reply on `adapter` can run, or until the caller can put it
    /// on. Throws `CancellationError` if the task is cancelled while waiting.
    func enter(adapter: String?) async throws -> Hold {
        let id = state.withLock { $0.newID() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let result: Result<Hold, Error>? = state.withLock { state in
                    // Looked at under the lock `cancel` takes: a cancel that
                    // came before finds no waiter, and this sees it.
                    if Task.isCancelled { return .failure(CancellationError()) }
                    if state.queue.isEmpty, let hold = state.grant(id, adapter: adapter) {
                        return .success(hold)
                    }
                    state.queue.append(Waiter(id: id, adapter: adapter, continuation: continuation))
                    return nil
                }
                if let result { continuation.resume(with: result) }
            }
        } onCancel: {
            cancel(id)
        }
    }

    /// Join the running replies without waiting: nil if `adapter` is not the
    /// one on, a change is under way, or someone is queued.
    func join(adapter: String?) -> Hold? {
        state.withLock { state in
            guard state.queue.isEmpty, state.adapter == adapter else { return nil }
            let id = state.newID()
            return state.grant(id, adapter: adapter)
        }
    }

    /// Begin a change to `adapter` without waiting: nil if it is on already,
    /// a reply runs, a change is under way, or someone is queued.
    func beginChange(to adapter: String) -> Hold? {
        state.withLock { state in
            guard state.queue.isEmpty, state.adapter != adapter else { return nil }
            let id = state.newID()
            return state.grant(id, adapter: adapter)
        }
    }

    /// Return once no change is under way. Changes always end, so this has no
    /// cancellation of its own.
    func waitForChange() async {
        await withCheckedContinuation { continuation in
            let mustWait = state.withLock { state in
                guard state.changing != nil else { return false }
                state.changeWaiters.append(continuation)
                return true
            }
            if !mustWait { continuation.resume() }
        }
    }

    private func cancel(_ id: Int) {
        resume {
            guard let index = $0.queue.firstIndex(where: { $0.id == id }) else { return nil }
            return $0.queue.remove(at: index)
        }
    }

    // MARK: Changing and leaving

    /// Record what is on the model now: `adapter`, or nil for the base model.
    func note(adapter: String?) { state.withLock { $0.adapter = adapter } }

    /// The change is done: its caller goes on as a running reply, and those
    /// who waited for the same adapter join it. False if the model was
    /// unloaded or replaced meanwhile, so the hold no longer counts.
    func finishChange(_ hold: Hold) -> Bool {
        resume {
            guard $0.changing == hold.id else { return nil }
            $0.changing = nil
            $0.running.insert(hold.id)
            return nil
        }
        return isCurrent(hold)
    }

    /// The reply is over, or the change was given up.
    func leave(_ hold: Hold) {
        resume {
            $0.running.remove(hold.id)
            if $0.changing == hold.id { $0.changing = nil }
            return nil
        }
    }

    /// The model was unloaded or is about to be replaced. Replies running on
    /// it keep their own copy, so nobody has to wait for them any more: every
    /// hold given so far stops counting, and the waiters go on to find out.
    func modelReplaced() {
        resume {
            $0.adapter = nil
            $0.running = []
            $0.changing = nil
            return nil
        }
    }

    /// Change the state, then wake whoever that lets go on, outside the lock.
    /// `change` may return a waiter it took out, which is cancelled.
    private func resume(after change: @Sendable (inout State) -> Waiter?) {
        let (cancelled, admitted, changeWaiters) = state.withLock { state in
            let cancelled = change(&state)
            return (cancelled, state.admit(), state.changeEnded())
        }
        cancelled?.continuation.resume(throwing: CancellationError())
        for (waiter, hold) in admitted { waiter.continuation.resume(returning: hold) }
        for waiter in changeWaiters { waiter.resume() }
    }
}
