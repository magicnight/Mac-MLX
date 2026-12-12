// MemoryFitPolicyBox.swift
// macMLX

import Foundation
import MacMLXCore

/// Thread-safe holder for the fit-check policy, read by the `@Sendable` pool
/// factory. `@unchecked Sendable` with an `NSLock`, like the coordinator's
/// prompt-cache box: the lock carries the synchronisation and the state is a
/// small value type.
nonisolated final class MemoryFitPolicyBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: MemoryFitPolicy

    init(_ value: MemoryFitPolicy) {
        self.value = value
    }

    var current: MemoryFitPolicy {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func set(_ new: MemoryFitPolicy) {
        lock.lock()
        defer { lock.unlock() }
        value = new
    }
}

/// Thread-safe holder for the prompt-cache budget the (synchronous, `@Sendable`)
/// pool factory reads when minting each engine. `@unchecked Sendable` with an
/// `NSLock` mirrors the repo's other tiny cross-isolation boxes (e.g.
/// `HFDownloader.SpeedSampler`): the lock carries the synchronisation, the state
/// is a small value type, so a plain lock is the right primitive. `nonisolated`
/// opts the box out of the app target's default `@MainActor` isolation so the
/// `@Sendable` factory closure can read `current` off the main actor.
private nonisolated final class PromptCacheConfigBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: PromptCacheConfig

    init(_ value: PromptCacheConfig) {
        self.value = value
    }

    var current: PromptCacheConfig {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func set(_ new: PromptCacheConfig) {
        lock.lock()
        defer { lock.unlock() }
        value = new
    }
}
