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
