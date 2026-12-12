// StubPoolEngineFactory.swift
// macMLXTests

import Foundation
import MacMLXCore
import os

/// Mints `StubPoolEngine`s for an `EngineCoordinator` under test and counts
/// them.
final class StubPoolEngineFactory: Sendable {
    private let minted = OSAllocatedUnfairLock(initialState: [String]())

    /// IDs of the models an engine was minted for, in order.
    var mintedModelIDs: [String] { minted.withLock { $0 } }

    var factory: ModelPool.EngineFactory {
        { [self] model in
            minted.withLock { $0.append(model.id) }
            return StubPoolEngine()
        }
    }
}
