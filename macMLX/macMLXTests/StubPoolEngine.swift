// StubPoolEngine.swift
// macMLXTests
//
// An engine the coordinator's pool can hold without touching MLX or disk:
// every load succeeds. `StubPoolEngineFactory` counts how many were minted,
// which is how a test tells that a load never reached the pool.

import Foundation
import MacMLXCore
import os

actor StubPoolEngine: InferenceEngine {
    nonisolated let engineID: EngineID = .mlxSwift
    private(set) var status: EngineStatus = .idle
    private(set) var loadedModel: LocalModel?
    let version = "stub-pool-engine 1.0"

    func load(_ model: LocalModel) async throws {
        loadedModel = model
        status = .ready(model: model.id)
    }

    func unload() async throws {
        loadedModel = nil
        status = .idle
    }

    nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
        AsyncThrowingStream { $0.finish() }
    }

    func healthCheck() async -> Bool { true }
}
