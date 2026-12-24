// ManualStreamEngine.swift
// macMLXTests
//
// An engine for the coordinator's pool whose reply the test writes by hand:
// each `generate` opens a stream that stays open until the test finishes it,
// so a test can act on the chat at an exact point of a reply.

import Foundation
import MacMLXCore
import os

actor ManualStreamEngine: InferenceEngine {
    nonisolated let engineID: EngineID = .mlxSwift
    let status: EngineStatus = .idle
    private(set) var loadedModel: LocalModel?
    let version = "manual-stream-engine 1.0"

    private let streams = OSAllocatedUnfairLock(
        initialState: [AsyncThrowingStream<GenerateChunk, Error>.Continuation]())

    /// How many generations have started.
    nonisolated var streamCount: Int { streams.withLock { $0.count } }

    /// Send `text` as the next chunk of the latest generation.
    nonisolated func emit(_ text: String) {
        _ = streams.withLock { $0.last }?.yield(GenerateChunk(text: text))
    }

    /// End the latest generation.
    nonisolated func finish() {
        streams.withLock { $0.last }?.finish()
    }

    func load(_ model: LocalModel) async throws { loadedModel = model }
    func unload() async throws { loadedModel = nil }
    func healthCheck() async -> Bool { true }

    nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
        AsyncThrowingStream { continuation in
            streams.withLock { $0.append(continuation) }
        }
    }
}
