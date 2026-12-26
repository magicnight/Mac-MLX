import Foundation
import MacMLXCore

/// An engine for the coordinator's pool that records the adapters applied to it.
actor AdapterRecordingEngine: InferenceEngine {
    nonisolated let engineID: EngineID = .mlxSwift
    let status: EngineStatus = .idle
    private(set) var loadedModel: LocalModel?
    let version = "adapter-recording-engine 1.0"
    private(set) var appliedAdapters: [String] = []

    func load(_ model: LocalModel) async throws { loadedModel = model }
    func unload() async throws { loadedModel = nil }
    func healthCheck() async -> Bool { true }
    func applyAdapter(_ adapter: LocalAdapter) async throws { appliedAdapters.append(adapter.name) }

    nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}
