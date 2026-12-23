// ScriptedPoolEngine.swift
// macMLXTests
//
// An engine for the coordinator's pool that plays back scripted replies and
// records what it was asked. One reply per `generate`, in order; an extra
// request gets an empty reply.

import Foundation
import MacMLXCore
import os

actor ScriptedPoolEngine: InferenceEngine {

    struct Reply: Sendable {
        enum Ending: Sendable {
            case finish
            case fail(EngineError)
            /// Stay open until the consumer stops, as a long generation does.
            case hang
        }
        var chunks: [GenerateChunk]
        var ending: Ending = .finish

        init(_ texts: [String], toolCalls: [ToolCallRequest]? = nil, ending: Ending = .finish) {
            chunks = texts.map { GenerateChunk(text: $0) }
            if let toolCalls {
                chunks.append(GenerateChunk(text: "", finishReason: .toolCalls, toolCalls: toolCalls))
            }
            self.ending = ending
        }
    }

    private struct State {
        var replies: [Reply]
        var requests: [GenerateRequest] = []
    }

    nonisolated let engineID: EngineID = .mlxSwift
    let status: EngineStatus = .idle
    private(set) var loadedModel: LocalModel?
    let version = "scripted-pool-engine 1.0"
    private let opensThink: Bool
    private let probeGate: AsyncGate?
    private let state: OSAllocatedUnfairLock<State>

    /// `opensThink` is what the prompt probe answers; `probeGate` holds it.
    init(opensThink: Bool, probeGate: AsyncGate? = nil, replies: [Reply]) {
        self.opensThink = opensThink
        self.probeGate = probeGate
        state = OSAllocatedUnfairLock(initialState: State(replies: replies))
    }

    /// The requests generated for, in order.
    nonisolated var requests: [GenerateRequest] { state.withLock { $0.requests } }

    func load(_ model: LocalModel) async throws { loadedModel = model }
    func unload() async throws { loadedModel = nil }
    func healthCheck() async -> Bool { true }

    func promptOpensThinkBlock(_ request: GenerateRequest) async -> Bool {
        await probeGate?.wait()
        return opensThink
    }

    nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
        let reply = state.withLock { state in
            state.requests.append(request)
            return state.replies.isEmpty ? Reply([]) : state.replies.removeFirst()
        }
        return AsyncThrowingStream { continuation in
            reply.chunks.forEach { continuation.yield($0) }
            switch reply.ending {
            case .finish: continuation.finish()
            case .fail(let error): continuation.finish(throwing: error)
            case .hang: break
            }
        }
    }
}
