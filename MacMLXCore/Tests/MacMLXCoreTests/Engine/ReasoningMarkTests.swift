import Foundation
import Testing
import os

@testable import MacMLXCore

/// `InferenceEngine.generateMarkingReasoning(_:)` over a scripted engine.
@Suite("ReasoningMark")
struct ReasoningMarkTests {

    /// Holds a caller until opened, and tells when one has arrived.
    private actor Gate {
        private var isOpen = false
        private var held: [CheckedContinuation<Void, Never>] = []
        private nonisolated let (arrivals, announce) = AsyncStream<Void>.makeStream()

        func pass() async {
            announce.yield()
            if !isOpen { await withCheckedContinuation { held.append($0) } }
        }
        /// Returns at the first arrival, or when the test is cancelled by
        /// its time limit.
        nonisolated func arrival() async {
            for await _ in arrivals { return }
        }
        func open() {
            isOpen = true
            held.forEach { $0.resume() }
            held = []
        }
    }

    private actor ScriptedEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        let status: EngineStatus = .idle
        let loadedModel: LocalModel? = nil
        let version = "scripted"
        private let opensThink: Bool
        private let probeGate: Gate?
        private let chunks: [GenerateChunk]
        private let failure: EngineError?
        nonisolated let generations = OSAllocatedUnfairLock(initialState: 0)

        init(opensThink: Bool, chunks: [GenerateChunk], failure: EngineError? = nil, probeGate: Gate? = nil) {
            self.opensThink = opensThink
            self.chunks = chunks
            self.failure = failure
            self.probeGate = probeGate
        }

        func load(_ model: LocalModel) async throws {}
        func unload() async throws {}
        func healthCheck() async -> Bool { true }
        func promptOpensThinkBlock(_ request: GenerateRequest) async -> Bool {
            await probeGate?.pass()
            return opensThink
        }
        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            generations.withLock { $0 += 1 }
            return AsyncThrowingStream { continuation in
                chunks.forEach { continuation.yield($0) }
                continuation.finish(throwing: failure)
            }
        }
    }

    private let request = GenerateRequest(model: "m", messages: [ChatMessage(role: .user, content: "hi")])

    private func collect(_ engine: ScriptedEngine) async throws -> [GenerateChunk] {
        var out: [GenerateChunk] = []
        for try await chunk in engine.generateMarkingReasoning(request) { out.append(chunk) }
        return out
    }

    /// The tag goes on the first text, and everything else on the chunks stays.
    @Test
    func theFirstTextCarriesTheTag() async throws {
        let usage = TokenUsage(promptTokens: 1, completionTokens: 2)
        let chunks = try await collect(ScriptedEngine(
            opensThink: true,
            chunks: [
                GenerateChunk(text: ""), GenerateChunk(text: "plan", logprobs: []), GenerateChunk(text: "</think>ok"),
                GenerateChunk(text: "", finishReason: .stop, usage: usage),
            ]))
        #expect(chunks == [
            GenerateChunk(text: ""), GenerateChunk(text: "<think>plan", logprobs: []),
            GenerateChunk(text: "</think>ok"), GenerateChunk(text: "", finishReason: .stop, usage: usage),
        ])
    }

    @Test
    func aPromptThatOpensNoBlockAddsNothing() async throws {
        let chunks = [GenerateChunk(text: "hello"), GenerateChunk(text: "", finishReason: .stop)]
        #expect(try await collect(ScriptedEngine(opensThink: false, chunks: chunks)) == chunks)
    }

    /// No text, no tag: the app tells an empty reply from a pending one.
    @Test
    func aReplyWithoutTextStaysEmpty() async throws {
        #expect(try await collect(ScriptedEngine(opensThink: true, chunks: [])).isEmpty)
        let end = [GenerateChunk(text: "", finishReason: .stop)]
        #expect(try await collect(ScriptedEngine(opensThink: true, chunks: end)) == end)
    }

    @Test
    func anErrorComesThroughAfterTheText() async throws {
        let engine = ScriptedEngine(opensThink: true, chunks: [GenerateChunk(text: "pl")], failure: .modelNotLoaded)
        var text = ""
        await #expect(throws: EngineError.modelNotLoaded) {
            for try await chunk in engine.generateMarkingReasoning(request) { text += chunk.text }
        }
        #expect(text == "<think>pl")
    }

    /// Stop while the prompt is still being looked at starts no generation.
    @Test(.timeLimit(.minutes(1)))
    func stoppingDuringTheProbeStartsNothing() async {
        let gate = Gate()
        let engine = ScriptedEngine(opensThink: true, chunks: [GenerateChunk(text: "x")], probeGate: gate)
        let request = self.request
        let consumer = Task {
            var count = 0
            for try await _ in engine.generateMarkingReasoning(request) { count += 1 }
            return count
        }
        await gate.arrival()
        consumer.cancel()
        _ = try? await consumer.value
        await gate.open()
        // The probe's caller resumes on the engine's executor; one more
        // probe through the open gate lets it go first.
        for _ in 0..<50 { _ = await engine.promptOpensThinkBlock(request); await Task.yield() }
        #expect(engine.generations.withLock { $0 } == 0)
    }
}
