// Copyright © 2026 macMLX. English comments only.

import Foundation
import Testing

@testable import MacMLXCore

/// A reply keeps the weights it began with, whatever asks for another LoRA
/// adapter meanwhile: an apply from the app, a request that names one, a
/// request that names none. Each reply is compared with the same request run
/// alone.
///
/// The second request starts once the first reply's first text has arrived.
/// The replies are long enough that the first one is then still being decoded;
/// were it ever over already, such a test would pass without having shown
/// anything. The tests under "Waiting" do not depend on that: a hold on the
/// gate stands in for the running reply.
@Suite(
    "LoRA adapter change during a reply", // Counts the turns other suites take on the actor, too.
    .timeLimit(.minutes(10)),
    .enabled(if: mlxMetallibIsAvailable, "needs the MLX Metal library"))
@MLXTestActor
struct AdapterChangeMidReplyTests {
    private let checkpoint: TinyCheckpoint

    init() throws {
        checkpoint = try TinyCheckpoint()
        try checkpoint.addAdapter("red", seed: 1)
        try checkpoint.addAdapter("blue", seed: 2)
    }

    private func request(_ text: String = "abcdef", adapter: String? = nil, tokens: Int = 120) -> GenerateRequest {
        GenerateRequest(
            model: "tiny", messages: [ChatMessage(role: .user, content: text)],
            parameters: GenerationParameters(temperature: 0, topP: 1, maxTokens: tokens, stream: true),
            adapters: adapter)
    }

    private struct Reply: Equatable {
        var text = ""
        var cachedPromptTokens = 0
    }

    private func read(
        _ stream: AsyncThrowingStream<GenerateChunk, Error>, onFirstText: () -> Void = {}
    ) async throws -> Reply {
        var reply = Reply()
        for try await chunk in stream {
            if reply.text.isEmpty, !chunk.text.isEmpty { onFirstText() }
            reply.text += chunk.text
            if let usage = chunk.usage { reply.cachedPromptTokens = usage.cachedPromptTokens ?? 0 }
        }
        return reply
    }

    /// The reply `request` gets on an engine of its own.
    private func alone(_ request: GenerateRequest) async throws -> String {
        let engine = try await checkpoint.loadedEngine()
        return try await read(engine.generate(request)).text
    }

    /// Start `first`, run `during` once its first text has arrived, and return
    /// the whole reply with what `during` gave.
    private func whileReplying<Result: Sendable>(
        _ first: AsyncThrowingStream<GenerateChunk, Error>,
        _ during: @escaping @Sendable () async throws -> Result
    ) async throws -> (reply: Reply, result: Result) {
        var other: Task<Result, Error>?
        let reply = try await read(first) { other = Task { try await during() } }
        return (reply, try await #require(other).value)
    }

    /// The comparisons below only mean something if the adapters show.
    @Test
    func eachAdapterChangesTheReply() async throws {
        defer { checkpoint.removeFiles() }
        let base = try await alone(request())
        let red = try await alone(request(adapter: "red"))
        let blue = try await alone(request(adapter: "blue"))
        #expect(base.count > 100)
        #expect(Set([base, red, blue]).count == 3)
    }

    @Test
    func anApplyFromTheAppLeavesARunningReplyAlone() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let red = try checkpoint.addAdapter("red", seed: 1)
        let reply = try await whileReplying(engine.generate(request())) { try await engine.applyAdapter(red) }.reply
        #expect(try await reply.text == alone(request()))
    }

    /// Busy, so the apply does nothing; the next message names the adapter and
    /// gets it.
    @Test
    func anApplyToABusyModelIsLeftToTheNextMessage() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let running = try #require(engine.adapterGate.join(adapter: nil))
        try await engine.applyAdapter(checkpoint.addAdapter("red", seed: 1))
        #expect(await engine.currentAdapterID == nil)
        engine.adapterGate.leave(running)
        #expect(try await read(engine.generate(request(adapter: "red"))).text == alone(request(adapter: "red")))
        #expect(await engine.currentAdapterID == "red")
    }

    @Test
    func aRequestWithAnAdapterWaitsForOneWithout() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let named = request(adapter: "red")
        let (base, red) = try await whileReplying(engine.generate(request())) { [self] in
            try await read(engine.generate(named)).text
        }
        #expect(try await base.text == alone(request()))
        #expect(try await red == alone(named))
    }

    /// Taking the adapter off reloads the base model.
    @Test
    func aRequestWithoutAnAdapterWaitsForOneWith() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let plain = request()
        let (red, seen) = try await whileReplying(engine.generate(request(adapter: "red"))) { [self] in
            let text = try await read(engine.generate(plain)).text
            return (text: text, adapter: await engine.currentAdapterID)
        }
        #expect(try await red.text == alone(request(adapter: "red")))
        #expect(try await seen.text == alone(plain))
        #expect(seen.adapter == nil)
    }

    @Test
    func replacingAnAdapterWaitsToo() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let second = request(adapter: "blue")
        let (red, blue) = try await whileReplying(engine.generate(request(adapter: "red"))) { [self] in
            try await read(engine.generate(second)).text
        }
        #expect(try await red.text == alone(request(adapter: "red")))
        #expect(try await blue == alone(second))
    }

    /// A reply that an adapter reached halfway must not leave its state behind
    /// under the base model's key.
    @Test
    func thePromptCacheHoldsNoMixedState() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let named = request(adapter: "red")
        let first = try await whileReplying(engine.generate(request())) { [self] in
            try await read(engine.generate(named)).text
        }.reply.text
        // The next turn of the same conversation, which reuses the first's state.
        let next = request("abcdef" + first + "ghij", tokens: 60)
        let warm = try await read(engine.generate(next))
        #expect(warm.cachedPromptTokens > 100)
        #expect(try await warm.text == alone(next))
    }

    // MARK: Waiting

    /// Start `request` while a reply on the base model is under way, stood in
    /// for by a hold, and return once it is queued.
    private func queued(
        _ request: GenerateRequest, on engine: MLXSwiftEngine
    ) async throws -> (running: AdapterGate.Hold, reply: Task<String, Error>) {
        let running = try #require(engine.adapterGate.join(adapter: engine.adapterGate.adapter))
        let reply = Task { try await read(engine.generate(request)).text }
        while engine.adapterGate.waiterCount == 0 { try await Task.sleep(for: .milliseconds(1)) }
        return (running, reply)
    }

    @Test
    func aWaitingRequestRunsOnceTheReplyIsOver() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        for adapter in ["red", "blue", nil] {
            let before = await engine.currentAdapterID
            let named = request(adapter: adapter, tokens: 20)
            let (running, reply) = try await queued(named, on: engine)
            #expect(await engine.currentAdapterID == before)
            engine.adapterGate.leave(running)
            #expect(try await reply.value == alone(named))
            #expect(await engine.currentAdapterID == adapter)
        }
    }

    @Test
    func aWaitingRequestCanBeStopped() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let (running, reply) = try await queued(request(adapter: "red"), on: engine)
        reply.cancel()
        _ = await reply.result
        while engine.adapterGate.waiterCount > 0 { try await Task.sleep(for: .milliseconds(1)) }
        engine.adapterGate.leave(running)
        #expect(try await read(engine.generate(request(tokens: 20))).text == alone(request(tokens: 20)))
    }

    @Test
    func unloadingEndsTheWait() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let (_, reply) = try await queued(request(adapter: "red"), on: engine)
        try await engine.unload()
        await #expect(throws: EngineError.self) { try await reply.value }
        try await engine.load(checkpoint.model)
        #expect(try await read(engine.generate(request(tokens: 20))).text == alone(request(tokens: 20)))
    }

    /// An adapter that cannot be put on fails its own request only.
    @Test
    func aFailedChangeLeavesTheBaseModelForTheNext() async throws {
        defer { checkpoint.removeFiles() }
        try checkpoint.addAdapter("misfit", seed: 3, fits: false)
        let engine = try await checkpoint.loadedEngine()
        for name in ["misfit", "nowhere"] {
            await #expect(throws: EngineError.self) { try await read(engine.generate(request(adapter: name))) }
            #expect(await engine.currentAdapterID == nil)
        }
        #expect(try await read(engine.generate(request(tokens: 20))).text == alone(request(tokens: 20)))
    }

    /// The server loads a model that is not `loadedModel`, and asks for the
    /// prompt's think block before it generates.
    @Test
    func theModelCountsAsLoadedWhileAnAdapterIsTakenOff() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        _ = try await read(engine.generate(request(adapter: "red", tokens: 5)))
        let plain = request(tokens: 5)
        let reply = Task { try await read(engine.generate(plain)).text }
        let tokens = try await engine.countPromptTokens(plain)
        // Gone from the record as the reload begins, before the model is back.
        while await engine.currentAdapterID != nil { await Task.yield() }
        #expect(await engine.loadedModel?.id == "tiny")
        #expect(try await engine.countPromptTokens(plain) == tokens)
        _ = try await reply.value
    }

    /// Start a request that takes "red" off, and return once the reload that
    /// needs is under way.
    private func reloading(_ engine: MLXSwiftEngine) async throws -> Task<String, Error> {
        _ = try await read(engine.generate(request(adapter: "red", tokens: 5)))
        let plain = request(tokens: 5)
        let reply = Task { try await read(engine.generate(plain)).text }
        while await engine.currentAdapterID != nil { await Task.yield() }
        return reply
    }

    /// The reload finishes after the unload, and must not bring the model back.
    @Test
    func anUnloadDuringAReloadStands() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let reply = try await reloading(engine)
        try await engine.unload()
        _ = await reply.result
        #expect(await engine.loadedModel == nil)
        #expect(await engine.status == .idle)
    }

    /// Nor may it take the place of a model loaded meanwhile.
    @Test
    func aModelLoadedDuringAReloadStays() async throws {
        defer { checkpoint.removeFiles() }
        let other = try TinyCheckpoint(id: "other")
        defer { other.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let reply = try await reloading(engine)
        try await engine.load(other.model)
        // The request can be at the gate for a moment, finding its model gone.
        let red = try other.addAdapter("red", seed: 1)
        while await engine.currentAdapterID != "red" { try await engine.applyAdapter(red) }
        _ = await reply.result
        #expect(await engine.loadedModel?.id == "other")
        #expect(await engine.currentAdapterID == "red")
    }

    @Test
    func anApplyDuringAReloadDoesNothing() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        let reply = try await reloading(engine)
        try await engine.applyAdapter(checkpoint.addAdapter("blue", seed: 2))
        _ = try await reply.value
    }

    /// Batched rows do not take the server's generation lock.
    @Test
    func aRequestWithAnAdapterWaitsForABatch() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        // Another submission under way: a lone request is left to the
        // single-stream path.
        await engine.batchCoordinator.enterSubmission()
        let reference = try await read(#require(await engine.submit(request()))).text
        #expect(reference.count > 100)

        let named = request(adapter: "red")
        let rows = try #require(await engine.submit(request()))
        let (row, red) = try await whileReplying(rows) { [self] in
            try await read(engine.generate(named)).text
        }
        #expect(row.text == reference)
        #expect(try await red == alone(named))
    }

    @Test
    func nothingIsBatchedWhileAnAdapterIsOn() async throws {
        defer { checkpoint.removeFiles() }
        let engine = try await checkpoint.loadedEngine()
        await engine.batchCoordinator.enterSubmission()
        try await engine.applyAdapter(checkpoint.addAdapter("red", seed: 1))
        #expect(await engine.submit(request()) == nil)
        // The single-stream path takes the adapter off, and batching is back.
        #expect(try await read(engine.generate(request())).text == alone(request()))
        let rows = try #require(await engine.submit(request()))
        #expect(try await read(rows).text.count > 100)
    }
}
