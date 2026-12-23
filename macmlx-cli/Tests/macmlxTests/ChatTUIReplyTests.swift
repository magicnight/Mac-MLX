import Foundation
import Testing
@testable import macmlx
import MacMLXCore

/// One turn of `macmlx run`'s chat loop: what it prints and what it puts in
/// the history.
@Suite("ChatTUIReply")
struct ChatTUIReplyTests {

    /// A model whose template opens the think block in the prompt.
    private actor ThinkingEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        let status: EngineStatus = .idle
        let loadedModel: LocalModel? = nil
        let version = "thinking"
        private let failure: EngineError?

        init(failure: EngineError? = nil) { self.failure = failure }

        func load(_ model: LocalModel) async throws {}
        func unload() async throws {}
        func healthCheck() async -> Bool { true }
        func promptOpensThinkBlock(_ request: GenerateRequest) async -> Bool { true }
        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            AsyncThrowingStream { continuation in
                continuation.yield(GenerateChunk(text: "Pla"))
                continuation.yield(GenerateChunk(text: "n"))
                continuation.finish(throwing: failure)
            }
        }
    }

    private let request = GenerateRequest(model: "m", messages: [ChatMessage(role: .user, content: "hi")])

    @Test
    func aReplyCutOffWhileThinkingIsMarkedInTheHistory() async {
        var printed = ""
        let turn = await ChatTUI.reply(to: request, engine: ThinkingEngine()) { printed += $0 }
        #expect(turn.role == .assistant)
        #expect(turn.content == "<think>Plan")
        #expect(printed == "<think>Plan\n")
    }

    @Test
    func aFailureIsPrintedButNotReplayed() async {
        var printed = ""
        let turn = await ChatTUI.reply(to: request, engine: ThinkingEngine(failure: .modelNotLoaded)) { printed += $0 }
        #expect(turn.content == "<think>Plan")
        #expect(printed.contains("[Error: "))
    }
}
