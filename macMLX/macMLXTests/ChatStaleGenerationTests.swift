import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// A reply that is still streaming when the chat changes under it: the
/// conversation is replaced, the turn is regenerated, or a row is deleted.
/// The old generation must not touch rows that are no longer its own.
@Suite("ChatStaleGeneration", .timeLimit(.minutes(1)))
@MainActor
struct ChatStaleGenerationTests {

    private let scratch: URL
    private let engine = ManualStreamEngine()

    init() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-chat-stale-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    private func chat() async throws -> ChatViewModel {
        let logs = try LoggerStore(storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        let engine = self.engine
        let coordinator = EngineCoordinator(logs: LogManager(store: logs), engineFactory: { _ in engine })
        _ = await coordinator.load(LocalModel(
            id: "m", displayName: "m", directory: scratch.appendingPathComponent("missing", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        try #require(coordinator.currentModel?.id == "m")
        return ChatViewModel(
            coordinator: coordinator,
            store: ConversationStore(directory: scratch.appendingPathComponent("conversations", isDirectory: true)),
            parameters: ParametersViewModel(store: ModelParametersStore(
                directory: scratch.appendingPathComponent("params", isDirectory: true))))
    }

    /// Polls for something that must happen; the suite's time limit ends it.
    private func wait(until condition: () -> Bool) async throws {
        while !condition() { try await Task.sleep(for: .milliseconds(5)) }
    }

    /// Start sending `text` and return once the reply shows `first`.
    private func startReply(_ text: String, first: String, in chat: ChatViewModel) async throws -> Task<Void, Never> {
        let started = engine.streamCount
        chat.inputText = text
        let sending = Task { await chat.send() }
        try await wait { engine.streamCount == started + 1 }
        engine.emit(first)
        try await wait { chat.messages.last?.content == first }
        return sending
    }

    @Test
    func aNewChatWhileAReplyStreamsLeavesAnEmptyChat() async throws {
        let chat = try await chat()
        let sending = try await startReply("Q", first: "Hi", in: chat)
        chat.createNew()
        await sending.value
        #expect(chat.messages.isEmpty)
        #expect(!chat.isGenerating)
    }

    /// The old generation ends after the new one has started, and must leave
    /// the new one shown as running.
    @Test
    func regeneratingWhileAReplyStreamsKeepsTheNewReplyRunning() async throws {
        let chat = try await chat()
        let sending = try await startReply("Q", first: "Hi", in: chat)
        let old = try #require(chat.messages.last?.id)
        let regenerating = Task { await chat.regenerate(from: old) }
        try await wait { engine.streamCount == 2 }
        engine.emit("Yo")
        try await wait { chat.messages.last?.content == "Yo" }
        await sending.value

        #expect(chat.isGenerating)
        #expect(chat.messages.last?.isGenerating == true)
        #expect(chat.messages.map(\.content) == ["Q", "Yo"])

        engine.finish()
        await regenerating.value
        #expect(!chat.isGenerating)
    }

    @Test
    func deletingAnEarlierRowWhileAReplyStreamsKeepsTheReplyInItsBubble() async throws {
        let chat = try await chat()
        let first = try await startReply("Q1", first: "A", in: chat)
        engine.finish()
        await first.value
        let second = try await startReply("Q2", first: "B", in: chat)

        chat.delete(try #require(chat.messages.first?.id))
        engine.emit("C")
        engine.finish()
        await second.value

        #expect(chat.messages.map(\.content) == ["A", "Q2", "BC"])
        #expect(chat.messages.allSatisfy { !$0.isGenerating })
        #expect(!chat.isGenerating)
    }

    /// The same in the MCP tool loop, which finds its bubble by id already.
    @Test
    func regeneratingInTheToolLoopKeepsTheNewReplyRunning() async throws {
        let chat = try await chat()
        let engine = self.engine
        chat.toolSessionProvider = {
            ToolCallingSession(
                generate: { engine.generate($0) }, callTool: { _, _, _ in "" }, toolIndex: ["t": "s"])
        }
        let sending = try await startReply("Q", first: "Hi", in: chat)
        let old = try #require(chat.messages.last?.id)
        let regenerating = Task { await chat.regenerate(from: old) }
        try await wait { engine.streamCount == 2 }
        engine.emit("Yo")
        try await wait { chat.messages.last?.content == "Yo" }
        await sending.value

        #expect(chat.isGenerating)

        engine.finish()
        await regenerating.value
        #expect(!chat.isGenerating)
    }
}
