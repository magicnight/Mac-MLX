import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// A thinking model's turn in the chat: how it is kept, what the next
/// request says of it, and what Copy and Read Aloud take from it.
@Suite("ChatReasoningHistory", .timeLimit(.minutes(1)))
@MainActor
struct ChatReasoningHistoryTests {

    private let scratch: URL

    init() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-chat-reasoning-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    private var store: ConversationStore {
        ConversationStore(directory: scratch.appendingPathComponent("conversations", isDirectory: true))
    }

    private func coordinator(_ engine: ScriptedPoolEngine) async throws -> EngineCoordinator {
        let logs = try LoggerStore(
            storeURL: scratch.appendingPathComponent("logs-\(UUID().uuidString).pulse"), options: [.create])
        let coordinator = EngineCoordinator(logs: LogManager(store: logs), engineFactory: { _ in engine })
        _ = await coordinator.load(LocalModel(
            id: "m", displayName: "m", directory: scratch.appendingPathComponent("missing", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        try #require(coordinator.currentModel?.id == "m")
        return coordinator
    }

    private func chat(_ coordinator: EngineCoordinator) -> ChatViewModel {
        ChatViewModel(
            coordinator: coordinator, store: store,
            parameters: ParametersViewModel(store: ModelParametersStore(
                directory: scratch.appendingPathComponent("params", isDirectory: true))))
    }

    private func send(_ text: String, _ chat: ChatViewModel) async {
        chat.inputText = text
        await chat.send()
    }

    /// Polls for something that must happen; the suite's time limit ends it.
    private func wait(until condition: () async -> Bool) async throws {
        while !(await condition()) { try await Task.sleep(for: .milliseconds(5)) }
    }

    private func history(_ request: GenerateRequest) -> [String] {
        request.messages.map { "\($0.role.rawValue): \($0.content)" }
    }

    // MARK: The next request

    @Test
    func aFinishedTurnKeepsItsReasoningMarked() async throws {
        let engine = ScriptedPoolEngine(opensThink: true, replies: [
            .init(["\nPlan", ".\n</think>", "\n\nHi."]), .init(["x</think>Ok"]),
        ])
        let chat = chat(try await coordinator(engine))
        await send("Q1", chat)
        #expect(chat.messages.last?.content == "<think>\nPlan.\n</think>\n\nHi.")
        await send("Q2", chat)
        #expect(history(engine.requests[1])
            == ["user: Q1", "assistant: <think>\nPlan.\n</think>\n\nHi.", "user: Q2"])
    }

    @Test
    func aTurnWithoutReasoningIsUnchanged() async throws {
        let engine = ScriptedPoolEngine(opensThink: false, replies: [.init(["Hi."])])
        let chat = chat(try await coordinator(engine))
        await send("Q1", chat)
        #expect(chat.messages.last?.content == "Hi.")
    }

    @Test
    func aTurnStoppedWhileThinkingIsKeptAsThinking() async throws {
        let engine = ScriptedPoolEngine(opensThink: true, replies: [.init(["Pla"], ending: .hang), .init([])])
        let chat = chat(try await coordinator(engine))
        chat.inputText = "Q1"
        let sending = Task { await chat.send() }
        try await wait { chat.messages.last?.content.hasSuffix("Pla") == true }
        chat.stopGeneration()
        await sending.value
        await send("Q2", chat)
        #expect(history(engine.requests[1]) == ["user: Q1", "assistant: <think>Pla", "user: Q2"])
    }

    /// The error is an answer to the user, so it is outside the block, which
    /// the chat folds away and the next request drops.
    @Test
    func aTurnThatFailedWhileThinkingShowsTheErrorOutsideTheBlock() async throws {
        let engine = ScriptedPoolEngine(opensThink: true, replies: [
            .init(["Pla"], ending: .fail(.engineNotReady))
        ])
        let chat = chat(try await coordinator(engine))
        await send("Q1", chat)
        let content = try #require(chat.messages.last?.content)
        let block = try #require(LeadingThinkBlock(content))
        #expect(block.isClosed)
        #expect(block.reasoning == "Pla")
        #expect(block.answer.hasPrefix("[Error: "))
    }

    @Test
    func aStoredConversationReplaysAsItWas() async throws {
        let old = "Plan.\n</think>\n\nHi."
        var conversation = Conversation()
        conversation.messages = [
            StoredMessage(role: .user, content: "Q1"), StoredMessage(role: .assistant, content: old),
        ]
        try await store.save(conversation)
        let engine = ScriptedPoolEngine(opensThink: true, replies: [])
        let chat = chat(try await coordinator(engine))
        try await wait { chat.messages.count == 2 }
        await send("Q2", chat)
        #expect(history(engine.requests[0]) == ["user: Q1", "assistant: \(old)", "user: Q2"])
    }

    // MARK: Tool loop

    private func session(_ coordinator: EngineCoordinator) -> ToolCallingSession {
        ToolCallingSession(
            generate: coordinator.toolLoopGenerator, callTool: { _, _, _ in "18C" }, toolIndex: ["w": "s"])
    }

    @Test
    func theToolLoopHandsItsOwnReasoningBackMarked() async throws {
        let engine = ScriptedPoolEngine(opensThink: true, replies: [
            .init(["Call w.</think>"], toolCalls: [ToolCallRequest(id: "c", name: "w", arguments: [:])]),
            .init(["Done.</think>18C"]),
        ])
        let coordinator = try await coordinator(engine)
        let chat = chat(coordinator)
        chat.toolSessionProvider = { session(coordinator) }
        await send("Weather?", chat)
        #expect(history(engine.requests[1])
            == ["user: Weather?", "assistant: <think>Call w.</think>", "tool: 18C"])
        #expect(chat.messages.last?.content == "<think>Done.</think>18C")
    }

    @Test
    func aToolLoopThatFailedWhileThinkingShowsTheErrorOutsideTheBlock() async throws {
        let engine = ScriptedPoolEngine(opensThink: true, replies: [
            .init(["Pla"], ending: .fail(.engineNotReady))
        ])
        let coordinator = try await coordinator(engine)
        let chat = chat(coordinator)
        chat.toolSessionProvider = { session(coordinator) }
        await send("Q1", chat)
        let content = try #require(chat.messages.last?.content)
        let block = try #require(LeadingThinkBlock(content))
        #expect(block.isClosed)
        #expect(block.answer.hasPrefix("[Error: "))
    }

    // MARK: The coordinator around the probe

    /// Loads a model larger than the pool's budget, which evicts every model
    /// that is neither pinned nor in use.
    private func fillPool(of coordinator: EngineCoordinator, with id: String) async throws {
        _ = try await coordinator.pool.load(LocalModel(
            id: id, displayName: id, directory: scratch.appendingPathComponent(id, isDirectory: true),
            sizeBytes: 1 << 50, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
    }

    /// Looking at the prompt counts as generating, and Stop during it starts
    /// no generation and leaves the model evictable again.
    @Test
    func stoppingWhileThePromptIsLookedAtGeneratesNothing() async throws {
        let gate = AsyncGate()
        let engine = ScriptedPoolEngine(opensThink: true, probeGate: gate, replies: [.init(["x"])])
        let coordinator = try await coordinator(engine)
        await coordinator.pool.setPinned("m", false)
        let consumer = Task {
            for try await _ in coordinator.generateMarkingReasoning(GenerateRequest(model: "m", messages: [])) {}
        }
        try await wait { gate.waiterCount == 1 }
        #expect(coordinator.status == .generating)
        try await fillPool(of: coordinator, with: "big-1")
        #expect(await coordinator.residentModelIDs().contains("m"), "in use while the prompt is looked at")

        consumer.cancel()
        _ = try? await consumer.value
        gate.open()
        try await wait { gate.waiterCount == 0 }
        var round = 1
        try await wait {
            round += 1
            try? await fillPool(of: coordinator, with: "big-\(round)")
            return !(await coordinator.residentModelIDs().contains("m"))
        }
        for _ in 0..<50 { await Task.yield() }
        #expect(engine.requests.isEmpty)
    }

    @Test
    func theBenchmarksStreamIsNotMarked() async throws {
        let gate = AsyncGate()
        let engine = ScriptedPoolEngine(opensThink: true, probeGate: gate, replies: [.init(["plan"])])
        let coordinator = try await coordinator(engine)
        var text = ""
        for try await chunk in coordinator.generate(GenerateRequest(model: "m", messages: [])) { text += chunk.text }
        #expect(text == "plan")
    }

    // MARK: Copy and Read Aloud

    @Test
    func copyAndReadAloudTakeTheAnswer() {
        let turn = UIChatMessage(role: .assistant, content: "<think>\nPlan.\n</think>\n\nUse <think>.")
        #expect(turn.copyText == "Use <think>.")
        #expect(turn.spokenText == "Use <think>.")

        let plain = UIChatMessage(role: .assistant, content: "Hi.")
        #expect(plain.copyText == "Hi.")
        #expect(plain.spokenText == "Hi.")
    }

    @Test
    func aTurnWithoutAnAnswerCopiesItsReasoningAndIsNotRead() {
        for content in ["<think>\nPlan", "<think>\nPlan\n</think>\n\n"] {
            let turn = UIChatMessage(role: .assistant, content: content)
            #expect(turn.copyText == "Plan")
            #expect(turn.spokenText == nil)
        }
    }

    @Test
    func otherRowsAreCopiedWhole() {
        let text = "<think>a</think>b"
        #expect(UIChatMessage(role: .user, content: text).copyText == text)
        #expect(UIChatMessage(role: .tool, content: text, toolActivity: .result(isError: false)).copyText == text)
    }
}
