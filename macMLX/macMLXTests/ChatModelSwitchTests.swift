import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// A message sent right after a switch, while the new model's parameter file
/// is still being read, goes out with the new model's parameters.
@Suite("ChatModelSwitch", .timeLimit(.minutes(1)))
@MainActor
struct ChatModelSwitchTests {

    private let engine = ScriptedPoolEngine(opensThink: false, replies: [.init(["Hi."])])
    private let gate = AsyncGate()
    private let panel: ParametersViewModel
    private let coordinator: EngineCoordinator
    private let chat: ChatViewModel
    private let conversations: ConversationStore

    /// Model "a" is loaded and set up; reading "b"'s parameters is held.
    init() async throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-chat-switch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let files = ModelParametersStore(directory: scratch.appendingPathComponent("params", isDirectory: true))
        for id in ["a", "b"] {
            var stored = ModelParameters.default
            stored.systemPrompt = "prompt-\(id)"
            stored.adapterName = "lora-\(id)"
            try await files.save(stored, for: id)
        }
        let held = HeldParameterStore(files: files)
        held.readGates["b"] = gate
        let panel = ParametersViewModel(store: held)
        self.panel = panel
        let logs = try LoggerStore(storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        let engine = self.engine
        coordinator = EngineCoordinator(logs: LogManager(store: logs), engineFactory: { _ in engine })
        coordinator.onModelLoaded = { await panel.loadForModel($0.id) }
        conversations = ConversationStore(
            directory: scratch.appendingPathComponent("conversations", isDirectory: true))
        chat = ChatViewModel(coordinator: coordinator, store: conversations, parameters: panel)
        await load("a")
    }

    private func load(_ id: String) async {
        let model = LocalModel(
            id: id, displayName: id, directory: URL(fileURLWithPath: "/nonexistent/\(id)", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
        if case .failure(let error) = await coordinator.load(model, interactive: false) {
            Issue.record("load of \(id) failed: \(error)")
        }
    }

    /// Polls for something that must happen; the suite's time limit ends it.
    private func wait(until condition: () -> Bool) async throws {
        while !condition() { try await Task.sleep(for: .milliseconds(5)) }
    }

    /// Switch to "b" and send a message before its parameters are there.
    private func sendDuringSwitch() async throws -> (switching: Task<Void, Never>, sending: Task<Void, Never>) {
        let switching = Task { await load("b") }
        try await wait { gate.waiterCount == 1 }
        try #require(coordinator.currentModel?.id == "b")
        chat.inputText = "Q"
        let sending = Task { await chat.send() }
        try await wait { !chat.messages.isEmpty }
        return (switching, sending)
    }

    @Test
    func aMessageSentDuringASwitchUsesTheNewModelsParameters() async throws {
        let (switching, sending) = try await sendDuringSwitch()
        gate.open()
        await sending.value
        await switching.value

        #expect(engine.requests.map(\.model) == ["b"])
        #expect(engine.requests.map(\.systemPrompt) == ["prompt-b"])
        #expect(engine.requests.map(\.adapters) == ["lora-b"])
        #expect(chat.messages.map(\.content) == ["Q", "Hi."])
        #expect(!chat.isGenerating)
    }

    /// Back on "a" before "b"'s parameters arrive: the reply is "a"'s.
    @Test
    func switchingBackWhileAMessageWaitsAnswersWithTheCurrentModel() async throws {
        let (switching, sending) = try await sendDuringSwitch()
        await load("a")
        gate.open()
        await sending.value
        await switching.value

        #expect(engine.requests.map(\.model) == ["a"])
        #expect(engine.requests.map(\.systemPrompt) == ["prompt-a"])
    }

    @Test
    func stoppingWhileAMessageWaitsSendsNothing() async throws {
        let (switching, sending) = try await sendDuringSwitch()
        #expect(chat.isGenerating)
        chat.stopGeneration()
        gate.open()
        await sending.value
        await switching.value

        #expect(engine.requests.isEmpty)
        #expect(chat.messages.map(\.content) == ["Q"])
        #expect(!chat.isGenerating)
    }

    /// The earlier question must not be answered in place of the deleted one.
    @Test
    func deletingTheQuestionWhileItWaitsSendsNothing() async throws {
        chat.messages = [UIChatMessage(role: .user, content: "Earlier")]
        let switching = Task { await load("b") }
        try await wait { gate.waiterCount == 1 }
        chat.inputText = "Q"
        let sending = Task { await chat.send() }
        try await wait { chat.messages.count == 2 }
        chat.delete(try #require(chat.messages.last?.id))
        gate.open()
        await sending.value
        await switching.value

        #expect(engine.requests.isEmpty)
        #expect(chat.messages.map(\.content) == ["Earlier"])
        #expect(!chat.isGenerating)
    }

    @Test
    func unloadingWhileAMessageWaitsKeepsTheQuestion() async throws {
        let (switching, sending) = try await sendDuringSwitch()
        await coordinator.unload()
        gate.open()
        await sending.value
        await switching.value

        #expect(engine.requests.isEmpty)
        #expect(!chat.isGenerating)
        // The save is fire-and-forget; the suite's time limit ends the wait.
        while try await conversations.list().first?.messages.map(\.content) != ["Q"] {
            try await Task.sleep(for: .milliseconds(5))
        }
    }

    /// Stop right after sending, before the reply has been asked for.
    @Test
    func stoppingRightAfterSendingShowsNoReply() async throws {
        chat.inputText = "Q"
        let sending = Task { await chat.send() }
        while chat.messages.isEmpty { await Task.yield() }
        chat.stopGeneration()
        await sending.value

        #expect(!chat.messages.contains { $0.content == "Hi." })
        #expect(!chat.isGenerating)
    }
}
