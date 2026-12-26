import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// The model is switched while a tool call runs. The rounds after it carry the
/// first model's prompt and adapter, so they go to that model or nowhere.
@Suite("ChatToolLoopSwitch", .timeLimit(.minutes(1)))
@MainActor
struct ChatToolLoopSwitchTests {

    private let other = ScriptedPoolEngine(opensThink: false, replies: [.init(["Wrong model."])])
    private let scratch = FileManager.default.temporaryDirectory
        .appendingPathComponent("macmlx-tool-switch-\(UUID().uuidString)", isDirectory: true)

    private func load(_ id: String, _ coordinator: EngineCoordinator) async {
        let model = LocalModel(
            id: id, displayName: id, directory: URL(fileURLWithPath: "/nonexistent/\(id)", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
        if case .failure(let error) = await coordinator.load(model, interactive: false) {
            Issue.record("load of \(id) failed: \(error)")
        }
    }

    /// Ask "a", which calls a tool, and run `meanwhile` during that call.
    /// "a" gives `answer` to the tool's result.
    private func ask(
        answer: ScriptedPoolEngine.Reply,
        meanwhile: (EngineCoordinator) async -> Void
    ) async throws -> (first: ScriptedPoolEngine, coordinator: EngineCoordinator, chat: ChatViewModel) {
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let first = ScriptedPoolEngine(opensThink: false, replies: [
            .init([""], toolCalls: [ToolCallRequest(id: "c", name: "w", arguments: [:])]), answer,
        ])
        let other = self.other
        let logs = try LoggerStore(storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        let coordinator = EngineCoordinator(
            logs: LogManager(store: logs), engineFactory: { $0.id == "a" ? first : other })
        await load("a", coordinator)

        let parameters = ParametersViewModel(store: ModelParametersStore(
            directory: scratch.appendingPathComponent("params", isDirectory: true)))
        await parameters.loadForModel("a")
        let chat = ChatViewModel(
            coordinator: coordinator,
            store: ConversationStore(directory: scratch.appendingPathComponent("conversations", isDirectory: true)),
            parameters: parameters)
        let gate = AsyncGate()
        chat.toolSessionProvider = {
            ToolCallingSession(
                generate: coordinator.toolLoopGenerator,
                callTool: { _, _, _ in
                    await gate.wait()
                    return "18C"
                },
                toolIndex: ["w": "s"])
        }
        chat.inputText = "Weather?"
        let sending = Task { await chat.send() }
        while gate.waiterCount == 0 { try await Task.sleep(for: .milliseconds(5)) }
        await meanwhile(coordinator)
        gate.open()
        await sending.value
        return (first, coordinator, chat)
    }

    @Test
    func theReplyIsFinishedByTheModelThatBeganIt() async throws {
        let (first, coordinator, chat) = try await ask(answer: .init(["18 degrees."])) { await load("b", $0) }

        #expect(first.requests.count == 2)
        #expect(other.requests.isEmpty)
        #expect(chat.messages.last?.content == "18 degrees.")
        #expect(coordinator.currentModel?.id == "b")
        #expect(coordinator.status == .ready(model: "b"))
    }

    @Test
    func theReplyEndsWithAnErrorWhenItsModelIsGone() async throws {
        let (first, coordinator, chat) = try await ask(answer: .init(["18 degrees."])) {
            await load("b", $0)
            await $0.pool.unload("a")
        }

        #expect(first.requests.count == 1)
        #expect(other.requests.isEmpty)
        #expect(chat.messages.last?.content == "[Error: Model is not loaded: a.]")
        #expect(!chat.isGenerating)
        #expect(coordinator.currentModel?.id == "b")
        #expect(coordinator.status == .ready(model: "b"))
    }

    /// The current model did not fail, so it must not be shown as failed.
    @Test
    func aFailureOfTheFirstModelIsNotTheCurrentOnes() async throws {
        let (first, coordinator, chat) = try await ask(answer: .init([], ending: .fail(.engineNotReady))) {
            await load("b", $0)
        }

        #expect(first.requests.count == 2)
        #expect(chat.messages.last?.content.contains("[Error: ") == true)
        #expect(coordinator.status == .ready(model: "b"))
    }
}
