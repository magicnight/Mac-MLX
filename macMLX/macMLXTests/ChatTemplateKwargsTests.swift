import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// The per-model chat-template arguments (`templateKwargs` in the model's
/// parameter file) reach the engine from the chat window, as they do from the
/// server, the CLI and the MCP bridge.
@Suite("ChatTemplateKwargs", .timeLimit(.minutes(1)))
@MainActor
struct ChatTemplateKwargsTests {

    private let scratch: URL

    init() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-chat-kwargs-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    /// Sends one message to model "m", whose stored parameters are `stored`,
    /// and returns the requests the engine got. With `toolLoop`, the model's
    /// first reply is a tool call, so there are two.
    private func requestsSent(
        stored: ModelParameters, toolLoop: Bool = false
    ) async throws -> [GenerateRequest] {
        let call = ScriptedPoolEngine.Reply(
            [""], toolCalls: [ToolCallRequest(id: "c", name: "w", arguments: [:])])
        let engine = ScriptedPoolEngine(
            opensThink: false, replies: (toolLoop ? [call] : []) + [.init(["Hi."])])
        let logs = try LoggerStore(storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        let coordinator = EngineCoordinator(logs: LogManager(store: logs), engineFactory: { _ in engine })
        _ = await coordinator.load(LocalModel(
            id: "m", displayName: "m", directory: scratch.appendingPathComponent("missing", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        try #require(coordinator.currentModel?.id == "m")

        let store = ModelParametersStore(directory: scratch.appendingPathComponent("params", isDirectory: true))
        try await store.save(stored, for: "m")
        let parameters = ParametersViewModel(store: store)
        await parameters.loadForModel("m")
        let chat = ChatViewModel(
            coordinator: coordinator,
            store: ConversationStore(directory: scratch.appendingPathComponent("conversations", isDirectory: true)),
            parameters: parameters)
        if toolLoop {
            chat.toolSessionProvider = {
                ToolCallingSession(
                    generate: coordinator.toolLoopGenerator, callTool: { _, _, _ in "" }, toolIndex: ["w": "s"])
            }
        }
        chat.inputText = "Q1"
        await chat.send()
        return engine.requests
    }

    @Test
    func theModelsTemplateArgumentsAreSent() async throws {
        let requests = try await requestsSent(
            stored: ModelParameters(templateKwargs: ["enable_thinking": .bool(false)]))
        #expect(requests.map(\.templateKwargs) == [["enable_thinking": .bool(false)]])
    }

    @Test
    func theToolLoopSendsThemOnEveryRound() async throws {
        let requests = try await requestsSent(
            stored: ModelParameters(templateKwargs: ["enable_thinking": .bool(false)]), toolLoop: true)
        #expect(requests.map(\.templateKwargs)
            == [["enable_thinking": .bool(false)], ["enable_thinking": .bool(false)]])
    }

    @Test
    func aModelWithoutThemSendsNone() async throws {
        let requests = try await requestsSent(stored: ModelParameters())
        #expect(requests.map(\.templateKwargs) == [nil])
    }
}
