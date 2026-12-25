import Foundation
import Testing
@testable import MacMLXCore

/// Where `system` and `developer` turns of a `/v1/chat/completions` request
/// go. OpenAI clients send `developer` in place of `system`; it used to be
/// dropped without a word, and so was every system turn after the first.
///
/// Port assignments (spaced by 10):
///   developerTurnIsTheSystemPrompt        : 25_500
///   leadingInstructionTurnsAreJoined      : 25_510
///   laterInstructionTurnStaysInPlace      : 25_520
///   instructionAfterAToolResultIsAUserTurn: 25_530
///   aSingleSystemTurnIsUnchanged          : 25_540
///   anImageOnAnInstructionTurnIsNoted     : 25_550
@Suite("ChatCompletionsSystemTurns")
struct ChatCompletionsSystemTurnsTests {

    /// Answers "ok" and keeps the request it was asked to generate for.
    private actor RecordingEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        private(set) var status: EngineStatus = .idle
        private(set) var loadedModel: LocalModel?
        let version = "system-turns-1"
        private(set) var captured: GenerateRequest?

        func load(_ model: LocalModel) async throws {
            loadedModel = model
            status = .ready(model: model.id)
        }

        func unload() async throws {
            loadedModel = nil
            status = .idle
        }

        private func capture(_ request: GenerateRequest) { captured = request }

        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            AsyncThrowingStream { continuation in
                Task {
                    await self.capture(request)
                    continuation.yield(GenerateChunk(text: "ok", finishReason: .stop))
                    continuation.finish()
                }
            }
        }

        func healthCheck() async -> Bool { true }
    }

    /// The system prompt and `role: content` turns the engine was handed.
    private func handed(
        _ messages: [[String: Any]], port: Int
    ) async throws -> (system: String?, turns: [String]) {
        let engine = RecordingEngine()
        try await engine.load(LocalModel(
            id: "stub-model", displayName: "stub-model", directory: URL(filePath: "/tmp"), sizeBytes: 0,
            format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        let server = HummingbirdServer(engine: engine)
        let bound = try await server.start(preferredPort: port)
        var req = URLRequest(url: try #require(URL(string: "http://127.0.0.1:\(bound)/v1/chat/completions")))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(
            withJSONObject: ["model": "stub-model", "messages": messages] as [String: Any])
        let (_, response) = try await URLSession.shared.data(for: req)
        await server.stop()
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let request = try #require(await engine.captured)
        return (request.systemPrompt, request.messages.map { "\($0.role.rawValue): \($0.content)" })
    }

    private func turn(_ role: String, _ content: String) -> [String: Any] { ["role": role, "content": content] }

    @Test
    func developerTurnIsTheSystemPrompt() async throws {
        let (system, turns) = try await handed(
            [turn("developer", "Be brief."), turn("user", "Hi")], port: 25_500)
        #expect(system == "Be brief.")
        #expect(turns == ["user: Hi"])
    }

    @Test
    func leadingInstructionTurnsAreJoined() async throws {
        let (system, turns) = try await handed(
            [turn("system", "A"), turn("developer", "B"), turn("user", "Hi")], port: 25_510)
        #expect(system == "A\n\nB")
        #expect(turns == ["user: Hi"])
    }

    @Test
    func laterInstructionTurnStaysInPlace() async throws {
        let (system, turns) = try await handed(
            [
                turn("system", "A"), turn("user", "Q1"), turn("assistant", "R1"),
                turn("user", "Q2"), turn("developer", "B"),
            ], port: 25_520)
        #expect(system == "A")
        #expect(turns == ["user: Q1", "assistant: R1", "user: Q2\n\nB"])
    }

    /// As on `/v1/responses`: inside the tool result the model could take the
    /// instruction for untrusted tool output.
    @Test
    func instructionAfterAToolResultIsAUserTurn() async throws {
        let (_, turns) = try await handed(
            [
                turn("user", "Weather?"),
                [
                    "role": "assistant", "content": "",
                    "tool_calls": [[
                        "id": "c1", "type": "function", "function": ["name": "w", "arguments": "{}"],
                    ]],
                ],
                ["role": "tool", "tool_call_id": "c1", "content": "18C"],
                turn("developer", "Use Celsius."),
            ], port: 25_530)
        #expect(turns == ["user: Weather?", "assistant: ", "tool: 18C", "user: Use Celsius."])
    }

    @Test
    func aSingleSystemTurnIsUnchanged() async throws {
        let (system, turns) = try await handed(
            [turn("system", "A"), turn("user", "Hi")], port: 25_540)
        #expect(system == "A")
        #expect(turns == ["user: Hi"])
    }

    /// As on the other two endpoints: the image cannot go where the text goes.
    @Test
    func anImageOnAnInstructionTurnIsNoted() async throws {
        let (system, _) = try await handed(
            [
                ["role": "developer", "content": [
                    ["type": "text", "text": "Match this."],
                    ["type": "image_url", "image_url": ["url": "data:image/png;base64,AAAA"]],
                ]],
                turn("user", "Hi"),
            ], port: 25_550)
        #expect(system == "Match this.\n[image omitted from a system message]")
    }
}
