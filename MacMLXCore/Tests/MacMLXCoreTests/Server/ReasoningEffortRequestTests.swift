import Foundation
import Testing

@testable import MacMLXCore

/// The template variables a request's reasoning effort becomes, per endpoint,
/// as the engine receives them.
///
/// Port assignments: 25_800 + 10 per endpoint, + 100 per test.
@Suite("ReasoningEffortRequest", .timeLimit(.minutes(1)))
struct ReasoningEffortRequestTests {

    enum Endpoint: Int, CaseIterable {
        case chat, responses, messages, countTokens

        var path: String {
            switch self {
            case .chat: "/v1/chat/completions"
            case .responses: "/v1/responses"
            case .messages: "/v1/messages"
            case .countTokens: "/v1/messages/count_tokens"
            }
        }

        func body(effort: Any?) -> [String: Any] {
            var body: [String: Any] = ["model": "m"]
            switch self {
            case .chat:
                body["messages"] = [["role": "user", "content": "hi"]]
                body["reasoning_effort"] = effort
            case .responses:
                body["input"] = "hi"
                body["reasoning"] = effort.map { ["effort": $0] }
            case .messages, .countTokens:
                body["messages"] = [["role": "user", "content": "hi"]]
                body["max_tokens"] = 16
                body["output_config"] = effort.map { ["effort": $0] }
            }
            return body
        }
    }

    private actor CapturingEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        private(set) var status: EngineStatus = .idle
        private(set) var loadedModel: LocalModel?
        let version = "effort-stub-1"
        private(set) var captured: GenerateRequest?

        func load(_ model: LocalModel) async throws {
            loadedModel = model
            status = .ready(model: model.id)
        }
        func unload() async throws { loadedModel = nil; status = .idle }
        func healthCheck() async -> Bool { true }
        func countPromptTokens(_ request: GenerateRequest) async throws -> Int {
            captured = request
            return 1
        }
        func clear() { captured = nil }
        private func capture(_ request: GenerateRequest) { captured = request }
        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            AsyncThrowingStream { continuation in
                Task {
                    await self.capture(request)
                    continuation.yield(GenerateChunk(
                        text: "{}", finishReason: .stop, usage: TokenUsage(promptTokens: 1, completionTokens: 1)))
                    continuation.finish()
                }
            }
        }
    }

    /// Posts each body in turn to one server and returns what the engine was
    /// given as template variables, nil when it was given none.
    private func kwargs(
        _ endpoint: Endpoint, port preferredPort: Int, configured: [String: JSONValue]? = nil,
        bodies: [[String: Any]]
    ) async throws -> [[String: JSONValue]?] {
        let directory = FileManager.default.temporaryDirectory
            .appending(path: "macmlx-effort-params-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ModelParametersStore(directory: directory)
        if let configured {
            var parameters = ModelParameters.default
            parameters.templateKwargs = configured
            try await store.save(parameters, for: "m")
        }
        let engine = CapturingEngine()
        try await engine.load(LocalModel(
            id: "m", displayName: "m", directory: URL(filePath: "/tmp/m"), sizeBytes: 0, format: .mlx,
            quantization: nil, parameterCount: nil, architecture: nil))
        let server = HummingbirdServer(engineProvider: { engine }, parameters: store)
        let port = try await server.start(preferredPort: preferredPort + endpoint.rawValue * 10)
        var results: [[String: JSONValue]?] = []
        do {
            for body in bodies {
                await engine.clear()
                var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(endpoint.path)")!)
                request.httpMethod = "POST"
                request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                request.httpBody = try JSONSerialization.data(withJSONObject: body)
                let (data, response) = try await URLSession.shared.data(for: request)
                #expect((response as? HTTPURLResponse)?.statusCode == 200, "\(String(decoding: data, as: UTF8.self))")
                results.append(try #require(await engine.captured).templateKwargs)
            }
        } catch {
            await server.stop()
            throw error
        }
        await server.stop()
        return results
    }

    @Test(arguments: Endpoint.allCases)
    func aLevelReachesTheTemplateAndTheTwoLowestSwitchThinkingOff(_ endpoint: Endpoint) async throws {
        let levels = ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"]
        let sent = try await kwargs(endpoint, port: 25_800, bodies: levels.map { endpoint.body(effort: $0) })
        for (level, variables) in zip(levels, sent) {
            var expected: [String: JSONValue] = ["reasoning_effort": .string(level)]
            if ["none", "off", "minimal"].contains(level) { expected["enable_thinking"] = .bool(false) }
            #expect(variables == expected, "\(level)")
        }
    }

    /// No field, null, a word that is no level and a value that is no text:
    /// all served, none of them changes the configured variables.
    @Test(arguments: Endpoint.allCases)
    func anythingElseLeavesTheConfiguredVariablesAlone(_ endpoint: Endpoint) async throws {
        let configured: [String: JSONValue] = ["reasoning_effort": .string("low"), "other": .int(1)]
        let efforts: [Any?] = [nil, NSNull(), "thorough", 7]
        let sent = try await kwargs(
            endpoint, port: 25_900, configured: configured, bodies: efforts.map { endpoint.body(effort: $0) })
        #expect(sent == Array(repeating: configured, count: efforts.count))
    }

    /// The request's level replaces the configured one; thinking the user
    /// switched off for the model stays off.
    @Test(arguments: Endpoint.allCases)
    func aLevelReplacesTheConfiguredOneAndDoesNotSwitchThinkingOn(_ endpoint: Endpoint) async throws {
        let sent = try await kwargs(
            endpoint, port: 26_000,
            configured: ["reasoning_effort": .string("low"), "enable_thinking": .bool(false)],
            bodies: [endpoint.body(effort: "high")])
        #expect(sent == [["reasoning_effort": .string("high"), "enable_thinking": .bool(false)]])
    }

    /// What must switch thinking off does so whatever level came with it.
    @Test(arguments: Endpoint.allCases)
    func aLevelDoesNotUndoThinkingOff(_ endpoint: Endpoint) async throws {
        var body = endpoint.body(effort: "high")
        switch endpoint {
        case .chat: body["response_format"] = ["type": "json_object"]
        case .responses: body["text"] = ["format": ["type": "json_object"]]
        case .messages, .countTokens: body["thinking"] = ["type": "disabled"]
        }
        let sent = try await kwargs(
            endpoint, port: 26_100, configured: ["enable_thinking": .bool(true)], bodies: [body])
        #expect(sent.first??["enable_thinking"] == .bool(false))
    }

    /// Fields these endpoints ignored whole before keep being served in any shape.
    @Test
    func anOutputConfigOfAnotherShapeIsServed() async throws {
        // Deeper than `JSONValue` decodes.
        var schema: [String: Any] = ["type": "object"]
        for _ in 0..<80 { schema = ["items": schema] }
        let bodies = ["x", ["format": ["type": "json_schema", "schema": schema]]].map { (config: Any) in
            var body = Endpoint.messages.body(effort: nil)
            body["output_config"] = config
            return body
        }
        #expect(try await kwargs(.messages, port: 26_200, bodies: bodies) == [nil, nil])
    }
}
