import Foundation
import Testing

@testable import MacMLXCore

/// An error that ends a stream is sent as JSON. Its text can come from a chat
/// template, so it may hold quotes, backslashes and line breaks.
///
/// Ports: 25_700 to 25_740.
@Suite("StreamedErrorFrame", .timeLimit(.minutes(1)))
struct StreamedErrorFrameTests {

    private static let text = "Bad \"role\" in C:\\chat\nline\ttwo"

    private actor RefusingEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        private(set) var status: EngineStatus = .idle
        private(set) var loadedModel: LocalModel?
        let version = "refusing-1"

        func load(_ model: LocalModel) async throws {
            loadedModel = model
            status = .ready(model: model.id)
        }
        func unload() async throws {
            loadedModel = nil
            status = .idle
        }
        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            AsyncThrowingStream { $0.finish(throwing: EngineError.invalidAudioModelID(reason: StreamedErrorFrameTests.text)) }
        }
        func healthCheck() async -> Bool { true }
    }

    @Test(arguments: [
        (path: "/v1/chat/completions", port: 25_700),
        (path: "/v1/completions", port: 25_710),
        (path: "/v1/messages", port: 25_720),
        (path: "/api/chat", port: 25_730),
        (path: "/api/generate", port: 25_740),
    ])
    func theTextArrivesUnchanged(path: String, port: Int) async throws {
        let engine = RefusingEngine()
        try await engine.load(LocalModel(
            id: "m", displayName: "m", directory: URL(filePath: "/tmp"), sizeBytes: 0,
            format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        let server = HummingbirdServer(engineProvider: { engine })
        let bound = try await server.start(preferredPort: port)
        var request = URLRequest(url: try #require(URL(string: "http://127.0.0.1:\(bound)\(path)")))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "m", "stream": true, "max_tokens": 8, "prompt": "Hi",
            "messages": [["role": "user", "content": "Hi"]],
        ])
        let (data, _) = try await URLSession.shared.data(for: request)
        await server.stop()

        // One JSON document per line, bare or after `data: `.
        let errors = String(decoding: data, as: UTF8.self).split(separator: "\n").compactMap { line -> String? in
            let payload = line.hasPrefix("data: ") ? line.dropFirst(6) : line
            guard let frame = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any]
            else { return nil }
            return (frame["error"] as? [String: Any])?["message"] as? String ?? frame["error"] as? String
        }
        #expect(errors == [Self.text])
    }
}
