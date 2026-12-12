import Foundation
import Testing
@testable import MacMLXCore

/// A cold swap to a model the engine refuses as too large for the machine
/// answers with the engine's message on every chat surface.
@Suite("OversizedModelEndpoint")
struct OversizedModelEndpointTests {

    private static let loaded = "stub-model"
    private static let oversized = "oversized-model"

    /// Refuses `oversized` the way `MLXSwiftEngine` does.
    private actor RefusingEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        private(set) var status: EngineStatus = .idle
        private(set) var loadedModel: LocalModel?
        let version = "refusing-stub-1"

        func checkCanLoad(_ model: LocalModel) async throws {
            if model.id == OversizedModelEndpointTests.oversized {
                throw EngineError.modelTooLargeForMemory(
                    model: model.id, weightBytes: 120_000_000_000, physicalBytes: 64_000_000_000)
            }
        }

        func load(_ model: LocalModel) async throws {
            try await checkCanLoad(model)
            loadedModel = model
            status = .ready(model: model.id)
        }

        func unload() async throws {
            loadedModel = nil
            status = .idle
        }

        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            AsyncThrowingStream { continuation in
                continuation.yield(GenerateChunk(text: "ok", finishReason: .stop))
                continuation.finish()
            }
        }

        func healthCheck() async -> Bool { true }
    }

    private func localModel(_ id: String) -> LocalModel {
        LocalModel(
            id: id, displayName: id, directory: URL(filePath: "/tmp"), sizeBytes: 0,
            format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
    }

    private static let surfaces: [(path: String, port: Int)] = [
        ("/v1/chat/completions", 25_200), ("/v1/messages", 25_230), ("/v1/responses", 25_260),
    ]

    @Test(arguments: [0, 1, 2])
    func theRefusalReachesTheClient(surface: Int) async throws {
        let (path, preferredPort) = Self.surfaces[surface]
        let engine = RefusingEngine()
        try await engine.load(localModel(Self.loaded))
        let oversized = localModel(Self.oversized)
        let server = HummingbirdServer(
            engine: engine, modelResolver: { $0 == Self.oversized ? oversized : nil })
        let port = try await server.start(preferredPort: preferredPort)

        var body: [String: Any] = ["model": Self.oversized, "max_tokens": 16]
        if path == "/v1/responses" {
            body["input"] = "hi"
        } else {
            body["messages"] = [["role": "user", "content": "hi"]]
        }
        var request = URLRequest(url: try #require(URL(string: "http://127.0.0.1:\(port)\(path)")))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: request)
        await server.stop()

        let text = String(decoding: data, as: UTF8.self)
        #expect((response as? HTTPURLResponse)?.statusCode == 500, "\(text)")
        #expect(text.contains("too large for this Mac"), "\(text)")
        #expect(text.contains("allowOversizedModels"), "\(text)")
        // The model that was resident is still the one loaded.
        #expect(await engine.loadedModel?.id == Self.loaded)
    }
}
