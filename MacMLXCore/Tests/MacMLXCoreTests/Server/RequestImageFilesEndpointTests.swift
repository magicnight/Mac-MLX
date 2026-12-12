import Foundation
import Testing
@testable import MacMLXCore

/// The server decodes each base64 image of a request into a temp file for the
/// engine to read. Agent clients replay their whole history every turn, so a
/// file that outlives its request is a leak that grows with the session.
/// These tests send one image per request and check that its decoded copy is
/// there while the engine generates and gone once the request is over, on
/// every surface and exit path.
///
/// Each test uses its own random image bytes and looks for decoded copies by
/// content, so suites running in parallel in the same temp directory do not
/// see each other's files.
@Suite("RequestImageFilesEndpoint")
struct RequestImageFilesEndpointTests {

    // MARK: Stub

    private struct StubFailure: Error, LocalizedError {
        var errorDescription: String? { "stub engine failed" }
    }

    private enum Script: Sendable {
        /// One chunk, then a clean finish.
        case reply
        /// Fails before producing anything.
        case fail
        /// A chunk every 20 ms until the consumer goes away.
        case endless
    }

    /// Records, as generation starts, whether each image file of the request
    /// is on disk, then plays its script.
    private actor ImageProbeEngine: InferenceEngine {
        nonisolated let engineID: EngineID = .mlxSwift
        private(set) var status: EngineStatus = .idle
        private(set) var loadedModel: LocalModel?
        let version = "image-probe-1"
        /// One entry per image of the last generated request.
        private(set) var imagesOnDiskAtGeneration: [Bool]?
        private(set) var countedImages: [Bool]?

        private let script: Script

        init(_ script: Script) { self.script = script }

        func load(_ model: LocalModel) async throws {
            loadedModel = model
            status = .ready(model: model.id)
        }

        func unload() async throws {
            loadedModel = nil
            status = .idle
        }

        nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerateChunk, Error> {
            let script = self.script
            return AsyncThrowingStream { continuation in
                let task = Task {
                    await self.recordGeneration(Self.imagesOnDisk(request))
                    switch script {
                    case .reply:
                        continuation.yield(GenerateChunk(text: "ok", finishReason: .stop))
                        continuation.finish()
                    case .fail:
                        continuation.finish(throwing: StubFailure())
                    case .endless:
                        while !Task.isCancelled {
                            continuation.yield(GenerateChunk(text: "x"))
                            try? await Task.sleep(for: .milliseconds(20))
                        }
                        continuation.finish()
                    }
                }
                continuation.onTermination = { _ in task.cancel() }
            }
        }

        func countPromptTokens(_ request: GenerateRequest) async throws -> Int {
            countedImages = Self.imagesOnDisk(request)
            return 7
        }

        func healthCheck() async -> Bool { true }

        private func recordGeneration(_ seen: [Bool]) { imagesOnDiskAtGeneration = seen }

        private static func imagesOnDisk(_ request: GenerateRequest) -> [Bool] {
            request.messages.flatMap(\.images).map { FileManager.default.fileExists(atPath: $0.fileURL.path) }
        }
    }

    // MARK: Helpers

    private static let model = "stub-model"

    private func start(_ script: Script, port: Int) async throws -> (ImageProbeEngine, HummingbirdServer, Int) {
        let engine = ImageProbeEngine(script)
        try await engine.load(LocalModel(
            id: Self.model, displayName: "Stub", directory: URL(filePath: "/tmp"), sizeBytes: 0,
            format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
        let server = HummingbirdServer(engine: engine)
        return (engine, server, try await server.start(preferredPort: port))
    }

    /// Image bytes no other test uses. The decoders do not look inside them.
    private func uniqueImage() -> Data {
        Data((0..<48).map { _ in UInt8.random(in: .min ... .max) })
    }

    /// The decoded copies of `image` now in the temp directory.
    private func decodedCopies(of image: Data) -> [URL] {
        let directory = FileManager.default.temporaryDirectory
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { $0.hasPrefix("macmlx-http-img-") }
            .map { directory.appendingPathComponent($0) }
            // Size first: the directory may hold large files from other runs.
            .filter { (try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize) == image.count }
            .filter { (try? Data(contentsOf: $0)) == image }
    }

    /// Waits for the decoded copies of `image` to be removed. The server
    /// removes them as the response finishes, which can be a moment after the
    /// client has read the last byte.
    private func copiesAreRemoved(of image: Data) async -> Bool {
        let deadline = ContinuousClock.now + .seconds(30)
        while ContinuousClock.now < deadline {
            if decodedCopies(of: image).isEmpty { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return false
    }

    private func request(port: Int, path: String, body: [String: Any]) throws -> URLRequest {
        var request = URLRequest(url: try #require(URL(string: "http://127.0.0.1:\(port)\(path)")))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    private func post(port: Int, path: String, body: [String: Any]) async throws -> (Data, HTTPURLResponse) {
        let (data, response) = try await URLSession.shared.data(for: try request(port: port, path: path, body: body))
        return (data, try #require(response as? HTTPURLResponse))
    }

    private func chatBody(_ image: Data, stream: Bool) -> [String: Any] {
        [
            "model": Self.model,
            "stream": stream,
            "messages": [[
                "role": "user",
                "content": [
                    ["type": "text", "text": "What is in this image?"],
                    ["type": "image_url", "image_url": ["url": "data:image/png;base64,\(image.base64EncodedString())"]],
                ],
            ]],
        ]
    }

    private func anthropicBody(_ image: Data, stream: Bool) -> [String: Any] {
        [
            "model": Self.model,
            "max_tokens": 64,
            "stream": stream,
            "messages": [[
                "role": "user",
                "content": [
                    ["type": "text", "text": "What is in this image?"],
                    ["type": "image", "source": [
                        "type": "base64", "media_type": "image/png", "data": image.base64EncodedString(),
                    ]],
                ],
            ]],
        ]
    }

    private func responsesBody(_ image: Data, stream: Bool) -> [String: Any] {
        [
            "model": Self.model,
            "stream": stream,
            "input": [[
                "type": "message",
                "role": "user",
                "content": [
                    ["type": "input_text", "text": "What is in this image?"],
                    ["type": "input_image", "image_url": "data:image/png;base64,\(image.base64EncodedString())"],
                ],
            ]],
        ]
    }

    /// Sends `body`, expects 200, and checks the image was on disk for the
    /// engine and is removed afterwards.
    private func expectRemovedAfterGeneration(
        port: Int, path: String, body: (Data) -> [String: Any]
    ) async throws {
        let (engine, server, port) = try await start(.reply, port: port)
        let image = uniqueImage()
        let (data, response) = try await post(port: port, path: path, body: body(image))
        #expect(response.statusCode == 200, "\(String(decoding: data, as: UTF8.self))")
        #expect(await engine.imagesOnDiskAtGeneration == [true], "the engine must find the image it was handed")
        #expect(await copiesAreRemoved(of: image))
        await server.stop()
    }

    // MARK: Success, every surface

    @Test
    func chatCompletionsRemovesItsImage() async throws {
        try await expectRemovedAfterGeneration(port: 25_000, path: "/v1/chat/completions") {
            chatBody($0, stream: false)
        }
    }

    @Test
    func streamingChatCompletionsRemovesItsImage() async throws {
        try await expectRemovedAfterGeneration(port: 25_010, path: "/v1/chat/completions") {
            chatBody($0, stream: true)
        }
    }

    @Test
    func anthropicMessagesRemovesItsImage() async throws {
        try await expectRemovedAfterGeneration(port: 25_020, path: "/v1/messages") {
            anthropicBody($0, stream: false)
        }
    }

    @Test
    func streamingAnthropicMessagesRemovesItsImage() async throws {
        try await expectRemovedAfterGeneration(port: 25_030, path: "/v1/messages") {
            anthropicBody($0, stream: true)
        }
    }

    @Test
    func responsesRemovesItsImage() async throws {
        try await expectRemovedAfterGeneration(port: 25_040, path: "/v1/responses") {
            responsesBody($0, stream: false)
        }
    }

    @Test
    func streamingResponsesRemovesItsImage() async throws {
        try await expectRemovedAfterGeneration(port: 25_050, path: "/v1/responses") {
            responsesBody($0, stream: true)
        }
    }

    @Test
    func countTokensRemovesItsImage() async throws {
        let (engine, server, port) = try await start(.reply, port: 25_060)
        let image = uniqueImage()
        var body = anthropicBody(image, stream: false)
        body["max_tokens"] = nil
        let (data, response) = try await post(port: port, path: "/v1/messages/count_tokens", body: body)
        #expect(response.statusCode == 200, "\(String(decoding: data, as: UTF8.self))")
        #expect(await engine.countedImages == [true])
        #expect(await copiesAreRemoved(of: image))
        await server.stop()
    }

    // MARK: Other exit paths

    /// A request rejected after its images were decoded never reaches the
    /// engine. Images with `response_format` is such a 400.
    @Test
    func rejectedRequestRemovesItsImage() async throws {
        let (engine, server, port) = try await start(.reply, port: 25_070)
        let image = uniqueImage()
        var body = chatBody(image, stream: false)
        body["response_format"] = ["type": "json_object"]
        let (_, response) = try await post(port: port, path: "/v1/chat/completions", body: body)
        #expect(response.statusCode == 400)
        #expect(await engine.imagesOnDiskAtGeneration == nil)
        #expect(await copiesAreRemoved(of: image))
        await server.stop()
    }

    /// A history with a decodable image followed by a malformed tool block
    /// fails to decode after the image file was written.
    @Test
    func undecodableHistoryRemovesTheImagesItDecoded() async throws {
        let (_, server, port) = try await start(.reply, port: 25_080)
        let image = uniqueImage()
        var body = anthropicBody(image, stream: false)
        let first = try #require((body["messages"] as? [[String: Any]])?.first)
        body["messages"] = [
            first,
            ["role": "user", "content": [["type": "tool_result", "content": "orphan"]]],
        ]
        let (_, response) = try await post(port: port, path: "/v1/messages", body: body)
        #expect(response.statusCode == 400)
        #expect(await copiesAreRemoved(of: image))
        await server.stop()
    }

    @Test(arguments: [false, true])
    func engineFailureRemovesTheImage(stream: Bool) async throws {
        let (engine, server, port) = try await start(.fail, port: stream ? 25_100 : 25_090)
        let image = uniqueImage()
        _ = try await post(port: port, path: "/v1/chat/completions", body: chatBody(image, stream: stream))
        #expect(await engine.imagesOnDiskAtGeneration == [true])
        #expect(await copiesAreRemoved(of: image))
        await server.stop()
    }

    /// The client reads the start of a stream and goes away while the engine
    /// is still generating.
    @Test(.timeLimit(.minutes(2)))
    func clientDisconnectRemovesTheImage() async throws {
        let (engine, server, port) = try await start(.endless, port: 25_110)
        let image = uniqueImage()
        let urlRequest = try request(port: port, path: "/v1/chat/completions", body: chatBody(image, stream: true))
        let reader = Task {
            let (bytes, _) = try await URLSession.shared.bytes(for: urlRequest)
            for try await line in bytes.lines where line.hasPrefix("data:") { return }
        }
        try await reader.value
        // The stream is under way, so the engine has been handed the image.
        #expect(await engine.imagesOnDiskAtGeneration == [true])
        // `reader` returned out of the byte stream, which cancels the request.
        #expect(await copiesAreRemoved(of: image))
        await server.stop()
    }
}
