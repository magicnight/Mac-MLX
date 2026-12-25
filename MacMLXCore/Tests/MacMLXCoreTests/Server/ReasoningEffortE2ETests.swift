import Foundation
import XCTest

@testable import MacMLXCore

/// Gated, real-model check that a request's reasoning effort changes what a
/// thinking model does, through `HummingbirdServer` on both protocols.
///
/// Skipped unless a Metal runtime is present and `MACMLX_EFFORT_MODEL_DIR` is
/// the absolute path of a thinking model whose template reads
/// `enable_thinking` (run with a Qwen3.5-4B checkpoint):
///   TEST_RUNNER_MACMLX_EFFORT_MODEL_DIR=/path/to/model \
///     xcodebuild test -scheme MacMLXCore -destination 'platform=macOS' \
///     -skipMacroValidation -skipPackagePluginValidation \
///     -only-testing:MacMLXCoreTests/ReasoningEffortE2ETests
final class ReasoningEffortE2ETests: XCTestCase {

    private struct Reply {
        let reasoning: String
        let answer: String
    }

    func testNoneAnswersWithoutThinkingAndLevelsThink() async throws {
        try requireMLXRuntimeOrSkip()
        guard let path = ProcessInfo.processInfo.environment["MACMLX_EFFORT_MODEL_DIR"] else {
            throw XCTSkip("Set MACMLX_EFFORT_MODEL_DIR to run the reasoning-effort check")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let parameters = FileManager.default.temporaryDirectory
            .appending(path: "macmlx-effort-e2e-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: parameters) }
        let engine = MLXSwiftEngine(promptCache: PromptCacheConfig(coldEnabled: false))
        try await engine.load(LocalModel(
            id: "m", displayName: "m", directory: directory, sizeBytes: 0, format: .mlx,
            quantization: nil, parameterCount: nil, architecture: nil))
        let server = HummingbirdServer(
            engineProvider: { engine }, parameters: ModelParametersStore(directory: parameters))
        let port = try await server.start(preferredPort: 26_300)
        do {
            // Every level is a 200, whatever words the template has.
            for level in [nil, "none", "minimal", "low", "medium", "high", "xhigh", "max"] as [String?] {
                let off = level == "none" || level == "minimal"
                let chat = try await chat(port: port, effort: level)
                XCTAssertEqual(chat.reasoning.isEmpty, off, "chat \(level ?? "absent"): \(chat)")
                let messages = try await messages(port: port, effort: level)
                XCTAssertEqual(messages.reasoning.isEmpty, off, "messages \(level ?? "absent"): \(messages)")
                if off {
                    XCTAssertTrue(chat.answer.contains("4"), chat.answer)
                    XCTAssertTrue(messages.answer.contains("4"), messages.answer)
                }
            }
        } catch {
            await server.stop()
            try await engine.unload()
            throw error
        }
        await server.stop()
        try await engine.unload()
    }

    private static let question = [["role": "user", "content": "What is 2 + 2? Reply with the number."]]

    private func chat(port: Int, effort: String?) async throws -> Reply {
        var body: [String: Any] = [
            "model": "m", "temperature": 0, "max_tokens": 48, "stream": true, "messages": Self.question,
        ]
        body["reasoning_effort"] = effort
        let deltas = try await events(port: port, path: "/v1/chat/completions", body: body)
            .compactMap { ($0["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any] }
        return Reply(
            reasoning: deltas.compactMap { $0["reasoning_content"] as? String }.joined(),
            answer: deltas.compactMap { $0["content"] as? String }.joined())
    }

    private func messages(port: Int, effort: String?) async throws -> Reply {
        var body: [String: Any] = [
            "model": "m", "temperature": 0, "max_tokens": 48, "stream": true, "messages": Self.question,
            "thinking": ["type": "adaptive"],
        ]
        body["output_config"] = effort.map { ["effort": $0] }
        let deltas = try await events(port: port, path: "/v1/messages", body: body)
            .compactMap { $0["delta"] as? [String: Any] }
        return Reply(
            reasoning: deltas.compactMap { $0["thinking"] as? String }.joined(),
            answer: deltas.compactMap { $0["text"] as? String }.joined())
    }

    /// The JSON payloads of a streamed reply. Streaming, because a
    /// non-streaming reply cut off while thinking comes back as content.
    private func events(port: Int, path: String, body: [String: Any]) async throws -> [[String: Any]] {
        var request = URLRequest(url: try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)\(path)")))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 300
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: request)
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200, text)
        XCTAssertFalse(text.contains("\"error\""), text)
        return text.split(whereSeparator: \.isNewline)
            .filter { $0.hasPrefix("data: {") }
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.dropFirst(6).utf8)) as? [String: Any] }
    }
}
