// Copyright © 2026 macMLX. English comments only.

import Foundation
import MLXLMCommon
import XCTest

@testable import MacMLXCore

/// Gated, real-weights check that `kv_bits` requests share the prompt cache
/// (docs/superpowers/specs/2026-12-05-kv-bits-prompt-cache-design.md): a
/// growing conversation sent with `kv_bits: 4` reuses its prefix and answers
/// as the same turns do cold with `kv_bits: 4`, and a plain turn afterwards
/// reuses what the `kv_bits` turns left. Greedy decoding, so a divergence in
/// what the hit hands the iterator shows up as different text.
///
/// Gemma 4 has sliding-window layers, which never quantize: they keep
/// growing after the full-attention layers are replaced, and the turn
/// rewinds them to the replaced layers before it stores the entry, so
/// `kv_bits` turns reuse the cache turn after turn as plain turns do. Qwen 3.5
/// (linear attention, which cannot rewind) reuses nothing on a conversation
/// this short with or without `kv_bits`, so it is not the model for this
/// check. The dense case is `FullPathVLMEngineTests` on a tiny model.
///
/// Self-skips unless ALL hold:
///   1. `requireMLXRuntimeOrSkip()` (real Metal, i.e. xcodebuild),
///   2. env `MACMLX_RUN_KV_BITS_E2E=1`,
///   3. a model is on disk: env `MACMLX_KV_BITS_MODEL` names a directory
///      under `~/.mac-mlx/models`, else `gemma-4-e2b-it-8bit` or
///      `gemma-4-e4b-it-8bit`.
final class KVBitsPromptCacheSmokeTests: XCTestCase {

    private func modelDirectory() -> URL? {
        let root = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
            .appending(path: ".mac-mlx/models", directoryHint: .isDirectory)
        var candidates: [String] = []
        if let override = ProcessInfo.processInfo.environment["MACMLX_KV_BITS_MODEL"] {
            candidates.append(override)
        }
        candidates.append(contentsOf: ["gemma-4-e2b-it-8bit", "gemma-4-e4b-it-8bit"])
        for name in candidates {
            let dir = root.appending(path: name, directoryHint: .isDirectory)
            if FileManager.default.fileExists(atPath: dir.path) { return dir }
        }
        return nil
    }

    private func request(_ model: String, _ messages: [ChatMessage], kvBits: Int?) -> GenerateRequest {
        var parameters = GenerationParameters(temperature: 0, topP: 1, maxTokens: 24, stream: true)
        parameters.kvBits = kvBits
        return GenerateRequest(model: model, messages: messages, parameters: parameters)
    }

    private func collect(
        _ engine: MLXSwiftEngine, _ request: GenerateRequest
    ) async throws -> (text: String, cached: Int) {
        var text = ""
        var cached = 0
        for try await chunk in engine.generate(request) {
            text += chunk.text
            if let usage = chunk.usage { cached = usage.cachedPromptTokens ?? 0 }
        }
        return (text, cached)
    }

    func testKVBitsTurnsReuseTheCacheAndAnswerAsTheyDoCold() async throws {
        try requireMLXRuntimeOrSkip()
        guard ProcessInfo.processInfo.environment["MACMLX_RUN_KV_BITS_E2E"] == "1" else {
            throw XCTSkip("Set MACMLX_RUN_KV_BITS_E2E=1 to run the kv_bits prompt-cache E2E")
        }
        guard let modelDir = modelDirectory() else {
            throw XCTSkip("No model found (set MACMLX_KV_BITS_MODEL to a dir name)")
        }
        let modelID = modelDir.lastPathComponent
        let model = LocalModel(
            id: modelID, displayName: modelID, directory: modelDir,
            sizeBytes: 0, format: .mlx, quantization: nil,
            parameterCount: nil, architecture: nil)

        let roots = [0, 1].map { _ in
            FileManager.default.temporaryDirectory
                .appending(path: "kv-bits-e2e-\(UUID().uuidString)", directoryHint: .isDirectory)
        }
        addTeardownBlock { for root in roots { try? FileManager.default.removeItem(at: root) } }
        let warm = MLXSwiftEngine(promptCacheRoot: roots[0])
        let oracle = MLXSwiftEngine(promptCacheRoot: roots[1])
        try await warm.load(model)
        try await oracle.load(model)

        var messages: [ChatMessage] = [
            ChatMessage(
                role: .system,
                content: "You are a terse assistant. Answer every question in one short sentence."),
            ChatMessage(role: .user, content: "Reply with exactly one short sentence about apples."),
        ]
        let followUps = ["Now one about oranges.", "Now one about pears."]

        var lastAnswer = ""
        for turn in 0..<3 {
            let req = request(modelID, messages, kvBits: 4)
            let warmResult = try await collect(warm, req)
            lastAnswer = warmResult.text
            await oracle.clearPromptCache()
            let oracleResult = try await collect(oracle, req)

            XCTAssertFalse(warmResult.text.isEmpty, "turn \(turn): warm output should be non-empty")
            XCTAssertEqual(oracleResult.cached, 0, "turn \(turn): the oracle runs cold")
            XCTAssertEqual(
                warmResult.text, oracleResult.text,
                "turn \(turn): a kv_bits turn on a warm cache must answer as it does cold")
            if turn > 0 {
                XCTAssertGreaterThan(
                    warmResult.cached, 0, "turn \(turn): a kv_bits turn reuses the cache")
            }
            if turn < followUps.count {
                messages.append(ChatMessage(role: .assistant, content: warmResult.text))
                messages.append(ChatMessage(role: .user, content: followUps[turn]))
            }
        }

        // A plain turn reuses what the kv_bits turns stored, and answers as
        // it does cold.
        messages.append(ChatMessage(role: .assistant, content: lastAnswer))
        messages.append(ChatMessage(role: .user, content: "Now one about plums."))
        let plain = request(modelID, messages, kvBits: nil)
        let warmPlain = try await collect(warm, plain)
        await oracle.clearPromptCache()
        let oraclePlain = try await collect(oracle, plain)
        XCTAssertGreaterThan(warmPlain.cached, 0, "a plain turn reuses what kv_bits turns stored")
        XCTAssertEqual(warmPlain.text, oraclePlain.text)
    }
}
