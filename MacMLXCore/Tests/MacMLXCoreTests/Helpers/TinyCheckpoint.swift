// Copyright © 2026 macMLX. English comments only.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXRandom

@testable import MacMLXCore

/// A random two-layer Qwen 3 written to a temporary directory as a checkpoint,
/// with LoRA adapters next to it, so a test can go through the engine's real
/// load: batching coverage, reloads and adapters included.
///
/// The special tokens' logits are always zero, so a greedy reply runs to its
/// token budget and its text encodes back to the same tokens. MLX-backed: gate on `mlxMetallibIsAvailable`.
struct TinyCheckpoint {
    let root: URL
    let model: LocalModel
    var adaptersDirectory: URL { root.appending(path: "adapters", directoryHint: .isDirectory) }

    init(id: String = "tiny") throws {
        root = FileManager.default.temporaryDirectory
            .appending(path: "tiny-checkpoint-\(UUID().uuidString)", directoryHint: .isDirectory)
        let directory = root.appending(path: "tiny", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        guard let tokenizer = Bundle.module.url(
            forResource: "ascii_bytelevel_chat_tokenizer", withExtension: nil, subdirectory: "Fixtures")
        else { throw CocoaError(.fileNoSuchFile) }
        try FileManager.default.copyItem(at: tokenizer, to: directory)

        let config = Data(
            #"""
            { "model_type": "qwen3", "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-6,
              "vocab_size": 100, "tie_word_embeddings": false, "eos_token_id": 2 }
            """#.utf8)
        try config.write(to: directory.appending(path: "config.json"))
        let weights = try withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = Qwen3Model(try JSONDecoder().decode(Qwen3Configuration.self, from: config))
            var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            // The first four rows are the special tokens', end of text included.
            weights["lm_head.weight"] = MLXRandom.normal([100, 32])
                * MLXArray((0..<100).map { Float($0 < 4 ? 0 : 1) }).reshaped(100, 1)
            eval(Array(weights.values))
            return weights
        }
        try MLX.save(arrays: weights, url: directory.appending(path: "model.safetensors"))
        model = LocalModel(
            id: id, displayName: id, directory: directory, sizeBytes: 0, format: .mlx,
            quantization: nil, parameterCount: nil, architecture: nil)
    }

    func removeFiles() { try? FileManager.default.removeItem(at: root) }

    /// An adapter on both layers' MLPs, strong enough to change every reply.
    /// `fits: false` names a module the model does not have.
    @discardableResult
    func addAdapter(_ name: String, seed: UInt64, fits: Bool = true) throws -> LocalAdapter {
        let directory = adaptersDirectory.appending(path: name, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(
            #"""
            { "fine_tune_type": "lora", "num_layers": 2,
              "lora_parameters": { "rank": 4, "scale": 4.0, "dropout": 0.0, "keys": ["mlp.down_proj"] } }
            """#.utf8
        ).write(to: directory.appending(path: "adapter_config.json"))
        let weights = withRandomState(MLXRandom.RandomState(seed: seed)) {
            var weights: [String: MLXArray] = [:]
            for layer in 0..<2 {
                let path = "model.layers.\(layer).mlp.\(fits ? "down_proj" : "missing_proj")"
                weights["\(path).lora_a"] = MLXRandom.normal([64, 4])
                weights["\(path).lora_b"] = MLXRandom.normal([4, 32])
            }
            return weights
        }
        try MLX.save(arrays: weights, url: directory.appending(path: "adapters.safetensors"))
        return LocalAdapter(
            name: name, directory: directory, format: .mlx, targetModel: nil, rank: 4,
            targetModules: ["mlp.down_proj"])
    }

    /// An engine with the model loaded, looking adapters up here.
    func loadedEngine() async throws -> MLXSwiftEngine {
        // No cold tier: it would sweep the real `~/.mac-mlx/kv-cache`.
        let engine = MLXSwiftEngine(promptCache: PromptCacheConfig(coldEnabled: false))
        await engine.setAdaptersDirectory(adaptersDirectory)
        try await engine.load(model)
        return engine
    }
}
