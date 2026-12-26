// Copyright © 2026 macMLX. English comments only.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MacMLXCore

/// `MLXSwiftEngine.applyAdapter` on a model that already carries an adapter:
/// switching back to a resident model whose pinned adapter was changed. The
/// new adapter must be the only one left, whichever layers the old one covered.
///
/// Runs on a two-layer model small enough to build by hand, with adapters
/// written to a temporary directory.
@Suite("Apply a LoRA adapter", .enabled(if: mlxMetallibIsAvailable, "needs the MLX Metal library"))
@MLXTestActor
struct ApplyAdapterTests {

    @Test
    func aNewAdapterLeavesNothingOfTheOneBefore() async throws {
        let bench = try await Bench()
        defer { bench.removeFiles() }

        try await bench.engine.applyAdapter(bench.adapter("wide", layers: [0, 1], keys: ["first", "second"], value: 1))
        #expect(
            await bench.adapted() == [
                "layers.0.first": 1, "layers.0.second": 1, "layers.1.first": 1, "layers.1.second": 1,
            ])

        // Fewer layers and fewer modules in each.
        try await bench.engine.applyAdapter(bench.adapter("narrow", layers: [1], keys: ["first"], value: 2))
        #expect(await bench.adapted() == ["layers.1.first": 2])
        #expect(await bench.baseWeightsAreUntouched())
        #expect(await bench.engine.currentAdapterID == "narrow")
    }

    /// Switching back to a model applies its pinned adapter again. A layer in
    /// training mode would drop inputs at random while generating.
    @Test
    func applyingAgainKeepsTheModelInEvaluationMode() async throws {
        let bench = try await Bench()
        defer { bench.removeFiles() }

        let adapter = try bench.adapter("wide", layers: [0, 1], keys: ["first"], value: 1, dropout: 0.5)
        try await bench.engine.applyAdapter(adapter)
        #expect(await bench.modulesInTraining().isEmpty)
        try await bench.engine.applyAdapter(adapter)
        #expect(await bench.modulesInTraining().isEmpty)

        let misfit = try bench.adapter("misfit", layers: [1], keys: ["third"], value: 2)
        await #expect(throws: EngineError.self) { try await bench.engine.applyAdapter(misfit) }
        #expect(await bench.modulesInTraining().isEmpty)
    }

    /// The weights name a module the model does not have, which only shows
    /// once the adapter layers are in.
    @Test
    func anAdapterThatDoesNotFitLeavesTheBaseModel() async throws {
        let bench = try await Bench()
        defer { bench.removeFiles() }

        try await bench.engine.applyAdapter(bench.adapter("wide", layers: [0, 1], keys: ["first"], value: 1))
        let misfit = try bench.adapter("misfit", layers: [1], keys: ["first", "third"], value: 2)
        await #expect(throws: EngineError.self) { try await bench.engine.applyAdapter(misfit) }

        #expect(await bench.adapted().isEmpty)
        #expect(await bench.baseWeightsAreUntouched())
        #expect(await bench.engine.currentAdapterID == nil)
    }

    /// Nothing was changed yet when the files turn out to be unreadable.
    @Test
    func anAdapterThatCannotBeReadKeepsTheOneBefore() async throws {
        let bench = try await Bench()
        defer { bench.removeFiles() }

        try await bench.engine.applyAdapter(bench.adapter("wide", layers: [1], keys: ["first"], value: 1))
        let missing = LocalAdapter(
            name: "missing", directory: bench.root.appending(path: "missing"), format: .mlx,
            targetModel: nil, rank: nil, targetModules: [])
        await #expect(throws: EngineError.self) { try await bench.engine.applyAdapter(missing) }

        #expect(await bench.adapted() == ["layers.1.first": 1])
        #expect(await bench.engine.currentAdapterID == "wide")
    }
}

// MARK: - Bench

/// An engine holding a `TwoLayerModel`, and a directory for adapters.
private struct Bench {
    let engine: MLXSwiftEngine
    let container: ModelContainer
    let root: URL

    init() async throws {
        root = FileManager.default.temporaryDirectory
            .appending(path: "apply-adapter-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        container = ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(directory: root),
                model: TwoLayerModel(), processor: NoInput(), tokenizer: NoTokens()))
        // No cold tier: it would sweep the real `~/.mac-mlx/kv-cache`.
        engine = MLXSwiftEngine(promptCache: PromptCacheConfig(coldEnabled: false))
        await engine.installForTesting(
            container: container,
            model: LocalModel(
                id: "two-layers", displayName: "two-layers", directory: root, sizeBytes: 0,
                format: .mlx, quantization: nil, parameterCount: nil, architecture: nil))
    }

    func removeFiles() { try? FileManager.default.removeItem(at: root) }

    /// An mlx-format adapter whose `lora_a` values are all `value`.
    func adapter(
        _ name: String, layers: [Int], keys: [String], value: Float, dropout: Float = 0
    ) throws -> LocalAdapter {
        let directory = root.appending(path: name, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "fine_tune_type": "lora", "num_layers": layers.count,
            "lora_parameters": ["rank": 2, "scale": 1.0, "dropout": dropout, "keys": keys] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: config)
            .write(to: directory.appending(path: "adapter_config.json"))
        var weights: [String: MLXArray] = [:]
        for layer in layers {
            for key in keys {
                weights["layers.\(layer).\(key).lora_a"] = MLXArray.full([4, 2], values: MLXArray(value))
                weights["layers.\(layer).\(key).lora_b"] = MLXArray.full([2, 4], values: MLXArray(value))
            }
        }
        try MLX.save(arrays: weights, url: directory.appending(path: "adapters.safetensors"))
        return LocalAdapter(
            name: name, directory: directory, format: .mlx, targetModel: nil, rank: 2,
            targetModules: keys)
    }

    /// The modules that carry an adapter, each with its first `lora_a` value.
    func adapted() async -> [String: Float] {
        await container.perform { context in
            var found: [String: Float] = [:]
            for (path, module) in context.model.namedModules() where module is any LoRALayer {
                let loraA = module.parameters().flattened().first { $0.0 == "lora_a" }?.1
                found[path] = loraA?[0, 0].item(Float.self) ?? .nan
            }
            return found
        }
    }

    func modulesInTraining() async -> [String] {
        await container.perform { context in
            context.model.namedModules().filter(\.1.training).map(\.0)
        }
    }

    func baseWeightsAreUntouched() async -> Bool {
        await container.perform { context in
            let weights = context.model.parameters().flattened().filter { $0.0.hasSuffix(".weight") }
            return weights.count == 4
                && weights.allSatisfy { ($0.1 .== TwoLayerModel.weight).all().item(Bool.self) }
        }
    }
}

private final class TwoLinears: Module {
    @ModuleInfo var first = Linear(weight: MLXArray.full([4, 4], values: MLXArray(TwoLayerModel.weight)))
    @ModuleInfo var second = Linear(weight: MLXArray.full([4, 4], values: MLXArray(TwoLayerModel.weight)))
}

/// Two layers of two `Linear`s each. Adapters are put in; nothing is generated.
private final class TwoLayerModel: Module, LanguageModel, LoRAModel {
    static let weight: Float = 3

    let layers = [TwoLinears(), TwoLinears()]
    var loraLayers: [Module] { layers }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { fatalError("never run") }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        fatalError("never run")
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { fatalError("never run") }
    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { fatalError("never run") }
    func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus { fatalError("never run") }
}

private struct NoInput: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput { fatalError("never run") }
}

private struct NoTokens: Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
