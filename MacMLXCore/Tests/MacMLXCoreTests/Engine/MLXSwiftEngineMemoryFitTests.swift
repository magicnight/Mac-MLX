import Foundation
import Testing
@testable import MacMLXCore

/// `MLXSwiftEngine.load` refuses a model that cannot fit the machine before
/// it touches the loader.
@Suite("MLXSwiftEngineMemoryFit")
struct MLXSwiftEngineMemoryFitTests {

    /// A model that is not on disk: a load that gets as far as the loader
    /// fails there with `modelLoadFailed`.
    private func model(sizeBytes: Int64) -> LocalModel {
        LocalModel(
            id: "oversized-\(UUID().uuidString)", displayName: "Oversized",
            directory: URL(filePath: "/tmp/definitely-not-a-model-\(UUID().uuidString)"),
            sizeBytes: sizeBytes, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
    }

    private func loadError(_ engine: MLXSwiftEngine, _ model: LocalModel) async -> EngineError? {
        do {
            try await engine.load(model)
            return nil
        } catch {
            return error as? EngineError
        }
    }

    @Test
    func aModelLargerThanTheMachineIsRefusedBeforeTheLoader() async {
        let engine = MLXSwiftEngine(memoryFit: MemoryFitPolicy(allowOversized: false, physicalBytes: 1_000))
        let oversized = model(sizeBytes: 950)
        let error = await loadError(engine, oversized)
        #expect(error == .modelTooLargeForMemory(model: oversized.id, weightBytes: 950, physicalBytes: 1_000))
        // Refused before anything changed: the engine never started loading.
        #expect(await engine.status == .idle)
        #expect(await engine.loadedModel == nil)
    }

    @Test
    func aTightModelGoesOnToTheLoader() async {
        let engine = MLXSwiftEngine(memoryFit: MemoryFitPolicy(allowOversized: false, physicalBytes: 1_000))
        guard case .modelLoadFailed = await loadError(engine, model(sizeBytes: 800)) else {
            Issue.record("a tight model must reach the loader")
            return
        }
    }

    @Test
    func theOverrideLetsAnOversizedModelReachTheLoader() async {
        let engine = MLXSwiftEngine(memoryFit: MemoryFitPolicy(allowOversized: true, physicalBytes: 1_000))
        guard case .modelLoadFailed = await loadError(engine, model(sizeBytes: 950)) else {
            Issue.record("with the override an oversized model must reach the loader")
            return
        }
    }

    @Test
    func theMessageGivesBothSizesAndNamesTheOverride() {
        let error = EngineError.modelTooLargeForMemory(
            model: "big", weightBytes: 120 * 1_073_741_824, physicalBytes: 64 * 1_073_741_824)
        let message = error.errorDescription ?? ""
        #expect(message.contains("big"))
        #expect(message.contains("120.0 GB"))
        #expect(message.contains("64.0 GB"))
        #expect(message.contains("allowOversizedModels"))
    }
}
