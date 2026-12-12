import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// The coordinator's part of the fit check: it refuses an oversized model
/// before the pool evicts anything for it, and asks before a tight load the
/// user started.
@Suite("EngineCoordinatorMemoryFit")
@MainActor
struct EngineCoordinatorMemoryFitTests {

    private let scratch: URL
    private let coordinator: EngineCoordinator

    init() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-coordinator-fit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let logs = try LoggerStore(
            storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        coordinator = EngineCoordinator(logs: LogManager(store: logs))
        coordinator.updateMemoryFitPolicy(MemoryFitPolicy(allowOversized: false, physicalBytes: 1_000))
    }

    /// Not on disk: a load that reaches the engine fails with `modelLoadFailed`.
    private func model(_ id: String, sizeBytes: Int64) -> LocalModel {
        LocalModel(
            id: id, displayName: id,
            directory: scratch.appendingPathComponent("missing-\(id)", isDirectory: true),
            sizeBytes: sizeBytes, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
    }

    private func failure(_ result: Result<Void, Error>) -> Error? {
        if case .failure(let error) = result { return error }
        return nil
    }

    /// Counts the questions and answers each with `answer`.
    private func confirm(answering answer: Bool) -> AskCounter {
        let counter = AskCounter()
        coordinator.confirmTightLoad = { _, _, _ in
            counter.asked += 1
            return answer
        }
        return counter
    }

    @Test
    func anOversizedModelIsRefusedWithoutAsking() async {
        let counter = confirm(answering: true)
        let result = await coordinator.load(model("big", sizeBytes: 950), interactive: true)
        #expect(failure(result) as? EngineError
            == .modelTooLargeForMemory(model: "big", weightBytes: 950, physicalBytes: 1_000))
        #expect(counter.asked == 0)
        if case .error = coordinator.status {} else {
            Issue.record("a refused load must show as an error, got \(coordinator.status)")
        }
    }

    @Test
    func theOverrideSendsAnOversizedModelToTheEngine() async {
        coordinator.updateMemoryFitPolicy(MemoryFitPolicy(allowOversized: true, physicalBytes: 1_000))
        let result = await coordinator.load(model("big", sizeBytes: 950))
        guard case .modelLoadFailed? = failure(result) as? EngineError else {
            Issue.record("with the override the load must reach the engine, got \(result)")
            return
        }
    }

    @Test
    func aDeclinedTightLoadChangesNothing() async {
        let counter = confirm(answering: false)
        let result = await coordinator.load(model("tight", sizeBytes: 800), interactive: true)
        #expect(failure(result) is CancellationError)
        #expect(counter.asked == 1)
        #expect(coordinator.status == .idle)
        #expect(coordinator.currentModel == nil)
    }

    @Test
    func aTightLoadIsConfirmedOncePerModel() async {
        let counter = confirm(answering: true)
        let tight = model("tight", sizeBytes: 800)
        guard case .modelLoadFailed? = failure(await coordinator.load(tight, interactive: true)) as? EngineError else {
            Issue.record("a confirmed tight load must reach the engine")
            return
        }
        _ = await coordinator.load(tight, interactive: true)
        #expect(counter.asked == 1)
        _ = await coordinator.load(model("other", sizeBytes: 800), interactive: true)
        #expect(counter.asked == 2)
    }

    /// A load nobody is watching (the API's cold swap, a benchmark) never
    /// waits on a dialog.
    @Test
    func aLoadTheUserDidNotStartIsNeverAsked() async {
        let counter = confirm(answering: false)
        guard case .modelLoadFailed? = failure(await coordinator.load(model("tight", sizeBytes: 800))) as? EngineError else {
            Issue.record("a tight load that is not interactive must reach the engine")
            return
        }
        #expect(counter.asked == 0)
    }

    @Test
    func aModelThatFitsIsNeverAsked() async {
        let counter = confirm(answering: false)
        _ = await coordinator.load(model("small", sizeBytes: 100), interactive: true)
        #expect(counter.asked == 0)
    }
}

@MainActor
private final class AskCounter {
    var asked = 0
}
