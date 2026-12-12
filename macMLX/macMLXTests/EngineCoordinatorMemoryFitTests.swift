import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// The coordinator's part of the fit check: it refuses an oversized model
/// before the pool mints or evicts anything for it, leaves a resident model
/// serving, and asks before a tight load the user started.
@Suite("EngineCoordinatorMemoryFit")
@MainActor
struct EngineCoordinatorMemoryFitTests {

    private let scratch: URL
    private let engines = StubPoolEngineFactory()
    private let coordinator: EngineCoordinator

    init() throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-coordinator-fit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let logs = try LoggerStore(
            storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        coordinator = EngineCoordinator(logs: LogManager(store: logs), engineFactory: engines.factory)
        coordinator.updateMemoryFitPolicy(MemoryFitPolicy(allowOversized: false, physicalBytes: 1_000))
    }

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

    private func succeeded(_ result: Result<Void, Error>) -> Bool {
        if case .success = result { return true }
        return false
    }

    /// Counts the questions and answers each with `answer`.
    private func confirm(answering answer: Bool) -> CallCounter {
        let counter = CallCounter()
        coordinator.confirmTightLoad = { _, _, _ in
            counter.count += 1
            return answer
        }
        return counter
    }

    private func countRefusalReports() -> CallCounter {
        let counter = CallCounter()
        coordinator.reportRefusedLoad = { _, _ in counter.count += 1 }
        return counter
    }

    @Test
    func anOversizedModelIsRefusedBeforeThePoolSeesIt() async {
        let asked = confirm(answering: true)
        let result = await coordinator.load(model("big", sizeBytes: 950), interactive: true)
        #expect(failure(result) as? EngineError
            == .modelTooLargeForMemory(model: "big", weightBytes: 950, physicalBytes: 1_000))
        #expect(asked.count == 0)
        #expect(engines.mintedModelIDs.isEmpty)
        if case .error = coordinator.status {} else {
            Issue.record("with nothing loaded a refused load shows as an error, got \(coordinator.status)")
        }
    }

    /// A refusal changes nothing: the model that was current still is, and
    /// the app still shows it as ready.
    @Test
    func aRefusalLeavesTheResidentModelCurrentAndReady() async {
        let reports = countRefusalReports()
        #expect(succeeded(await coordinator.load(model("small", sizeBytes: 100))))

        let result = await coordinator.load(model("big", sizeBytes: 950), interactive: true)

        #expect(failure(result) is EngineError)
        #expect(engines.mintedModelIDs == ["small"])
        #expect(await coordinator.residentModelIDs() == ["small"])
        #expect(coordinator.currentModel?.id == "small")
        #expect(coordinator.status == .ready(model: "small"))
        #expect(reports.count == 1)
    }

    /// The API's cold swap gets the error in its response; nobody is shown an
    /// alert for it.
    @Test
    func aRefusalNobodyStartedIsNotReported() async {
        let reports = countRefusalReports()
        _ = await coordinator.load(model("small", sizeBytes: 100))
        _ = await coordinator.load(model("big", sizeBytes: 950))
        #expect(reports.count == 0)
        #expect(coordinator.status == .ready(model: "small"))
    }

    @Test
    func theOverrideLoadsAnOversizedModel() async {
        coordinator.updateMemoryFitPolicy(MemoryFitPolicy(allowOversized: true, physicalBytes: 1_000))
        #expect(succeeded(await coordinator.load(model("big", sizeBytes: 950))))
        #expect(engines.mintedModelIDs == ["big"])
    }

    /// A model loaded while the override was on is still there to switch
    /// back to once it is off.
    @Test
    func aModelAlreadyResidentIsNotCheckedAgain() async {
        coordinator.updateMemoryFitPolicy(MemoryFitPolicy(allowOversized: true, physicalBytes: 1_000))
        _ = await coordinator.load(model("big", sizeBytes: 950))
        coordinator.updateMemoryFitPolicy(MemoryFitPolicy(allowOversized: false, physicalBytes: 1_000))
        let asked = confirm(answering: false)

        #expect(succeeded(await coordinator.load(model("big", sizeBytes: 950), interactive: true)))
        #expect(asked.count == 0)
    }

    @Test
    func aDeclinedTightLoadChangesNothing() async {
        let asked = confirm(answering: false)
        let result = await coordinator.load(model("tight", sizeBytes: 800), interactive: true)
        #expect(failure(result) is CancellationError)
        #expect(asked.count == 1)
        #expect(coordinator.status == .idle)
        #expect(coordinator.currentModel == nil)
        #expect(engines.mintedModelIDs.isEmpty)
    }

    @Test
    func aTightLoadIsConfirmedOncePerModel() async {
        let asked = confirm(answering: true)
        #expect(succeeded(await coordinator.load(model("tight", sizeBytes: 800), interactive: true)))
        await coordinator.unload()
        _ = await coordinator.load(model("tight", sizeBytes: 800), interactive: true)
        #expect(asked.count == 1)
        _ = await coordinator.load(model("other", sizeBytes: 800), interactive: true)
        #expect(asked.count == 2)
    }

    /// A load nobody is watching (the API's cold swap, a benchmark) never
    /// waits on a dialog.
    @Test
    func aLoadTheUserDidNotStartIsNeverAsked() async {
        let asked = confirm(answering: false)
        #expect(succeeded(await coordinator.load(model("tight", sizeBytes: 800))))
        #expect(asked.count == 0)
    }

    @Test
    func aModelThatFitsIsNeverAsked() async {
        let asked = confirm(answering: false)
        #expect(succeeded(await coordinator.load(model("small", sizeBytes: 100), interactive: true)))
        #expect(asked.count == 0)
    }
}

@MainActor
private final class CallCounter {
    var count = 0
}
