import Foundation
import os
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// Freeing a model takes a while. A model loaded meanwhile stays the current
/// one when the unload ends.
@Suite("EngineCoordinatorUnload", .timeLimit(.minutes(1)))
@MainActor
struct EngineCoordinatorUnloadTests {

    private let gate = AsyncGate()
    private let coordinator: EngineCoordinator

    /// Unloading the first engine made is held at `gate`.
    init() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-unload-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let logs = try LoggerStore(storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        let engines = OSAllocatedUnfairLock(initialState: [StubPoolEngine(unloadGate: gate)])
        coordinator = EngineCoordinator(
            logs: LogManager(store: logs),
            engineFactory: { _ in engines.withLock { $0.popLast() } ?? StubPoolEngine() })
    }

    private func load(_ id: String) async {
        let model = LocalModel(
            id: id, displayName: id, directory: URL(fileURLWithPath: "/nonexistent/\(id)", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
        if case .failure(let error) = await coordinator.load(model, interactive: false) {
            Issue.record("load of \(id) failed: \(error)")
        }
    }

    @Test(arguments: ["b", "a"])
    func aModelLoadedWhileAnotherUnloadsStaysCurrent(next: String) async throws {
        await load("a")
        let unloading = Task { await coordinator.unload() }
        while gate.waiterCount == 0 { try await Task.sleep(for: .milliseconds(5)) }
        await load(next)
        gate.open()
        await unloading.value

        #expect(coordinator.currentModel?.id == next)
        #expect(coordinator.status == .ready(model: next))
        #expect(!coordinator.engineVersion.isEmpty)
        #expect(await coordinator.activeEngine != nil)
        #expect(await coordinator.pool.residentModelIDs() == [next])
    }

    @Test
    func unloadingLeavesNoCurrentModel() async {
        gate.open()
        await load("a")
        await coordinator.unload()

        #expect(coordinator.currentModel == nil)
        #expect(coordinator.status == .idle)
        #expect(await coordinator.pool.residentModelIDs().isEmpty)
    }
}
