import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// The pool never evicts a pinned model, and the coordinator pins the current
/// one. When loads overlap, the pin must end up on the model that is current.
@Suite("EngineCoordinatorPin", .timeLimit(.minutes(1)))
@MainActor
struct EngineCoordinatorPinTests {

    private let coordinator: EngineCoordinator

    init() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-pin-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let logs = try LoggerStore(storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create])
        coordinator = EngineCoordinator(
            logs: LogManager(store: logs), engineFactory: { _ in AdapterRecordingEngine() })
    }

    private func model(_ id: String) -> LocalModel {
        LocalModel(
            id: id, displayName: id, directory: URL(fileURLWithPath: "/nonexistent/\(id)", isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
    }

    private func load(_ id: String) async {
        if case .failure(let error) = await coordinator.load(model(id), interactive: false) {
            Issue.record("load of \(id) failed: \(error)")
        }
    }

    /// Hold the setup that follows a load of `id` at the returned gate.
    private func holdSetup(of id: String) -> AsyncGate {
        let gate = AsyncGate()
        coordinator.onModelLoaded = { if $0.id == id { await gate.wait() } }
        return gate
    }

    /// Polls for something that must happen; the suite's time limit ends it.
    private func wait(until condition: () -> Bool) async throws {
        while !condition() { try await Task.sleep(for: .milliseconds(5)) }
    }

    @Test
    func switchingMovesThePin() async {
        await load("a")
        await load("b")
        #expect(await !coordinator.pool.isPinned("a"))
        #expect(await coordinator.pool.isPinned("b"))
    }

    /// Back to "a" while the setup after loading "b" is still running.
    @Test
    func switchingBackDuringASetupKeepsTheCurrentModelResident() async throws {
        await load("a")
        let gate = holdSetup(of: "b")
        let second = Task { await load("b") }
        try await wait { gate.waiterCount == 1 }
        await load("a")
        gate.open()
        await second.value

        #expect(coordinator.currentModel?.id == "a")
        #expect(await coordinator.pool.isPinned("a"))
        #expect(await !coordinator.pool.isPinned("b"))

        // Room for two: a third model takes the place of the one not in use.
        await coordinator.setPoolBudget(bytes: 2)
        try await coordinator.pool.load(model("c"))
        #expect(await coordinator.pool.residentModelIDs() == ["a", "c"])
    }

    /// The first model's setup ends after the second model became current.
    @Test
    func aSetupThatEndsLateLeavesNoPinBehind() async throws {
        let gate = holdSetup(of: "a")
        let first = Task { await load("a") }
        try await wait { gate.waiterCount == 1 }
        await load("b")
        gate.open()
        await first.value

        #expect(await !coordinator.pool.isPinned("a"))
        #expect(await coordinator.pool.isPinned("b"))
    }

    @Test
    func theCurrentModelIsPinnedWhileItsSetupRuns() async throws {
        let gate = holdSetup(of: "a")
        let loading = Task { await load("a") }
        try await wait { gate.waiterCount == 1 }
        #expect(await coordinator.pool.isPinned("a"))
        gate.open()
        await loading.value
    }
}
