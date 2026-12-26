import Foundation
import Pulse
import Testing
@testable import macMLX
import MacMLXCore

/// Two loads can overlap: the second model is current before the first one's
/// setup is through. Each model must end up with its own adapter or none.
@Suite("LoadedModelSetup", .timeLimit(.minutes(1)))
@MainActor
struct LoadedModelSetupTests {

    private let scratch: URL
    private let held: HeldParameterStore
    private let panel: ParametersViewModel
    private let coordinator: EngineCoordinator
    private let logs: LogManager

    init() async throws {
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-loaded-setup-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let files = ModelParametersStore(directory: scratch)
        for name in ["a", "b"] {
            var stored = ModelParameters.default
            stored.adapterName = "lora-\(name)"
            try await files.save(stored, for: name)
        }
        held = HeldParameterStore(files: files)
        panel = ParametersViewModel(store: held)
        logs = LogManager(
            store: try LoggerStore(
                storeURL: scratch.appendingPathComponent("logs.pulse"), options: [.create]))
        coordinator = EngineCoordinator(logs: logs, engineFactory: { _ in AdapterRecordingEngine() })
    }

    /// Run the setup after every load. `beforeScan` gets the number of the
    /// scan, from 1, and can hold it.
    @discardableResult
    private func install(
        beforeScan: @escaping @MainActor @Sendable (Int) async -> Void = { _ in }
    ) -> @MainActor (LocalModel) async -> Void {
        let scans = ScanCounter()
        let adapters = ["lora-a", "lora-b"].map {
            LocalAdapter(
                name: $0, directory: scratch.appendingPathComponent($0, isDirectory: true),
                format: .mlx, targetModel: nil, rank: nil, targetModules: [])
        }
        let setup = LoadedModelSetup(
            parameters: panel, coordinator: coordinator, logs: logs, adaptersDirectory: scratch,
            scanAdapters: { _ in
                await beforeScan(await scans.next())
                return adapters
            })
        coordinator.onModelLoaded = { await setup.run(for: $0) }
        return { await setup.run(for: $0) }
    }

    private func load(_ id: String) async {
        let model = LocalModel(
            id: id, displayName: id, directory: scratch.appendingPathComponent(id, isDirectory: true),
            sizeBytes: 1, format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
        if case .failure(let error) = await coordinator.load(model, interactive: false) {
            Issue.record("load of \(id) failed: \(error)")
        }
    }

    private func applied(to modelID: String) async -> [String]? {
        await (coordinator.pool.engine(for: modelID) as? AdapterRecordingEngine)?.appliedAdapters
    }

    /// Polls for something that must happen; the suite's time limit ends it.
    private func wait(until condition: () -> Bool) async throws {
        while !condition() { try await Task.sleep(for: .milliseconds(5)) }
    }

    @Test
    func aLoadedModelGetsItsOwnAdapter() async {
        install()
        await load("a")
        await load("b")
        #expect(await applied(to: "a") == ["lora-a"])
        #expect(await applied(to: "b") == ["lora-b"])
    }

    /// The first model's parameters arrive once the second one's are shown.
    @Test
    func aModelWhoseParametersArriveLateLeavesTheNewerOneAlone() async throws {
        install()
        let gate = AsyncGate()
        held.readGates["a"] = gate
        let first = Task { await load("a") }
        try await wait { gate.waiterCount == 1 }
        await load("b")
        gate.open()
        await first.value

        #expect(await applied(to: "b") == ["lora-b"])
        #expect(await applied(to: "a") == [])
        #expect(panel.currentModelID == "b")
    }

    /// The first model's setup only starts once the second one is current and
    /// set up. The panel must stay on the current model: chat sends what it
    /// holds, adapter included.
    @Test
    func aSetupThatStartsLateLeavesThePanelOnTheCurrentModel() async throws {
        let run = install()
        let gate = AsyncGate()
        coordinator.onModelLoaded = {
            if $0.id == "a" { await gate.wait() }
            await run($0)
        }
        let first = Task { await load("a") }
        try await wait { gate.waiterCount == 1 }
        await load("b")
        gate.open()
        await first.value

        #expect(coordinator.currentModel?.id == "b")
        #expect(panel.currentModelID == "b")
        #expect(panel.parameters.adapterName == "lora-b")
        #expect(await applied(to: "b") == ["lora-b"])
    }

    /// The first model's adapter is found once the second model is current.
    @Test
    func anAdapterFoundLateGoesToTheModelItIsPinnedTo() async throws {
        let gate = AsyncGate()
        install(beforeScan: { if $0 == 1 { await gate.wait() } })
        let first = Task { await load("a") }
        try await wait { gate.waiterCount == 1 }
        await load("b")
        gate.open()
        await first.value

        #expect(await applied(to: "b") == ["lora-b"])
        #expect(await applied(to: "a") == ["lora-a"])
    }
}

private actor ScanCounter {
    private var count = 0
    func next() -> Int {
        count += 1
        return count
    }
}
