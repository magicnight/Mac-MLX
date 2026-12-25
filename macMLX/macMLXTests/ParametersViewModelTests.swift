import Foundation
import Testing
@testable import macMLX
import MacMLXCore

/// The Parameters panel and a person with a text editor share one JSON file
/// per model. The panel may write what was changed in the panel, and nothing
/// else.
@Suite("ParametersViewModel", .timeLimit(.minutes(1)))
@MainActor
struct ParametersViewModelTests {

    private let directory: URL
    private let store: ModelParametersStore
    private let panel: ParametersViewModel

    init() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-params-vm-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        store = ModelParametersStore(directory: directory)
        panel = ParametersViewModel(store: store)
    }

    private func file(_ modelID: String) -> URL {
        directory.appendingPathComponent("\(modelID).json")
    }

    /// Change the stored file behind the panel's back.
    private func editByHand(_ modelID: String, _ change: (inout ModelParameters) -> Void) async throws {
        var stored = await store.load(for: modelID)
        change(&stored)
        try await store.save(stored, for: modelID)
    }

    @Test
    func aSliderKeepsWhatWasEditedInTheFile() async throws {
        await panel.loadForModel("m")
        try await editByHand("m") {
            $0.templateKwargs = ["enable_thinking": .bool(false)]
            $0.alias = "short"
            $0.ttlSeconds = 60
            $0.topP = 0.5
        }

        panel.parameters.temperature = 0.2
        panel.persist()
        await panel.flush()

        let stored = await store.load(for: "m")
        #expect(stored.temperature == 0.2)
        #expect(stored.templateKwargs == ["enable_thinking": .bool(false)])
        #expect(stored.alias == "short")
        #expect(stored.ttlSeconds == 60)
        #expect(stored.topP == 0.5)
        // The next request uses the file's values too.
        #expect(panel.parameters == stored)
    }

    @Test
    func loadingTheSameModelAgainReadsTheFileAgain() async throws {
        await panel.loadForModel("m")
        try await editByHand("m") { $0.templateKwargs = ["enable_thinking": .bool(false)] }

        await panel.loadForModel("m")

        #expect(panel.parameters.templateKwargs == ["enable_thinking": .bool(false)])
    }

    @Test
    func loadingTheSameModelAgainKeepsAnUnsavedChange() async throws {
        await panel.loadForModel("m")
        panel.parameters.temperature = 0.2
        panel.persist()

        await panel.loadForModel("m")

        #expect(panel.parameters.temperature == 0.2)
        await panel.flush()
        #expect(await store.load(for: "m").temperature == 0.2)
    }

    @Test
    func aFileWithATypoIsLeftAlone() async throws {
        let typo = Data(#"{"temperature": 0.1, "templateKwargs": {"enable_thinking": fals}}"#.utf8)
        try typo.write(to: file("m"))
        await panel.loadForModel("m")
        #expect(panel.fileProblem != nil)

        panel.parameters.temperature = 0.2
        panel.persist()
        await panel.flush()

        #expect(try Data(contentsOf: file("m")) == typo)
        #expect(panel.parameters.temperature == 0.2)
        #expect(panel.fileProblem != nil)

        // Once the file is repaired, the change made meanwhile is saved.
        try await store.save(ModelParameters(temperature: 0.1, alias: "short"), for: "m")
        await panel.loadForModel("m")
        await panel.flush()
        let stored = await store.load(for: "m")
        #expect(stored.temperature == 0.2)
        #expect(stored.alias == "short")
        #expect(panel.fileProblem == nil)
    }

    @Test
    func aChangeMadeJustBeforeSwitchingModelsIsSaved() async throws {
        await panel.loadForModel("a")
        panel.parameters.temperature = 0.2
        panel.persist()
        await panel.loadForModel("b")
        panel.parameters.temperature = 0.9
        panel.persist()
        await panel.flush()

        #expect(await store.load(for: "a").temperature == 0.2)
        #expect(await store.load(for: "b").temperature == 0.9)
    }

    @Test
    func resetReplacesTheWholeFile() async throws {
        try await editByHand("m") { $0.alias = "short"; $0.temperature = 0.1 }
        await panel.loadForModel("m")
        try await editByHand("m") { $0.ttlSeconds = 60 }

        panel.resetToDefaults()
        await panel.flush()

        #expect(await store.load(for: "m") == .default)
        #expect(panel.parameters == .default)
    }

    @Test
    func resetReplacesAFileWithATypo() async throws {
        try Data("{".utf8).write(to: file("m"))
        await panel.loadForModel("m")

        panel.resetToDefaults()
        await panel.flush()

        #expect(try await store.read(for: "m") == .default)
        #expect(panel.fileProblem == nil)
    }
}
