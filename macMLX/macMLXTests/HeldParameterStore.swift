import Foundation
@testable import macMLX
import MacMLXCore

/// A real parameter store whose reads and merges can be held at a gate, and
/// whose writes can be made to fail.
@MainActor
final class HeldParameterStore: ParameterFileStore {

    private let files: ModelParametersStore
    /// Holds a read of this model once the file has been read.
    var readGates: [String: AsyncGate] = [:]
    /// Holds a merge once the file has been written.
    var mergeGate: AsyncGate?
    var writesFail = false

    init(files: ModelParametersStore) {
        self.files = files
    }

    func read(for modelID: String) async throws -> ModelParameters {
        let stored = try await files.read(for: modelID)
        await readGates[modelID]?.wait()
        return stored
    }

    func merge(
        _ edited: ModelParameters, since base: ModelParameters, for modelID: String
    ) async throws -> ModelParameters {
        if writesFail { throw CocoaError(.fileWriteOutOfSpace) }
        let stored = try await files.merge(edited, since: base, for: modelID)
        await mergeGate?.wait()
        return stored
    }

    func save(_ parameters: ModelParameters, for modelID: String) async throws {
        if writesFail { throw CocoaError(.fileWriteOutOfSpace) }
        try await files.save(parameters, for: modelID)
    }
}
