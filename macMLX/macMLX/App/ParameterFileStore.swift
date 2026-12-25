import MacMLXCore

/// What the Parameters panel needs from the parameter files. A protocol so a
/// test can hold a read or a write halfway, or make one fail.
protocol ParameterFileStore: Sendable {
    func read(for modelID: String) async throws -> ModelParameters
    func merge(
        _ edited: ModelParameters, since base: ModelParameters, for modelID: String
    ) async throws -> ModelParameters
    func save(_ parameters: ModelParameters, for modelID: String) async throws
}

extension ModelParametersStore: ParameterFileStore {}
