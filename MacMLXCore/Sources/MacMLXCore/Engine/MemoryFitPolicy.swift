import Foundation

/// What an engine checks a model against before loading it.
public struct MemoryFitPolicy: Equatable, Sendable {
    /// Load a model that does not fit anyway (`Settings.allowOversizedModels`,
    /// `--allow-oversized`).
    public var allowOversized: Bool
    /// The machine's physical memory. Injectable for tests.
    public var physicalBytes: UInt64

    public init(allowOversized: Bool = false, physicalBytes: UInt64 = MemoryProbe.totalMemoryBytes()) {
        self.allowOversized = allowOversized
        self.physicalBytes = physicalBytes
    }

    public init(from settings: Settings) {
        self.init(allowOversized: settings.allowOversizedModels)
    }

    public func assess(weightBytes: Int64) -> MemoryFit {
        MemoryFit.assess(weightBytes: weightBytes, physicalBytes: physicalBytes)
    }

    /// Whether a load of this size is refused.
    public func refuses(weightBytes: Int64) -> Bool {
        !allowOversized && assess(weightBytes: weightBytes) == .doesNotFit
    }
}
