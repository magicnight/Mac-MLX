import Foundation
import MacMLXCore

/// What the CLI says about a model's size before loading it, and the policy
/// its engines load under.
enum MemoryFitNotice {
    /// `--allow-oversized` or `Settings.allowOversizedModels` lets a model
    /// that does not fit load anyway.
    static func policy(settings: Settings, allowOversizedFlag: Bool) -> MemoryFitPolicy {
        MemoryFitPolicy(allowOversized: allowOversizedFlag || settings.allowOversizedModels)
    }

    /// A one-line warning for a model that will load with little memory to
    /// spare: a tight one, or an oversized one the policy lets through. Nil
    /// for a model that fits, and for one the engine is about to refuse with
    /// its own message.
    static func warning(for model: LocalModel, policy: MemoryFitPolicy) -> String? {
        let weightBytes = MemoryFit.weightBytes(of: model)
        switch policy.assess(weightBytes: weightBytes) {
        case .fits:
            return nil
        case .doesNotFit where !policy.allowOversized:
            return nil
        case .tight, .doesNotFit:
            return "Warning: \(model.displayName) weighs \(MemoryFit.gigabytes(UInt64(max(0, weightBytes)))) "
                + "and this Mac has \(MemoryFit.gigabytes(policy.physicalBytes)) of memory. "
                + "It may run slowly or run out of memory."
        }
    }

    /// Prints the warning for `model`, if any, to stderr.
    static func warn(about model: LocalModel, policy: MemoryFitPolicy) {
        guard let warning = warning(for: model, policy: policy) else { return }
        FileHandle.standardError.write(Data((warning + "\n").utf8))
    }
}
