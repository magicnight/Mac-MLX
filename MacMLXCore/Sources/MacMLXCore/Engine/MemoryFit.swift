import Foundation

/// Whether a model's weights fit this machine, judged before loading it.
///
/// The measure is the size of the weight files against physical memory: the
/// same number the model pool charges a model, and the only one known without
/// loading. It says nothing of what generation will add (KV cache, prefill),
/// so `fits` is no promise; `doesNotFit` is the case that is sure to end in
/// swap.
public enum MemoryFit: Equatable, Sendable {
    case fits
    /// Above ``tightRatio`` of physical memory: it loads, with little left
    /// for the KV cache and the rest of the system.
    case tight
    /// Above ``refuseRatio`` of physical memory.
    case doesNotFit

    public static let tightRatio = 0.7
    public static let refuseRatio = 0.9

    /// A size nobody knows (zero or negative weights, zero physical memory)
    /// is `fits`: an unknown is never a reason to refuse.
    public static func assess(weightBytes: Int64, physicalBytes: UInt64) -> MemoryFit {
        guard weightBytes > 0, physicalBytes > 0 else { return .fits }
        let share = Double(weightBytes) / Double(physicalBytes)
        if share > refuseRatio { return .doesNotFit }
        if share > tightRatio { return .tight }
        return .fits
    }

    /// What a model weighs: its recorded size, or its weight files' when
    /// none was recorded. What the model pool charges it.
    public static func weightBytes(of model: LocalModel) -> Int64 {
        model.sizeBytes > 0 ? model.sizeBytes : estimateModelSize(at: model.directory)
    }

    /// `bytes` in gigabytes of 2^30, one decimal, for messages. That is the
    /// unit macOS labels memory in: a 64 GB Mac has 64 * 2^30 bytes, and in
    /// 10^9 units would read as 68.7. Weights are shown in the same unit so
    /// the two numbers in a message compare the way the check compares them.
    public static func gigabytes(_ bytes: UInt64) -> String {
        String(format: "%.1f GB", Double(bytes) / 1_073_741_824)
    }
}
