import Foundation
import Testing
@testable import macmlx
import MacMLXCore

@Suite("MemoryFitNotice")
struct MemoryFitNoticeTests {

    private func model(sizeBytes: Int64) -> LocalModel {
        LocalModel(
            id: "m", displayName: "Big Model", directory: URL(filePath: "/tmp/m"), sizeBytes: sizeBytes,
            format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
    }

    @Test
    func theFlagOrTheSettingAllowsOversizedModels() {
        var settings = Settings.default
        #expect(MemoryFitNotice.policy(settings: settings, allowOversizedFlag: false).allowOversized == false)
        #expect(MemoryFitNotice.policy(settings: settings, allowOversizedFlag: true).allowOversized == true)
        settings.allowOversizedModels = true
        #expect(MemoryFitNotice.policy(settings: settings, allowOversizedFlag: false).allowOversized == true)
    }

    @Test
    func aModelThatFitsGetsNoWarning() {
        let policy = MemoryFitPolicy(allowOversized: false, physicalBytes: 100 * 1_073_741_824)
        #expect(MemoryFitNotice.warning(for: model(sizeBytes: 10 * 1_073_741_824), policy: policy) == nil)
    }

    @Test
    func aTightModelGetsAWarningWithBothSizes() throws {
        let policy = MemoryFitPolicy(allowOversized: false, physicalBytes: 100 * 1_073_741_824)
        let warning = try #require(MemoryFitNotice.warning(for: model(sizeBytes: 80 * 1_073_741_824), policy: policy))
        #expect(warning.contains("Big Model"))
        #expect(warning.contains("80.0 GB"))
        #expect(warning.contains("100.0 GB"))
    }

    /// The engine refuses it, with its own message.
    @Test
    func anOversizedModelGetsNoWarningWhenItWillBeRefused() {
        let policy = MemoryFitPolicy(allowOversized: false, physicalBytes: 100 * 1_073_741_824)
        #expect(MemoryFitNotice.warning(for: model(sizeBytes: 95 * 1_073_741_824), policy: policy) == nil)
    }

    @Test
    func anOversizedModelLoadedAnywayGetsAWarning() throws {
        let policy = MemoryFitPolicy(allowOversized: true, physicalBytes: 100 * 1_073_741_824)
        let warning = try #require(MemoryFitNotice.warning(for: model(sizeBytes: 95 * 1_073_741_824), policy: policy))
        #expect(warning.contains("95.0 GB"))
    }
}
