import Foundation
import Testing
@testable import MacMLXCore

@Suite("MemoryFit")
struct MemoryFitTests {

    private let physical: UInt64 = 1_000

    @Test
    func aSmallModelFits() {
        #expect(MemoryFit.assess(weightBytes: 100, physicalBytes: physical) == .fits)
    }

    /// Tight is above 70% of physical memory, up to and including 90%.
    @Test
    func theTightBandIsAbove70PercentUpTo90() {
        #expect(MemoryFit.assess(weightBytes: 700, physicalBytes: physical) == .fits)
        #expect(MemoryFit.assess(weightBytes: 701, physicalBytes: physical) == .tight)
        #expect(MemoryFit.assess(weightBytes: 900, physicalBytes: physical) == .tight)
    }

    @Test
    func above90PercentDoesNotFit() {
        #expect(MemoryFit.assess(weightBytes: 901, physicalBytes: physical) == .doesNotFit)
        #expect(MemoryFit.assess(weightBytes: 5_000, physicalBytes: physical) == .doesNotFit)
    }

    /// A size nobody knows is never a reason to refuse.
    @Test
    func unknownSizesFit() {
        #expect(MemoryFit.assess(weightBytes: 0, physicalBytes: physical) == .fits)
        #expect(MemoryFit.assess(weightBytes: -1, physicalBytes: physical) == .fits)
        #expect(MemoryFit.assess(weightBytes: 5_000, physicalBytes: 0) == .fits)
    }

    @Test
    func aModelIsWeighedByItsSizeOrItsWeightFiles() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("memory-fit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(count: 300).write(to: directory.appendingPathComponent("model.safetensors"))
        try Data(count: 50).write(to: directory.appendingPathComponent("config.json"))

        func model(sizeBytes: Int64) -> LocalModel {
            LocalModel(
                id: "m", displayName: "m", directory: directory, sizeBytes: sizeBytes,
                format: .mlx, quantization: nil, parameterCount: nil, architecture: nil)
        }
        #expect(MemoryFit.weightBytes(of: model(sizeBytes: 950)) == 950)
        #expect(MemoryFit.weightBytes(of: model(sizeBytes: 0)) == 300)
    }

    @Test
    func thePolicyRefusesOnlyWhatDoesNotFit() {
        let strict = MemoryFitPolicy(allowOversized: false, physicalBytes: physical)
        #expect(strict.refuses(weightBytes: 950))
        #expect(!strict.refuses(weightBytes: 800))
        let lenient = MemoryFitPolicy(allowOversized: true, physicalBytes: physical)
        #expect(!lenient.refuses(weightBytes: 950))
    }

    @Test
    func theDefaultPolicyReadsTheMachine() {
        let policy = MemoryFitPolicy()
        #expect(policy.allowOversized == false)
        #expect(policy.physicalBytes == MemoryProbe.totalMemoryBytes())
        #expect(policy.physicalBytes > 0)
    }

    @Test
    func settingsCarryTheOverrideAndDefaultToOff() throws {
        #expect(Settings.default.allowOversizedModels == false)
        var settings = Settings.default
        settings.allowOversizedModels = true
        let data = try JSONEncoder().encode(settings)
        #expect(try JSONDecoder().decode(Settings.self, from: data).allowOversizedModels == true)
        // A settings file written before the key existed.
        var object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        object["allowOversizedModels"] = nil
        let older = try JSONSerialization.data(withJSONObject: object)
        #expect(try JSONDecoder().decode(Settings.self, from: older).allowOversizedModels == false)
        #expect(MemoryFitPolicy(from: settings).allowOversized == true)
    }

    /// Memory is counted the way macOS labels it: a 64 GB Mac reports
    /// 64 * 2^30 bytes, and must read as 64, not 68.7.
    @Test
    func sizesAreShownInTheUnitMacOSLabelsMemoryIn() {
        #expect(MemoryFit.gigabytes(64 * 1_073_741_824) == "64.0 GB")
        #expect(MemoryFit.gigabytes(137_438_953_472) == "128.0 GB")
    }
}
