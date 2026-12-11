import Testing
import Foundation

/// mlx-swift comes from upstream, declared once, in `MacMLXCore/Package.swift`,
/// with a floor of 0.33.1: the first release whose core (v0.32.5) contains
/// `mlx#4775` (affine quantize range for an all-negative group) and
/// `mlx#4903` (the NAX attention JIT build at head dimension 256 and 512).
/// mlx-swift-lm and mlx-audio-swift both accept 0.33.0, which has neither, so
/// the floor is what keeps a resolve from landing there.
///
/// Until 2026-12 every root pinned a fork (`magicnight/mlx-swift`) by
/// revision, because a fork and upstream share the SwiftPM identity
/// `mlx-swift` and the root package's declaration picks the winner. With one
/// upstream URL there is nothing to pick: Core's requirement reaches the CLI
/// and the app through their dependency on Core, and a second declaration in
/// either could only disagree with it. If a fork returns, every root has to
/// declare it again (`.claude/distribution.md`).
@Suite("mlx-swift is upstream, declared by Core alone")
struct CLIMLXSwiftPinTests {

    private static let upstream = "github.com/ml-explore/mlx-swift"
    private static let floor = [0, 33, 1]

    /// Repo root, located relative to this source file so the test works from
    /// any working directory.
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // macmlxTests
            .deletingLastPathComponent()   // Tests
            .deletingLastPathComponent()   // macmlx-cli
            .deletingLastPathComponent()   // repo root
    }

    private static func contents(_ relativePath: String) throws -> String {
        try String(contentsOf: repoRoot.appending(path: relativePath), encoding: .utf8)
    }

    /// One spelling for a package URL: manifests and lockfiles differ in
    /// scheme, case and `.git`.
    private static func normalized(_ location: String) -> String {
        var trimmed = location.trimmingCharacters(in: .whitespaces).lowercased()
        for scheme in ["https://", "http://"] where trimmed.hasPrefix(scheme) {
            trimmed.removeFirst(scheme.count)
        }
        while trimmed.hasSuffix("/") { trimmed.removeLast() }
        if trimmed.hasSuffix(".git") { trimmed.removeLast(4) }
        return trimmed
    }

    private static func components(_ version: String) -> [Int] {
        version.split(separator: ".").map { Int($0) ?? 0 }
    }

    private static func isAtLeastFloor(_ version: String) -> Bool {
        !components(version).lexicographicallyPrecedes(floor)
    }

    /// Every `.package(url: "…")` URL in a manifest whose last path component
    /// is `mlx-swift`, normalized. A plain scan, not a manifest parse: the
    /// point is to read what a human reading the file would read.
    private static func mlxSwiftURLs(in manifest: String) -> [String] {
        manifest.components(separatedBy: "\"")
            .filter { $0.contains("://") }
            .map(normalized)
            .filter { $0.hasSuffix("/mlx-swift") }
    }

    private struct Lockfile: Decodable {
        struct Pin: Decodable {
            struct State: Decodable {
                let version: String?
            }

            let identity: String
            let location: String
            let state: State
        }

        let pins: [Pin]
    }

    private static func mlxSwiftPin(_ relativePath: String) throws -> Lockfile.Pin? {
        let data = try Data(contentsOf: repoRoot.appending(path: relativePath))
        return try JSONDecoder().decode(Lockfile.self, from: data).pins
            .first { $0.identity == "mlx-swift" }
    }

    @Test("Core declares upstream mlx-swift with the floor that carries both fixes")
    func coreDeclaresUpstreamWithTheFloor() throws {
        let core = try Self.contents("MacMLXCore/Package.swift")
        #expect(Self.mlxSwiftURLs(in: core) == [Self.upstream])
        let declaration = try #require(
            core.range(of: "ml-explore/mlx-swift"),
            "MacMLXCore/Package.swift does not declare upstream mlx-swift")
        let after = core[declaration.upperBound...].prefix(120)
        let from = try #require(
            after.range(of: "from: \""),
            "upstream mlx-swift is not declared by a version floor")
        let version = String(after[from.upperBound...].prefix { $0 != "\"" })
        #expect(
            Self.isAtLeastFloor(version),
            "the mlx-swift floor is \(version); below 0.33.1 a resolve can land on a core without mlx#4775 and mlx#4903")
    }

    @Test("the CLI does not declare mlx-swift itself")
    func cliDoesNotDeclareMLXSwift() throws {
        let cli = try Self.contents("macmlx-cli/Package.swift")
        #expect(
            Self.mlxSwiftURLs(in: cli).isEmpty,
            "macmlx-cli/Package.swift declares mlx-swift; Core's declaration is the only one, so the roots cannot disagree")
    }

    @Test(
        "Core's and the CLI's lockfiles resolve upstream mlx-swift at or above the floor",
        arguments: ["MacMLXCore/Package.resolved", "macmlx-cli/Package.resolved"])
    func lockfileResolvesUpstream(_ lockfile: String) throws {
        let pin = try #require(try Self.mlxSwiftPin(lockfile), "\(lockfile) names no mlx-swift")
        #expect(
            Self.normalized(pin.location) == Self.upstream,
            "\(lockfile) resolved mlx-swift from \(pin.location)")
        let version = try #require(pin.state.version, "\(lockfile) pins mlx-swift by revision alone")
        #expect(Self.isAtLeastFloor(version), "\(lockfile) pins mlx-swift \(version)")
    }

    @Test("Core pins the mlx-audio-swift fork by revision")
    func corePinsAudioForkByRevision() throws {
        // The fork's branch carries cache and endpoint fixes that no upstream
        // release has (the fork sits on v0.2.1, which still downloads some
        // models beside the cache it is given). A `from:` here would let a
        // resolve wander back to an upstream tag without them.
        let core = try Self.contents("MacMLXCore/Package.swift")
        let audioURL = "https://github.com/magicnight/mlx-audio-swift.git"
        guard let range = core.range(of: audioURL) else {
            Issue.record("MacMLXCore/Package.swift no longer declares \(audioURL)")
            return
        }
        let after = core[range.upperBound...].prefix(200)
        #expect(
            after.contains("revision:"),
            "the mlx-audio-swift fork must be pinned by revision, not a version range")
    }
}
