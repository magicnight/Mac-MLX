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
/// upstream URL there is nothing to pick, and a second declaration in the CLI
/// or the app could only disagree with Core's.
///
/// Core's requirement reaches those two roots only because the `MacMLXCore`
/// target links a product of mlx-swift: when another package is the root,
/// SwiftPM drops a dependency that no target of the products in use
/// references, and its requirement with it. Probed on 2026-12-11 with a floor
/// no release satisfies (0.33.2): the CLI resolved as if the line were not
/// there until the target listed `MLX`, and then failed as it should. If a
/// fork returns, every root has to declare it again
/// (`.claude/distribution.md`).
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

    /// Every line of a manifest that declares a package named `mlx-swift`,
    /// whatever the form: an https or ssh URL, with or without `.git`, or a
    /// local path. A plain scan, not a manifest parse: the point is to read
    /// what a human reading the file would read.
    private static func mlxSwiftDeclarations(in manifest: String) -> [String] {
        manifest.components(separatedBy: "\n").filter { line in
            let code = line.trimmingCharacters(in: .whitespaces)
            guard code.hasPrefix(".package(") else { return false }
            return code.contains("/mlx-swift\"") || code.contains("/mlx-swift.git\"")
                || code.contains(":mlx-swift\"") || code.contains(":mlx-swift.git\"")
        }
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
        let declarations = Self.mlxSwiftDeclarations(in: core)
        #expect(declarations.count == 1, "MacMLXCore/Package.swift declares mlx-swift \(declarations.count) times")
        let declaration = try #require(declarations.first)
        let url = try #require(
            declaration.components(separatedBy: "\"").first { $0.contains("mlx-swift") })
        #expect(Self.normalized(url) == Self.upstream, "mlx-swift is declared from \(url)")
        let from = try #require(
            declaration.range(of: "from: \""),
            "upstream mlx-swift is not declared by a version floor")
        let version = String(declaration[from.upperBound...].prefix { $0 != "\"" })
        #expect(
            Self.isAtLeastFloor(version),
            "the mlx-swift floor is \(version); below 0.33.1 a resolve can land on a core without mlx#4775 and mlx#4903")
    }

    @Test("the MacMLXCore target links mlx-swift, so the floor reaches the other roots")
    func coreTargetLinksMLXSwift() throws {
        let core = try Self.contents("MacMLXCore/Package.swift")
        #expect(
            core.contains("package: \"mlx-swift\")"),
            """
            No target in MacMLXCore/Package.swift lists a product of mlx-swift. \
            With the CLI or the app as root SwiftPM then drops Core's \
            declaration, and the 0.33.1 floor with it.
            """)
    }

    @Test("the CLI does not declare mlx-swift itself")
    func cliDoesNotDeclareMLXSwift() throws {
        let cli = try Self.contents("macmlx-cli/Package.swift")
        #expect(
            Self.mlxSwiftDeclarations(in: cli).isEmpty,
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
