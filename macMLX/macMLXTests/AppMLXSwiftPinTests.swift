import Testing
import Foundation

/// The Xcode project is a root of its own, and from 2026-08 to 2026-12 it
/// declared the mlx-swift fork itself: a fork and upstream share the SwiftPM
/// identity `mlx-swift`, the root's declaration picks the winner, and before
/// that declaration existed every DMG shipped upstream kernels while
/// MacMLXCore's tests ran the fork's.
///
/// mlx-swift is upstream again, declared once in `MacMLXCore/Package.swift`
/// with the floor that carries the fixes the fork existed for (see
/// `CLIMLXSwiftPinTests`). The project must not declare it: a package
/// reference here would override Core's requirement for the app alone.
/// `AppLockfileParityTests` holds what the app actually resolves. If a fork
/// returns, the project has to declare it again (`.claude/distribution.md`).
@Suite("The app leaves mlx-swift to Core")
struct AppMLXSwiftPinTests {

    /// Repo root, located relative to this source file so the test works from
    /// any working directory.
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // macMLXTests
            .deletingLastPathComponent()   // macMLX
            .deletingLastPathComponent()   // repo root
    }

    @Test("the Xcode project has no mlx-swift package reference")
    func projectDoesNotDeclareMLXSwift() throws {
        let project = try String(
            contentsOf: Self.repoRoot.appending(path: "macMLX/macMLX.xcodeproj/project.pbxproj"),
            encoding: .utf8)
        let references = project.components(separatedBy: "\n")
            .filter { $0.contains("repositoryURL") }
        #expect(references.count >= 1, "the project still declares Sparkle")
        #expect(
            !references.contains { $0.contains("/mlx-swift") },
            "macMLX.xcodeproj declares mlx-swift; Core's declaration is the only one, so the roots cannot disagree")
    }
}
