import ArgumentParser
import Darwin
import Foundation
import MacMLXCore

struct ServeCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "serve",
        abstract: "Start the OpenAI-compatible inference server."
    )

    @Option(help: "Model ID or display name to load at startup.")
    var model: String?

    @Option(help: "Require this bearer token on all API routes (overrides the persisted serverAPIKey setting).")
    var apiKey: String?

    @Option(help: "Port to listen on (default: 8000).")
    var port: Int = 8000

    @Flag(name: .long, help: "Disable TUI dashboard and use plain stdout.")
    var noTui = false

    @Flag(name: .customLong("allow-oversized"), help: "Load a model even when its weights exceed what this Mac's memory can hold.")
    var allowOversized = false

    func run() async throws {
        let ctx = try await CLIContext.bootstrap()
        // Honour `settings.preferredEngine` — keeps CLI + GUI consistent.
        let engine = try ctx.makeEngine(allowOversized: allowOversized)

        if let modelName = model {
            let models = try await ctx.library.scan(ctx.settings.modelDirectory)
            guard let local = models.first(where: {
                $0.id == modelName || $0.displayName == modelName
            }) else {
                throw ValidationError("Model not found: \(modelName). Run `macmlx list` to see available models.")
            }
            print("Loading model \(local.displayName)…")
            MemoryFitNotice.warn(
                about: local,
                policy: MemoryFitNotice.policy(settings: ctx.settings, allowOversizedFlag: allowOversized))
            try await engine.load(local)
            print("Model loaded.")
        }

        // Cold-swap (v0.3.3): resolver lets the server pull any
        // locally-downloaded model into memory on demand when an
        // inbound `/v1/chat/completions` names an unloaded model.
        let library = ctx.library
        let modelDirectory = ctx.settings.modelDirectory
        let resolver: HummingbirdServer.ModelResolver = { modelID in
            let models = (try? await library.scan(modelDirectory)) ?? []
            return models.first { $0.id == modelID || $0.displayName == modelID }
        }
        // `GET /v1/models` lists what the resolver can load, not only the
        // loaded model.
        let lister: HummingbirdServer.ModelLister = {
            (try? await library.scan(modelDirectory)) ?? []
        }
        // Refuse to double-bind if another macMLX process (GUI or CLI)
        // is already serving. `kill(pid, 0)` is the POSIX "is this PID
        // alive?" probe — returns 0 when the process exists. A stale
        // PID file (process gone) falls through and gets overwritten.
        if let existing = try? PIDFile.read(),
           kill(existing.pid, 0) == 0 {
            let ownerLabel = existing.owner == .gui ? "GUI" : "CLI"
            throw ValidationError("""
                Another macMLX server is already running on :\(existing.port) (\(ownerLabel), PID \(existing.pid)).
                Close the \(ownerLabel) or run `macmlx stop` first.
                """)
        }

        // SRV-1: the CLI has exactly one engine instance (mutated in place
        // by cold-swap), so a fixed provider is semantically equivalent to
        // the old captured reference — but using the provider-based
        // primary init (rather than the `engine:` back-compat convenience)
        // lets us also plumb the configured stall-watchdog timeout (SRV-4).
        // A2d-2: continuous batching is on by default when the resident engine
        // supports it. The CLI's single engine instance is the seam directly (a
        // fixed reference is correct here — it is mutated in place by cold-swap).
        // A non-batch engine casts to `nil`, so the seam is simply absent and every
        // request keeps the legacy single-stream path (zero regression). The
        // per-model coverage gate inside `submit` routes uncoverable models
        // (VLM/off-allowlist/non-dense) to the legacy path too.
        let server = HummingbirdServer(
            engineProvider: { engine },
            modelResolver: resolver,
            modelLister: lister,
            apiKey: apiKey ?? ctx.settings.serverAPIKey,
            stallTimeoutSeconds: TimeInterval(ctx.settings.generationStallTimeoutSeconds),
            batchServing: engine as? (any BatchGenerationServing)
        )
        let actualPort = try await server.start(preferredPort: port)

        let startedAt = Date()
        let record = PIDFile.Record(
            pid: getpid(),
            port: actualPort,
            modelID: model,
            startedAt: startedAt,
            owner: .cli
        )
        try PIDFile.write(record)

        // Register SIGINT / SIGTERM handlers for graceful shutdown.
        // SwiftTUI intercepts SIGINT internally, but in plain mode we need
        // to handle it ourselves.
        let stopFlag = UnsafeSendable(DispatchSemaphore(value: 0))
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        sigintSource.setEventHandler {
            stopFlag.value.signal()
        }
        sigintSource.resume()

        let sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        sigtermSource.setEventHandler {
            stopFlag.value.signal()
        }
        sigtermSource.resume()

        // Print status regardless of TUI mode (TUI is plain stdout in v0.1)
        ServeDashboard.printStatus(port: actualPort, modelID: model ?? "(none)")

        // Wait for signal
        await withCheckedContinuation { continuation in
            DispatchQueue.global().async {
                stopFlag.value.wait()
                continuation.resume()
            }
        }

        print("\nStopping server…")
        try? PIDFile.clear()
        await server.stop()
        print("Server stopped.")
    }
}

// MARK: - Helpers

/// Wrapper to pass a non-Sendable value across async boundaries under Swift 6.
private struct UnsafeSendable<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
