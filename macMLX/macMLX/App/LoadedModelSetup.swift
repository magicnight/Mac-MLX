import Foundation
import MacMLXCore

/// What the app does after any model load, whichever surface started it: read
/// the model's stored parameters into the Inspector's view model, then apply
/// the LoRA adapter pinned in them.
///
/// The adapter is a head start: the engine leaves a model that is in use as it
/// is, and the next chat message, which names the adapter, has it put on.
///
/// Loads can overlap, and every step here waits, so another model may have
/// become current by the time one returns.
@MainActor
struct LoadedModelSetup {
    let parameters: ParametersViewModel
    let coordinator: EngineCoordinator
    let logs: LogManager
    let adaptersDirectory: URL
    /// Lists the adapters under a directory.
    let scanAdapters: @Sendable (URL) async -> [LocalAdapter]

    func run(for model: LocalModel) async {
        // Setups can start in another order than the loads finished. Only the
        // current model's parameters may end up in the view model; this one is
        // set up again when it is next switched to.
        guard coordinator.currentModel?.id == model.id else { return }
        await parameters.loadForModel(model.id)

        // A newer load took over the view model in the meantime, so what it
        // holds belongs to that model.
        guard parameters.currentModelID == model.id else { return }
        guard let adapterName = parameters.parameters.adapterName, !adapterName.isEmpty
        else { return }

        // Failures are logged and dropped: the model still works without the
        // adapter.
        let scanned = await scanAdapters(adaptersDirectory)
        guard let adapter = scanned.first(where: { $0.name == adapterName }) else {
            await logs.log(
                "LoRA adapter '\(adapterName)' configured for \(model.id) but not found under \(adaptersDirectory.path)",
                level: .warning,
                category: .engine
            )
            return
        }
        // The model's own engine: the active one may be another model's by now.
        guard let engine = await coordinator.pool.engine(for: model.id) else { return }
        do {
            try await engine.applyAdapter(adapter)
        } catch {
            await logs.log(
                "LoRA adapter '\(adapterName)' failed to apply: \(error.localizedDescription)",
                level: .error,
                category: .engine
            )
        }
    }
}
