// ParametersViewModel.swift
// macMLX
//
// @Observable facade over ModelParametersStore (MacMLXCore). Holds the
// parameters for the currently-loaded model, auto-reloads when the model
// changes, and debounce-persists slider drags. The file may also be edited by
// hand, so a save writes only what was changed here.

import Foundation
import MacMLXCore

@Observable
@MainActor
final class ParametersViewModel {

    // MARK: - State

    /// Parameters for the current model — driven by the Inspector UI.
    /// Default values until `loadForModel(_:)` fires on first model load.
    var parameters: ModelParameters = .default

    /// HF-style ID of the model `parameters` belongs to. Nil if no model
    /// is loaded; writes to `parameters` are not persisted in that case.
    var currentModelID: String?

    /// Why changes are not reaching the model's file, for the Inspector to
    /// show. Nil while the file can be read and written.
    private(set) var fileProblem: String?

    // MARK: - Private

    private let store: any ParameterFileStore
    /// What the file held when it was last read or written. The difference
    /// from `parameters` is what has been changed here and not saved yet.
    private var base: ModelParameters = .default
    /// Set by a reset: the next save replaces the file instead of merging.
    private var replacesFile = false
    /// The model asked for last; an older load that finishes late is dropped.
    private var requestedModelID: String?
    private var saveTask: Task<Void, Never>?
    /// The latest write. Each one waits for the one before it.
    private var writeTask: Task<Void, Never>?

    // MARK: - Init

    init(store: any ParameterFileStore) {
        self.store = store
    }

    // MARK: - Public API

    /// Read the stored overrides for `modelID` into `parameters`. For the
    /// model that is already current this picks up edits made to the file,
    /// and keeps changes made here that are not saved yet.
    func loadForModel(_ modelID: String?) async {
        requestedModelID = modelID
        await flush()

        var stored = ModelParameters.default
        var problem: String?
        if let modelID {
            do { stored = try await store.read(for: modelID) } catch { problem = Self.describe(error) }
        }
        guard requestedModelID == modelID else { return }

        if modelID != currentModelID {
            saveBeforeLeaving()
            currentModelID = modelID
            base = stored
            parameters = stored
            fileProblem = problem
        } else {
            if problem == nil { adopt(stored, keepingChangesSince: base) }
            // A failed save stays reported for as long as it is unsaved.
            if problem != nil || !hasUnsavedChanges { fileProblem = problem }
        }
    }

    /// Persist the changes made to `parameters`. Debounced by 300 ms
    /// so rapid slider drags collapse into a single disk write.
    func persist() {
        guard currentModelID != nil else { return }
        saveTask?.cancel()
        saveTask = Task {
            try? await Task.sleep(for: .milliseconds(300))
            guard !Task.isCancelled else { return }
            await write()
        }
    }

    /// Save now instead of waiting for the debounce, and return once the
    /// file is written.
    func flush() async {
        saveTask?.cancel()
        await write()
    }

    /// Reset to factory defaults and persist. Replaces the whole file,
    /// including settings the Inspector does not show.
    func resetToDefaults() {
        parameters = .default
        replacesFile = true
        persist()
    }

    // MARK: - Saving

    private var hasUnsavedChanges: Bool { replacesFile || parameters != base }

    private func write() async {
        let previous = writeTask
        let task = Task {
            await previous?.value
            await writeChanges()
        }
        writeTask = task
        await task.value
    }

    private func writeChanges() async {
        guard let modelID = currentModelID, hasUnsavedChanges else { return }
        let edited = parameters
        let replaces = replacesFile
        replacesFile = false
        do {
            let stored = try await Self.save(edited, since: base, replaces: replaces, for: modelID, in: store)
            guard currentModelID == modelID else { return }
            adopt(stored, keepingChangesSince: edited)
            fileProblem = nil
        } catch {
            guard currentModelID == modelID else { return }
            replacesFile = replacesFile || replaces
            fileProblem = Self.describe(error)
        }
    }

    /// Save what changed while the next model's file was being read.
    private func saveBeforeLeaving() {
        saveTask?.cancel()
        defer { replacesFile = false }
        guard let modelID = currentModelID, hasUnsavedChanges else { return }
        let previous = writeTask
        writeTask = Task { [store, edited = parameters, base, replaces = replacesFile] in
            await previous?.value
            _ = try? await Self.save(edited, since: base, replaces: replaces, for: modelID, in: store)
        }
    }

    private static func save(
        _ edited: ModelParameters, since base: ModelParameters, replaces: Bool,
        for modelID: String, in store: any ParameterFileStore
    ) async throws -> ModelParameters {
        guard replaces else { return try await store.merge(edited, since: base, for: modelID) }
        try await store.save(edited, for: modelID)
        return edited
    }

    private func adopt(_ stored: ModelParameters, keepingChangesSince saved: ModelParameters) {
        base = stored
        // After a reset nothing from the file may come back.
        guard !replacesFile else { return }
        let current = parameters.changes(since: saved, appliedTo: stored)
        // Assigning an equal value would still redraw the system prompt editor.
        if current != parameters { parameters = current }
    }

    private static func describe(_ error: any Error) -> String {
        error is DecodingError
            ? "This model's parameter file is not valid JSON or lacks a field. Changes are not saved until it is fixed or reset."
            : "This model's parameters could not be saved or read: \(error.localizedDescription)"
    }
}
