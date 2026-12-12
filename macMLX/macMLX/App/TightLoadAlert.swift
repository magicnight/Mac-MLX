// TightLoadAlert.swift
// macMLX
//
// What the user is shown when a model they chose is tight on memory (a
// question) or too large to load (a notice).

import AppKit
import MacMLXCore

@MainActor
enum TightLoadAlert {
    /// The question's wording, apart from AppKit so it can be read in tests.
    static func message(model: LocalModel, weightBytes: Int64, physicalBytes: UInt64) -> String {
        "\(model.displayName) weighs \(MemoryFit.gigabytes(UInt64(max(0, weightBytes)))) and this Mac has "
            + "\(MemoryFit.gigabytes(physicalBytes)) of memory. It may run slowly or run out of memory."
    }

    /// Asks whether to load `model` anyway. `true` loads it.
    static func confirm(model: LocalModel, weightBytes: Int64, physicalBytes: UInt64) async -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "This model is tight on memory"
        alert.informativeText = message(model: model, weightBytes: weightBytes, physicalBytes: physicalBytes)
        alert.addButton(withTitle: "Load Anyway")
        alert.addButton(withTitle: "Cancel")
        return await present(alert) == .alertFirstButtonReturn
    }

    /// Tells the user a model they chose was refused as too large.
    static func reportRefusal(model: LocalModel, error: Error) async {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "\(model.displayName) was not loaded"
        alert.informativeText = error.localizedDescription
        alert.addButton(withTitle: "OK")
        _ = await present(alert)
    }

    /// Shows `alert` as a sheet on the front window and waits for the answer
    /// without blocking the main actor: the server and a streaming chat hop
    /// to it on every request and must keep running while the alert is up.
    /// `runModal` would hold the main actor for as long as it is open, so it
    /// is only the fallback for when there is no window to attach to.
    private static func present(_ alert: NSAlert) async -> NSApplication.ModalResponse {
        if let window = NSApp.keyWindow ?? NSApp.mainWindow {
            return await alert.beginSheetModal(for: window)
        }
        return alert.runModal()
    }
}
