// TightLoadAlert.swift
// macMLX
//
// The question asked before the user loads a model that is tight on memory.

import AppKit
import MacMLXCore

@MainActor
enum TightLoadAlert {
    /// The alert's wording, apart from AppKit so it can be read in tests.
    static func message(model: LocalModel, weightBytes: Int64, physicalBytes: UInt64) -> String {
        "\(model.displayName) weighs \(MemoryFit.gigabytes(UInt64(max(0, weightBytes)))) and this Mac has "
            + "\(MemoryFit.gigabytes(physicalBytes)) of memory. It may run slowly or run out of memory."
    }

    /// Asks whether to load `model` anyway. `true` loads it.
    static func confirm(model: LocalModel, weightBytes: Int64, physicalBytes: UInt64) -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "This model is tight on memory"
        alert.informativeText = message(model: model, weightBytes: weightBytes, physicalBytes: physicalBytes)
        alert.addButton(withTitle: "Load Anyway")
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }
}
