// Copyright © 2026 macMLX. English comments only.

import Foundation
import Jinja
import XCTest

/// A chat template may name a loop variable after a block tag. Qwen4's does:
/// it walks an assistant message's tool calls with `{% for call in ... %}`.
/// swift-jinja 3.2.1 refused to parse that ("Expected identifier but found
/// call"), which failed every request to the model; 3.4.0 accepts it
/// (huggingface/swift-jinja#118). This holds the floor in `Package.swift`.
///
/// UNGATED: no weights and no Metal.
final class BlockTagNameAsVariableTests: XCTestCase {

    func testALoopVariableNamedCallRenders() throws {
        let template = try Jinja.Template(
            "{% for call in calls %}<{{ call.name }}>{% endfor %}",
            with: .init(lstripBlocks: true, trimBlocks: true))
        let calls: [[String: String]] = [["name": "get_weather"], ["name": "Bash"]]
        let rendered = try template.render(["calls": try Jinja.Value(any: calls)])
        XCTAssertEqual(rendered, "<get_weather><Bash>")
    }
}
