import Foundation
import Testing

@testable import MacMLXCore

/// Which template file decides, in the order swift-transformers reads them.
@Suite("ChatTemplateReasoning")
struct ChatTemplateReasoningTests {

    private let reads = "{{ message.reasoning_content }}"
    private let ignores = "{{ message.content }}"

    private func isRead(_ files: [String: String], override: String? = nil) throws -> Bool {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("macmlx-template-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for (name, text) in files {
            try Data(text.utf8).write(to: dir.appendingPathComponent(name))
        }
        return ChatTemplateReasoning.isRead(
            by: ChatTemplateReasoning.templates(modelDirectory: dir, override: override))
    }

    private func config(_ template: Any) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: ["chat_template": template]), as: UTF8.self)
    }

    @Test
    func eachPlaceATemplateCanBeIsRead() throws {
        #expect(try isRead(["chat_template.jinja": reads]))
        #expect(try isRead(["chat_template.json": config(reads)]))
        #expect(try isRead(["tokenizer_config.json": config(reads)]))
        #expect(try !isRead(["chat_template.jinja": ignores]))
        #expect(try !isRead(["tokenizer_config.json": config(ignores)]))
    }

    @Test
    func theFileSwiftTransformersPrefersDecides() throws {
        #expect(try !isRead(["chat_template.jinja": ignores, "tokenizer_config.json": config(reads)]))
        #expect(try !isRead(["chat_template.json": config(ignores), "tokenizer_config.json": config(reads)]))
        #expect(try isRead(["chat_template.jinja": reads, "chat_template.json": config(ignores)]))
    }

    @Test
    func anOverrideDecidesAlone() throws {
        #expect(try !isRead(["chat_template.jinja": reads], override: ignores))
        #expect(try isRead(["chat_template.jinja": ignores], override: reads))
    }

    /// Which named template renders depends on the request's tools.
    @Test
    func everyNamedTemplateMustReadIt() throws {
        func named(_ a: String, _ b: String) throws -> String {
            try config([["name": "default", "template": a], ["name": "tool_use", "template": b]])
        }
        #expect(try isRead(["tokenizer_config.json": named(reads, reads)]))
        #expect(try !isRead(["tokenizer_config.json": named(reads, ignores)]))
    }

    @Test
    func noTemplateReadsNothing() throws {
        #expect(try !isRead([:]))
        #expect(try !isRead(["tokenizer_config.json": "{}"]))
        #expect(try !isRead(["tokenizer_config.json": "not json"]))
        #expect(try !isRead(["tokenizer_config.json": config([Any]())]))
    }
}
