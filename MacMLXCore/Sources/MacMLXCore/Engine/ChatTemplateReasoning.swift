import Foundation

/// Whether a model's chat template can be handed an assistant turn's
/// reasoning apart from its content.
enum ChatTemplateReasoning {
    /// The message key `MLXSwiftEngine.injectingReasoning` sets.
    static let key = "reasoning_content"

    /// Whether `templates` read ``key``. Of several named templates every one
    /// must, since which is used depends on the request. False for none.
    static func isRead(by templates: [String]) -> Bool {
        !templates.isEmpty && templates.allSatisfy { $0.contains(key) }
    }

    /// The templates the tokenizer loaded from `modelDirectory` may render
    /// with: `override` when there is one, else the checkpoint's own, looked
    /// up in the order swift-transformers does (`chat_template.jinja`,
    /// `chat_template.json`, `tokenizer_config.json`). Empty when there is no
    /// readable template.
    static func templates(modelDirectory: URL, override: String?) -> [String] {
        override.map { [$0] } ?? checkpointTemplates(modelDirectory)
    }

    private static func checkpointTemplates(_ directory: URL) -> [String] {
        let jinja = directory.appendingPathComponent("chat_template.jinja")
        if FileManager.default.fileExists(atPath: jinja.path) {
            return (try? String(contentsOf: jinja, encoding: .utf8)).map { [$0] } ?? []
        }
        for name in ["chat_template.json", "tokenizer_config.json"] {
            guard let data = try? Data(contentsOf: directory.appendingPathComponent(name)),
                  let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let template = config["chat_template"]
            else { continue }
            if let single = template as? String { return [single] }
            return (template as? [[String: Any]])?.compactMap { $0["template"] as? String } ?? []
        }
        return []
    }
}
