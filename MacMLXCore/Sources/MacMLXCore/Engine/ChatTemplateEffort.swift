/// Puts a reasoning effort into the words a chat template accepts.
///
/// Templates disagree on them. Qwen4 raises on anything but `xhigh`, `high`,
/// `low` and `off`; gpt-oss writes whatever it is given into the prompt. The
/// words are read off the template's text, not by running it.
struct ChatTemplateEffort: Sendable {
    private static let switchKey = "enable_thinking"

    private let isRead: Bool
    private let readsSwitch: Bool
    /// The words the template accepts, lowest level first.
    private let words: [(level: ReasoningEffort, word: String)]

    /// `templates` are what the tokenizer may render with (see
    /// ``ChatTemplateReasoning/templates(modelDirectory:override:)``).
    init(templates: [String] = []) {
        isRead = templates.contains { $0.contains(ReasoningEffort.templateKey) }
        readsSwitch = templates.contains { $0.contains(Self.switchKey) }
        guard isRead else {
            words = []
            return
        }
        let quoted = ReasoningEffort.allCases.flatMap { level in
            level.words.map { (level: level, word: $0) }
        }.filter { entry in
            templates.contains { $0.contains("'\(entry.word)'") || $0.contains("\"\(entry.word)\"") }
        }
        // A single word is a default, not a list (gpt-oss quotes `medium`).
        words = quoted.count > 1 ? quoted : [ReasoningEffort.low, .medium, .high].map { ($0, "\($0)") }
    }

    /// The template variables with the effort made one the template accepts.
    /// Thinking switched off wins over an effort where the template reads
    /// both: Qwen4 raises on the pair. A value that is no level is left alone.
    func resolving(_ context: [String: any Sendable]?) -> [String: any Sendable]? {
        guard isRead, var context, let word = context[ReasoningEffort.templateKey] as? String else {
            return context
        }
        if readsSwitch, context[Self.switchKey] as? Bool == false {
            context[ReasoningEffort.templateKey] = nil
        } else if !words.contains(where: { $0.word == word }), let level = ReasoningEffort(word: word) {
            // Nearest level; `words` runs upwards, so `<=` lets a tie go up.
            func distance(_ other: ReasoningEffort) -> Int { abs(other.rawValue - level.rawValue) }
            let nearest = words.dropFirst().reduce(words[0]) {
                distance($1.level) <= distance($0.level) ? $1 : $0
            }
            context[ReasoningEffort.templateKey] = nearest.word
        }
        return context
    }
}
