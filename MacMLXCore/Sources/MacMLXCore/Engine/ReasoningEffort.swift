/// How hard a model is asked to think, lowest first. The union of the words
/// clients send and templates accept.
enum ReasoningEffort: Int, CaseIterable, Comparable, Sendable {
    case off, minimal, low, medium, high, xhigh, max

    /// The chat template variable that carries it.
    static let templateKey = "reasoning_effort"

    init?(word: String) {
        guard let level = Self.allCases.first(where: { $0.words.contains(word) }) else { return nil }
        self = level
    }

    /// Every spelling of this level; only the lowest has two.
    var words: [String] {
        self == .off ? ["off", "none"] : ["\(self)"]
    }

    /// Whether a request for this level asks for no thinking at all.
    var disablesThinking: Bool { self <= .minimal }

    static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
}
