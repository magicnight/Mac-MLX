import Foundation

/// The `<think>` block an assistant turn's text begins with, and the answer
/// after it.
///
/// The app and `macmlx run` keep a turn as one text whose reasoning, if it
/// has any, comes first and is marked (see
/// `InferenceEngine.generateMarkingReasoning(_:)`). This is how that text is
/// taken apart again: by the engine when it replays the turn, and by the app
/// for Copy and Read Aloud, so all of them agree on what the answer is.
///
/// Only a block at the very start counts. A `<think>` further in is part of
/// the answer, which may be about the tag, unlike in
/// `MessageSegmenter.splitReasoning(_:)`, which collects every block.
public struct LeadingThinkBlock: Equatable, Sendable {
    /// The reasoning, without the newlines around it. May be empty.
    public let reasoning: String
    /// The text after the block, without the newlines before it. Empty when
    /// the block is not closed.
    public let answer: String
    /// False when the turn ended while the model was still thinking.
    public let isClosed: Bool

    static let open = "<think>"
    private static let close = "</think>"

    /// What closes a block that was cut off, before more text is added.
    static let closing = "\n</think>\n\n"

    /// Nil when `text` does not begin with `<think>` (whitespace aside).
    public init?(_ text: String) {
        let trimmed = text.drop(while: \.isWhitespace)
        guard trimmed.hasPrefix(Self.open) else { return nil }
        var body = trimmed.dropFirst(Self.open.count)
        // A model can write the opener its prompt already gave it.
        let repeated = body.drop(while: \.isWhitespace)
        if repeated.hasPrefix(Self.open) { body = repeated.dropFirst(Self.open.count) }

        let close = body.range(of: Self.close)
        isClosed = close != nil
        reasoning = String(body[..<(close?.lowerBound ?? body.endIndex)]).trimmingCharacters(in: .newlines)
        answer = close.map { String(body[$0.upperBound...].drop(while: \.isNewline)) } ?? ""
    }

    /// `text`, with its leading block closed if it was cut off.
    public static func closingIfOpen(_ text: String) -> String {
        guard let block = LeadingThinkBlock(text), !block.isClosed else { return text }
        return text + closing
    }
}
