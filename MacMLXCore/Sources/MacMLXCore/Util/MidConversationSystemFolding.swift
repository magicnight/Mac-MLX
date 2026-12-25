// Copyright © 2026 macMLX. English comments only.

/// Places a conversation's system turns where every chat template accepts them.
///
/// Agent clients interleave instructions with the conversation: the Responses
/// API carries `system` / `developer` items anywhere in `input`, and Claude
/// Code sends `role:"system"` turns between (and after) its turns. Many chat
/// templates (Gemma's among them) reject a system turn anywhere but first, and
/// macMLX renders the system prompt once, ahead of the messages
/// (`GenerateRequest.systemPrompt`). So:
///
///  - the system turns before the first other turn are joined, in order, with
///    a blank line into the system prompt;
///  - a later system turn whose previous message is a user turn is appended to
///    that turn's text, after a blank line; with `appendsToToolTurns`, one
///    after a tool turn is appended to it the same way (after several tool
///    turns, to the last one);
///  - any other later system turn (after an assistant turn, or a tool turn
///    without `appendsToToolTurns`) opens a new user turn at its own position
///    carrying its text. Further system
///    turns append to it like any user turn, and a user turn directly after it
///    is merged into it: its text follows the system text, and the merged
///    turn keeps that user turn's id and images.
///
/// A system turn that would open a user turn while the assistant turn's tool
/// calls still wait for a result is held back and placed, by the same rules,
/// after the last of the results. A user turn in between would cut the results
/// off from their call: Gemma 4's template reads them only up to the first
/// message that is not one, and drops the rest without an error. If the results
/// never come, it is placed before the next other turn, or at the end.
///
/// `appendsToToolTurns` is for `/v1/messages`. Claude Code ends every request
/// in a tool loop with a system turn after the tool result, and it is
/// metadata (`<total_tokens>…</total_tokens>`). Opened as a user turn, the
/// thinking templates (Qwen3.x, Mellum2) take it for a new query, since they
/// count any user turn that is not a tool response as one, and stop
/// rendering the reasoning of the loop's assistant turns. `/v1/responses`
/// keeps opening a user turn: a Codex developer item after a tool output is
/// an instruction (a permissions change, say), and inside the tool response
/// the model could take it for untrusted tool output. `/v1/chat/completions`
/// does the same.
///
/// The rule is position-stable, because the prompt cache depends on it:
/// clients replay the whole conversation every turn, and macMLX reuses the
/// longest common token prefix between consecutive prompts. A system turn
/// only ever changes the message just before it (or the one it opens), never
/// an earlier one, and never the system prompt once the conversation has
/// begun — so the rendering of a history is a prefix of the rendering of that
/// history extended, except that its last message may grow by appended text.
/// (A history that ends between a call and its result is no request a client
/// makes, so an instruction held back there moving behind the result costs
/// nothing.)
/// One case goes further: when the user turn merged into an opened turn
/// carries images, the last message gains them too, and a VLM's template may
/// render them ahead of the text, so that message's tokens can shift from
/// where its images go. It is still only the last message.
/// (Folding into the NEXT user turn would move a trailing reminder from one
/// turn to another as the conversation grows and re-prefill everything after
/// the system prompt every turn.)
///
/// A system turn's images cannot go where its text goes — the system prompt
/// and a folded user turn's text are text — so each becomes the placeholder
/// ``omittedImage`` at the end of the turn's text. A system turn with no text
/// and no images is dropped.
///
/// Pure: the caller decides which wire roles count as system and builds
/// `.system` messages for them.
enum MidConversationSystemFolding {

    /// The separator between joined instruction texts.
    static let separator = "\n\n"

    /// What an image on a system turn becomes.
    static let omittedImage = "[image omitted from a system message]"

    /// Splits `messages` into a system prompt and system-free messages.
    ///
    /// - Parameter appendsToToolTurns: a system turn right after a tool turn
    ///   is appended to that turn instead of opening a user turn (see above).
    ///
    /// - Returns: `systemPrompt` is nil when no text ends up there; `messages`
    ///   holds every non-system message in order, plus the user turns opened
    ///   by system turns. A user turn that gains folded text keeps its id,
    ///   images and tool fields; every other message, an assistant turn's
    ///   reasoning included, passes through unchanged.
    static func fold(
        _ messages: [ChatMessage],
        appendsToToolTurns: Bool
    ) -> (systemPrompt: String?, messages: [ChatMessage]) {
        var systemParts: [String] = []
        var out: [ChatMessage] = []
        // Whether `out.last` is a user turn a system turn opened, which a user
        // turn directly after it merges into.
        var lastWasOpenedBySystem = false
        // The last assistant turn's calls with no result yet, and the system
        // texts held back until they have one.
        var unanswered: Set<String> = []
        var held: [String] = []

        func appendsToLast() -> Bool {
            guard let last = out.last else { return false }
            return last.role == .user || (appendsToToolTurns && last.role == .tool)
        }
        func place(_ text: String) {
            if appendsToLast(), let last = out.last {
                out[out.count - 1] = replacingContent(of: last, with: join([last.content, text]))
            } else {
                out.append(ChatMessage(role: .user, content: text))
                lastWasOpenedBySystem = true
            }
        }
        func placeHeld() {
            held.forEach(place)
            held = []
        }

        for message in messages {
            if message.role == .system {
                let text = systemText(message)
                guard !text.isEmpty else { continue }
                if out.isEmpty {
                    systemParts.append(text)
                } else if !unanswered.isEmpty, !held.isEmpty || !appendsToLast() {
                    held.append(text)
                } else {
                    place(text)
                }
                continue
            }
            if message.role == .tool {
                out.append(message)
                lastWasOpenedBySystem = false
                if let id = message.toolCallID { unanswered.remove(id) }
                if unanswered.isEmpty { placeHeld() }
                continue
            }
            placeHeld()
            unanswered = Set((message.toolCalls ?? []).map(\.id))
            if message.role == .user, lastWasOpenedBySystem, let opened = out.last {
                out[out.count - 1] = replacingContent(of: message, with: join([opened.content, message.content]))
            } else {
                out.append(message)
            }
            lastWasOpenedBySystem = false
        }
        placeHeld()

        let prompt = join(systemParts)
        return (prompt.isEmpty ? nil : prompt, out)
    }

    /// A system turn's text, one placeholder line per image after it.
    private static func systemText(_ message: ChatMessage) -> String {
        ([message.content] + message.images.map { _ in omittedImage })
            .filter { !$0.isEmpty }
            .joined(separator: "\n")
    }

    /// Joins texts with the separator, skipping empty ones so an empty turn
    /// adds no stray blank line.
    private static func join(_ parts: [String]) -> String {
        parts.filter { !$0.isEmpty }.joined(separator: separator)
    }

    private static func replacingContent(of message: ChatMessage, with content: String) -> ChatMessage {
        ChatMessage(
            id: message.id,
            role: message.role,
            content: content,
            images: message.images,
            toolCallID: message.toolCallID,
            toolCalls: message.toolCalls,
            reasoning: message.reasoning
        )
    }
}
