import Foundation
import Jinja
import MLXLMCommon
@preconcurrency import Tokenizers

// MARK: - Tokenizer loader

/// Concrete `TokenizerLoader` that uses the HuggingFace swift-transformers library.
///
/// This is the manual equivalent of the `#huggingFaceTokenizerLoader()` macro
/// from MLXHuggingFace, inlined here so MacMLXCore does not need the macro-only
/// MLXHuggingFace product. Shared by both the generation engine (`MLXSwiftEngine`)
/// and the embedding engine (`EmbeddingEngine`), which each hand it to their
/// respective `loadContainer(from:using:)` factory call.
struct HuggingFaceTokenizerLoader: TokenizerLoader, @unchecked Sendable {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await AutoTokenizer.from(modelFolder: directory)
        // Resolve a per-model chat-template override (user file → built-in by
        // model_type → checkpoint default) BEFORE any template compilation. A
        // model with no override yields `resolved == nil` here and is
        // byte-for-byte unchanged. Log both outcomes worth knowing about — an
        // applied override, AND a user override file that was present but
        // unusable (empty / unreadable / not valid UTF-8) — never silent either
        // way.
        let resolution = ChatTemplateOverride.resolveDetailed(modelDirectory: directory)
        if let skippedReason = resolution.skippedUserFileReason {
            await LogManager.shared.warning(
                "Chat-template user override \(ChatTemplateOverride.userOverrideFilename) "
                    + "found but \(skippedReason) — ignoring, falling back to "
                    + (resolution.resolved?.source ?? "the checkpoint's own template")
                    + " for model at \(directory.lastPathComponent)",
                category: .inference
            )
        }
        if let override = resolution.resolved {
            await LogManager.shared.info(
                "Chat-template override applied (\(override.source)) "
                    + "for model at \(directory.lastPathComponent)",
                category: .inference
            )
        }
        let template = resolution.resolved?.template
        let templates = ChatTemplateReasoning.templates(modelDirectory: directory, override: template)
        return TokenizerBridge(
            upstream, chatTemplateOverride: template,
            templateReadsReasoning: ChatTemplateReasoning.isRead(by: templates),
            templateEffort: ChatTemplateEffort(templates: templates))
    }
}

/// Bridge between `Tokenizers.Tokenizer` (swift-transformers) and `MLXLMCommon.Tokenizer`.
struct TokenizerBridge: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private let upstream: any Tokenizers.Tokenizer
    /// When non-nil, this Jinja template is applied INSTEAD of the checkpoint's
    /// own `chat_template` (see ``ChatTemplateOverride``). Passed to
    /// swift-transformers as a `.literal`, which the library prefers over the
    /// tokenizer-config template — the substitution therefore happens before any
    /// template compilation.
    private let chatTemplateOverride: String?

    /// Whether the template this renders with reads a turn's
    /// `reasoning_content` (see ``ChatTemplateReasoning``).
    let templateReadsReasoning: Bool

    /// The reasoning efforts that template accepts.
    private let templateEffort: ChatTemplateEffort

    init(
        _ upstream: any Tokenizers.Tokenizer, chatTemplateOverride: String? = nil,
        templateReadsReasoning: Bool = false, templateEffort: ChatTemplateEffort = ChatTemplateEffort()
    ) {
        self.upstream = upstream
        self.chatTemplateOverride = chatTemplateOverride
        self.templateReadsReasoning = templateReadsReasoning
        self.templateEffort = templateEffort
    }

    /// `addSpecialTokens: false` MUST mean no special tokens. Up to
    /// swift-transformers 1.3.5, `RobertaProcessing.postProcess` ignored the
    /// flag and always wrapped the tokens in `<s> … </s>` (its `BertProcessing`
    /// and `TemplateProcessing` honoured it); 1.4.0 fixed that
    /// (huggingface/swift-transformers#400), and the bypass below stays as the
    /// one path that does not depend on a post-processor getting it right.
    /// mlx-swift-lm's pair encoders rely on the flag: they encode
    /// the query and the document bare and add the special tokens themselves,
    /// so a RoBERTa-tokenizer reranker received `<s><s> q </s></s> </s><s> d
    /// </s></s>` and scored a different input — top-1 flipped on
    /// `cross-encoder/nli-MiniLM2-L6-H768` against the PyTorch reference, with
    /// no error anywhere. When no special tokens are wanted, bypass the
    /// post-processor: tokenize, then map tokens to ids. For the post-processors
    /// that do honour the flag this is the same sequence they would return
    /// (checked against 16 local tokenizers: byte-level BPE, SentencePiece
    /// BPE, WordPiece and Unigram). The `?? unknown` is unreachable in
    /// practice — every tokenizer model's `convertTokenToId` already falls
    /// back to its unknown id, so a `nil` here means the model has none —
    /// and is spelled out so a vocabulary gap degrades to an unknown token
    /// rather than the library's force-unwrap trap.
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        guard !addSpecialTokens else {
            return upstream.encode(text: text, addSpecialTokens: true)
        }
        let unknown = upstream.unknownTokenId ?? 0
        return upstream.tokenize(text: text).map { upstream.convertTokenToId($0) ?? unknown }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    /// What a template said in `raise_exception("…")`. swift-jinja keeps the
    /// text in an internal property and gives the error no description, so
    /// `localizedDescription` would be a generic sentence without it.
    private static func describe(_ exception: TemplateException) -> String {
        guard let message = Mirror(reflecting: exception).descendant("message") as? String else {
            return "the model's chat template raised an error without a message."
        }
        return "the model's chat template raised an error: \(message)"
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext,
            addGenerationPrompt: true)
    }

    /// The protocol requirement above with the generation prompt made a
    /// choice. `MLXLMCommon.Tokenizer` always renders with the generation
    /// prompt; the history-boundary prompt-cache snapshot (see
    /// ``HistoryBoundary``) also needs the same chat rendered without it, the
    /// way the next turn will render this turn's messages. Both renders go
    /// through this one call, so they differ in nothing but the flag.
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?,
        addGenerationPrompt: Bool
    ) throws -> [Int] {
        do {
            // `.literal` wins over the config template in swift-transformers;
            // `nil` selects the checkpoint's own. Called through the
            // `any Tokenizer` existential, so every parameter of the protocol
            // requirement is explicit (no default args): `truncation: false`
            // and `maxLength: nil` are what swift-transformers' own
            // `applyChatTemplate(messages:tools:additionalContext:)` passes.
            return try upstream.applyChatTemplate(
                messages: messages,
                chatTemplate: chatTemplateOverride.map { .literal($0) },
                addGenerationPrompt: addGenerationPrompt,
                truncation: false,
                maxLength: nil,
                tools: tools,
                additionalContext: templateEffort.resolving(additionalContext))
        } catch let tokenizerError as Tokenizers.TokenizerError {
            // The callers fall back to plain text on mlx-swift-lm's own error.
            if case .missingChatTemplate = tokenizerError {
                throw MLXLMCommon.TokenizerError.missingChatTemplate
            }
            throw tokenizerError
        } catch let exception as TemplateException {
            throw EngineError.promptPreparationFailed(reason: Self.describe(exception))
        }
    }
}
